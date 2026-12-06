"""Measure what each shot's camera sees, and have the model fix the shots that fail.

The model that designs sets cannot look at pictures, so this stands in for its eyes: for every
shot it works out, from the built geometry, whether each character is in frame, how large, seen
from the front or the back, and what stands between them and the lens. Shots that break the
rules for their shot size are sent back to the model with those numbers.

CLI: python -m mediastudio.sets.framing <set.json> --breakdown <breakdown.json> [--fix] [-o out]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from ..breakdown.schema import Breakdown
from .geometry import build_meshes, shape_mesh
from .schema import Mark, SetSpec, Shape, ShotSetup

FIGURE_M = 1.7  # the stand-in's height; its head centre is at HEAD_M
HEAD_M = 1.57
SENSOR_MM = 36.0
ASPECT = 16 / 9
BLOCKED_M = 0.6
TOOL_NAME = "record_shots"
MAX_ROUNDS = 3
MAX_TOKENS = 64000
BATCH = 3  # failing shots per model call: the model reasons at length about each one

# Figure height as a multiple of frame height that each shot size should give.
SCALE = {
    "EWS": (0.0, 0.3),
    "WS": (0.12, 0.7),
    "FS": (0.55, 1.25),
    "MS": (1.2, 2.8),
    "MCU": (2.5, 5.0),
    "CU": (4.0, 10.0),
    "ECU": (8.0, 40.0),
    "OTS": (1.0, 5.0),
}
ALL_IN_FRAME = {"EWS", "WS", "FS"}
NEEDS_FACE = {"MS", "MCU", "CU", "ECU", "OTS"}
OBJECT_SIZES = {"CU", "ECU", "INSERT"}


def _basis(eye: np.ndarray, target: np.ndarray):
    fwd = target - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    up = np.array([0, 0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([0, 1.0, 0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    return fwd, right, np.cross(right, fwd)


class Tris:
    """A bag of named triangles that rays can be cast against."""

    def __init__(self, parts: list[tuple[str, np.ndarray, np.ndarray]]):
        self.names = [p[0] for p in parts]
        if parts:
            self.v0 = np.concatenate([v[f[:, 0]] for _, v, f in parts]).astype(float)
            self.e1 = np.concatenate([v[f[:, 1]] - v[f[:, 0]] for _, v, f in parts]).astype(float)
            self.e2 = np.concatenate([v[f[:, 2]] - v[f[:, 0]] for _, v, f in parts]).astype(float)
            self.owner = np.concatenate([np.full(len(f), k) for k, (_, _, f) in enumerate(parts)])
        else:
            self.v0 = self.e1 = self.e2 = np.zeros((0, 3))
            self.owner = np.zeros(0, int)

    def cast(self, origin, direction, skip: str | None = None) -> tuple[float, str | None]:
        """Distance to the first triangle hit along a unit direction, and whose it is."""
        if not len(self.v0):
            return np.inf, None
        p = np.cross(direction, self.e2)
        det = np.einsum("ij,ij->i", self.e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = origin - self.v0
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, self.e1)
        v = (q @ direction) * inv
        t = np.einsum("ij,ij->i", q, self.e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
        if skip is not None and skip in self.names:
            hit &= self.owner != self.names.index(skip)
        if not hit.any():
            return np.inf, None
        k = int(np.argmin(np.where(hit, t, np.inf)))
        return float(t[k]), self.names[int(self.owner[k])]


def _standin(mark: Mark, feet: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    bv, bf = shape_mesh(Shape(shape="cylinder", size=(0.38, 0.38, 1.45)))
    hv, hf = shape_mesh(Shape(shape="sphere", size=(0.26, 0.26, 0.26)))
    v = np.concatenate([bv, hv + [0, 0, 1.44]]) + feet
    return f"character {mark.character_id}", v, np.concatenate([bf, hf + len(bv)])


@dataclass
class Seen:
    """How one character appears in one shot."""

    character_id: str
    head: tuple[float, float, float]  # set coordinates: x, y, height above the ground there
    facing_deg: float
    distance_m: float
    in_frame: bool
    screen: tuple[float, float] | None  # head position, 0..1 from left and from top
    scale: float | None  # figure height / frame height
    turned_deg: float  # 0 = facing the lens, 180 = back to it
    blocked_by: str | None

    @property
    def visible(self) -> bool:
        return self.in_frame and self.blocked_by is None


@dataclass
class ShotReview:
    shot_id: str
    shot_size: str
    lens_mm: float
    clear_m: float | None  # how far the lens sees along its axis; None = open sky
    looks_at: str | None
    near_m: float | None = None  # nearest thing in the middle of the frame
    seen: list[Seen] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "shot_size": self.shot_size,
            "lens_mm": self.lens_mm,
            "lens_axis_clear_m": self.clear_m,
            "lens_axis_hits": self.looks_at,
            "characters": [
                {
                    "character_id": s.character_id,
                    "head_position": [round(c, 2) for c in s.head],
                    "faces_bearing_deg": s.facing_deg,
                    "distance_m": round(s.distance_m, 2),
                    "head_in_frame": s.in_frame,
                    "head_on_screen_xy": s.screen and [round(c, 2) for c in s.screen],
                    "figure_height_over_frame_height": s.scale and round(s.scale, 2),
                    "turned_from_lens_deg": round(s.turned_deg),
                    "blocked_by": s.blocked_by,
                }
                for s in self.seen
            ],
            "issues": self.issues,
        }


def target_distance(shot_size: str, lens_mm: float) -> float | None:
    """Camera-to-head distance that puts a figure in the middle of the range for a shot size."""
    if shot_size not in SCALE:
        return None
    lo, hi = SCALE[shot_size]
    mid = np.sqrt(max(lo, 0.08) * hi)
    return round(float(FIGURE_M * lens_mm / (SENSOR_MM / ASPECT * mid)), 2)


class Reviewer:
    """Builds the set's geometry once and reviews shot set-ups against it."""

    def __init__(self, spec: SetSpec, breakdown: Breakdown | None = None):
        meshes, self.ground = build_meshes(spec)
        self.tris = Tris([(m.name, np.asarray(m.v, float), np.asarray(m.f)) for m in meshes])
        self.has_terrain = spec.terrain is not None
        self.shots = {s.id: s for s in breakdown.shots} if breakdown else {}

    def _world(self, x, y, z) -> np.ndarray:
        return np.array([x, y, self.ground.at(x, y) + z], float)

    def _cast(self, people: Tris, origin, direction, skip=None) -> tuple[float, str | None]:
        a, b = self.tris.cast(origin, direction), people.cast(origin, direction, skip)
        return a if a[0] <= b[0] else b

    def review(self, setup: ShotSetup) -> ShotReview:
        shot = self.shots.get(setup.shot_id)
        size = (shot.shot_size if shot else "").upper().split()[0] if shot else ""
        cam = setup.camera
        eye, target = self._world(*cam.position), self._world(*cam.look_at)
        fwd, right, up = _basis(eye, target)
        tan_h = SENSOR_MM / 2 / cam.lens_mm
        tan_v = tan_h / ASPECT
        feet = {m.character_id: self._world(*m.position, m.height) for m in setup.marks}
        people = Tris([_standin(m, feet[m.character_id]) for m in setup.marks])

        clear, what = self._cast(people, eye, fwd)
        r = ShotReview(
            setup.shot_id, size, cam.lens_mm, None if np.isinf(clear) else round(clear, 2), what
        )
        hits = [(clear, what)] + [
            self._cast(people, eye, d / np.linalg.norm(d))
            for d in (
                fwd + right * tan_h * i + up * tan_v * j
                for i, j in ((-0.25, 0), (0.25, 0), (0, -0.25), (0, 0.25))
            )
        ]
        near, near_what = min(hits, key=lambda h: h[0])
        if not np.isinf(near):
            r.near_m, r.looks_at = round(near, 2), r.looks_at or near_what
        if self.has_terrain and cam.position[2] < 0.1:
            r.issues.append("The camera is at or under the ground; raise camera.position z.")
        if clear < BLOCKED_M:
            r.issues.append(
                f"The lens is blocked: {what} is {clear:.2f} m in front of it. Move the camera "
                "clear of it."
            )

        for m in setup.marks:
            base = feet[m.character_id]
            head = base + [0, 0, HEAD_M]
            rel = head - eye
            depth = float(rel @ fwd)
            dist = float(np.linalg.norm(rel))
            screen, in_frame, scale = None, False, None
            if depth > 0.05:
                sx, sy = (rel @ right) / (depth * tan_h), (rel @ up) / (depth * tan_v)
                screen = (float(0.5 + sx / 2), float(0.5 - sy / 2))
                in_frame = bool(abs(sx) < 0.92 and abs(sy) < 0.92)
                scale = float(FIGURE_M / (2 * depth * tan_v))
            t, blocker = self._cast(people, eye, rel / dist, skip=f"character {m.character_id}")
            face = np.array([np.sin(np.radians(m.facing_deg)), np.cos(np.radians(m.facing_deg))])
            to_cam = -rel[:2] / (np.linalg.norm(rel[:2]) + 1e-9)
            turned = float(np.degrees(np.arccos(np.clip(face @ to_cam, -1, 1))))
            r.seen.append(
                Seen(
                    m.character_id,
                    (m.position[0], m.position[1], m.height + HEAD_M),
                    m.facing_deg,
                    dist,
                    in_frame,
                    screen,
                    scale,
                    turned,
                    blocker if t < dist - 0.15 else None,
                )
            )
            if dist < 0.45:
                r.issues.append(
                    f"The camera is inside {m.character_id}; move it at least 0.6 m away."
                )
        if shot:
            self._judge(r, setup, shot, target)
        return r

    def _judge(self, r: ShotReview, setup: ShotSetup, shot, target: np.ndarray) -> None:
        size, by_id = r.shot_size, {s.character_id: s for s in r.seen}
        wanted = [c for c in shot.character_ids]
        for c in wanted:
            if c not in by_id:
                r.issues.append(f"{c} is in this shot but has no mark.")
        subjects = [by_id[c] for c in wanted if c in by_id]
        if not subjects or size not in SCALE:
            if size in OBJECT_SIZES:
                self._judge_object(r)
            return
        lo, hi = SCALE[size]
        want_d = target_distance(size, r.lens_mm)

        def fits(s: Seen) -> bool:
            return s.visible and s.scale is not None and lo <= s.scale <= hi

        def why_not(s: Seen) -> str:
            if not s.in_frame:
                where = (
                    f"at screen {s.screen[0]:.2f}, {s.screen[1]:.2f}"
                    if s.screen
                    else "behind the camera"
                )
                return (
                    f"{s.character_id}'s head is out of frame ({where}); aim look_at at their head."
                )
            if s.blocked_by:
                return f"{s.character_id}'s head is hidden behind {s.blocked_by}; move the camera to a clear line."  # noqa: E501
            verb = "too small" if s.scale < lo else "too large"
            return (
                f"{s.character_id} is {verb} for {'an' if size[0] in 'EO' else 'a'} {size}: the figure is "  # noqa: E501
                f"{s.scale:.2f} x frame height at {s.distance_m:.1f} m, wanted {lo:g} to {hi:g}. "
                f"At {r.lens_mm:g} mm put the camera about {want_d} m from their head"
                + (
                    f", or keep the position and use a {min(400, r.lens_mm * np.sqrt(lo * hi) / s.scale):.0f} mm lens."  # noqa: E501
                    if s.scale < lo
                    else "."
                )
            )

        if size in ALL_IN_FRAME:
            for s in subjects:
                if not s.visible:
                    r.issues.append(why_not(s))
            nearest = min(subjects, key=lambda s: s.distance_m)
            if nearest.visible and not fits(nearest):
                r.issues.append(why_not(nearest))
            return

        if size == "OTS":
            near = min(r.seen, key=lambda s: s.distance_m)
            if near.distance_m > 1.8:
                r.issues.append(
                    f"No one is close to the lens (nearest is {near.character_id} at {near.distance_m:.1f} m); "  # noqa: E501
                    "put the camera 0.7 to 1.2 m behind and beside the near character's shoulder."
                )
            subjects = [s for s in r.seen if s is not near]
            if not subjects:  # over one person's shoulder at the view beyond
                return

        # an object close-up that merely happens during a character's action
        if size in ("CU", "ECU") and all(
            np.linalg.norm(self._world(*s.head) - target) > 0.8 for s in subjects
        ):
            self._judge_object(r)
            return
        good = [s for s in subjects if fits(s)]
        if not good:
            best = max(
                subjects,
                key=lambda s: (
                    s.visible,
                    s.in_frame,
                    -abs(np.log((s.scale or 1e-3) / np.sqrt(lo * hi))),
                ),
            )
            r.issues.append(why_not(best))
            good = [best]
        if size in NEEDS_FACE:
            s = min(good, key=lambda s: s.turned_deg)
            if s.turned_deg > 110:
                r.issues.append(
                    f"The camera sees the back of {s.character_id}'s head (turned {s.turned_deg:.0f} deg from "  # noqa: E501
                    f"the lens). They face bearing {s.facing_deg:g}: put the camera on that side of them, "  # noqa: E501
                    "or turn their mark, so the lens sees their face."
                )

    def _judge_object(self, r: ShotReview) -> None:
        limit = r.lens_mm * 0.05
        near = r.near_m
        if near is None:
            r.issues.append(
                "A close shot of an object, but the lens sees nothing near the middle of the frame; "  # noqa: E501
                "aim look_at at the object."
            )
        elif near > limit and near >= BLOCKED_M:
            r.issues.append(
                f"A close shot, but the lens is {near:.1f} m from what it looks at ({r.looks_at}); "
                f"at {r.lens_mm:g} mm come within {limit:.1f} m."
            )


def review_set(
    spec: SetSpec, breakdown: Breakdown, reviewer: Reviewer | None = None
) -> list[ShotReview]:
    reviewer = reviewer or Reviewer(spec, breakdown)
    return [reviewer.review(s) for s in spec.shots]


# ---- the repair loop ----

SYSTEM_PROMPT = """\
You are the director of photography on a film whose sets are built in 3D. You cannot see the \
frames, so a measuring tool reports what each camera sees. You are given the set, and the shots \
that fail with their measurements and problems. Fix every failing shot and call record_shots \
with the complete corrected set-up for each one (camera and all marks).

Coordinates: metres, x east, y north. Every z is a height above the ground at that x, y. A \
bearing is a compass direction: 0 north (+y), 90 east (+x). A character is 1.7 m tall with the \
head centre 1.57 m above their feet; head_position in the measurements is already that point, \
so a camera at eye level to them has that z.

How to fix:
- To frame a person, set look_at to their head_position (for a full shot, about 0.9 m up their \
body) and put the camera at the distance the problem states, on a clear line.
- To see a face, the camera must be on the side the character faces: within about 60 degrees of \
their facing bearing, measured from the character. A point d metres from a head at (hx, hy) on \
bearing b is (hx + d*sin(b), hy + d*cos(b)).
- For over-the-shoulder, put the camera 0.8 to 1.2 m behind the near character's head, 0.3 m to \
one side and slightly above it, looking at the far character's head; the far character faces the \
near one.
- Keep the camera at least 0.6 m from every solid part and character, and inside the room for an \
interior. Check positions against the parts listed in the set. If a part blocks the line, move \
the camera round it or closer; you may move a mark a little when the staging allows.
- Keep each shot's lens unless a problem cannot be solved without changing it. Keep the intent \
of the shot description and camera angle.
- Change only the shots listed. Do the arithmetic for each shot before answering."""


@dataclass
class FramingResult:
    spec: SetSpec
    before: list[ShotReview]
    after: list[ShotReview]
    rounds: int
    usage: dict[str, int]


def _tool_config() -> dict[str, Any]:
    schema = {
        "type": "object",
        "properties": {"shots": {"type": "array", "items": ShotSetup.model_json_schema()}},
        "required": ["shots"],
    }
    defs = schema["properties"]["shots"]["items"].pop("$defs", None)
    if defs:
        schema["$defs"] = defs
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": TOOL_NAME,
                    "description": "Record the corrected set-ups for the failing shots.",
                    "inputSchema": {"json": schema},
                }
            }
        ],
        "toolChoice": {"tool": {"name": TOOL_NAME}},
    }


def _failing_brief(spec: SetSpec, breakdown: Breakdown, failing: list[ShotReview]) -> str:
    shots = {s.id: s for s in breakdown.shots}
    setups = {s.shot_id: s for s in spec.shots}
    rows = []
    for r in failing:
        shot = shots[r.shot_id]
        rows.append(
            {
                "shot": shot.model_dump(
                    include={
                        "id",
                        "shot_size",
                        "camera_angle",
                        "camera_move",
                        "description",
                        "character_ids",
                    }
                ),
                "current_setup": setups[r.shot_id].model_dump(),
                "measured": r.to_dict(),
            }
        )
    return json.dumps(rows, indent=1)


def _count(reviews: list[ShotReview]) -> int:
    return sum(len(r.issues) for r in reviews)


def fix_framing(
    spec: SetSpec,
    breakdown: Breakdown,
    *,
    client: Any | None = None,
    max_rounds: int = MAX_ROUNDS,
    max_tokens: int = MAX_TOKENS,
    log=None,
) -> FramingResult:
    """Review every shot; send the failing ones to the model with their measurements until they
    pass or the rounds run out. A new set-up replaces the old one only if it has fewer problems."""
    reviewer = Reviewer(spec, breakdown)
    before = review_set(spec, breakdown, reviewer)
    current = {r.shot_id: r for r in before}
    setups = {s.shot_id: s for s in spec.shots}
    usage: dict[str, int] = {}
    rounds = 0
    set_json = json.dumps(
        spec.model_dump(exclude={"shots"}, exclude_defaults=True), separators=(",", ":")
    )
    while rounds < max_rounds and any(r.issues for r in current.values()):
        failing = [r for r in current.values() if r.issues]
        if client is None:
            from ..breakdown.bedrock import BedrockClient

            client = BedrockClient()
        rounds += 1
        work = spec.model_copy(update={"shots": list(setups.values())})

        def ask(
            batch: list[ShotReview], work=work, client=client
        ) -> tuple[dict[str, Any], Any, str]:
            text = (
                f"<set>\n{set_json}\n</set>\n\nThese {len(batch)} shots fail. Fix each one.\n\n"
                f"<failing_shots>\n{_failing_brief(work, breakdown, batch)}\n</failing_shots>"
            )
            response = client.converse(
                messages=[{"role": "user", "content": [{"text": text}]}],
                system=SYSTEM_PROMPT,
                tool_config=_tool_config(),
                max_tokens=max_tokens,
            )
            found = None
            for block in response.get("output", {}).get("message", {}).get("content", []):
                if block.get("toolUse", {}).get("name") == TOOL_NAME:
                    found = block["toolUse"].get("input")
            return response.get("usage") or {}, found, response.get("stopReason", "")

        batches = [failing[k : k + BATCH] for k in range(0, len(failing), BATCH)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = list(pool.map(ask, batches))
        payload: dict[str, Any] = {"shots": []}
        for batch, (used, found, stop) in zip(batches, answers, strict=True):
            for key, value in used.items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
            if isinstance(found, dict) and isinstance(found.get("shots"), list):
                payload["shots"] += found["shots"]
            elif log:
                ids = ", ".join(r.shot_id for r in batch)
                log(f"round {rounds}: no answer for {ids} (stopReason={stop})")
        improved = 0
        for raw in (payload or {}).get("shots", []) if isinstance(payload, dict) else []:
            try:
                new = ShotSetup.model_validate(raw)
            except ValidationError:
                continue
            old = current.get(new.shot_id)
            if old is None or not old.issues:
                continue
            checked = reviewer.review(new)
            if len(checked.issues) < len(old.issues):
                current[new.shot_id], setups[new.shot_id] = checked, new
                improved += 1
        if log:
            left = sum(1 for r in current.values() if r.issues)
            log(
                f"round {rounds}: {len(failing)} failing, {improved} improved, {left} still failing"
            )
    final = spec.model_copy(update={"shots": [setups[s.shot_id] for s in spec.shots]})
    return FramingResult(final, before, [current[s.shot_id] for s in spec.shots], rounds, usage)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mediastudio.sets.framing")
    ap.add_argument("set", type=Path)
    ap.add_argument("--breakdown", type=Path, required=True)
    ap.add_argument("--fix", action="store_true", help="have the model fix the failing shots")
    ap.add_argument(
        "-o", "--output", type=Path, help="where to write the fixed set (default: in place)"
    )
    ap.add_argument("--report", type=Path, help="write the measurements as JSON")
    ap.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    breakdown = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    if a.fix:
        from ..breakdown.bedrock import BedrockClient

        result = fix_framing(
            spec,
            breakdown,
            client=BedrockClient(model=a.model),
            max_rounds=a.rounds,
            log=lambda m: print(m, file=sys.stderr),
        )
        reviews = result.after
        (a.output or a.set).write_text(
            result.spec.model_dump_json(indent=1) + "\n", encoding="utf-8"
        )
        print(
            f"{spec.location_id}: problems {_count(result.before)} -> {_count(reviews)} in "
            f"{result.rounds} rounds, tokens {result.usage.get('totalTokens', 0)}"
        )
    else:
        reviews = review_set(spec, breakdown)
    for r in reviews:
        print(f"{r.shot_id} {r.shot_size:6} {'ok' if not r.issues else ''}")
        for issue in r.issues:
            print("   -", issue)
    if a.report:
        a.report.write_text(json.dumps([r.to_dict() for r in reviews], indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
