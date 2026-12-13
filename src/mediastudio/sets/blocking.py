"""Character blocking: how each actor moves during a shot, so the previs is not frozen.

A set gives each actor one mark per shot. Blocking adds timed beats to that mark: where the actor
is at a moment of the shot, which way they face, and what their hands and head do. Ergo writes
the beats from the shot's description and script lines, given the set around the camera;
``state_at`` samples them per frame for the Blender controls (``mediastudio.film.control``).

    python -m mediastudio.sets.blocking samples/sets/loc_saltmarsh_headland.set.json \\
        --breakdown samples/the_lamp_keeper.breakdown.json \\
        --script samples/the_lamp_keeper.fountain \\
        -o samples/sets/loc_saltmarsh_headland.blocking.json [--shots sh_001_020,...]
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..breakdown.schema import Breakdown
from .schema import SetSpec, ShotSetup

Gesture = Literal[
    "none",
    "hand_out",  # right arm held out at chest height: offering, handing over
    "point",  # right arm straight out and up a little
    "raise_hand",  # right hand up past the head: hail, wave, shield the eyes
    "both_hands_forward",  # carrying or holding something in front, at the waist
    "hands_on_rail",  # both hands forward on a rail or table at hip height
    "look_down",  # head bowed: reading, looking at something in the hands
    "look_up",  # head tipped back: looking up at a tower or a light
    "look_left",  # head turned 60 degrees to the actor's left
    "look_right",  # head turned 60 degrees to the actor's right
]
GESTURES: tuple[str, ...] = Gesture.__args__  # type: ignore[attr-defined]
WALK_SPEED = 1.3  # m/s, an ordinary walk
MAX_SPEED = 3.0  # m/s, a run; faster than this is an error in the blocking
STRIDE = 1.4  # metres per full gait cycle (two steps)
BLEND_S = 0.4  # seconds a gesture takes to come in or go out


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Beat(_Model):
    """One moment of an actor's blocking. Between beats the actor walks in a straight line."""

    at_s: float = Field(ge=0, description="Seconds from the start of the shot.")
    position: tuple[float, float] = Field(description="Where the actor's feet are, x y metres.")
    facing_deg: float | None = Field(
        None,
        description="Compass bearing the body faces (0 = north, +Y; 90 = east). Omit while "
        "walking to face the way they walk.",
    )
    gesture: Gesture = Field("none", description="What the hands or head do from this beat on.")


class ActorBlocking(_Model):
    character_id: str
    beats: list[Beat] = Field(
        min_length=1,
        max_length=12,
        description="In time order. The first beat (at_s 0) is where the actor starts; for an "
        "actor who does not move, give one beat at their mark.",
    )


class ShotBlocking(_Model):
    """The blocking of one shot: every actor in it and how they move."""

    shot_id: str
    notes: str = Field(max_length=400, description="The action in a sentence or two.")
    actors: list[ActorBlocking]


class Blocking(_Model):
    location_id: str
    shots: list[ShotBlocking] = Field(default_factory=list)

    def for_shot(self, shot_id: str) -> ShotBlocking | None:
        return next((s for s in self.shots if s.shot_id == shot_id), None)


SYSTEM_PROMPT = """You are a film director blocking a shot on a built set: you decide how each \
actor moves during the shot so that the action in the script plays on camera.

Coordinates are metres: X is east, Y is north. Bearings: 0 = facing north (+Y), 90 = east, \
180 = south, 270 = west.

Rules:
- Every actor in the shot gets beats. The first beat is at 0 s and is the actor's mark unless the \
action needs them to start elsewhere (for example walking into frame).
- Between two beats the actor walks straight from one position to the next. An ordinary walk is \
1.3 m/s, a hurried one 2 m/s; never faster than 3 m/s. Leave a pause where they stop to speak or \
look. Keep to open ground: do not walk through walls, posts, the lamp or the rail.
- Movement must read on camera: keep actors inside the camera's view unless the script has them \
enter or leave, and keep them in front of the camera (never behind it).
- Use gestures for what the hands and head do: handing something over is hand_out, reading is \
look_down, looking up at a tower is look_up. A gesture lasts until the next beat that sets \
another. Facing can be omitted while walking.
- Small, motivated movement is better than none: a turn of the head, a step, a hand. But do not \
invent action the script does not support, and an actor who is still in the script stays still.
- The shot lasts duration_s seconds; the last beat must be at or before it.

Call the record_blocking tool once."""


def shot_brief(
    spec: SetSpec, breakdown: Breakdown, setup: ShotSetup, script_lines: list[str]
) -> dict[str, Any]:
    """What the director needs for one shot: the action, the camera, the marks, and the set
    elements near the action."""
    shot = next(s for s in breakdown.shots if s.id == setup.shot_id)
    names = {c.id: c.name for c in breakdown.characters}
    centre = [
        sum(p) / len(p)
        for p in zip(
            *([m.position for m in setup.marks] or [setup.camera.look_at[:2]]), strict=True
        )
    ]
    near = []
    for el in spec.elements:
        pos = getattr(el, "position", None) or getattr(el, "center", None)
        if pos is None or math.dist(pos[:2], centre) > 12:
            continue
        item = {"id": el.id, "name": el.name, "kind": el.kind, "position": list(pos)}
        if hasattr(el, "size") and el.kind == "part":
            item["size"] = list(el.size)
        near.append(item)
    return {
        "shot": {
            "id": shot.id,
            "description": shot.description,
            "shot_size": shot.shot_size,
            "camera_move": shot.camera_move,
            "duration_s": shot.duration_s,
            "script": "\n".join(script_lines[shot.script_line_start - 1 : shot.script_line_end])
            if script_lines
            else None,
        },
        "camera": setup.camera.model_dump(),
        "marks": [
            {**m.model_dump(), "name": names.get(m.character_id, m.character_id)}
            for m in setup.marks
        ],
        "set_near_the_action": near[:60],
    }


def problems(blk: ShotBlocking, setup: ShotSetup, duration_s: float) -> str:
    """What is wrong with a blocking, as text for a repair round; empty if it is usable."""
    out = []
    want = {m.character_id for m in setup.marks}
    got = {a.character_id for a in blk.actors}
    if want - got:
        out.append(f"missing actors: {sorted(want - got)}")
    if got - want:
        out.append(f"actors not in this shot: {sorted(got - want)}")
    for a in blk.actors:
        times = [b.at_s for b in a.beats]
        if times != sorted(times):
            out.append(f"{a.character_id}: beats are not in time order")
        if times[0] > 0.01:
            out.append(f"{a.character_id}: the first beat must be at 0 s")
        if times[-1] > duration_s + 0.01:
            out.append(f"{a.character_id}: a beat at {times[-1]} s is after the shot ends")
        for b0, b1 in zip(a.beats, a.beats[1:], strict=False):
            d, dt = math.dist(b0.position, b1.position), b1.at_s - b0.at_s
            if d > 0.05 and (dt <= 0 or d / dt > MAX_SPEED):
                out.append(
                    f"{a.character_id}: {d:.1f} m in {dt:.1f} s between {b0.at_s} and "
                    f"{b1.at_s} s is faster than {MAX_SPEED} m/s"
                )
    return "\n".join(out)


def block_shot(
    spec: SetSpec,
    breakdown: Breakdown,
    setup: ShotSetup,
    script_lines: list[str],
    client: Any = None,
) -> tuple[ShotBlocking, dict[str, int]]:
    from ..breakdown.bedrock import BedrockClient
    from ..film.prompts import ask_tool

    shot = next(s for s in breakdown.shots if s.id == setup.shot_id)
    brief = shot_brief(spec, breakdown, setup, script_lines)
    return ask_tool(
        client or BedrockClient(),
        SYSTEM_PROMPT,
        brief,
        ShotBlocking,
        "record_blocking",
        check=lambda b: problems(b, setup, shot.duration_s),
    )


def still(setup: ShotSetup, shot_id: str) -> ShotBlocking:
    """The blocking of a shot nobody blocked: everyone on their mark."""
    return ShotBlocking(
        shot_id=shot_id,
        notes="",
        actors=[
            ActorBlocking(
                character_id=m.character_id,
                beats=[Beat(at_s=0, position=m.position, facing_deg=m.facing_deg)],
            )
            for m in setup.marks
        ],
    )


# Sampling -----------------------------------------------------------------------------------


@dataclass
class State:
    x: float
    y: float
    facing_deg: float
    speed: float  # m/s at this moment
    walked: float  # metres walked since the shot began (drives the gait phase)
    gestures: dict[str, float]  # gesture -> weight 0..1
    aim_deg: float = 0.0  # where hand_out / point reach, from straight ahead (left +); see aim


def _bearing(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360


def _turn(a: float, b: float, t: float) -> float:
    """Interpolate bearings the short way round."""
    d = (b - a + 180) % 360 - 180
    return (a + d * t) % 360


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def state_at(actor: ActorBlocking, t: float, start_facing: float = 0.0) -> State:
    """Where an actor is at time t, which way they face, how fast they move and what their
    gestures weigh. Walks start and stop gently; the body turns to face the way it walks."""
    beats = actor.beats
    # facing held at each beat: given, else the way the next leg goes, else the last one
    facing = []
    last = beats[0].facing_deg if beats[0].facing_deg is not None else start_facing
    for i, b in enumerate(beats):
        if b.facing_deg is not None:
            last = b.facing_deg
        elif i + 1 < len(beats) and math.dist(b.position, beats[i + 1].position) > 0.05:
            nxt = beats[i + 1].position
            last = _bearing(nxt[0] - b.position[0], nxt[1] - b.position[1])
        facing.append(last)
    walked = 0.0
    x, y = beats[-1].position
    face, speed = facing[-1], 0.0
    for i, (b0, b1) in enumerate(zip(beats, beats[1:], strict=False)):
        d = math.dist(b0.position, b1.position)
        dt = max(b1.at_s - b0.at_s, 1e-6)
        if t < b1.at_s:
            u = max(0.0, (t - b0.at_s) / dt)
            if d > 0.05:  # walking: ease in and out, face the way of travel
                s = _smooth(u)
                heading = _bearing(b1.position[0] - b0.position[0], b1.position[1] - b0.position[1])
                face = _turn(facing[i], heading, _smooth(u * 4)) if u < 0.25 else heading
                if u > 0.75 and b1.facing_deg is not None:
                    face = _turn(heading, b1.facing_deg, _smooth((u - 0.75) * 4))
                speed = d / dt * 6 * u * (1 - u)  # derivative of smoothstep
            else:  # standing: turn to the next facing over the interval
                s, face = 0.0, _turn(facing[i], facing[i + 1], _smooth(u * 2))
            x = b0.position[0] + (b1.position[0] - b0.position[0]) * s
            y = b0.position[1] + (b1.position[1] - b0.position[1]) * s
            walked += d * s
            break
        walked += d
    else:
        if len(beats) == 1:
            x, y = beats[0].position
    weights = {g: 0.0 for g in GESTURES if g != "none"}
    for i, b in enumerate(beats):
        if b.gesture == "none":
            continue
        end = next((c.at_s for c in beats[i + 1 :] if c.gesture != b.gesture), math.inf)
        w = _smooth((t - b.at_s) / BLEND_S + 0.5) * (1 - _smooth((t - end) / BLEND_S + 0.5))
        weights[b.gesture] = max(weights[b.gesture], w)
    return State(x, y, face, speed, walked, weights)


def aim(state: State, others: list[tuple[float, float]], limit: float = 75.0) -> float:
    """The angle from straight ahead (left positive) to the nearest of ``others`` (x, y), so a
    hand held out or a point goes to the person it is for. 0 when nobody else is there."""
    if not others:
        return 0.0
    ox, oy = min(others, key=lambda p: math.dist(p, (state.x, state.y)))
    rel = (_bearing(ox - state.x, oy - state.y) - state.facing_deg + 180) % 360 - 180
    return max(-limit, min(limit, -rel))


# CLI ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser(prog="python -m mediastudio.sets.blocking")
    ap.add_argument("set", type=Path)
    ap.add_argument("--breakdown", type=Path, required=True)
    ap.add_argument("--script", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--shots", help="comma list (default: every shot with an actor)")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    lines = a.script.read_text(encoding="utf-8").splitlines() if a.script else []
    out = (
        Blocking.model_validate_json(a.output.read_text())
        if a.output.exists()
        else Blocking(location_id=spec.location_id)
    )
    wanted = set(a.shots.split(",")) if a.shots else None
    setups = [s for s in spec.shots if s.marks and (wanted is None or s.shot_id in wanted)]
    with ThreadPoolExecutor(4) as ex:
        done = list(ex.map(lambda s: block_shot(spec, bd, s, lines)[0], setups))
    keep = {b.shot_id for b in done}
    out.shots = [s for s in out.shots if s.shot_id not in keep] + done
    out.shots.sort(key=lambda s: s.shot_id)
    a.output.write_text(out.model_dump_json(indent=1), encoding="utf-8")
    for b in done:
        moves = sum(len(x.beats) - 1 for x in b.actors)
        print(f"{b.shot_id}: {moves} moves. {b.notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
