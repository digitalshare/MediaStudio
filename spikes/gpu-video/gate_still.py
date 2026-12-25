"""Gate a still before GPU time is spent on it: are the people in it the people the previs
puts in the shot, each exactly once?

The critic (Kimi K3.1) lists every person it can see, backs of heads included, and names each
from the cast portraits. The still passes when every character of the shot's previs people mask
appears exactly once and nobody else does (someone the critic cannot name, such as a back of
a head, may stand for a character it did not find). Two votes; it fails if either vote fails.
A still with the right people is then compared with the first clay previs frame: each
mannequin needs a person on its side of the frame and at its distance.

    uv run python spikes/gpu-video/gate_still.py sh_002_110=out/bake2/stills/sh_002_110.png ...

Prints one line per still and exits 1 if any fails.
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import bake  # noqa: E402

from mediastudio.film.critic import Critic  # noqa: E402

QUESTION = """The first image is a still from a film. The other images are portraits of the \
cast, in this order: {names}.

List every person visible in the still, one entry each: people seen from behind, out of focus, \
partly cut off by the frame or small in the background all count. Do not count reflections.
For each person give:
- "who": the cast name they look like (by face, hair, build and clothes), or "unknown"
- "x": where they are across the frame, 0 = left edge, 1 = right edge
- "view": "front", "side" or "back"
- "note": a few words (clothes, hair)
Answer with JSON only: {{"people": [{{"who": "...", "x": 0.5, "view": "...", "note": "..."}}]}}"""


def jpeg(path: Path, size: tuple[int, int]) -> bytes:
    buf = io.BytesIO()
    im = Image.open(path).convert("RGB")
    im.thumbnail(size)
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def people_in(critic: Critic, still: Path, cast: list[dict]) -> list[dict]:
    content = [{"image": {"format": "jpeg", "source": {"bytes": jpeg(still, (1280, 720))}}}]
    for c in cast:
        content.append(
            {
                "image": {
                    "format": "jpeg",
                    "source": {"bytes": jpeg(Path(c["portrait"]), (512, 512))},
                }
            }
        )
    content.append({"text": QUESTION.format(names=", ".join(c["name"] for c in cast))})
    r = critic.rt.converse(
        modelId=critic.model,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": 4000},
    )
    text = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)).get("people", []) if m else []
    except json.JSONDecodeError:
        return []


EXTRA = """Image 1 is a still from a film. Image 2 is the 3D layout the still was made from: it \
shows exactly {n} mannequin(s), and those are the only people meant to be in the shot.

Image 1 shows more people than that. Match each mannequin to the person in image 1 who stands \
in for it (same side of the frame, same distance from the camera: a mannequin that fills the \
near foreground is the person nearest the camera). Everyone left over is extra.
For each extra person give a short description and a box that covers all of them, bag and \
shadow included, as fractions of image 1: [left, top, right, bottom], 0 to 1.
Answer with JSON only: {{"extra": [{{"who": "...", "box": [0.1, 0.2, 0.3, 0.9]}}]}}"""


def extras(critic: Critic, sid: str, still: Path) -> list[dict]:
    """Who in the still has no mannequin in the previs: [{"who": text, "box": [l, t, r, b]}]."""
    n = len(bake.people_left_to_right(sid, bake.manifest()["cast"], bake.IN_STILL))
    content = [
        {"image": {"format": "jpeg", "source": {"bytes": jpeg(p, (1280, 720))}}}
        for p in (still, bake.CONTROL / sid / "clay_0000.png")
    ]
    content.append({"text": EXTRA.format(n=n)})
    r = critic.rt.converse(
        modelId=critic.model,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": 4000},
    )
    text = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    return [e for e in v.get("extra", []) if isinstance(e, dict) and len(e.get("box", [])) == 4]


LAYOUT = """Image 1 is a still from a film. Image 2 is the rough 3D layout it was made from, \
with {n} mannequin(s).

Judge only where people are, loosely. For each mannequin, is there a person in image 1 on the \
same side of the frame (left, centre or right) and at a similar distance from the camera (a \
mannequin that fills the near foreground needs a person in the near foreground; a small distant \
mannequin needs a distant person)? Ignore which way anyone faces, poses, clothes, and small \
shifts in position or size.
Answer with JSON only: {{"match": true or false, "note": "one short sentence"}}"""


def layout_ok(critic: Critic, sid: str, still: Path, n: int) -> tuple[bool, str]:
    """Do the people in the still stand where the previs mannequins stand?"""
    content = [
        {"image": {"format": "jpeg", "source": {"bytes": jpeg(p, (1280, 720))}}}
        for p in (still, bake.CONTROL / sid / "clay_0000.png")
    ]
    content.append({"text": LAYOUT.format(n=n)})
    r = critic.rt.converse(
        modelId=critic.model,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": 4000},
    )
    text = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    return bool(v.get("match")), str(v.get("note", "no answer"))


def gate(critic: Critic, sid: str, still: Path, votes: int = 2) -> dict:
    """{"ok": bool, "expected": [...], "seen": [[...], ...], "problems": [...]}"""
    m = bake.manifest()
    expected = [c["name"] for c in bake.people_left_to_right(sid, m["cast"], bake.IN_STILL)]
    cast = [c for c in m["cast"]["characters"] if c.get("portrait")]
    problems, seen = [], []
    for _ in range(votes):
        people = people_in(critic, still, cast)
        names = Counter(str(p.get("who", "unknown")).strip().title() for p in people)
        seen.append([f"{p.get('who')} {p.get('view')} x={p.get('x')}" for p in people])
        want = Counter(n.title() for n in expected)
        short = sum((want - names).values())  # expected people the critic did not name
        spare = names.pop("Unknown", 0)  # a back of a head can stand for one of them
        if len(people) != len(expected):
            problems.append(f"{len(people)} people, expected {len(expected)}")
        for n in sorted(set(names) | set(want)):
            if names[n] > want[n]:
                problems.append(f"{n} appears {names[n]} times")
        if spare > short:
            problems.append(f"{spare - short} unknown extra")
        elif short > spare:
            problems.append(f"missing: {', '.join(sorted((want - names).elements()))}")
    if not problems:  # the right people: are they where the previs puts them?
        ok, note = layout_ok(critic, sid, still, len(expected))
        if not ok:
            problems.append(f"layout: {note}")
    return {
        "ok": not problems,
        "expected": expected,
        "seen": seen,
        "problems": sorted(set(problems)),
    }


def main() -> None:
    critic, failed = Critic(), False
    for arg in sys.argv[1:]:
        sid, path = arg.split("=", 1)
        g = gate(critic, sid, Path(path))
        failed |= not g["ok"]
        print(
            f"{sid}: {'ok' if g['ok'] else 'FAIL'}  expected {', '.join(g['expected'])}"
            + ("" if g["ok"] else f"  problems: {'; '.join(g['problems'])}")
        )
        for vote in g["seen"]:
            print(f"    saw: {' | '.join(vote)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
