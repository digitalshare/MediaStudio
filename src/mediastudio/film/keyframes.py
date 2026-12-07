"""Render each shot's key frames from its built set: the first frame, and the last frame when the
camera moves. Runs under Blender's Python module (see mediastudio.sets.blender).

usage: python -m mediastudio.film.keyframes <set.json> --breakdown <breakdown.json> -o <dir>
           [--res 1280x720] [--samples 32] [--shots id,id]
Writes <dir>/<shot_id>_0.png and, for moving shots, <dir>/<shot_id>_1.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..breakdown.schema import Breakdown
from ..sets import blender as B
from ..sets.schema import SetSpec
from .moves import end_pose, parse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mediastudio.film.keyframes")
    ap.add_argument("set", type=Path)
    ap.add_argument("--breakdown", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--shots")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    res = tuple(map(int, a.res.split("x")))
    a.output.mkdir(parents=True, exist_ok=True)
    wanted = set(a.shots.split(",")) if a.shots else None
    scene, _, _, table = B.build(spec, bd)
    done = {}
    for row in table:
        sid = row["shot_id"]
        if (wanted and sid not in wanted) or row["shot"] is None:
            continue
        move = parse(row["shot"].camera_move)
        poses = [(row["eye"], row["target"])]
        if move.kind != "static":
            poses.append(end_pose(move, row["eye"], row["target"], row["shot"].lens_mm or 35))
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = False
        B.set_lighting(scene, row["time_of_day"], spec.interior)
        for k, (eye, tgt) in enumerate(poses):
            path = a.output / f"{sid}_{k}.png"
            if not path.exists():
                scene.camera = B.add_camera(f"key_{sid}_{k}", eye, tgt, row["shot"].lens_mm or 35)
                B.render(scene, path, res, a.samples)
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = True
        done[sid] = {"move": move.kind, "frames": len(poses)}
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
