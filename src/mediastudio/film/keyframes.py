"""Render each shot's key frames from its built set: the first frame, and the last frame when the
camera moves. Runs under Blender's Python module (see mediastudio.sets.blender).

usage: python -m mediastudio.film.keyframes <set.json> --breakdown <breakdown.json> -o <dir>
           [--res 1280x720] [--samples 32] [--shots id,id]
Writes <dir>/<shot_id>_0.png and, for moving shots, <dir>/<shot_id>_1.png, each with a flat
mask of the stand-ins, <shot_id>_<k>_people.png, and <dir>/masks.json giving each character's
mask colour. The keys are previs for an image model, not pictures: stand-ins are light, a soft
light sits at the camera, stone gets a fine bump and glass is frosted (see previs_style).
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
    ap.add_argument("--plain", action="store_true", help="render the set as built, no previs style")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    res = tuple(map(int, a.res.split("x")))
    a.output.mkdir(parents=True, exist_ok=True)
    wanted = set(a.shots.split(",")) if a.shots else None
    scene, _, _, table = B.build(spec, bd)
    if not a.plain:
        B.previs_style()
    masks_path = a.output / "masks.json"
    masks = json.loads(masks_path.read_text()) if masks_path.exists() else {}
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
        if not a.plain:
            B.figures_lit(row["people"])
        by_id: dict[str, list] = {}
        for ob in row["people"]:
            root = ob if ob.parent is None else ob.parent
            by_id.setdefault(root.name.removeprefix(f"{sid}_"), []).append(ob)
        B.set_lighting(scene, row["time_of_day"], spec.interior)
        for k, (eye, tgt) in enumerate(poses):
            path = a.output / f"{sid}_{k}.png"
            mask = a.output / f"{sid}_{k}_people.png"
            if path.exists() and (mask.exists() or not by_id):
                continue
            scene.camera = B.add_camera(f"key_{sid}_{k}", eye, tgt, row["shot"].lens_mm or 35)
            if not path.exists():
                if not a.plain:
                    B.headlight(scene, eye, 60.0 if spec.interior else 0.0, tgt)
                B.render(scene, path, res, a.samples)
            if by_id:
                masks[sid] = {
                    cid: list(rgb) for cid, rgb in B.people_mask(scene, mask, by_id, res).items()
                }
                masks_path.write_text(json.dumps(masks, indent=1))
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = True
        done[sid] = {"move": move.kind, "frames": len(poses)}
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
