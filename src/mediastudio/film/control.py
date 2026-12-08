"""Render a shot's control video from its built set: one depth frame and one stand-in mask per
video frame, along the shot's camera move. Video models that take a control video (Wan VACE,
LTX IC-LoRA) then copy the layout and the camera move frame by frame, and the masks say where
the people are. Runs under Blender's Python module (see mediastudio.sets.blender).

usage: python -m mediastudio.film.control <set.json> --breakdown <breakdown.json> -o <dir>
           --shots id,id [--fps 16] [--res 832x480] [--seconds N]
Writes <dir>/<shot>/depth_0000.png ... (near is white, as from a depth estimator),
<dir>/<shot>/people_0000.png ... (each character in its mask colour) and <dir>/<shot>/info.json.

Depth is rendered raw (an emission shader reading View Z Depth, 1 sample, to EXR), then turned
into inverse depth scaled by the 2nd and 98th percentiles over the whole shot, so the scale does
not flicker from frame to frame. The stand-ins do not move: only the camera does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

from ..breakdown.schema import Breakdown
from ..sets import blender as B
from ..sets.schema import SetSpec
from .moves import end_pose, parse


def ease(t: float) -> float:
    """Camera moves start and stop gently, as on a dolly."""
    return t * t * (3 - 2 * t)


def path(move, eye, target, lens_mm: float, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    if move.kind == "static" or n < 2:
        return [(eye, target)] * n
    e1, t1 = end_pose(move, eye, target, lens_mm)
    out = []
    for i in range(n):
        u = ease(i / (n - 1))
        if move.kind == "arc":  # orbit: rotate about the target rather than cut across
            d0, d1 = eye - target, e1 - t1
            a0, a1 = np.arctan2(d0[1], d0[0]), np.arctan2(d1[1], d1[0])
            da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            a, r = a0 + u * da, np.hypot(d0[0], d0[1])
            out.append((target + np.array([r * np.cos(a), r * np.sin(a), d0[2]]), target))
        else:
            out.append((eye + u * (e1 - eye), target + u * (t1 - target)))
    return out


def depth_material():
    mat = bpy.data.materials.get("ctl_depth") or bpy.data.materials.new("ctl_depth")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    cam = nt.nodes.new("ShaderNodeCameraData")
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cam.outputs["View Z Depth"], em.inputs["Strength"])
    em.inputs["Color"].default_value = (1, 1, 1, 1)
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def render_depth(scene, exr: Path, res) -> np.ndarray:
    """Raw camera-space depth in metres; 0 where nothing is hit (sky)."""
    mat = depth_material()
    saved = {}
    for ob in scene.objects:
        if ob.type == "MESH" and not ob.hide_render:
            saved[ob.name] = [sl.material for sl in ob.material_slots]
            for sl in ob.material_slots:
                sl.material = mat
            if not ob.material_slots:
                ob.data.materials.append(mat)
                saved[ob.name] = []
    lights = [ob for ob in scene.objects if ob.type == "LIGHT" and not ob.hide_render]
    for ob in lights:
        ob.hide_render = True
    world = scene.world
    scene.world = bpy.data.worlds.get("mask_world") or bpy.data.worlds.new("mask_world")
    scene.world.use_nodes = False
    scene.world.color = (0, 0, 0)
    keep = (scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.filter_width)
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.filter_width = 1, False, 0.01
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    st = scene.render.image_settings
    fmt = (st.file_format, st.color_depth)
    st.file_format, st.color_depth = "OPEN_EXR", "32"
    scene.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    st.file_format, st.color_depth = fmt
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.filter_width = keep
    scene.world = world
    for ob in lights:
        ob.hide_render = False
    for name, mats in saved.items():
        ob = scene.objects[name]
        if not mats:
            ob.data.materials.clear()
        for sl, m in zip(ob.material_slots, mats, strict=False):
            sl.material = m
    img = bpy.data.images.load(str(exr))
    px = np.array(img.pixels[:], dtype=np.float32).reshape(res[1], res[0], 4)[::-1, :, 0]
    bpy.data.images.remove(img)
    exr.unlink()
    return px


def to_inverse_depth(depths: list[np.ndarray]) -> list[np.ndarray]:
    """Inverse depth, scaled over the whole shot to 0..255 with near white; sky black."""
    inv = [np.where(d > 1e-3, 1.0 / np.maximum(d, 1e-3), 0.0) for d in depths]
    hit = np.concatenate([i[i > 0] for i in inv]) if any((i > 0).any() for i in inv) else None
    if hit is None:
        return [np.zeros_like(i, dtype=np.uint8) for i in inv]
    lo, hi = np.percentile(hit, 2), np.percentile(hit, 98)
    return [
        np.where(i > 0, np.clip((i - lo) / max(hi - lo, 1e-9), 0, 1) * 235 + 20, 0).astype(np.uint8)
        for i in inv
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mediastudio.film.control")
    ap.add_argument("set", type=Path)
    ap.add_argument("--breakdown", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--res", default="832x480")
    ap.add_argument("--seconds", type=float, help="length to render (default: the shot's)")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    res = tuple(map(int, a.res.split("x")))
    wanted = set(a.shots.split(","))
    scene, _, _, table = B.build(spec, bd)
    done = {}
    for row in table:
        sid = row["shot_id"]
        if sid not in wanted or row["shot"] is None:
            continue
        out = a.output / sid
        out.mkdir(parents=True, exist_ok=True)
        lens = row["shot"].lens_mm or 35
        move = parse(row["shot"].camera_move)
        seconds = a.seconds or row["shot"].duration_s
        n = int(round(seconds * a.fps)) + 1
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = False
        by_id: dict[str, list] = {}
        for ob in row["people"]:
            root = ob if ob.parent is None else ob.parent
            by_id.setdefault(root.name.removeprefix(f"{sid}_"), []).append(ob)
        depths, colors = [], {}
        for i, (eye, tgt) in enumerate(path(move, row["eye"], row["target"], lens, n)):
            scene.camera = B.add_camera(f"ctl_{sid}_{i}", eye, tgt, lens)
            depths.append(render_depth(scene, out / f"depth_{i:04d}.exr", res))
            if by_id:
                colors = B.people_mask(scene, out / f"people_{i:04d}.png", by_id, res)
            bpy.data.objects.remove(scene.camera)
        for i, d in enumerate(to_inverse_depth(depths)):
            Image.fromarray(d).convert("RGB").save(out / f"depth_{i:04d}.png")
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = True
        info = {
            "shot": sid,
            "move": move.kind,
            "fps": a.fps,
            "frames": n,
            "res": list(res),
            "masks": {cid: list(rgb) for cid, rgb in colors.items()},
        }
        (out / "info.json").write_text(json.dumps(info, indent=1))
        done[sid] = info
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
