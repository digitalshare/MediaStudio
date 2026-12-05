"""Splats and ordinary CG objects in one Cycles shot: a chrome ball and a matte cube sit in the
splat scene, lit only by the splats, with real depth of field.

usage: python run_hero.py [--ply scene.ply | --n 30000] [--res 960x540] [--samples 24] [--gpu] [--out out]
"""
import argparse, json
from pathlib import Path

import bpy
import numpy as np

import cycles_splat as cs
import splatlib as sl

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30_000)
ap.add_argument("--ply")
ap.add_argument("--res", default="960x540")
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
w, h = map(int, a.res.split("x"))

s = sl.load_ply(a.ply) if a.ply else sl.synth_scene(a.n)
scene = cs.reset_scene()
device = cs.enable_gpu(scene) if a.gpu else None
cs.add_splats(s, color_mode="linear")

def principled(name, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.42, location=(0.9, -1.75, 0.43), segments=96, ring_count=48)
ball = bpy.context.object; bpy.ops.object.shade_smooth()
ball.data.materials.append(principled("Chrome", **{"Base Color": (0.95, 0.95, 0.95, 1), "Metallic": 1.0, "Roughness": 0.03}))
bpy.ops.mesh.primitive_cube_add(size=0.55, location=(2.0, -0.55, 0.28), rotation=(0, 0, 0.5))
bpy.context.object.data.materials.append(principled("Matte", **{"Base Color": (0.8, 0.8, 0.8, 1), "Roughness": 0.9}))

R, eye = sl.look_at((3.6, -3.4, 1.5), (0.3, -0.5, 0.75)); fov = np.radians(40)
cam = cs.add_camera(R, eye, fov)
cam.data.dof.use_dof = True; cam.data.dof.focus_object = ball; cam.data.dof.aperture_fstop = 1.4
cs.configure(scene, w, h, samples=a.samples)
scene.cycles.use_denoising = True
secs = cs.render(scene, out / "hero.png")
info = {"splats": len(s), "resolution": [w, h], "samples": a.samples, "device": device or "CPU", "render_s": round(secs, 1)}
(out / "hero.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info))
