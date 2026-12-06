"""Render a real captured splat scene in Cycles from automatically chosen cameras, compare each
view with the reference rasteriser, then drop a chrome ball into the scene.

usage: python run_real.py scene.ply|scene.splat [--res 640] [--samples 8] [--views 4] [--gpu] [--out out]
"""
import argparse, json, time
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

import cycles_splat as cs
import splatlib as sl

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("--res", type=int, default=640)
ap.add_argument("--samples", type=int, default=8)
ap.add_argument("--views", type=int, default=4)
ap.add_argument("--max-splats", type=int, default=0)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--proxy", default="ellipsoid", choices=["ellipsoid", "disc"])
ap.add_argument("--ball-res", default="1280x720")
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
res = {"scene": Path(a.scene).name, "proxy": a.proxy, "views": []}
def flush(): (out / "real.json").write_text(json.dumps(res, indent=2))

s = sl.load_any(a.scene)
good = np.isfinite(s.xyz).all(1) & np.isfinite(s.scale).all(1) & (s.opacity > 0.02)
s = s.subset(np.nonzero(good)[0])
if a.max_splats and len(s) > a.max_splats:
    s = s.subset(np.random.default_rng(0).choice(len(s), a.max_splats, replace=False))
res["splats"] = len(s)

# camera ring: centre = median, up = axis of least spread among the central splats
c = np.median(s.xyz, 0)
d = np.linalg.norm(s.xyz - c, axis=1); core = s.xyz[d < np.quantile(d, 0.6)]
evals, evecs = np.linalg.eigh(np.cov((core - c).T))
up = evecs[:, 0]; a1, a2 = evecs[:, 2], evecs[:, 1]
radius = 2.2 * np.sqrt(evals[2]); w = h = a.res; fov = np.radians(50)
res.update(centre=c.tolist(), up=up.tolist(), ring_radius=float(radius))

def save(img, name): Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / name)
def load(name): return np.asarray(Image.open(out / name).convert("RGB"), np.float32) / 255

scene = cs.reset_scene()
res["device"] = (cs.enable_gpu(scene) if a.gpu else None) or "CPU"
t = time.time(); cs.add_splats(s, color_mode="linear", proxy=a.proxy); res["build_s"] = round(time.time() - t, 1)
cs.configure(scene, w, h, samples=a.samples)
views = []
for sign in (1, -1):                       # the up axis has no known sign, so try both sides
    for k in range(a.views // 2):
        ang = 2 * np.pi * k / (a.views // 2) + (0.4 if sign < 0 else 0)
        eye = c + radius * (np.cos(ang) * a1 + np.sin(ang) * a2) + sign * 0.45 * radius * up
        views.append((sl.look_at(eye, c, up=sign * up)))
for i, (R, eye) in enumerate(views):
    cam = cs.add_camera(R, eye, fov, name=f"cam{i}")
    secs = cs.render(scene, out / f"cycles_{i}.png")
    t = time.time(); ref = sl.rasterise(s, R, eye, fov, w, h, blend="linear"); rs = time.time() - t
    save(ref, f"reference_{i}.png")
    res["views"].append({"view": i, "cycles_s": round(secs, 1), "reference_s": round(rs, 1),
                         "psnr_db": round(sl.psnr(load(f"cycles_{i}.png"), ref), 2), "eye": eye.tolist()})
    flush()

# chrome ball near the scene centre, seen from the first two views at a wider frame
bw, bh = map(int, a.ball_res.split("x"))
scene.render.resolution_x, scene.render.resolution_y = bw, bh
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07 * radius, location=(c + 0.25 * radius * a1).tolist(), segments=96, ring_count=48)
bpy.ops.object.shade_smooth()
m = bpy.data.materials.new("Chrome"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Metallic"].default_value = 1; b.inputs["Roughness"].default_value = 0.03
bpy.context.object.data.materials.append(m)
res["ball"] = []
for i in range(min(2, len(views))):
    scene.camera = bpy.data.objects[f"cam{i}"]
    res["ball"].append({"view": i, "cycles_s": round(cs.render(scene, out / f"ball_{i}.png"), 1)}); flush()
print(json.dumps(res, indent=2))
