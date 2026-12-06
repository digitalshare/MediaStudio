"""Check the Cycles splat renderer against the reference rasteriser on a synthetic scene.

usage: python run_compare.py [--n 50000] [--res 512] [--out out]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from PIL import Image

import cycles_splat as cs
import splatlib as sl

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50_000)
ap.add_argument("--res", type=int, default=512)
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--ply")
ap.add_argument("--proxy", default="ellipsoid", choices=["ellipsoid", "disc"])
ap.add_argument("--modes", default="linear,raw")
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

if a.ply:
    s = sl.load_ply(a.ply)
else:
    s = sl.synth_scene(a.n); sl.save_ply(out / "synth.ply", s)
    s = sl.load_ply(out / "synth.ply")              # round-trip through the real file format
R, eye = sl.look_at((3.4, -3.0, 2.3), (0, 0, 0.9)); fov = np.radians(45)
w = h = a.res
res = {"proxy": a.proxy, "splats": len(s), "resolution": [w, h], "samples": a.samples}

def save(img, name): Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / name)
def load(name): return np.asarray(Image.open(out / name).convert("RGB"), np.float32) / 255

for mode, view in [(m, {"linear": "Standard", "raw": "Raw"}[m]) for m in a.modes.split(",")]:
    t = time.time(); ref = sl.rasterise(s, R, eye, fov, w, h, blend="linear" if mode == "linear" else "srgb")
    res[f"reference_{mode}_s"] = round(time.time() - t, 1); save(ref, f"reference_{mode}.png")
    scene = cs.reset_scene(); cs.add_splats(s, color_mode=mode, proxy=a.proxy); cs.add_camera(R, eye, fov)
    cs.configure(scene, w, h, samples=a.samples, view=view)
    res[f"cycles_{mode}_s"] = round(cs.render(scene, out / f"cycles_{mode}.png"), 1)
    cyc = load(f"cycles_{mode}.png")
    res[f"psnr_{mode}_db"] = round(sl.psnr(cyc, load(f"reference_{mode}.png")), 2)
    save(np.abs(cyc - ref) * 4, f"diff_x4_{mode}.png")

(out / "compare.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
