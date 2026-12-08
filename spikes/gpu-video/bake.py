"""Bake-off: make a shot with open models on the GPU lab machine, from the Blender previs.

    uv run python spikes/gpu-video/bake.py still sh_002_110      # Qwen-Image-Edit still
    uv run python spikes/gpu-video/bake.py vace sh_002_110       # Wan 2.2 VACE clip

Inputs: out/film3 (manifest, cast portraits, previs keys) and out/control/<shot> (depth and
stand-in masks per frame, from mediastudio.film.control). Outputs: out/bake/<shot>/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import graphs  # noqa: E402

FILM = Path("out/film3")
CONTROL = Path("out/control")
OUT = Path("out/bake")
W, H = 832, 480


def manifest() -> dict:
    return json.loads((FILM / "manifest.json").read_text())


def people_left_to_right(sid: str, cast: dict) -> list[dict]:
    """Characters in the shot, ordered by where their stand-in is in the first frame."""
    info = json.loads((CONTROL / sid / "info.json").read_text())
    mask = np.asarray(Image.open(CONTROL / sid / "people_0000.png").convert("RGB")).astype(int)
    order = []
    for cid, rgb in info["masks"].items():
        hit = (np.abs(mask - np.array(rgb)).sum(-1) < 60).nonzero()
        if len(hit[1]):
            order.append((hit[1].mean() / mask.shape[1], cid))
    by_id = {c["character_id"]: c for c in cast["characters"]}
    return [{**by_id[cid], "x": x} for x, cid in sorted(order)]


def outfit(c: dict, scene: str, shot: str) -> str:
    here = [o for o in c["wardrobe"] if o["scene_id"] == scene]
    started = [o for o in here if not o.get("from_shot") or o["from_shot"] <= shot]
    o = max(started or here[:1], key=lambda o: o.get("from_shot", ""))
    return o["wardrobe"]


def where(x: float) -> str:
    return "on the left" if x < 0.4 else "on the right" if x > 0.6 else "in the centre"


def still_prompt(
    sid: str, m: dict, people: list[dict], first_ref: int = 2, layout: str = "key"
) -> str:
    r, scene_id = m["shots"][sid], next(s for s in m["scenes"] if sid.startswith(f"sh_{s[3:]}"))
    sc = m["scenes"][scene_id]
    if layout == "frame":
        names = ", ".join(c["name"] for c in people)
        lines = [
            "Image 1 is a frame from a film. Re-light and re-grade it as a finished 35mm cinema "
            "still: keep the exact camera angle, framing, set, and every listed person with the "
            "same pose, place and size. Remove anyone who is not listed. "
            f"The only people in the shot are: {names}, and each appears exactly once: if "
            "anyone appears twice, remove the second copy and fill in the set behind them.",
            f"It is: {sc['setting']} {sc['look']}",
            "Low-key, motivated light from the practical sources; deep shadows, real night beyond "
            "the glass, rain on the panes. Anamorphic film look, natural grain, shallow depth of "
            "field.",
        ]
        for k, c in enumerate(people):
            lines.append(
                f"{c['name']} ({where(c['x'])}) looks like the person in image {first_ref + k}: "
                f"{c['face']} Wearing {outfit(c, scene_id, sid)}"
            )
        lines.append("No text.")
        return "\n".join(lines)
    lines = [
        (
            "Turn image 1, a grey 3D layout, into a photorealistic 35mm film still. Keep the exact "
            "camera angle, lens, framing and the position and size of every shape in image 1."
            if layout == "key"
            else "Generate a photorealistic 35mm film still that follows the depth map in image 1 "
            "exactly: same camera angle, framing, and every shape and figure at the same place, "
            "size and distance (white is near, black is far or sky)."
        ),
        f"Setting: {sc['setting']} {sc['look']}",
    ]
    for k, c in enumerate(people):
        lines.append(
            f"The {'grey ' if layout == 'key' else ''}figure {where(c['x'])} is the person in image {first_ref + k}: "
            f"{c['face']} Wearing {outfit(c, scene_id, sid)}"
        )
    lines.append(f"Shot: {r['image_prompt']}")
    lines.append("Real skin, natural film grain, motivated practical light, no text.")
    return "\n".join(lines)


def run_still(sid: str, seed: int, layout: str = "key", source: Path | None = None) -> Path:
    m = manifest()
    people = people_left_to_right(sid, m["cast"])
    if layout == "frame":  # frame 0 of a layout-true clip, to re-light
        import subprocess

        key = OUT / sid / f"{sid}_{source.stem}_f0.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", source, "-frames:v", "1", key], check=True
        )
    elif layout == "key":
        key = FILM / "keys" / f"{sid}_0.png"
    else:  # the first depth frame, at the key's size, under a name of its own
        key = OUT / sid / f"{sid}_depth0.png"
        key.parent.mkdir(parents=True, exist_ok=True)
        Image.open(CONTROL / sid / "depth_0000.png").convert("RGB").resize((1280, 720)).save(key)
    portraits = [Path(c["portrait"]) for c in people][:2]
    prompt = still_prompt(sid, m, people, layout=layout)
    graph = graphs.qwen_edit_still(
        [key.name] + [p.name for p in portraits],
        prompt,
        seed,
        steps=8,
        lora="Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
    )
    dest = OUT / sid
    name = f"{sid}_still_{layout}_{seed}" + (f"_{source.stem[-5:]}" if source else "")
    res = graphs.run_job(name, graph, [key, *portraits], dest)
    out = dest / f"{name}__{res['files'][0]}"
    (dest / f"{name}.txt").write_text(prompt)
    print(f"{out} in {res['seconds']} s")
    return out


def frames_to_video(frames: list[Image.Image], dest: Path, fps: int) -> Path:
    tmp = dest.parent / f".{dest.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(tmp / f"{i:04d}.png")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "%04d.png"),
            "-c:v",
            "libx264",
            "-crf",
            "8",
            "-pix_fmt",
            "yuv444p",
            str(dest),
        ],
        check=True,
    )
    return dest


def reference_sheet(people: list[dict], dest: Path) -> Path:
    """The cast portraits side by side on white, the size of the video."""
    sheet = Image.new("RGB", (W, H), "white")
    n = max(len(people), 1)
    for k, c in enumerate(people):
        p = Image.open(c["portrait"]).convert("RGB")
        p.thumbnail((W // n - 16, H - 16))
        sheet.paste(p, (k * W // n + (W // n - p.width) // 2, (H - p.height) // 2))
    sheet.save(dest)
    return dest


def control_frame(sid: str, i: int, mode: str) -> Image.Image:
    """One control frame. depth: the Blender depth as is. pose: depth for the set, and in the
    stand-ins' place black with their OpenPose skeleton. grey: depth with the stand-ins greyed
    out, so the model paints the people from the prompt and the reference alone."""
    from PIL import ImageFilter

    depth = Image.open(CONTROL / sid / f"depth_{i:04d}.png").convert("RGB")
    if mode == "depth" or not (CONTROL / sid / f"people_{i:04d}.png").exists():
        return depth.resize((W, H))
    people = (
        Image.open(CONTROL / sid / f"people_{i:04d}.png")
        .convert("L")
        .point(lambda v: 255 if v > 20 else 0)
    )
    if mode == "lead":  # the skeleton places the actor; after that the area around them is free
        mode = "pose" if i < 8 else "grey"
        if mode == "grey":
            people = people.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MaxFilter(61))
    people = people.filter(ImageFilter.MaxFilter(9))
    fill = Image.new("RGB", depth.size, (0, 0, 0) if mode == "pose" else (127, 127, 127))
    out = Image.composite(fill, depth, people)
    if mode == "pose":
        pose = Image.open(CONTROL / sid / f"pose_{i:04d}.png").convert("RGB")
        drawn = pose.convert("L").point(lambda v: 255 if v > 10 else 0)
        out = Image.composite(pose, out, drawn)
    return out.resize((W, H))


def run_vace(
    sid: str,
    still: Path | None,
    seed: int,
    use_reference: bool,
    keep_first: bool,
    mode: str = "depth",
    strength: float = 1.0,
) -> Path:
    m = manifest()
    people = people_left_to_right(sid, m["cast"])
    info = json.loads((CONTROL / sid / "info.json").read_text())
    n = min(info["frames"], 81)
    n = (n - 1) // 4 * 4 + 1
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    depth = [control_frame(sid, i, mode) for i in range(n)]
    first = Image.open(still).convert("RGB").resize((W, H), Image.LANCZOS) if keep_first else None
    tag = f"vace_{mode}_{'ref' if use_reference else 'noref'}_{'first' if keep_first else 'free'}_{seed}"
    if strength != 1.0:
        tag += f"_s{int(strength * 100)}"
    control = frames_to_video(
        ([first] + depth[1:]) if keep_first else depth, dest / f"{tag}_control.mp4", 16
    )
    black, white = Image.new("RGB", (W, H), "black"), Image.new("RGB", (W, H), "white")
    masks = frames_to_video(
        ([black] if keep_first else [white]) + [white] * (n - 1), dest / f"{tag}_masks.mp4", 16
    )
    ref = reference_sheet(people, dest / f"{tag}_ref.png") if use_reference else None
    r = m["shots"][sid]
    scene_id = next(s for s in m["scenes"] if sid.startswith(f"sh_{s[3:]}"))
    sc = m["scenes"][scene_id]
    who = " ".join(
        f"{c['name']}, {where(c['x'])}: {c['face']} Wearing {outfit(c, scene_id, sid)}"
        for c in people
    )
    prompt = f"{who} {r['motion_prompt']} {sc['setting']} {sc['look']} Photorealistic 35mm film."
    for c in m["cast"]["characters"]:
        prompt = prompt.replace(f"[{c['token']}]", c["name"])
    graph = graphs.wan_vace(
        control.name,
        masks.name,
        ref.name if ref else None,
        prompt,
        seed,
        W,
        H,
        n,
        strength=strength,
    )
    inputs = [control, masks] + ([ref] if ref else [])
    res = graphs.run_job(f"{sid}_{tag}", graph, inputs, dest, timeout_s=5400)
    out = dest / f"{sid}_{tag}__{res['files'][0]}"
    (dest / f"{tag}.txt").write_text(f"{prompt}\n\n{res}")
    print(f"{out} in {res['seconds']} s")
    return out


def run_i2v(sid: str, seed: int) -> Path:
    """Baseline: Wan 2.2 I2V from the same keyframes and motion prompt Luma got (first frame,
    and the end key if the shot has one)."""
    m = manifest()
    r = m["shots"][sid]
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    keys = []
    for k in (0, 1):
        src = FILM / "looks" / f"{sid}_{k}.jpg"
        if src.exists():
            fit = dest / f"i2v_key{k}.png"
            Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS).save(fit)
            keys.append(fit)
    prompt = r.get("motion_sent") or r["motion_prompt"]
    for c in m["cast"]["characters"]:
        prompt = prompt.replace(f"[{c['token']}]", c["name"])
    prompt += " Photorealistic 35mm film."
    tag = f"i2v_{'flf' if len(keys) > 1 else 'first'}_{seed}"
    graph = graphs.wan_flf2v(keys[0].name, keys[1].name if len(keys) > 1 else None, prompt, seed)
    res = graphs.run_job(f"{sid}_{tag}", graph, keys, dest, timeout_s=5400)
    out = dest / f"{sid}_{tag}__{res['files'][0]}"
    (dest / f"{tag}.txt").write_text(f"{prompt}\n\n{res}")
    print(f"{out} in {res['seconds']} s")
    return out


def run_finish(clip: Path, resolution: int, multiplier: int) -> Path:
    """Upscale (SeedVR2) and interpolate (RIFE) a clip on the machine, then make a 24 fps cut."""
    import subprocess

    tag = f"{clip.stem}_x{resolution}"
    graph = graphs.finish(clip.name, resolution=resolution, multiplier=multiplier)
    res = graphs.run_job(tag, graph, [clip], clip.parent, timeout_s=5400)
    raw = clip.parent / f"{tag}__{res['files'][0]}"
    out = clip.parent / f"{tag}_24fps.mp4"
    keep = ["-vf", "fps=24"] if multiplier == 3 else []
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            raw,
            *keep,
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            out,
        ],
        check=True,
    )
    print(f"{out} in {res['seconds']} s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["still", "vace", "i2v", "finish"])
    ap.add_argument("shot", help="shot id, or the clip for finish")
    ap.add_argument("--resolution", type=int, default=1080)
    ap.add_argument("--multiplier", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--still", type=Path, help="first frame for vace")
    ap.add_argument(
        "--layout", choices=["key", "depth", "frame"], default="key", help="image 1 for the still"
    )
    ap.add_argument("--source", type=Path, help="clip whose first frame --layout frame re-lights")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--free-first", action="store_true", help="do not pin the first frame")
    ap.add_argument("--strength", type=float, default=1.0, help="VACE control strength")
    ap.add_argument("--control", choices=["depth", "pose", "grey", "lead"], default="depth")
    a = ap.parse_args()
    if a.what == "i2v":
        run_i2v(a.shot, a.seed)
    elif a.what == "finish":
        run_finish(Path(a.shot), a.resolution, a.multiplier)
    elif a.what == "still":
        run_still(a.shot, a.seed, a.layout, a.source)
    else:
        run_vace(
            a.shot, a.still, a.seed, not a.no_reference, not a.free_first, a.control, a.strength
        )
