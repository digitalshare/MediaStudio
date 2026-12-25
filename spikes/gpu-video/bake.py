"""Bake-off: make a shot with open models on the GPU lab machine, from the Blender previs.

    uv run python spikes/gpu-video/bake.py still sh_002_110      # Qwen-Image-Edit still
    uv run python spikes/gpu-video/bake.py vace sh_002_110       # Wan 2.2 VACE clip

Inputs: out/film3 (manifest, cast portraits, previs keys) and out/control/<shot> (depth and
stand-in masks per frame, from mediastudio.film.control). Outputs: out/bake/<shot>/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import graphs  # noqa: E402

FILM = Path("out/film3")
# Blocked controls, full shot length at 24 fps (mediastudio.film.control --fps 24). The first
# round (out/control, 16 fps, frozen stand-ins) is kept in out/control_v1 and out/bake.
CONTROL = Path(os.environ.get("BAKE_CONTROL", "out/control24"))
OUT = Path(os.environ.get("BAKE_OUT", "out/bake2"))
W, H = 832, 480
LW, LH = 1216, 704  # LTX: multiples of 32, the same shape as 832x480


def manifest() -> dict:
    return json.loads((FILM / "manifest.json").read_text())


def people_left_to_right(sid: str, cast: dict, min_area: float = 0.0) -> list[dict]:
    """Characters in the shot, ordered by where their stand-in is in the first frame.
    ``min_area`` leaves out anyone whose stand-in covers less than that share of the frame (a
    sliver at the edge is not a person a still can show)."""
    info = json.loads((CONTROL / sid / "info.json").read_text())
    mask = np.asarray(Image.open(CONTROL / sid / "people_0000.png").convert("RGB")).astype(int)
    order = []
    for cid, rgb in info["masks"].items():
        hit = (np.abs(mask - np.array(rgb)).sum(-1) < 60).nonzero()
        if len(hit[1]) and len(hit[1]) >= min_area * mask.shape[0] * mask.shape[1]:
            order.append((hit[1].mean() / mask.shape[1], cid))
    by_id = {c["character_id"]: c for c in cast["characters"]}
    return [{**by_id[cid], "x": x} for x, cid in sorted(order)]


IN_STILL = 0.005  # a stand-in under 0.5 % of the first frame is out of the still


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
            if layout in ("key", "clay")
            else "Generate a photorealistic 35mm film still that follows the depth map in image 1 "
            "exactly: same camera angle, framing, and every shape and figure at the same place, "
            "size and distance (white is near, black is far or sky)."
        ),
        f"Setting: {sc['setting']} {sc['look']}",
    ]
    for k, c in enumerate(people):
        lines.append(
            f"The {'grey ' if layout in ('key', 'clay') else ''}figure {where(c['x'])} is the "
            f"person in image {first_ref + k}: "
            f"{c['face']} Wearing {outfit(c, scene_id, sid)}"
        )
    n = len(people)
    lines.append(
        f"There {'is exactly one person' if n == 1 else f'are exactly {n} people'} in the "
        "picture, one for each figure in image 1, at the figure's place and size and facing the "
        "way the figure faces: a figure with its back to the camera stays seen from behind, its "
        "face hidden. Nobody appears twice, and nobody else is in the picture, not even small in "
        "the background."
    )
    names = {c["name"].lower() for c in people}
    away = [c for c in m["cast"]["characters"] if f"[{c['token']}]" in r["image_prompt"]]
    away = [c["name"] for c in away if c["name"].lower() not in names]
    for line in r.get("staging", []):
        if line.split(":")[0].strip().lower() in names:
            lines.append(f"Staging: {line}")
    if away:  # in the shot but out of the first frame: the shot line would bring them in
        lines.append(f"{' and '.join(away)} is out of frame and must not appear.")
    else:
        lines.append(f"Shot: {r['image_prompt']}")
    lines.append("Real skin, natural film grain, motivated practical light, no text.")
    return "\n".join(lines)


def run_still(
    sid: str, seed: int, layout: str = "key", source: Path | None = None, remove: list[dict] = ()
) -> Path:
    """A still for the shot. ``layout`` is image 1: the grey key frame, the first depth frame, a
    frame of a clip to re-light, or (repair) the still in ``source`` with the people in
    ``remove`` (gate_still.extras: a box each) painted over and filled in with the set."""
    m = manifest()
    people = people_left_to_right(sid, m["cast"], IN_STILL)
    if layout == "repair":
        from PIL import ImageDraw

        key = OUT / sid / f"{sid}_repair_src.png"
        key.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(source).convert("RGB")
        draw = ImageDraw.Draw(im)
        for r in remove:  # a little wider than the box, so no outline of the person is left
            x0, y0, x1, y1 = r["box"]
            px, py = 0.015 * im.width, 0.02 * im.height
            draw.rectangle(
                [x0 * im.width - px, y0 * im.height - py, x1 * im.width + px, y1 * im.height + py],
                fill=(255, 0, 255),
            )
        im.save(key)
    elif layout == "frame":  # frame 0 of a layout-true clip, to re-light
        import subprocess

        key = OUT / sid / f"{sid}_{source.stem}_f0.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", source, "-frames:v", "1", key], check=True
        )
    elif layout == "key":
        key = FILM / "keys" / f"{sid}_0.png"
    elif layout == "clay":  # the first clay previs frame: grey mannequins, clearly people
        key = OUT / sid / f"{sid}_clay0.png"
        key.parent.mkdir(parents=True, exist_ok=True)
        Image.open(CONTROL / sid / "clay_0000.png").convert("RGB").resize((1280, 720)).save(key)
    else:  # the first depth frame, at the key's size, under a name of its own
        key = OUT / sid / f"{sid}_depth0.png"
        key.parent.mkdir(parents=True, exist_ok=True)
        Image.open(CONTROL / sid / "depth_0000.png").convert("RGB").resize((1280, 720)).save(key)
    portraits = [Path(c["portrait"]) for c in people][:2]
    prompt = still_prompt(sid, m, people, layout=layout)
    if layout == "repair":
        portraits = []
        sc = m["scenes"][next(s for s in m["scenes"] if sid.startswith(f"sh_{s[3:]}"))]
        prompt = (
            "Part of this film still is covered by a flat magenta rectangle. Replace every "
            "magenta rectangle with what is behind it: continue the set, the windows, the floor "
            "and the light from the rest of the picture so that no edge shows. There is no person "
            f"in that area. The place is: {sc['setting']}\n"
            "Change nothing outside the rectangle: keep every person, the framing, the set, the "
            "light and the colour exactly as they are. Do not add anyone. No magenta, no text."
        )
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


def shot_prompt(sid: str, m: dict, people: list[dict], action: str = "") -> str:
    """Who is in the shot and what they wear, the action (the motion prompt and the blocking),
    then the place and the look."""
    r = m["shots"][sid]
    scene_id = next(s for s in m["scenes"] if sid.startswith(f"sh_{s[3:]}"))
    sc = m["scenes"][scene_id]
    who = " ".join(
        f"{c['name']}, {where(c['x'])}: {c['face']} Wearing {outfit(c, scene_id, sid)}"
        for c in people
    )
    prompt = (
        f"{who} {r['motion_prompt']} {action} {sc['setting']} {sc['look']} "
        "Photorealistic 35mm film."
    )
    for c in m["cast"]["characters"]:
        prompt = prompt.replace(f"[{c['token']}]", c["name"])
    return " ".join(prompt.split())


LAYOUT_LORA = "ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors"
INGREDIENTS_LORA = "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"


def unnamed(prompt: str, people: list[dict]) -> str:
    """The prompt with each character's name replaced by who they are and where they stand
    (\"the man in the centre\"): LTX writes capitalised names on screen as captions."""
    for c in people:
        kind = re.search(r"\b(man|woman|boy|girl)\b", c["face"])
        who = f"the {kind.group(1) if kind else 'person'} {where(c['x'])}"
        prompt = re.sub(
            rf"\b{re.escape(c['name'])}\b, {re.escape(where(c['x']))}:",
            who + ":",
            prompt,
            flags=re.I,
        )
        prompt = re.sub(rf"\b{re.escape(c['name'])}\b", who, prompt, flags=re.I)
    return re.sub(r"(^|[.:] )the ", lambda mm: mm.group(1) + "The ", prompt)


def run_ltx(
    sid: str,
    still: Path,
    seed: int,
    lora: str | None = None,
    control: str = "pose",
    ingredients: float = 1.0,
    full: bool = False,
    start: int = 0,
) -> Path:
    """LTX-2.5 from the re-lit still: image to video, or with an IC-LoRA driven by ``control``:
    pose = depth with skeletons, clay = the grey viewport render (Layout-To-Render), sheet = the
    shot's reference sheet from sheet.py, pinned before frame 0 as a reference (Ingredients,
    trained at 768x448 and 121 frames, so the clip is that size and 5 s). stack = both LoRAs at
    once (``lora`` is ignored): the clay as the guide video and the sheet as the reference, at
    the Ingredients size and length; ``ingredients`` is the Ingredients LoRA's weight there.

    Past 5 s with the sheet: ``full`` runs the whole shot in one go (up to 241 frames);
    ``start`` continues a clip instead: ``still`` is the last frame of the part before, and the
    guide frames are taken from previs frame ``start`` on (join the parts with join_clips)."""
    m = manifest()
    people = people_left_to_right(sid, m["cast"])
    info = json.loads((CONTROL / sid / "info.json").read_text())
    total = min(info["frames"], 241)
    frames = (total - start - 1) // 8 * 8 + 1
    sheet_used = control in ("sheet", "stack")
    w, h = (768, 448) if sheet_used else (LW, LH)
    if sheet_used and not full:
        frames = min(frames, 121)
    if control == "stack":
        lora = [(LAYOUT_LORA, 1.0), (INGREDIENTS_LORA, ingredients)]
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    if control == "stack":
        tag = f"ltx_stack_{seed}" if ingredients == 1.0 else f"ltx_stack_i{ingredients:g}_{seed}"
    else:
        name = Path(lora).stem.split("lora-")[-1] if lora else None
        tag = f"ltx_{'i2v' if not lora else name + '_' + control}_{seed}"
        if control == "sheet":
            tag = tag.replace("_sheet_", "_ref_")
    tag += ("_full" if full and sheet_used else "") + (f"_from{start}" if start else "")
    first = dest / f"{tag}_first.png"
    Image.open(still).convert("RGB").resize((w, h), Image.LANCZOS).save(first)
    inputs = [first]
    guide = reference = None
    if lora:
        if sheet_used:
            reference = dest / f"{tag}_sheet.png"
            Image.open(Path("out/sheets") / f"{sid}.png").convert("RGB").resize(
                (w, h), Image.LANCZOS
            ).save(reference)
            inputs.append(reference)
        frames_img = []
        if control in ("clay", "stack"):
            frames_img = [
                Image.open(CONTROL / sid / f"clay_{i:04d}.png").convert("RGB").resize((w, h))
                for i in range(start, start + frames)
            ]
        elif control == "pose":
            frames_img = [
                control_frame(sid, i, "pose").resize((w, h)) for i in range(start, start + frames)
            ]
        if frames_img:
            guide = frames_to_video(frames_img, dest / f"{tag}_control.mp4", info["fps"])
            inputs.append(guide)
    prompt = shot_prompt(sid, m, people, info.get("blocking", ""))
    if sheet_used:
        ref = json.loads((Path("out/sheets") / f"{sid}.json").read_text())["reference_sheet"]
        target = unnamed(prompt, people)
        prompt = f"### Reference Sheet Description {ref} ### Target Description {target}"
    graph = graphs.ltx(
        first.name,
        prompt,
        seed,
        w,
        h,
        frames,
        int(info["fps"]),
        control=guide.name if guide else None,
        lora=lora,
        reference=reference.name if reference else None,
    )
    res = graphs.run_job(f"{sid}_{tag}", graph, inputs, dest, timeout_s=5400)
    out = dest / f"{sid}_{tag}__{res['files'][0]}"
    (dest / f"{tag}.txt").write_text(f"{prompt}\n\n{res}")
    print(f"{out} in {res['seconds']} s")
    return out


def last_frame(clip: Path) -> Path:
    """The clip's last frame as a PNG beside it, to start the next part from."""
    out = clip.with_name(clip.stem + "_last.png")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-sseof", "-0.2", "-i", clip, "-update", "1", out],
        check=True,
    )
    return out


def join_clips(parts: list[Path], dest: Path) -> Path:
    """The parts end to end; each later part loses its first frame, which repeats the last
    frame of the part before."""
    args, f = [], ""
    for k, p in enumerate(parts):
        args += ["-i", str(p)]
        f += f"[{k}:v]" + ("trim=start_frame=1,setpts=PTS-STARTPTS" if k else "null") + f"[v{k}];"
    f += "".join(f"[v{k}]" for k in range(len(parts))) + f"concat=n={len(parts)}:v=1[v]"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", f, "-map", "[v]", "-an"]
        + ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(dest)],
        check=True,
    )
    print(dest)
    return dest


def sampled(sid: str, most: int = 81, step: int = 4) -> tuple[list[int], float, dict]:
    """Up to ``most`` control frames (a multiple of ``step`` plus 1) taken evenly over the whole
    shot, and the frame rate that keeps them in real time."""
    info = json.loads((CONTROL / sid / "info.json").read_text())
    total = info["frames"]
    n = (min(total, most) - 1) // step * step + 1
    idx = [int(i) for i in np.round(np.linspace(0, total - 1, n))]
    return idx, (n - 1) / ((total - 1) / info["fps"]), info


def run_fun(sid: str, still: Path, seed: int) -> Path:
    """Wan 2.2 Fun Control: the blocked previs (depth with skeletons) plus the re-lit still."""
    m = manifest()
    people = people_left_to_right(sid, m["cast"])
    idx, fps, info = sampled(sid)
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    tag = f"fun_{seed}"
    first = dest / f"{tag}_first.png"
    Image.open(still).convert("RGB").resize((W, H), Image.LANCZOS).save(first)
    control = frames_to_video(
        [control_frame(sid, i, "pose") for i in idx], dest / f"{tag}_control.mp4", fps
    )
    prompt = shot_prompt(sid, m, people, info.get("blocking", ""))
    graph = graphs.wan_fun_control(
        control.name, first.name, prompt, seed, W, H, len(idx), round(fps, 3)
    )
    return _finish_job(sid, tag, graph, [control, first], dest, prompt)


def run_hunyuan(sid: str, still: Path, seed: int) -> Path:
    """HunyuanVideo 1.5 720p image to video from the re-lit still (no control)."""
    m = manifest()
    people = people_left_to_right(sid, m["cast"])
    info = json.loads((CONTROL / sid / "info.json").read_text())
    frames = (min(info["frames"], 121) - 1) // 4 * 4 + 1
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    tag = f"hunyuan_{seed}"
    first = dest / f"{tag}_first.png"
    Image.open(still).convert("RGB").resize((1248, 720), Image.LANCZOS).save(first)
    prompt = shot_prompt(sid, m, people, info.get("blocking", ""))
    graph = graphs.hunyuan15_i2v(first.name, prompt, seed, 1248, 720, frames, int(info["fps"]))
    return _finish_job(sid, tag, graph, [first], dest, prompt)


def _finish_job(sid: str, tag: str, graph: dict, inputs: list[Path], dest: Path, prompt: str):
    res = graphs.run_job(f"{sid}_{tag}", graph, inputs, dest, timeout_s=5400)
    out = dest / f"{sid}_{tag}__{res['files'][0]}"
    (dest / f"{tag}.txt").write_text(f"{prompt}\n\n{res}")
    print(f"{out} in {res['seconds']} s")
    return out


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
    # VACE makes at most 81 frames: take them evenly over the whole shot, and save the clip at
    # the rate that keeps real time (the finish step retimes it to 24 fps).
    total = info["frames"]
    n = min(total, 81)
    n = (n - 1) // 4 * 4 + 1
    idx = np.round(np.linspace(0, total - 1, n)).astype(int)
    fps = (n - 1) / ((total - 1) / info["fps"])
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    depth = [control_frame(sid, int(i), mode) for i in idx]
    first = Image.open(still).convert("RGB").resize((W, H), Image.LANCZOS) if keep_first else None
    ref = "ref" if use_reference else "noref"
    tag = f"vace_{mode}_{ref}_{'first' if keep_first else 'free'}_{seed}"
    if strength != 1.0:
        tag += f"_s{int(strength * 100)}"
    control = frames_to_video(
        ([first] + depth[1:]) if keep_first else depth, dest / f"{tag}_control.mp4", fps
    )
    black, white = Image.new("RGB", (W, H), "black"), Image.new("RGB", (W, H), "white")
    masks = frames_to_video(
        ([black] if keep_first else [white]) + [white] * (n - 1), dest / f"{tag}_masks.mp4", fps
    )
    ref = reference_sheet(people, dest / f"{tag}_ref.png") if use_reference else None
    prompt = shot_prompt(sid, m, people, info.get("blocking", ""))
    graph = graphs.wan_vace(
        control.name,
        masks.name,
        ref.name if ref else None,
        prompt,
        seed,
        W,
        H,
        n,
        fps=round(fps, 3),
        strength=strength,
    )
    inputs = [control, masks] + ([ref] if ref else [])
    res = graphs.run_job(f"{sid}_{tag}", graph, inputs, dest, timeout_s=5400)
    out = dest / f"{sid}_{tag}__{res['files'][0]}"
    (dest / f"{tag}.txt").write_text(f"{prompt}\n\n{res}")
    print(f"{out} in {res['seconds']} s")
    return out


def run_i2v(sid: str, seed: int, still: Path | None = None) -> Path:
    """Baseline: Wan 2.2 I2V from the same keyframes and motion prompt Luma got (first frame,
    and the end key if the shot has one)."""
    m = manifest()
    r = m["shots"][sid]
    dest = OUT / sid
    dest.mkdir(parents=True, exist_ok=True)
    keys = []
    if still is not None:  # the same re-lit first frame the other models get
        fit = dest / "i2v_still.png"
        Image.open(still).convert("RGB").resize((W, H), Image.LANCZOS).save(fit)
        keys.append(fit)
    for k in (0, 1) if still is None else ():
        src = FILM / "looks" / f"{sid}_{k}.jpg"
        if src.exists():
            fit = dest / f"i2v_key{k}.png"
            Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS).save(fit)
            keys.append(fit)
    prompt = r.get("motion_sent") or r["motion_prompt"]
    for c in m["cast"]["characters"]:
        prompt = prompt.replace(f"[{c['token']}]", c["name"])
    prompt += " Photorealistic 35mm film."
    if still is not None:
        info = json.loads((CONTROL / sid / "info.json").read_text())
        prompt = shot_prompt(sid, m, people_left_to_right(sid, m["cast"]), info.get("blocking", ""))
    tag = f"i2v_{'still' if still else 'flf' if len(keys) > 1 else 'first'}_{seed}"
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
    rate = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "csv=p=0",
            str(clip),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    num, den = (rate.split("/") + ["1"])[:2]
    fps_in = float(num) / float(den)
    graph = graphs.finish(clip.name, resolution=resolution, multiplier=multiplier, fps_in=fps_in)
    res = graphs.run_job(tag, graph, [clip], clip.parent, timeout_s=5400)
    raw = clip.parent / f"{tag}__{res['files'][0]}"
    out = clip.parent / f"{tag}_24fps.mp4"
    keep = ["-vf", "fps=24"]  # whatever the interpolated rate, deliver 24 fps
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
    ap.add_argument("what", choices=["still", "vace", "i2v", "ltx", "fun", "hunyuan", "finish"])
    ap.add_argument("shot", help="shot id, or the clip for finish")
    ap.add_argument("--resolution", type=int, default=1080)
    ap.add_argument("--multiplier", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--still", type=Path, help="first frame for vace")
    ap.add_argument(
        "--layout",
        choices=["key", "clay", "depth", "frame", "repair"],
        default="key",
        help="image 1 for the still; repair removes the extra people from the still in --source",
    )
    ap.add_argument("--source", type=Path, help="clip whose first frame --layout frame re-lights")
    ap.add_argument(
        "--tries", type=int, default=1, help="still: seeds to try until gate_still.py passes it"
    )
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--free-first", action="store_true", help="do not pin the first frame")
    ap.add_argument("--lora", help="LTX IC-LoRA file (e.g. the Layout-To-Render one)")
    ap.add_argument("--ltx-control", choices=["pose", "clay", "sheet", "stack"], default="pose")
    ap.add_argument(
        "--ingredients", type=float, default=1.0, help="Ingredients LoRA weight in the stack"
    )
    ap.add_argument("--full", action="store_true", help="ltx sheet/stack: the whole shot at once")
    ap.add_argument(
        "--chain",
        action="store_true",
        help="ltx: 5 s parts, each from the last frame of the one before, joined at the end",
    )
    ap.add_argument("--strength", type=float, default=1.0, help="VACE control strength")
    ap.add_argument("--control", choices=["depth", "pose", "grey", "lead"], default="depth")
    a = ap.parse_args()
    if a.what == "fun":
        run_fun(a.shot, a.still, a.seed)
    elif a.what == "hunyuan":
        run_hunyuan(a.shot, a.still, a.seed)
    elif a.what == "ltx":
        if a.chain:
            total = min(json.loads((CONTROL / a.shot / "info.json").read_text())["frames"], 241)
            parts, still, start = [], a.still, 0
            while total - start >= 9:
                part = run_ltx(
                    a.shot, still, a.seed, a.lora, a.ltx_control, a.ingredients, start=start
                )
                parts.append(part)
                still, start = last_frame(part), start + 120
            name = parts[0].name.split("__clip")[0] + "_chain.mp4"
            join_clips(parts, parts[0].with_name(name))
        else:
            run_ltx(a.shot, a.still, a.seed, a.lora, a.ltx_control, a.ingredients, a.full)
    elif a.what == "i2v":
        run_i2v(a.shot, a.seed, a.still)
    elif a.what == "finish":
        run_finish(Path(a.shot), a.resolution, a.multiplier)
    elif a.what == "still":
        if a.tries > 1 or a.layout == "repair":  # new seeds until the people match the previs
            import gate_still

            from mediastudio.film.critic import Critic

            critic = Critic()
            remove = gate_still.extras(critic, a.shot, a.source) if a.layout == "repair" else []
            for r in remove:
                print(f"removing: {r['who']} {r['box']}")
            for seed in range(a.seed, a.seed + a.tries):
                out = run_still(a.shot, seed, a.layout, a.source, remove)
                g = gate_still.gate(critic, a.shot, out)
                print(f"seed {seed}: {'ok' if g['ok'] else 'FAIL ' + '; '.join(g['problems'])}")
                if g["ok"]:
                    break
            else:
                sys.exit(1)
        else:
            run_still(a.shot, a.seed, a.layout, a.source)
    else:
        run_vace(
            a.shot, a.still, a.seed, not a.no_reference, not a.free_first, a.control, a.strength
        )
