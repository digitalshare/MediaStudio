"""Reference sheets for the LTX-2.5 Ingredients IC-LoRA.

The LoRA keeps characters, props and the place consistent with a *reference sheet*: one image on
black, no text, a panel per element (each character as a face close-up and a body turnaround, one
clean location panel). It reads the sheet as a static video at the output size.

    uv run python spikes/gpu-video/sheet.py turnaround char_tobin sc_002 sh_002_040 [--seed 7]
    uv run python spikes/gpu-video/sheet.py clean sh_002_040 --still out/bake2/stills/x.png
    uv run python spikes/gpu-video/sheet.py compose sh_002_040   # -> out/sheets/<shot>.png

``turnaround`` and ``clean`` run Qwen-Image-Edit-2511 on the GPU lab; ``compose`` lays the
panels out here. The text for the prompt's "Reference sheet:" part is written beside the sheet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import graphs
from bake import manifest, outfit, people_left_to_right
from PIL import Image

SHEETS = Path("out/sheets")
SHEETS.mkdir(parents=True, exist_ok=True)
LORA = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
SIZE = (1216, 704)  # the LTX output size: the sheet goes in at downscale factor 1


def _canvas(path: Path, size=(1344, 768)) -> Path:
    """A black image: image 1 of the edit, which sets the output size."""
    Image.new("RGB", size, (0, 0, 0)).save(path)
    return path


def _edit(name: str, images: list[Path], prompt: str, seed: int) -> Path:
    SHEETS.mkdir(parents=True, exist_ok=True)
    graph = graphs.qwen_edit_still([p.name for p in images], prompt, seed, steps=8, lora=LORA)
    res = graphs.run_job(name, graph, images, SHEETS)
    out = SHEETS / f"{name}.png"
    (SHEETS / f"{name}__{res['files'][0]}").rename(out)
    (SHEETS / f"{name}.txt").write_text(prompt)
    print(f"{out} in {res['seconds']} s")
    return out


def turnaround(cid: str, scene: str, shot: str, seed: int) -> Path:
    """A character sheet panel: a face close-up on the left, then front, three-quarter, side
    and back views of the whole body, in the outfit for this scene, on black."""
    m = manifest()
    c = next(c for c in m["cast"]["characters"] if c["character_id"] == cid)
    wear = outfit(c, scene, shot)
    prompt = (
        "Make a character reference sheet on a plain pure black background, no text, no labels. "
        f"The character is the person in image 2: {c['face']}. Keep exactly that face, age, "
        "sex, hair and skin in every view: it is the same single person five times, never "
        "anyone else. On the left, a large face close-up looking at the camera. To the right, "
        "the whole body standing, four times side by side: front view, three-quarter view, "
        f"side profile, back view. Same person and same clothes in every view: {wear}. "
        "Even, soft studio light, sharp photographic detail, realistic, not a drawing."
    )
    canvas = _canvas(SHEETS / f"canvas_{cid}.png")
    return _edit(f"{cid}_{scene}_{seed}", [canvas, Path(c["portrait"])], prompt, seed)


def clean(shot: str, still: Path, seed: int) -> Path:
    """The location panel: the shot's still with nobody in it."""
    prompt = (
        "Erase all the people from image 1: delete every man and woman completely, including "
        "their heads, bodies, hands and shadows, and paint in the empty room or landscape that "
        "was behind them (walls, windows, floor, ground, sky). Keep the exact place, camera "
        "angle, framing, light and colour. The result is an empty set with no person, no "
        "figure and no face anywhere."
    )
    return _edit(f"{shot}_place_{seed}", [still], prompt, seed)


def compose(shot: str, panels: list[Path], place: Path) -> Path:
    """Lay the panels out on black at the output size: characters in rows on the left two
    thirds, the location on the right third. Writes <shot>.png and <shot>.json (the text)."""
    W, H = SIZE
    sheet = Image.new("RGB", SIZE, (0, 0, 0))
    pad = 8
    left_w = W * 2 // 3
    row_h = (H - pad * (len(panels) + 1)) // max(1, len(panels))
    for k, p in enumerate(panels):
        im = Image.open(p).convert("RGB")
        im.thumbnail((left_w - 2 * pad, row_h))
        sheet.paste(im, (pad, pad + k * (row_h + pad)))
    loc = Image.open(place).convert("RGB")
    loc.thumbnail((W - left_w - pad, H - 2 * pad))
    sheet.paste(loc, (left_w, (H - loc.height) // 2))
    out = SHEETS / f"{shot}.png"
    sheet.save(out)
    return out


def describe(shot: str, people: list[dict], scene: str, setting: str) -> str:
    """The "Reference sheet:" text: what is in each panel, as the LoRA's examples write it."""
    rows = ["Top" if len(people) > 1 else "Left", "Bottom"]
    parts = []
    for k, c in enumerate(people):
        where = (
            f"**{rows[min(k, 1)]} Left (Character):**"
            if len(people) > 1
            else ("**Left (Character):**")
        )
        parts.append(
            f"{where} {c['face']}, shown as a face close-up and from the front, three-quarter, "
            f"side and back, wearing {outfit(c, scene, shot)}"
        )
    parts.append(f"**Right (Setting):** {setting}")
    return " ".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("turnaround")
    t.add_argument("cid")
    t.add_argument("scene")
    t.add_argument("shot")
    t.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("clean")
    c.add_argument("shot")
    c.add_argument("--still", type=Path, required=True)
    c.add_argument("--seed", type=int, default=7)
    k = sub.add_parser("compose")
    k.add_argument("shot")
    k.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.what == "turnaround":
        turnaround(a.cid, a.scene, a.shot, a.seed)
    elif a.what == "clean":
        clean(a.shot, a.still, a.seed)
    else:
        m = manifest()
        scene = f"sc_{a.shot[3:6]}"
        people = people_left_to_right(a.shot, m["cast"])
        panels = [SHEETS / f"{p['character_id']}_{scene}_{a.seed}.png" for p in people]
        out = compose(a.shot, panels, SHEETS / f"{a.shot}_place_{a.seed}.png")
        text = describe(a.shot, people, scene, m["scenes"][scene]["setting"])
        (SHEETS / f"{a.shot}.json").write_text(json.dumps({"reference_sheet": text}, indent=1))
        print(out)
