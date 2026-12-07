"""A labelled contact sheet of frames (Pillow only, no Blender)."""

from __future__ import annotations


def contact_sheet(rows, out_path, res, columns=4):
    """rows: (image path, label) pairs; res: the size of each cell."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = res
    font = ImageFont.load_default(size=max(14, h // 16))
    n = len(rows)
    sheet = Image.new(
        "RGB", (w * min(columns, n), h * ((n + columns - 1) // columns)), (12, 12, 14)
    )
    for k, (path, label) in enumerate(rows):
        im = Image.open(path).convert("RGB").resize((w, h))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, d.textlength(label, font=font) + 16, font.size + 12], fill=(0, 0, 0))
        d.text((8, 5), label, fill=(255, 255, 255), font=font)
        sheet.paste(im, ((k % columns) * w, (k // columns) * h))
    sheet.save(out_path, quality=90)
