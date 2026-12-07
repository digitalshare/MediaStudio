"""Assemble clips into one film with ffmpeg: trim each to its shot length, then join."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def _run(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def title_card(path: Path, title: str, subtitle: str, seconds: float = 3.0) -> None:
    font = f":fontfile={FONT}" if Path(FONT).exists() else ""
    vf = (
        f"drawtext=text='{_esc(title)}'{font}:fontcolor=white:fontsize=64:"
        f"x=(w-text_w)/2:y=(h-text_h)/2-30,"
        f"drawtext=text='{_esc(subtitle)}'{font}:fontcolor=0xbbbbbb:fontsize=26:"
        f"x=(w-text_w)/2:y=(h-text_h)/2+50,fade=in:0:12,fade=out:st={seconds - 0.6}:d=0.6"
    )
    _run(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=black:s=1280x720:r=24:d={seconds}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )


def assemble(
    clips: list[tuple[Path, float]], out: Path, title: str | None = None, subtitle: str = ""
) -> float:
    """Join (clip, seconds) pairs in order. Returns the film's length in seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        if title:
            parts.append(Path(tmp) / "title.mp4")
            title_card(parts[-1], title, subtitle)
        for k, (clip, secs) in enumerate(clips):
            part = Path(tmp) / f"{k:03d}.mp4"
            _run(
                [
                    "-i",
                    str(clip),
                    "-t",
                    f"{secs:.2f}",
                    "-an",
                    "-vf",
                    "scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    str(part),
                ]
            )
            parts.append(part)
        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        _run(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())
