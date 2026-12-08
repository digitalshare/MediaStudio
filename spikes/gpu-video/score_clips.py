"""Score clips the same way whatever made them: Luma, Wan, LTX...

For each clip, frames at 1/3 and 2/3 of the shot (not the end, which a clip given an end frame
copies) go to the Kimi critic against the cast portraits and the place. Motion is the mean
absolute difference between frames 0.5 s apart (0 = frozen, a few % = gentle movement).

    uv run python spikes/gpu-video/score_clips.py out/film3 clips_dir_a clips_dir_b ... \
        --shots sh_002_110,sh_002_040 -o scores.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from mediastudio.breakdown.schema import Breakdown
from mediastudio.film.__main__ import likeness
from mediastudio.film.cast import Cast
from mediastudio.film.critic import Critic


def frame(clip: Path, t: float, dest: Path, size: tuple[int, int] | None = None) -> Path:
    vf = ["-vf", f"scale={size[0]}:{size[1]}"] if size else []
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(clip)]
        + vf
        + ["-frames:v", "1", str(dest)],
        check=True,
    )
    return dest


def length(clip: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def motion(clip: Path, seconds: float, tmp: Path) -> float:
    diffs, prev = [], None
    t = 0.0
    while t < seconds - 0.1:
        f = np.asarray(Image.open(frame(clip, t, tmp / f"m{t:.1f}.jpg", (320, 180))).convert("L"))
        if prev is not None:
            diffs.append(np.abs(f.astype(float) - prev).mean() / 255)
        prev, t = f.astype(float), t + 0.5
    return round(100 * st.mean(diffs), 2) if diffs else 0.0


def label(folder: Path) -> str:
    return f"{folder.parent.name}/{folder.name}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("film", type=Path, help="film folder with manifest.json (cast, scenes)")
    ap.add_argument("clips", nargs="+", type=Path, help="folders of <shot>.mp4 to score")
    ap.add_argument(
        "--breakdown", type=Path, default=Path("samples/the_lamp_keeper.breakdown.json")
    )
    ap.add_argument("--shots", required=True)
    ap.add_argument("-o", "--output", type=Path)
    a = ap.parse_args()
    m = json.loads((a.film / "manifest.json").read_text())
    bd = Breakdown.model_validate_json(a.breakdown.read_text())
    chars = Cast.model_validate(m["cast"]).by_id()
    shots = {s.id: s for s in bd.shots}
    critic = Critic()

    def score(job):
        folder, sid = job
        s, clip = shots[sid], folder / f"{sid}.mp4"
        if not clip.exists():
            return label(folder), sid, None
        staging = m["shots"][sid].get("staging", [])
        portraits = {
            chars[c].name: (Path(chars[c].portrait), chars[c].outfit(s.scene_id, s.id))
            for c in s.character_ids
            if c in chars and chars[c].portrait
        }
        setting = m["scenes"][s.scene_id]["setting"]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            secs = min(s.duration_s, length(clip))  # open models make 5 s clips
            out = {"motion": motion(clip, secs, tmp), "frames": [], "seconds": round(secs, 2)}
            for k, t in enumerate((secs / 3, 2 * secs / 3)):
                f = frame(clip, t, tmp / f"f{k}.jpg")
                if portraits:
                    v = critic.identity(f, portraits, setting)
                    v["likeness"] = likeness(v, staging)
                    out["frames"].append(v)
        fr = [f for f in out["frames"] if "likeness" in f]
        if fr:
            out["likeness"] = round(st.mean(f["likeness"] for f in fr), 2)
            out["face"] = round(st.mean(f["face"] for f in fr), 2)
            out["wardrobe"] = round(st.mean(f["wardrobe"] for f in fr), 2)
            out["place_ok"] = all(f["place_ok"] for f in fr)
            out["missing"] = sorted({n for f in fr for n in f.get("missing", [])})
        return label(folder), sid, out

    jobs = [(f, sid) for f in a.clips for sid in a.shots.split(",")]
    results: dict = {}
    with ThreadPoolExecutor(4) as ex:
        for name, sid, out in ex.map(score, jobs):
            results.setdefault(name, {})[sid] = out
    for name, per in results.items():
        got = [v for v in per.values() if v and "likeness" in v]
        if got:
            print(
                f"{name}: n {len(got)} likeness {st.mean(v['likeness'] for v in got):.2f} "
                f"face {st.mean(v['face'] for v in got):.2f} "
                f"wardrobe {st.mean(v['wardrobe'] for v in got):.2f} "
                f"place {sum(v['place_ok'] for v in got)}/{len(got)} "
                f"motion {st.mean(v['motion'] for v in got):.2f}"
            )
    if a.output:
        a.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
