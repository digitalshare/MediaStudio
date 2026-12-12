"""The Luma Ray 2 entry for the model race: the same re-lit first frame and the same prompt the
open models get (bake.shot_prompt), one job at a time on Bedrock (us-west-2).

    uv run python spikes/gpu-video/luma_race.py sh_002_040=path/to/still.png sh_002_110=...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bake  # noqa: E402

from mediastudio.film.video import Animator  # noqa: E402

BUCKET = "mediastudio-video-572396339554-us-west-2"


def main() -> None:
    m = bake.manifest()
    anim = Animator(BUCKET, "race/luma")
    for arg in sys.argv[1:]:
        sid, still = arg.split("=", 1)
        dest = bake.OUT / sid / f"{sid}_luma_still.mp4"
        if dest.exists():
            print(f"{dest} exists")
            continue
        info = json.loads((bake.CONTROL / sid / "info.json").read_text())
        prompt = bake.shot_prompt(
            sid, m, bake.people_left_to_right(sid, m["cast"]), info.get("blocking", "")
        )
        seconds = (info["frames"] - 1) / info["fps"]
        arn = anim.start(f"{sid}", prompt, Path(still), None, int(round(seconds)))
        job = anim.wait(arn)
        if job["status"] != "Completed":
            print(f"{sid}: {job['status']} {job.get('failureMessage', '')}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        anim.fetch(job, dest)
        print(dest)


if __name__ == "__main__":
    main()
