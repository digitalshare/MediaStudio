"""Make a film from a breakdown and its built sets.

usage: python -m mediastudio.film <breakdown.json> --script <script> --sets <dir> -o <dir>
           [--stages keys,prompts,looks,clips,cut] [--shots id,id] [--no-end-frames]

Stages, each skipped for files that already exist, so a run can be resumed:
  keys     render each shot's first (and, if the camera moves, last) frame from its 3D set.
           Needs Blender's Python: --blender-python or MEDIASTUDIO_BLENDER_PYTHON.
  prompts  the model writes each shot's image and motion prompts, told who is where in frame.
  looks    Stability control-structure repaints the key frames as film stills.
  clips    Luma Ray 2 animates them (us-west-2, one at a time).
  cut      ffmpeg trims every clip to its shot length and joins them, with a title card.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..breakdown.schema import Breakdown
from ..sets import framing
from ..sets.schema import SetSpec
from . import staging as staging_mod
from .moves import parse

STAGES = ["keys", "prompts", "looks", "clips", "cut"]
VIDEO_BUCKET = "mediastudio-video-572396339554-us-west-2"
ARTIFACTS = "mediastudio-artifacts-572396339554-us-east-1"
SRC = Path(__file__).resolve().parents[2]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mediastudio.film")
    ap.add_argument("breakdown", type=Path)
    ap.add_argument("--script", type=Path)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--shots")
    ap.add_argument("--blender-python", default=os.environ.get("MEDIASTUDIO_BLENDER_PYTHON"))
    ap.add_argument(
        "--no-end-frames", action="store_true", help="animate from the first frame only"
    )
    ap.add_argument("--candidates", type=int, default=3, help="look frames tried per shot")
    ap.add_argument("--good-enough", type=float, default=8.0, help="critic score that stops trying")
    ap.add_argument("--upload", action="store_true", help="copy the film to the artifacts bucket")
    a = ap.parse_args(argv)
    stages = a.stages.split(",")
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    script = a.script.read_text(encoding="utf-8") if a.script else None
    out = a.output
    keys, looks, clips = out / "keys", out / "looks", out / "clips"
    for d in (keys, looks, clips):
        d.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"shots": {}, "usage": {}}

    def save() -> None:
        mpath.write_text(json.dumps(manifest, indent=1))

    wanted = set(a.shots.split(",")) if a.shots else None
    shots = [s for s in bd.shots if not wanted or s.id in wanted]
    scene_of = {s.id: s for s in bd.scenes}
    sets = {}
    for loc in bd.locations:
        p = a.sets / f"{loc.id}.set.json"
        if p.exists():
            sets[loc.id] = (p, SetSpec.model_validate_json(p.read_text(encoding="utf-8")))
    loc_of = {s.id: scene_of[s.scene_id].location_id for s in bd.shots}
    for s in shots:
        rec = manifest["shots"].setdefault(s.id, {})
        rec["move"] = parse(s.camera_move).kind
        rec["seconds"] = s.duration_s

    if "keys" in stages:
        if not a.blender_python:
            sys.exit("keys stage: give --blender-python or set MEDIASTUDIO_BLENDER_PYTHON")
        for loc_id, (p, _) in sets.items():
            ids = [s.id for s in shots if loc_of[s.id] == loc_id]
            if not ids or all((keys / f"{i}_0.png").exists() for i in ids):
                continue
            log(f"keys: rendering {len(ids)} shots of {loc_id}")
            subprocess.run(
                [
                    a.blender_python,
                    "-m",
                    "mediastudio.film.keyframes",
                    str(p),
                    "--breakdown",
                    str(a.breakdown),
                    "-o",
                    str(keys),
                    "--shots",
                    ",".join(ids),
                ],
                check=True,
                env={**os.environ, "PYTHONPATH": str(SRC)},
                stdout=subprocess.DEVNULL,
            )

    if "prompts" in stages and not all("image_prompt" in manifest["shots"][s.id] for s in shots):
        from .prompts import write_all

        staging: dict[str, list[str]] = {}
        for _, (_, spec) in sets.items():
            reviewer = framing.Reviewer(spec, bd)
            for setup in spec.shots:
                staging[setup.shot_id] = staging_mod.describe(reviewer.review(setup), bd)
        log("prompts: asking the model, one call per scene")
        scenes, usage = write_all(bd, staging, script)
        manifest["usage"]["prompts"] = usage
        for sid, sp in scenes.items():
            manifest.setdefault("scenes", {})[sid] = {
                "look": sp.scene_look,
                "setting": sp.setting,
                "avoid": sp.avoid,
            }
            for p in sp.shots:
                rec = manifest["shots"].setdefault(p.shot_id, {})
                rec.update(
                    staging=staging.get(p.shot_id, []),
                    image_prompt=p.image_prompt,
                    motion_prompt=p.motion_prompt,
                )
        save()

    if "looks" in stages:
        from .critic import Critic
        from .look import Looker, without_people

        looker = Looker()
        critic = Critic() if a.candidates > 1 else None

        def one(s):
            rec = manifest["shots"][s.id]
            seed = zlib.crc32(s.scene_id.encode()) % 4_000_000_000
            first, last = looks / f"{s.id}_0.jpg", looks / f"{s.id}_1.jpg"
            scene = manifest.get("scenes", {}).get(s.scene_id, {})
            # the image model weights the start of a prompt: people first, then where we are
            prompt = f"{rec['image_prompt']} {scene.get('setting', '')}".strip()
            avoid = without_people(scene.get("avoid", ""))
            if not first.exists():
                people = [
                    f"{c.name.title()}: {c.description}"
                    for c in bd.characters
                    if c.id in s.character_ids
                ]
                best = None
                for k in range(a.candidates):
                    cand = looks / f"{s.id}_0_c{k}.jpg"
                    cand.write_bytes(
                        looker.structure(
                            keys / f"{s.id}_0.png", prompt, seed + 7919 * k, avoid=avoid
                        )
                    )
                    verdict = (
                        critic.judge(cand, s.description, rec.get("staging", []), people)
                        if critic
                        else {"score": 0.0}
                    )
                    rec.setdefault("candidates", []).append({"file": cand.name, **verdict})
                    if best is None or verdict["score"] > best[1]["score"]:
                        best = (cand, verdict)
                    if verdict["score"] >= a.good_enough:
                        break
                shutil.copyfile(best[0], first)
                rec["critic"] = best[1]
            k1 = keys / f"{s.id}_1.png"
            if k1.exists() and not a.no_end_frames and not last.exists():
                raw = looks / f"{s.id}_1_raw.jpg"
                raw.write_bytes(looker.structure(k1, prompt, seed, avoid=avoid))
                last.write_bytes(looker.match(raw, first, prompt, seed, avoid=avoid))
            return s.id

        todo = [s for s in shots if (keys / f"{s.id}_0.png").exists()]
        log(f"looks: {len(todo)} shots")
        with ThreadPoolExecutor(max_workers=2) as pool:
            for sid in pool.map(one, todo):
                log(f"looks: {sid}")
        contact = [
            (looks / f"{s.id}_0.jpg", s.id) for s in shots if (looks / f"{s.id}_0.jpg").exists()
        ]
        if contact:
            from ..sets.sheet import contact_sheet

            contact_sheet(contact, out / "looks_sheet.jpg", (480, 270))

    if "clips" in stages:
        from .video import Animator

        run = manifest.setdefault("run", time.strftime("%Y%m%d-%H%M%S"))
        anim = Animator(VIDEO_BUCKET, f"film/{run}")
        for s in shots:
            rec, dest = manifest["shots"][s.id], clips / f"{s.id}.mp4"
            first, last = looks / f"{s.id}_0.jpg", looks / f"{s.id}_1.jpg"
            if dest.exists() or not first.exists():
                continue
            t = time.time()
            arn = rec.get("job") or anim.start(
                s.id,
                rec["motion_prompt"],
                first,
                last if last.exists() and not a.no_end_frames else None,
                int(s.duration_s + 0.99),
            )
            rec["job"] = arn
            save()
            job = anim.wait(arn)
            if job["status"] != "Completed":
                log(f"clips: {s.id} {job['status']}: {job.get('failureMessage')}")
                rec.pop("job")
                rec["clip_error"] = job.get("failureMessage")
                save()
                continue
            anim.fetch(job, dest)
            rec["clip_s"] = round(time.time() - t)
            save()
            log(f"clips: {s.id} in {rec['clip_s']} s")

    if "cut" in stages:
        from .cut import assemble

        order = [
            (clips / f"{s.id}.mp4", s.duration_s)
            for s in bd.shots
            if (clips / f"{s.id}.mp4").exists()
        ]
        missing = [s.id for s in bd.shots if not (clips / f"{s.id}.mp4").exists()]
        film = out / "film.mp4"
        length = assemble(order, film, bd.title.upper(), "previs to picture on Amazon Bedrock")
        manifest["film"] = {"path": str(film), "seconds": round(length, 1), "missing": missing}
        save()
        log(f"cut: {film} {length:.1f} s, missing {missing}")
        if a.upload:
            import boto3

            key = f"film/{manifest.get('run', 'local')}/film.mp4"
            boto3.Session(profile_name="media").client("s3").upload_file(str(film), ARTIFACTS, key)
            log(f"uploaded s3://{ARTIFACTS}/{key}")
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
