"""Make a film from a breakdown and its built sets.

usage: python -m mediastudio.film <breakdown.json> --script <script> --sets <dir> -o <dir>
           [--stages keys,prompts,looks,clips,cut] [--shots id,id] [--no-end-frames]

Stages, each skipped for files that already exist, so a run can be resumed:
  keys     render each shot's first (and, if the camera moves, last) frame from its 3D set.
           Needs Blender's Python: --blender-python or MEDIASTUDIO_BLENDER_PYTHON.
  cast     the model writes one fixed description per character (face, clothes per scene);
           Stability paints a reference portrait of each over their previs close-up.
  prompts  the model writes each shot's image and motion prompts, told who is where in frame.
  looks    Stability control-structure repaints the key frames as film stills.
  clips    Luma Ray 2 animates them (us-west-2, one at a time).
  cut      ffmpeg trims every clip to its shot length and joins them, with a title card.
  sound    Polly voices the script's dialogue; ffmpeg lays it over an ambience bed per scene
           and muxes it with the cut as film_sound.mp4; Amazon Transcribe checks every line
           is heard.
  finish   AWS Elemental MediaConvert makes the deliverables in the artifacts bucket: a
           loudness-normalised MP4, an HLS ladder and poster frames (role from
           infra/mediaconvert-role.yaml).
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

STAGES = ["keys", "cast", "prompts", "looks", "clips", "cut", "sound", "finish"]
VIDEO_BUCKET = "mediastudio-video-572396339554-us-west-2"
ARTIFACTS = "mediastudio-artifacts-572396339554-us-east-1"
SRC = Path(__file__).resolve().parents[2]


def clip_rank(check: dict) -> tuple[bool, float]:
    """Order clip attempts: keeping the place beats a closer likeness in the wrong place."""
    return (bool(check.get("place_ok", True)), check.get("likeness", 0.0))


def likeness(idv: dict, staging: list[str]) -> float:
    """Face and wardrobe agreement with the portraits; a back staged to the camera has no face
    to judge, so it counts the wardrobe only."""
    if any("back to the camera" in ln for ln in staging):
        return idv.get("wardrobe", 0.0)
    return (idv.get("face", 0.0) + idv.get("wardrobe", 0.0)) / 2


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
    ap.add_argument(
        "--hold-static",
        action="store_true",
        help="give a locked-off shot its first frame as the end frame too",
    )
    ap.add_argument("--candidates", type=int, default=4, help="look frames tried per shot")
    ap.add_argument(
        "--redo-below",
        type=float,
        help="first discard the look frames and clips of shots whose score is below this",
    )
    ap.add_argument("--redo", help="comma-separated shots whose look frames and clips are remade")
    ap.add_argument("--redo-clips", help="comma-separated shots whose clips are rendered again")
    ap.add_argument("--good-enough", type=float, default=8.0, help="critic score that stops trying")
    ap.add_argument("--upload", action="store_true", help="copy the film to the artifacts bucket")
    ap.add_argument(
        "--clip-retries",
        type=int,
        default=1,
        help="render a clip again when its last frame drifts from the cast or the place",
    )
    ap.add_argument("--voices", help="Polly voices by character token, e.g. MARA=Amy,TOBIN=Brian")
    a = ap.parse_args(argv)
    stages = a.stages.split(",")
    bd = Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
    script = a.script.read_text(encoding="utf-8") if a.script else None
    out = a.output
    keys, looks, clips = out / "keys", out / "looks", out / "clips"
    castdir = out / "cast"
    for d in (keys, looks, clips, castdir):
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

    def staging_lines() -> dict[str, list[str]]:
        staging: dict[str, list[str]] = {}
        for _, (_, spec) in sets.items():
            reviewer = framing.Reviewer(spec, bd)
            for setup in spec.shots:
                staging[setup.shot_id] = staging_mod.describe(reviewer.review(setup), bd)
        return staging

    from .cast import Cast

    cast = Cast.model_validate(manifest["cast"]) if "cast" in manifest else None

    if "cast" in stages:
        from .cast import portrait_shot, write_cast

        if cast is None:
            from ..breakdown.bedrock import BedrockClient

            log("cast: asking the model for the cast bible")
            cast, usage = write_cast(bd, script, BedrockClient())
            manifest["usage"]["cast"] = usage
            manifest["cast"] = cast.model_dump()
            save()
        missing = [c for c in cast.characters if not (castdir / f"{c.token.lower()}.jpg").exists()]
        if missing:
            from .critic import Critic
            from .look import Looker

            looker, critic, staging = Looker(), Critic(), staging_lines()
            for c in missing:
                shot = portrait_shot(bd, c.character_id, staging)
                if not shot or not (keys / f"{shot}_0.png").exists():
                    log(f"cast: no close-up key for {c.name}, no portrait")
                    continue
                first_scene = next(
                    (x.id for x in bd.scenes if c.character_id in x.character_ids), None
                )
                looks_like = c.describe(first_scene)
                prompt = (
                    f"{looks_like}, head-and-shoulders portrait, soft overcast light, plain dark "
                    "background, photorealistic film still, 85mm lens"
                )
                best = None
                for k, seed in enumerate((11, 22, 33)):
                    f = castdir / f"{c.token.lower()}_c{k}.jpg"
                    f.write_bytes(looker.structure(keys / f"{shot}_0.png", prompt, seed))
                    v = critic.judge(
                        f,
                        f"A head-and-shoulders portrait of {looks_like}",
                        ["One person, head and shoulders, facing the camera."],
                    )
                    if best is None or v["score"] > best[1]:
                        best = (f, v["score"])
                shutil.copyfile(best[0], castdir / f"{c.token.lower()}.jpg")
                c.portrait = str(castdir / f"{c.token.lower()}.jpg")
                log(f"cast: {c.name} portrait from {shot} ({best[1]:.0f}/10)")
            manifest["cast"] = cast.model_dump()
            save()

    if "prompts" in stages and not all("image_prompt" in manifest["shots"][s.id] for s in shots):
        from .prompts import write_all

        staging = staging_lines()
        log("prompts: asking the model, one call per scene")
        scenes, usage = write_all(bd, staging, script, cast=cast)
        manifest["usage"]["prompts"] = usage
        for sid, sp in scenes.items():
            manifest.setdefault("scenes", {})[sid] = {
                "look": sp.scene_look,
                "setting": sp.setting,
                "avoid": sp.avoid,
                "place": sp.place,
            }
            for p in sp.shots:
                rec = manifest["shots"].setdefault(p.shot_id, {})
                rec.update(
                    staging=staging.get(p.shot_id, []),
                    image_prompt=p.image_prompt,
                    motion_prompt=p.motion_prompt,
                )
        save()

    def discard(s, what: tuple[str, ...], why: str) -> None:
        """Move a shot's files to old/<n>/ and keep its scores in the shot's history."""
        rec = manifest["shots"][s.id]
        n = len(rec.get("history", []))
        dirs = {"looks": looks, "clips": clips}
        for name in what:
            d = dirs[name]
            keep = d / "old" / str(n)
            keep.mkdir(parents=True, exist_ok=True)
            for f in d.glob(f"{s.id}[._]*"):
                if f.is_file():
                    f.replace(keep / f.name)
        keys_ = ("critic", "candidates", "prompt_sent") if "looks" in what else ()
        keys_ += ("job", "clip_s", "clip_check", "clip_checks")
        rec.setdefault("history", []).append(
            {"why": why, **{k: rec.pop(k) for k in keys_ if k in rec}}
        )
        log(f"redo: {s.id} {'+'.join(what)} ({why})")

    redo = set(a.redo.split(",")) if a.redo else set()
    redo_clips = set(a.redo_clips.split(",")) if a.redo_clips else set()
    for s in shots:
        score = manifest["shots"][s.id].get("critic", {}).get("score")
        if s.id in redo:
            discard(s, ("looks", "clips"), "asked")
        elif a.redo_below is not None and score is not None and score < a.redo_below:
            discard(s, ("looks", "clips"), f"scored {score}")
        elif s.id in redo_clips:
            discard(s, ("clips",), "clip asked")
    save()

    if "looks" in stages:
        from .cast import image_prompt
        from .critic import Critic
        from .look import Looker, without_people

        looker = Looker()
        critic = Critic() if a.candidates > 1 else None
        chars = cast.by_id() if cast else {}

        def score(s, rec, cand, people, scene) -> dict:
            v = critic.judge(cand, s.description, rec.get("staging", []), people)
            portraits = {
                chars[c].name: (Path(chars[c].portrait), chars[c].outfit(s.scene_id, s.id))
                for c in s.character_ids
                if c in chars and chars[c].portrait
            }
            idv = critic.identity(cand, portraits, scene.get("setting", ""))
            total = v["score"]
            if portraits:
                total = (total + likeness(idv, rec.get("staging", []))) / 2
            if not idv["place_ok"]:
                total = min(total, 3.0)
            return {**v, "shot_score": v["score"], **idv, "score": round(total, 2)}

        def add_missing(s, rec, best, people, scene, seed, avoid):
            """Paint each person the critic found missing (in a two-person shot, everyone) into
            their stand-in's place, from the key's flat figure mask, and keep the result if it
            scores better."""
            from .look import person_mask

            colours = json.loads((keys / "masks.json").read_text()).get(s.id, {})
            by_name = {c.name.lower(): c for c in cast.characters}
            image, fixed = best[0], []
            # with two or more people the image model also swaps who stands where, so paint
            # every person into their own stand-in, the missing ones and the rest
            names = best[1]["missing"]
            if len(s.character_ids) > 1:
                names = [c.name for c in cast.characters if c.character_id in s.character_ids]
            for name in names:
                c = by_name.get(name.strip().lower())
                if c is None or c.character_id not in colours:
                    continue
                mask = person_mask(keys / f"{s.id}_0_people.png", colours[c.character_id])
                if mask is None:
                    continue
                where = next(
                    (
                        ln.split(":", 1)[1].strip()
                        for ln in rec.get("staging", [])
                        if ln.lower().startswith(c.name.lower())
                    ),
                    "",
                )
                prompt = (
                    f"(a person: {c.in_shot(s.scene_id, s.id)}:1.5), {where} one person, "
                    "photorealistic film still, 35mm film grain"
                )
                out = looks / f"{s.id}_0_fix{len(fixed)}.jpg"
                out.write_bytes(looker.inpaint(image, mask, prompt, seed, avoid=avoid))
                image = out
                fixed.append(c.name)
            if not fixed:
                return best
            verdict = score(s, rec, image, people, scene)
            rec.setdefault("repairs", []).append(
                {"file": image.name, "added": fixed, "before": best[1]["score"], **verdict}
            )
            log(f"looks: {s.id} painted in {fixed}: {best[1]['score']} -> {verdict['score']}")
            better = verdict["score"] > best[1]["score"]
            if len(s.character_ids) > 1:
                # the portrait match cannot see who stands where (the image model often paints
                # one person in the other's place); the staging score can
                better = better or (
                    verdict.get("shot_score", 0) > best[1].get("shot_score", 0)
                    and verdict["score"] >= best[1]["score"] - 1
                )
            if best[1].get("place_ok") and not verdict.get("place_ok"):
                better = False  # never trade the right place for the right staging
            return (image, verdict) if better else best

        def one(s):
            rec = manifest["shots"][s.id]
            # a redone shot gets fresh seeds, or it would repaint the same candidates
            seed = zlib.crc32(s.scene_id.encode()) % 4_000_000_000
            seed += 104_729 * len(rec.get("history", []))
            first, last = looks / f"{s.id}_0.jpg", looks / f"{s.id}_1.jpg"
            scene = manifest.get("scenes", {}).get(s.scene_id, {})
            # the image model weights the start of a prompt: people first, then where we are
            if cast is not None:
                prompt = image_prompt(
                    rec["image_prompt"],
                    cast,
                    s.scene_id,
                    scene.get("place", ""),
                    scene_of[s.scene_id].time_of_day,
                    s.id,
                )
            else:
                prompt = f"{rec['image_prompt']} {scene.get('setting', '')}".strip()
            rec["prompt_sent"] = prompt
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
                    verdict = score(s, rec, cand, people, scene) if critic else {"score": 0.0}
                    rec.setdefault("candidates", []).append({"file": cand.name, **verdict})
                    if best is None or verdict["score"] > best[1]["score"]:
                        best = (cand, verdict)
                    if verdict["score"] >= a.good_enough:
                        break
                if critic and cast is not None and best[1].get("missing"):
                    best = add_missing(s, rec, best, people, scene, seed, avoid)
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
        from .cast import motion_prompt
        from .video import Animator

        run = manifest.setdefault("run", time.strftime("%Y%m%d-%H%M%S"))
        anim = Animator(VIDEO_BUCKET, f"film/{run}")
        checker = None
        if cast is not None and a.clip_retries:
            from .critic import Critic

            checker = Critic()
        chars = cast.by_id() if cast else {}

        def render_clip(s, rec, dest, attempt):
            """One Luma job for shot ``s``; returns True when ``dest`` was written."""
            first, last = looks / f"{s.id}_0.jpg", looks / f"{s.id}_1.jpg"
            motion = motion_prompt(rec["motion_prompt"], cast) if cast else rec["motion_prompt"]
            # Luma drifts to a house or a ship's deck when the camera holds or turns away:
            # name the place first, as in the image prompts
            place = manifest.get("scenes", {}).get(s.scene_id, {}).get("place", "")
            if place:
                motion = f"{place[0].upper()}{place[1:].rstrip('. ')}. {motion}"
            rec["motion_sent"] = motion
            arn = rec.get("job") or anim.start(
                s.id if attempt == 0 else f"{s.id}_r{attempt}",
                motion,
                first,
                end_frame(rec, first, last),
                int(s.duration_s + 0.99),
            )
            rec["job"] = arn
            save()
            job = anim.wait(arn)
            rec.pop("job")
            if job["status"] != "Completed":
                log(f"clips: {s.id} {job['status']}: {job.get('failureMessage')}")
                rec["clip_error"] = job.get("failureMessage")
                save()
                return False
            anim.fetch(job, dest)
            return True

        def end_frame(rec, first, last):
            """The frame Luma must land on. A locked-off shot with no end key can hold on its
            first frame (--hold-static), which stops Luma wandering into another place."""
            if a.no_end_frames:
                return None
            if last.exists():
                return last
            return first if a.hold_static and rec.get("move") == "static" else None

        def drift(s, rec, clip) -> dict | None:
            """Check the last frame the audience sees against the portraits and the place."""
            portraits = {
                chars[c].name: (Path(chars[c].portrait), chars[c].outfit(s.scene_id, s.id))
                for c in s.character_ids
                if c in chars and chars[c].portrait
            }
            if checker is None or not portraits:
                return None
            frame = clip.with_suffix(".end.jpg")
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{max(s.duration_s - 0.2, 0):.2f}",
                    "-i",
                    str(clip),
                    "-frames:v",
                    "1",
                    str(frame),
                ],
                check=True,
            )
            scene = manifest.get("scenes", {}).get(s.scene_id, {})
            v = checker.identity(frame, portraits, scene.get("setting", ""))
            v["likeness"] = likeness(v, rec.get("staging", []))
            look = rec.get("critic", {})
            v["drop"] = round(likeness(look, rec.get("staging", [])) - v["likeness"], 2)
            v["bad"] = v["drop"] >= 3 or (look.get("place_ok", True) and not v["place_ok"])
            return v

        for s in shots:
            rec, dest = manifest["shots"][s.id], clips / f"{s.id}.mp4"
            if dest.exists() or not (looks / f"{s.id}_0.jpg").exists():
                continue
            t = time.time()
            if not render_clip(s, rec, dest, 0):
                continue
            check = drift(s, rec, dest)
            for attempt in range(1, a.clip_retries + 1):
                if not check or not check["bad"]:
                    break
                log(f"clips: {s.id} drifted ({check['problems']}); rendering again")
                again = clips / f"{s.id}_r{attempt}.mp4"
                if not render_clip(s, rec, again, attempt):
                    break
                check2 = drift(s, rec, again)
                tries = rec.setdefault("clip_checks", [])
                if not tries:
                    tries.append({"attempt": 0, **check})
                if check2:
                    tries.append({"attempt": attempt, **check2})
                if check2 and clip_rank(check2) > clip_rank(check):
                    dest.replace(clips / f"{s.id}_r{attempt}_rejected_first.mp4")
                    again.replace(dest)
                    check = check2
            if check:
                rec["clip_check"] = check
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
    if "sound" in stages and (out / "film.mp4").exists():
        from . import sound

        if not script:
            sys.exit("sound stage: give --script")
        voices = dict(v.split("=") for v in a.voices.split(",")) if a.voices else {}
        names = {c.id: c.name.upper() for c in bd.characters}
        faces = {c.character_id: c.face for c in cast.characters} if cast else {}
        audio = out / "audio"
        audio.mkdir(exist_ok=True)
        lines = sound.dialogue(bd, script)
        voice = sound.Voice()
        for k, ln in enumerate(lines):
            token = names[ln.character_id]
            vid = voices.get(token) or sound.default_voice(faces.get(ln.character_id, ""))
            ln.file = str(audio / f"{k:02d}_{ln.shot_id}_{token.lower()}.wav")
            ln.seconds = voice.say(ln.text, vid, Path(ln.file))
        starts = sound.timeline(bd, lines)
        sound.mix(bd, lines, starts, audio / "mix.wav")
        sound.mux(out / "film.mp4", audio / "mix.wav", out / "film_sound.mp4")
        manifest["sound"] = {
            "lines": [vars(ln) for ln in lines],
            "late": {
                ln.shot_id: round(ln.start - starts[ln.shot_id], 2)
                for ln in lines
                if ln.start > starts[ln.shot_id] + 0.31
            },
        }
        from . import listen

        run = manifest.setdefault("run", time.strftime("%Y%m%d-%H%M%S"))
        transcript = listen.transcribe(audio / "mix.wav", ARTIFACTS, f"film/{run}/listen")
        manifest["sound"]["heard"] = listen.heard(manifest["sound"]["lines"], transcript)
        save()
        worst = min((h["match"] for h in manifest["sound"]["heard"]), default=1.0)
        log(f"sound: {len(lines)} lines voiced, film_sound.mp4; Transcribe heard >= {worst:.0%}")

    if a.upload:
        import boto3

        s3 = boto3.Session(profile_name="media").client("s3")
        for name in ("film.mp4", "film_sound.mp4"):
            if (out / name).exists():
                key = f"film/{manifest.get('run', 'local')}/{name}"
                s3.upload_file(str(out / name), ARTIFACTS, key)
                log(f"uploaded s3://{ARTIFACTS}/{key}")
    if "finish" in stages and (out / "film_sound.mp4").exists():
        import boto3

        from .finish import Finisher

        run = manifest.setdefault("run", time.strftime("%Y%m%d-%H%M%S"))
        session = boto3.Session(profile_name="media")
        src_key = f"film/{run}/film_sound.mp4"
        session.client("s3").upload_file(str(out / "film_sound.mp4"), ARTIFACTS, src_key)
        dest = f"s3://{ARTIFACTS}/film/{run}/finished/"
        log("finish: MediaConvert job")
        t = time.time()
        job = Finisher().run(f"s3://{ARTIFACTS}/{src_key}", dest)
        manifest["finish"] = {
            "job": job["Id"],
            "status": job["Status"],
            "error": job.get("ErrorMessage"),
            "seconds": round(time.time() - t),
            "outputs": dest,
            "hls": f"{dest}hls/film_sound.m3u8",
        }
        save()
        if job["Status"] == "COMPLETE":
            session.client("s3").download_file(
                ARTIFACTS,
                f"film/{run}/finished/mp4/film_sound_finished.mp4",
                str(out / "film_finished.mp4"),
            )
        log(f"finish: {job['Status']} in {manifest['finish']['seconds']} s, {dest}")
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
