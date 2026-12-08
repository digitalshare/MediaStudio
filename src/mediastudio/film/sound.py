"""The film's sound: the script's dialogue voiced by Amazon Polly, over a synthesized
ambience bed for each scene, mixed with ffmpeg to the cut's timeline."""

from __future__ import annotations

import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import boto3

from ..breakdown.schema import Breakdown

REGION = "us-east-1"
RATE = 48000
TITLE_S = 3.0  # the cut opens with a title card of this length
GAP_S = 0.25

# ffmpeg lavfi sources, one bed per kind of scene
BEDS = {
    "gale": (
        "anoisesrc=color=brown:amplitude=0.6:sample_rate={rate},lowpass=f=500,highpass=f=50,"
        "volume='0.55+0.35*sin(2*PI*t/6.3)':eval=frame,tremolo=f=0.3:d=0.4[w];"
        "anoisesrc=color=pink:amplitude=0.4:sample_rate={rate},lowpass=f=1400,"
        "volume='0.25+0.25*sin(2*PI*t/8.1)':eval=frame[s];[w][s]amix=inputs=2:normalize=0"
    ),
    "rain_inside": (
        "anoisesrc=color=white:amplitude=0.25:sample_rate={rate},highpass=f=2500,lowpass=f=9000,"
        "volume='0.35+0.1*sin(2*PI*t/3.7)':eval=frame[r];"
        "anoisesrc=color=brown:amplitude=0.5:sample_rate={rate},lowpass=f=250,"
        "volume='0.35+0.25*sin(2*PI*t/9.0)':eval=frame[w];[r][w]amix=inputs=2:normalize=0"
    ),
    "calm_sea": (
        "anoisesrc=color=pink:amplitude=0.35:sample_rate={rate},lowpass=f=900,"
        "volume='0.15+0.2*pow(sin(PI*t/7.5),4)':eval=frame"
    ),
}


def bed_for(slugline: str) -> str:
    s = slugline.upper()
    if s.startswith("INT"):
        return "rain_inside"
    if "DAWN" in s or "DAY" in s or "MORNING" in s:
        return "calm_sea"
    return "gale"


@dataclass
class Line:
    shot_id: str
    character_id: str
    text: str
    direction: str = ""
    start: float = 0.0
    seconds: float = 0.0
    file: str = ""


def dialogue(breakdown: Breakdown, script: str) -> list[Line]:
    """The dialogue in each shot's script lines (Fountain: a character cue in capitals, an
    optional parenthetical, then the speech). Each speech belongs to the first shot that
    covers its cue."""
    lines = script.splitlines()
    names = {c.name.upper(): c.id for c in breakdown.characters}
    out: list[Line] = []
    taken: set[int] = set()
    for shot in breakdown.shots:
        k = shot.script_line_start - 1
        while k < min(shot.script_line_end, len(lines)):
            cue = re.sub(r"\s*\(.*\)$", "", lines[k].strip())
            if cue in names and k not in taken:
                taken.add(k)
                direction, speech = "", []
                j = k + 1
                while j < len(lines) and lines[j].strip():
                    t = lines[j].strip()
                    if t.startswith("(") and t.endswith(")"):
                        direction = t.strip("()")
                    else:
                        speech.append(t)
                    j += 1
                text = " ".join(speech).replace("--", "…").strip()
                if text:
                    out.append(Line(shot.id, names[cue], text, direction))
                k = j
            k += 1
    return out


def default_voice(face: str) -> str:
    return "Amy" if re.search(r"\b(woman|girl)\b", face, re.I) else "Brian"


class Voice:
    def __init__(self, profile: str = "media"):
        self.polly = boto3.Session(profile_name=profile, region_name=REGION).client("polly")

    def say(self, text: str, voice: str, dest: Path) -> float:
        """Voice ``text`` into a WAV at ``dest``; returns its length in seconds. (Polly's PCM
        output stops at 16 kHz, so this asks for 24 kHz MP3 and decodes it.)"""
        r = self.polly.synthesize_speech(
            Text=text, VoiceId=voice, Engine="generative", OutputFormat="mp3", SampleRate="24000"
        )
        mp3 = dest.with_suffix(".mp3")
        mp3.write_bytes(r["AudioStream"].read())
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(mp3), str(dest)],
            check=True,
        )
        with wave.open(str(dest)) as w:
            return w.getnframes() / w.getframerate()


def timeline(breakdown: Breakdown, lines: list[Line]) -> dict[str, float]:
    """Each shot's start in the cut, and each line's start: shortly into its shot, never over
    the line before."""
    starts, t = {}, TITLE_S
    for s in breakdown.shots:
        starts[s.id] = t
        t += s.duration_s
    starts["_end"] = t
    free = 0.0
    for ln in lines:
        ln.start = round(max(starts[ln.shot_id] + 0.3, free), 2)
        free = ln.start + ln.seconds + GAP_S
    return starts


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def mix(breakdown: Breakdown, lines: list[Line], starts: dict[str, float], dest: Path) -> None:
    """Scene beds with short fades plus the voiced lines, as one stereo 48 kHz WAV of the
    cut's exact length. Each bed is rendered to its own file first: delayed noise sources
    mixed in one graph came out seconds short."""
    scenes = {sc.id: sc for sc in breakdown.scenes}
    shots_of: dict[str, list] = {}
    for s in breakdown.shots:
        shots_of.setdefault(s.scene_id, []).append(s)
    end = starts["_end"]
    tracks: list[tuple[str, float, float]] = []  # (file, start, gain)
    with tempfile.TemporaryDirectory() as tmp:
        for k, (sid, shots) in enumerate(shots_of.items()):
            t0 = max(starts[shots[0].id] - 0.3, 0.0)
            dur = starts[shots[-1].id] + shots[-1].duration_s + 0.3 - t0
            bed = Path(tmp) / f"bed{k}.wav"
            src = BEDS[bed_for(scenes[sid].slugline)].format(rate=RATE)
            _ffmpeg(
                "-filter_complex",
                f"{src},afade=t=in:d=0.6,afade=t=out:st={dur - 0.8:.2f}:d=0.8[out]",
                "-map",
                "[out]",
                "-t",
                f"{dur:.2f}",
                str(bed),
            )
            tracks.append((str(bed), t0, 0.5))
        for ln in lines:
            tracks.append((ln.file, ln.start, 1.6 if "shout" in ln.direction.lower() else 1.15))
        inputs, filters = [], []
        for k, (f, t, gain) in enumerate(tracks):
            inputs += ["-i", f]
            filters.append(
                f"[{k}:a]aresample={RATE},aformat=channel_layouts=stereo,volume={gain},"
                f"adelay={int(t * 1000)}:all=1[a{k}]"
            )
        labels = "".join(f"[a{k}]" for k in range(len(tracks)))
        filters.append(
            f"{labels}amix=inputs={len(tracks)}:normalize=0:duration=longest,apad,"
            f"afade=t=out:st={end - 1.5:.2f}:d=1.5,alimiter=limit=0.9[out]"
        )
        _ffmpeg(
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-t",
            f"{end:.2f}",
            str(dest),
        )


def mux(video: Path, audio: Path, dest: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
