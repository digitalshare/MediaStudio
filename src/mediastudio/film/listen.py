"""Amazon Transcribe listens to the finished soundtrack and checks each scripted line is heard
over the ambience: a word-match score per line, from the transcript's word timings."""

from __future__ import annotations

import json
import re
import time
import urllib.request
import uuid
from difflib import SequenceMatcher
from pathlib import Path

import boto3

REGION = "us-east-1"


ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "twelve": "twelfth"}
BRITISH = {"harbour": "harbor", "colour": "color", "grey": "gray"}


def spoken(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return str(n)


def words(text: str) -> list[str]:
    """Lower-case words, with Transcribe's digits ("41", "1st") and British spellings written
    the way a script spells them."""
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower().replace("-", " ")):
        m = re.fullmatch(r"(\d+)(st|nd|rd|th)?", w)
        if m:
            w = spoken(int(m.group(1)))
            if m.group(2):
                *head, last = w.split()
                w = " ".join([*head, ORDINAL.get(last, last + "th")])
        out += BRITISH.get(w, w).split()
    return out


def transcribe(audio: Path, bucket: str, prefix: str, profile: str = "media") -> dict:
    session = boto3.Session(profile_name=profile, region_name=REGION)
    key = f"{prefix}/{audio.name}"
    session.client("s3").upload_file(str(audio), bucket, key)
    tr = session.client("transcribe")
    name = f"mediastudio-{uuid.uuid4().hex[:12]}"
    tr.start_transcription_job(
        TranscriptionJobName=name,
        Media={"MediaFileUri": f"s3://{bucket}/{key}"},
        MediaFormat=audio.suffix.lstrip("."),
        LanguageCode="en-GB",
    )
    while True:
        job = tr.get_transcription_job(TranscriptionJobName=name)["TranscriptionJob"]
        if job["TranscriptionJobStatus"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(5)
    if job["TranscriptionJobStatus"] == "FAILED":
        raise RuntimeError(job.get("FailureReason"))
    with urllib.request.urlopen(job["Transcript"]["TranscriptFileUri"]) as r:
        return json.loads(r.read())


def heard(lines: list[dict], transcript: dict, window: float = 1.5) -> list[dict]:
    """For each line ({text, start, seconds}), the share of its words Transcribe heard in its
    time window, and what it heard there."""
    items = [
        (float(i["start_time"]), i["alternatives"][0]["content"])
        for i in transcript["results"]["items"]
        if i["type"] == "pronunciation"
    ]
    out = []
    for ln in lines:
        t0, t1 = ln["start"] - window, ln["start"] + ln["seconds"] + window
        got = [w for t, w in items if t0 <= t <= t1]
        want = words(ln["text"])
        sm = SequenceMatcher(None, want, words(" ".join(got)))
        match = sum(b.size for b in sm.get_matching_blocks()) / max(len(want), 1)
        out.append({"text": ln["text"], "heard": " ".join(got), "match": round(match, 2)})
    return out
