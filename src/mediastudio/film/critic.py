"""A vision model on Bedrock checks a look frame against what the shot needs."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import boto3
from botocore.config import Config

REGION = "us-east-1"
MODEL = "us.moonshotai.kimi-k3.1"

QUESTION = """\
You check frames for a film. The frame should show this shot:
{description}

The characters:
{people}

Who must be visible and how:
{staging}

Score the frame from 0 to 10 for how well it shows this shot: every listed person present as a \
real human (not an object, lamp or statue in their place), with the right apparent age, facing \
the way listed, in the right place, and nothing absurd (merged objects, extra people, wrong \
location). Answer with JSON only:
{{"score": <0-10>, "people_ok": <true|false>, "problems": "<one short sentence>"}}"""


class Critic:
    def __init__(self, profile: str = "media", model: str = MODEL):
        self.model = model
        self.rt = boto3.Session(profile_name=profile, region_name=REGION).client(
            "bedrock-runtime",
            config=Config(read_timeout=120, retries={"max_attempts": 6, "mode": "adaptive"}),
        )

    def judge(
        self, image: Path, description: str, staging: list[str], people: list[str] = ()
    ) -> dict:
        from PIL import Image

        buf = io.BytesIO()
        Image.open(image).convert("RGB").resize((960, 540)).save(buf, "JPEG", quality=90)
        text = QUESTION.format(
            description=description,
            staging="\n".join(staging) or "No people.",
            people="\n".join(people) or "None.",
        )
        r = self.rt.converse(
            modelId=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"image": {"format": "jpeg", "source": {"bytes": buf.getvalue()}}},
                        {"text": text},
                    ],
                }
            ],
            inferenceConfig={"maxTokens": 4000},
        )
        out = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
        return parse(out)


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    score = data.get("score")
    return {
        "score": float(score) if isinstance(score, int | float) else 0.0,
        "people_ok": bool(data.get("people_ok", False)),
        "problems": str(data.get("problems", text[:200] if not data else "")),
    }
