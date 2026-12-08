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


IDENTITY = """\
Reference portraits of the cast come first, one image each:
{cast}

The last image is a frame from the film. For each listed person who appears in it, compare \
them with their portrait. Score the face (features, apparent age, hair colour and style) and \
the wardrobe separately. Judge the wardrobe against the clothes listed for them in this shot, \
not against the portrait: costumes change between scenes. A uniform, gold braid or brass \
buttons that are not listed are wrong. A person who is missing, unrecognisable or has their \
face hidden scores 0 for face. Then judge only the kind of place, not its details: \
is the frame plausibly set here? {setting} (A town street, a house interior or a city is wrong \
for a remote lighthouse.)
Answer with JSON only:
{{"face": <0-10>, "wardrobe": <0-10>, "place_ok": <true|false>, \
"missing": [<names of listed people not visible at all>], \
"problems": "<one short sentence>"}}"""


def _jpeg(path: Path, size: tuple[int, int]) -> bytes:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail(size)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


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

    def identity(self, image: Path, portraits: dict[str, tuple[Path, str]], setting: str) -> dict:
        """Compare the people in ``image`` with their reference portraits, and check the place.

        ``portraits`` maps a label (for example "Mara") to (portrait path, what they wear in this
        shot)."""
        content = []
        lines = []
        for k, (name, (path, desc)) in enumerate(portraits.items(), 1):
            content.append(
                {"image": {"format": "jpeg", "source": {"bytes": _jpeg(path, (512, 512))}}}
            )
            lines.append(f"Image {k}: {name}, wearing in this shot: {desc}")
        content.append({"image": {"format": "jpeg", "source": {"bytes": _jpeg(image, (960, 540))}}})
        content.append(
            {
                "text": IDENTITY.format(
                    cast="\n".join(lines),
                    setting=setting or "anywhere",
                )
            }
        )
        r = self.rt.converse(
            modelId=self.model,
            messages=[{"role": "user", "content": content}],
            inferenceConfig={"maxTokens": 4000},
        )
        out = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
        return parse_identity(out)


def parse_identity(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}

    def num(key: str) -> float:
        v = data.get(key)
        return float(v) if isinstance(v, int | float) else 0.0

    return {
        "face": num("face"),
        "wardrobe": num("wardrobe"),
        "identity": min(num("face"), num("wardrobe")),
        "place_ok": bool(data.get("place_ok", False)),
        "missing": [str(n) for n in data.get("missing") or [] if isinstance(n, str)],
        "problems": str(data.get("problems", text[:200] if not data else "")),
    }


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
