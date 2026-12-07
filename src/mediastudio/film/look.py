"""Repaint previs key frames as film stills with Stability models on Bedrock."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

REGION = "us-east-1"
STRUCTURE = "us.stability.stable-image-control-structure-v1:0"
STYLE_TRANSFER = "us.stability.stable-style-transfer-v1:0"
NEGATIVE = (
    "cartoon, illustration, 3d render, toy, low poly, mannequin, faceless, deformed hands, "
    "extra limbs, blurry, text, caption, watermark, logo"
)


PEOPLE = re.compile(
    r"((?:\b(?:[Aa]n?|[Tt]he) )?(?:\w+-[\w-]+ )*(?:woman|man|girl|boy) "
    r"in (?:her|his|their) (?:\w+ies|teens|\d+s))"
)


def emphasise_people(prompt: str, weight: float = 1.5) -> str:
    """Weight the descriptions of people, which the image model otherwise lets slip."""
    return PEOPLE.sub(rf"(\1:{weight})", prompt)


PEOPLE_WORDS = re.compile(
    r"\b(people|person|persons|crowds?|figures?|humans?|men|women|man|woman)\b", re.I
)


def without_people(avoid: str) -> str:
    """Drop avoid-list terms about people: in a negative prompt they remove the cast too."""
    return ", ".join(
        t.strip() for t in avoid.split(",") if t.strip() and not PEOPLE_WORDS.search(t)
    )


def _png_b64(path: Path, size=(1280, 720)) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.open(path).convert("RGB").resize(size, Image.LANCZOS).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class Looker:
    def __init__(self, profile: str = "media"):
        self.rt = boto3.Session(profile_name=profile, region_name=REGION).client(
            "bedrock-runtime",
            config=Config(read_timeout=180, retries={"max_attempts": 6, "mode": "adaptive"}),
        )

    def _invoke(self, model: str, body: dict) -> bytes:
        for attempt in range(3):
            r = self._call(model, body)
            reason = (r.get("finish_reasons") or [None])[0]
            if reason is None:
                return base64.b64decode(r["images"][0])
            body = {**body, "seed": body.get("seed", 0) + 1000 + attempt}  # filtered: new seed
            time.sleep(1)
        raise RuntimeError(f"{model}: {reason}")

    def _call(self, model: str, body: dict) -> dict:
        for wait in (10, 20, 40, 60, 90, 120, 0):
            try:
                resp = self.rt.invoke_model(modelId=model, body=json.dumps(body))
                return json.loads(resp["body"].read())
            except ClientError as exc:
                if exc.response["Error"]["Code"] != "ThrottlingException" or not wait:
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def structure(
        self, src: Path, prompt: str, seed: int, strength: float = 0.75, avoid: str = ""
    ) -> bytes:
        """Keep the previs frame's layout, paint it as the prompt describes."""
        return self._invoke(
            STRUCTURE,
            {
                "image": _png_b64(src),
                "prompt": emphasise_people(prompt),
                "negative_prompt": f"{NEGATIVE}, {avoid}" if avoid else NEGATIVE,
                "control_strength": strength,
                "seed": seed,
                "output_format": "jpeg",
            },
        )

    def match(self, init: Path, style: Path, prompt: str, seed: int, avoid: str = "") -> bytes:
        """Repaint ``init`` in the look of ``style`` while keeping init's content."""
        return self._invoke(
            STYLE_TRANSFER,
            {
                "init_image": _png_b64(init),
                "style_image": _png_b64(style),
                "prompt": prompt,
                "negative_prompt": f"{NEGATIVE}, {avoid}" if avoid else NEGATIVE,
                "composition_fidelity": 0.95,
                "change_strength": 0.5,
                "seed": seed,
                "output_format": "jpeg",
            },
        )
