"""Animate look frames with Luma Ray 2 on Bedrock (us-west-2, one job at a time)."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REGION = "us-west-2"
MODEL = "luma.ray-v2:0"


def _frame(path: Path) -> dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.open(path).convert("RGB").resize((1280, 720), Image.LANCZOS).save(buf, "JPEG", quality=92)
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


class Animator:
    def __init__(self, bucket: str, prefix: str, profile: str = "media"):
        s = boto3.Session(profile_name=profile, region_name=REGION)
        self.rt, self.s3 = s.client("bedrock-runtime"), s.client("s3")
        self.bucket, self.prefix = bucket, prefix.strip("/")

    def start(self, shot_id: str, prompt: str, first: Path, last: Path | None, seconds: int) -> str:
        frames = {"frame0": _frame(first)}
        if last is not None:
            frames["frame1"] = _frame(last)
        body = {
            "prompt": prompt[:1500],
            "aspect_ratio": "16:9",
            "duration": "9s" if seconds > 5 else "5s",
            "resolution": "720p",
            "loop": False,
            "keyframes": frames,
        }
        out = {"s3OutputDataConfig": {"s3Uri": f"s3://{self.bucket}/{self.prefix}/{shot_id}/"}}
        for _ in range(120):  # the account runs one job at a time; wait for a slot
            try:
                r = self.rt.start_async_invoke(modelId=MODEL, modelInput=body, outputDataConfig=out)
                return r["invocationArn"]
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in (
                    "ThrottlingException",
                    "ServiceQuotaExceededException",
                ):
                    raise
                time.sleep(20)
        raise RuntimeError(f"{shot_id}: no Luma slot after 40 minutes")

    def wait(self, arn: str, timeout_s: int = 1200) -> dict:
        t = time.time()
        while time.time() - t < timeout_s:
            r = self.rt.get_async_invoke(invocationArn=arn)
            if r["status"] != "InProgress":
                return r
            time.sleep(10)
        raise TimeoutError(arn)

    def fetch(self, job: dict, dest: Path) -> None:
        uri = job["outputDataConfig"]["s3OutputDataConfig"]["s3Uri"].rstrip("/")
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        self.s3.download_file(bucket, f"{key}/output.mp4", str(dest))
