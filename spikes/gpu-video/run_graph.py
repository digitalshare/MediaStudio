"""Runs on the GPU lab machine: run one ComfyUI job kept in S3 and put its outputs back.

    /opt/comfy/venv/bin/python run_graph.py s3://bucket/gpu-lab/jobs/<name>

The job folder holds graph.json (a ComfyUI API-format graph) and in/ (images and videos the
graph's LoadImage and LoadVideo nodes name). Outputs go to <job>/out/, with result.json giving
the run time and the files.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8188"
IN, OUT = Path("/opt/comfy/in"), Path("/opt/comfy/out")


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        API + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main(job: str) -> int:
    job = job.rstrip("/")
    local = Path("/opt/jobs") / job.rsplit("/", 1)[1]
    subprocess.run(["aws", "s3", "sync", job, str(local), "--only-show-errors"], check=True)
    for f in (local / "in").glob("*"):
        (IN / f.name).write_bytes(f.read_bytes())
    graph = json.loads((local / "graph.json").read_text())
    t = time.time()
    try:
        pid = call("/prompt", {"prompt": graph})["prompt_id"]
    except urllib.error.HTTPError as exc:
        print(exc.read().decode()[:4000])
        return 1
    while True:
        time.sleep(5)
        hist = call(f"/history/{pid}").get(pid)
        if hist and hist.get("status", {}).get("completed") is not None:
            if (
                hist["status"].get("status_str") != "success"
                or hist["status"].get("completed") is False
            ):
                print(json.dumps(hist["status"], indent=1)[:6000])
                return 1
            break
        if hist and hist.get("status", {}).get("status_str") == "error":
            print(json.dumps(hist["status"], indent=1)[:6000])
            return 1
    files = []
    for node_out in hist["outputs"].values():
        for key in ("images", "videos", "gifs", "animated"):
            for item in node_out.get(key, []) or []:
                if not isinstance(item, dict) or "filename" not in item:
                    continue
                p = OUT / item.get("subfolder", "") / item["filename"]
                if p.exists():
                    files.append(p)
    (local / "out").mkdir(exist_ok=True)
    result = {"seconds": round(time.time() - t, 1), "files": [p.name for p in files]}
    for p in files:
        (local / "out" / p.name).write_bytes(p.read_bytes())
    (local / "out" / "result.json").write_text(json.dumps(result, indent=1))
    subprocess.run(
        ["aws", "s3", "sync", str(local / "out"), f"{job}/out", "--only-show-errors"], check=True
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
