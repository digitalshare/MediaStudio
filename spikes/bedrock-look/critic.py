import json, sys, time, io
import boto3
from botocore.config import Config
from PIL import Image
s = boto3.Session(profile_name="media", region_name="us-east-1")
rt = s.client("bedrock-runtime", config=Config(read_timeout=180, retries={"max_attempts": 2}))
img = sys.argv[1]
buf = io.BytesIO(); Image.open(img).convert("RGB").save(buf, "PNG")
q = ("This is a rough 3D previs frame for a film. Grey cylinders with ball heads are stand-in actors. "
     "The shot is meant to be: " + sys.argv[2] + " In at most 5 short bullet points, say what is actually visible, "
     "then whether the framing achieves the intended shot, and the single most useful camera change.")
for m in sys.argv[3:]:
    t = time.time()
    try:
        r = rt.converse(modelId=m, messages=[{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": buf.getvalue()}}}, {"text": q}]}],
                        inferenceConfig={"maxTokens": 4000})
        txt = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])
        print(f"=== {m}  {time.time()-t:.1f}s  out={r['usage']['outputTokens']}\n{txt.strip()[:900]}\n")
    except Exception as e:
        print(f"=== {m} ERROR {str(e)[:200]}\n")
