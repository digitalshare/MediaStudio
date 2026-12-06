import base64, io, json, sys, time
import boto3
from PIL import Image
s = boto3.Session(profile_name="media", region_name="us-east-1")
rt = s.client("bedrock-runtime")
def b64(path, size=(1280, 720)):
    im = Image.open(path).convert("RGB").resize(size, Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()
jobs = json.load(open(sys.argv[1]))
for j in jobs:
    t = time.time()
    try:
        r = rt.invoke_model(modelId=j["model"], body=json.dumps({"image": b64(j["src"]), "prompt": j["prompt"],
            "negative_prompt": "cartoon, toy, low poly, mannequin, blurry, text, watermark",
            "control_strength": j.get("strength", 0.7), "seed": 7, "output_format": "jpeg"}))
        out = json.loads(r["body"].read())
        print(j["out"], out.get("finish_reasons"), round(time.time() - t, 1), "s")
        open(j["out"], "wb").write(base64.b64decode(out["images"][0]))
    except Exception as e:
        print(j["out"], "ERROR", str(e)[:300])
