import base64, io, json, sys
import boto3
from PIL import Image
s = boto3.Session(profile_name="media", region_name="us-west-2")
rt = s.client("bedrock-runtime")
src, prompt, name = sys.argv[1:4]
im = Image.open(src).convert("RGB").resize((1280, 720), Image.LANCZOS)
buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
r = rt.start_async_invoke(modelId="luma.ray-v2:0", modelInput={"prompt": prompt, "aspect_ratio": "16:9", "duration": "5s", "resolution": "720p", "loop": False,
    "keyframes": {"frame0": {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}}},
    outputDataConfig={"s3OutputDataConfig": {"s3Uri": f"s3://mediastudio-video-572396339554-us-west-2/luma/{name}/"}})
print(name, r["invocationArn"])
