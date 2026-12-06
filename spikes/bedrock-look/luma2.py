import base64, io, sys, boto3
from PIL import Image
rt = boto3.Session(profile_name="media", region_name="us-west-2").client("bedrock-runtime")
def kf(p):
    buf = io.BytesIO(); Image.open(p).convert("RGB").resize((1280, 720)).save(buf, "JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}
r = rt.start_async_invoke(modelId="luma.ray-v2:0", modelInput={"prompt": sys.argv[3], "aspect_ratio": "16:9", "duration": "5s", "resolution": "720p", "loop": False,
    "keyframes": {"frame0": kf(sys.argv[1]), "frame1": kf(sys.argv[2])}},
    outputDataConfig={"s3OutputDataConfig": {"s3Uri": "s3://mediastudio-video-572396339554-us-west-2/luma/sh_001_010_two/"}})
print(r["invocationArn"])
