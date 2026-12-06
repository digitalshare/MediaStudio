# Spike: from blocking render to finished-looking video on Bedrock (2026-12-06)

Question: can AWS services turn our blocky Blender previs into footage that looks like a film,
while the 3D set stays in charge of composition and camera?

Answer: yes, with two Bedrock steps after the Blender render.

```
Blender blocking frame --> Stability "control structure" --> look frame --> Luma Ray 2 --> 5 s clip
   (our camera, our set)      (keeps the layout, adds the look)            (adds motion)
```

## What was tried

| Step | Service and model | Region | Result |
|---|---|---|---|
| Look frame | Bedrock `us.stability.stable-image-control-structure-v1:0` (InvokeModel) | us-east-1 | 9 to 17 s per frame. Keeps our composition, makes it photographic. `results/look_compare.jpg` |
| Video, start frame only | Bedrock `luma.ray-v2:0` (StartAsyncInvoke, `keyframes.frame0`) | us-west-2 | 720p, 5 s, about 90 s to make. Looks like footage, but Luma chooses its own camera move. `results/sh_003_020_frames.jpg` |
| Video, start and end frame | same, `frame0` and `frame1` from two points on our camera path | us-west-2 | The clip follows our move. `results/luma_compare.jpg` row 2 |
| Eyes for the framing loop | Bedrock vision models through Converse | us-east-1 | See below |

In `results/luma_compare.jpg`: row 1 is the clip from one keyframe, row 2 the clip from two,
row 3 the two blocking renders and their two look frames.

## What I learned

- **Control structure is the bridge.** It needs only the blocking render and a prompt. A
  `control_strength` of 0.7 to 0.8 held the layout. It does reinterpret detail: the lantern room's
  lens became a giant oil lamp, and the headland's coast changed shape.
- **Two keyframes control the camera, but the two look frames are styled separately**, so they
  disagree on details (cliff shape, where the sun is) and the clip morphs the landscape between
  them. Next thing to try: style one frame, then get the second from it (style-guide or inpaint
  with the first as reference) instead of styling both from scratch.
- **Luma Ray 2 limits:** only in us-west-2, output must go to an S3 bucket in that Region
  (`infra/video-bucket.yaml`), one job at a time on this account (a second start is throttled),
  5 s or 9 s, prompt under 300 tokens. No sound.
- **No Amazon video or image generator is listed for this account** in us-east-1, us-west-2,
  us-east-2, eu-west-1 or ap-northeast-1 (checked with ListFoundationModels): no Nova Reel, no
  Nova Canvas. us-west-2 also has Stable Image Ultra, Core and SD 3.5 for text to image.
- **Vision critics.** Asked to judge one previs frame (`sh_001_040`, a failed over-the-shoulder):
  Kimi K3.1 and Qwen3 VL read the frame correctly and said the shot fails; Nova 2 Lite was mostly
  right; Nova Pro and Pixtral Large misread it (Pixtral said the shot works). GPT and GLM models
  are listed but not enabled for the account. Ergo does not accept images. One frame is not a
  benchmark, but Kimi K3.1 is the one to try first as a second pair of eyes.

## Not tried yet

Voices (Nova Sonic 2.5 or Polly), a render farm for the Blender step (Deadline Cloud or Batch),
finishing and delivery (MediaConvert, CloudFront), video understanding to review cuts (TwelveLabs
Pegasus 1.5), and search over generated assets (Nova multimodal embeddings).

## Files

`look.py` styles frames, `luma.py` and `luma2.py` start video jobs with one or two keyframes,
`twoframes.py` renders two points on a shot's camera path (needs the Blender environment),
`critic.py` asks vision models about a frame. All use the `media` profile.
