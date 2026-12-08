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

## Follow-up 2026-12-07: what made look frames work for all 26 shots

Each change was measured with the vision critic (Kimi K3.1 scores each frame 0 to 10 against the
shot's description and staging), on the whole film or on the shots that failed.

| Change | Effect |
|---|---|
| Style transfer from one look reference per location | Rejected: faces became lamps; the style image wins over the people |
| Control structure with Ergo's per-shot prompts | People appear and match across shots, but half the lantern room shots became city streets (the previs glass reads as town windows) |
| Staging lines from the framing measurements ("Mara: right, foreground, back to camera") | Prompts say who is where; the image model follows them only loosely |
| A "where we are" sentence first, plus an avoid list | Every shot in the right place, but people vanished from 8 shots (critic mean 3.8) |
| Stronger or weaker layout hold (`control_strength` 0.3 to 0.85) | No effect on the missing people |
| People first, setting last; no people-words in the avoid list ("extra people" removed the cast) | People back (critic mean 5.9); some places slip again |
| Ages shown as visible features plus prompt weighting `(phrase:1.5)` | Mara reads as 60s instead of 40s |
| Best of three candidates by critic score | Picks the right frame when one exists; cannot fix a systematic prompt fault |

Still wrong: two-person staging (over-the-shoulder) is rarely right, three lantern room shots sit
on a street, and props in the action (the notice, the wrench) are usually missing.

## First rough film (2026-12-07)

`python -m mediastudio.film ... --stages clips,cut --upload`: 26 Luma clips, rendered one at a time
(102 to 194 s each, 56 minutes in all), cut to 124 s at 1280x720, 24 fps. Uploaded to
`s3://mediastudio-artifacts-572396339554-us-east-1/film/20261207-033738/film.mp4`.
Strong: atmosphere, light and palette per location; the headland and lantern room read as places;
camera moves follow the previs. Weak: the cast drifts between shots (Mara's age and hair, the
young man's wardrobe), because each shot is generated on its own with no identity reference; a few
shots still land on a town street; scale slips (the lighthouse becomes a hand lantern in the
last shot).

## Second film (2026-12-08): same faces, right places, sound, finishing

Run `20261208-014155`: cast bible plus reference portraits, place-first prompts, critic checks
for face, wardrobe and place, Polly dialogue, ambience, a Transcribe check, and MediaConvert.

| Critic measure (Kimi K3.1, 26 shots) | First film | Second film |
|---|---|---|
| Frames in the right kind of place | 8 / 26 | 26 / 26 |
| Face matches the reference portrait (0 to 10, shots with people) | 6.4 | 7.4 |
| Wardrobe matches (0 to 10) | 5.4 | 6.7 |
| Fit to the shot description and staging (0 to 10) | 5.9 | 5.7 |

Dead end on the way: pasting the full 60-word character description at weight 1.4 gave the
same faces (face 8.3) but turned every shot into a front-on portrait on a plain wall, in the
wrong place and light (place 8 / 26). A short brief at weight 1.2, with the place phrase first,
fixed it.

Sound: all 8 lines heard by Transcribe (word match 0.8 to 1.0). MediaConvert: 82 s for the MP4
(-17.1 LUFS integrated, -1.1 dBTP), a 720p/540p/360p HLS ladder and poster frames.

Still wrong: in two-person shots the image model usually paints one person (sh_001_040,
sh_002_040, sh_002_060); one Luma clip turns Mara's grey braid blond as she turns away; the gate
pillars are concrete blocks because the previs gate is two boxes.
