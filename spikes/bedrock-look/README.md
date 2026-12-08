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

## Third film (2026-12-08): better previs, person repair, clip drift check

Run `20261208-043548`. Three changes over the second film:

1. Previs: mannequin figures, a real gate and a prism lens, a little surface texture, darker
   figures and a headlight set back 1.5 m (a near back of the head used to blow out to a white
   blob that the image model painted as a lamp). The gate and the brass lantern room now come
   through in the frames.
2. Missing people: Blender renders a flat-colour mask per figure (Cycles emission; Workbench
   needs libEGL, which the container lacks). When the critic says someone is missing, every
   person is inpainted into their own mask (`stable-image-inpaint`, person-only prompt). A repair
   is kept only if it scores higher, or for two-person shots if it fits the staging better and
   loses at most 1 point, and never if it loses the place.
3. Clip drift: Kimi checks each clip's last frame against the portraits and the place. If
   likeness drops by 3 or more, or the place is lost, the clip is rendered once more.

| Critic measure (Kimi K3.1, 26 shots) | Second film | Third film |
|---|---|---|
| Frames in the right kind of place | 26 / 26 | 26 / 26 |
| Face matches (0 to 10) | 7.4 | 7.45 |
| Wardrobe matches (0 to 10) | 6.7 | 5.4 |
| Fit to the shot (0 to 10) | 5.7 | 6.0 |

Person repair: sh_002_140 went from 5.75 to 7.5 (Tobin painted in). sh_002_040 stayed at 3.0
with Tobin missing.

Clip drift (first measurement; the second film had none): the last frames of the 22 clips with
people average face 4.9 and wardrobe 4.9, against 7.45 and 5.4 for the stills they started from,
and 16 of 22 keep the place. 10 clips drifted and were rendered again. In 4 of them the retry was
better and was kept (sh_001_060 from 4.0 to 7.0, sh_002_080 from 5.5 to 8.5 with the place back).
For the other 6 the retry was no better. Lessons:

- Luma drifts most when the camera turns away or the move is long. The usual failure is the
  room turning into a wooden house interior or a ship's deck. One retry fixes about 40%.
- Kimi is noisy on hidden faces. Scored a second time, a retry it had rejected went from 2.5 or
  less to 4.0. The rule now prefers a clip that keeps the place over a closer face, and records
  every attempt (the first version saved only the first attempt's score).

Sound: Transcribe heard all 8 lines (0.8 to 1.0). Finish: MediaConvert 72 s, -17.2 LUFS,
-1.1 dBTP.

### Tobin's coat and the drifted clips (same run, second pass)

The young man's coat changed between shots: a beige trench, and in the lantern room a naval
uniform with brass buttons and gold braid. Three causes, all fixed:

- "Navy serge jacket" in his costume reads as a ship's uniform to the image model. Costumes
  are now written in plain civilian words (the cast writer is told so).
- The costume was per scene, but he takes his coat off partway through scene 2. An outfit can
  now start at a shot (`from_shot`).
- The critic judged wardrobe against the portrait, not against what the shot calls for. It now
  gets the shot's outfit; scored that way his old lantern-room frames got 0 to 4.

13 of his 15 shots were remade (`--redo`). His wardrobe score on those went from 0 to 4 to
3 to 10 (sh_002_120 2 to 10, sh_002_130 0 to 9, sh_002_140 4 to 10).

Clips: every motion prompt now starts with the scene's place phrase, and 15 clips were rendered
again (`--redo-clips` for Mara's two). Over all 22 clips with people, the clip's last frame:

| Clip last frame | Before | After |
|---|---|---|
| Right kind of place | 16 / 22 | 21 / 22 |
| Face (0 to 10) | 4.9 | 5.4 |
| Wardrobe (0 to 10) | 4.9 | 6.2 |

12 of the 15 still drifted on the first render and were rendered again. The second attempt was
kept in 7 (sh_002_120 from 3.5 to 8.5, sh_002_130 from 4.0 to 9.0).

Not fixed: still shot fit fell from 6.0 to 5.6. sh_001_040 and sh_002_040 still lose Tobin.
sh_002_120 paints him twice, and sh_002_140 ends on the gears without either person. Both
people are hard for one prompt: the model keeps the one it reads first.
