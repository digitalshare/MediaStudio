# GPU video spike: open models driven by the Blender previs

Question: how do we get video that looks like a feature film *and* keeps the shot the script and
the previs asked for (who is where, the set, the camera move, the cast's faces and clothes)?

The film pipeline (`python -m mediastudio.film`) uses Luma Ray 2 on Bedrock. Luma only takes text
plus a first and last frame, so it looks like cinema but drifts: it invents its own sets, loses
actors and changes clothes. This spike runs open-weights models on our own EC2 GPU, where we can
feed the Blender previs in as a control video.

## The machine

- `infra/gpu-lab.yaml` (stack `mediastudio-gpu-lab`): a launch template with no inbound access,
  SSM only, S3 `gpu-lab/` for files, a 600 GB gp3 disk, and it stops itself after `MaxHours`.
- `lab.py launch|up|run|put|get|stop|status`. `up` starts the stopped instance as the first type
  that has capacity (g6e.2xlarge L40S 48 GB, then g6.2xlarge, then g5.2xlarge A10G 24 GB). Our G
  quota is 8 vCPU in us-east-1. Round 1 ran on a **g5.2xlarge (A10G 24 GB, 32 GB RAM)**; round 2
  got a **g6e.2xlarge (L40S 46 GB, 61 GB RAM)** in us-east-1d.
- The Hugging Face token (for gated repos such as LTX-2.5) is in Secrets Manager
  `mediastudio/gpu-lab/hf-token` under its own KMS key; only the instance role can read it, and
  `models.py` fetches it on the machine. Hugging Face tokens cannot be rotated by AWS: replace the
  secret value by hand when the token changes.
- `setup.sh` installs ComfyUI as the `comfy` service on 127.0.0.1:8188 with VideoHelperSuite,
  KJNodes, Frame-Interpolation and SeedVR2. A 32 GB machine needs swap for the 14B models: make a
  64 GB swapfile on the instance store (`/opt/dlami/nvme`), which is wiped on every stop.
- `models.py <set>` downloads on the machine (the container cannot reach Hugging Face).
  Long downloads must run as their own unit (`systemd-run --unit=dl ...`); a `nohup` child is
  killed when the SSM command returns.
- `run_graph.py` runs one ComfyUI API graph from an S3 job folder; `graphs.py` builds the graphs
  and `run_job` drives a job from here.

## Controls from Blender

`python -m mediastudio.film.control` (runs under Blender) renders, for every frame of the camera
move: inverse depth (near white), a people mask, and an **OpenPose COCO-18 skeleton** for each
stand-in (face points dropped when the figure faces away). `bake.py control_frame` builds the
control video:

| mode | control frame | result |
|---|---|---|
| `depth` | depth only | exact layout, but a smooth mannequin is read as an object: Tobin became a lamp |
| `pose` | depth for the set, the stand-ins blacked out with their skeleton drawn in | a person in the right place, pose and facing |
| `grey` / `lead` | the stand-in area grey ("no control"), skeleton only on the first frames | the grey area came out as an object (a white door); not useful |

## The recipe that worked

1. **Layout pass**: Wan 2.2 VACE-Fun A14B (fp8, 4-step lightx2v LoRAs, cfg 1), `pose` control,
   a reference sheet of the cast portraits, free first frame. Gives the right people in the
   right places, but flat TV light, and the reference sheet can leak an extra copy of a person.
2. **Art direction**: Qwen-Image-Edit-2511 (Lightning 8-step) re-lights frame 0 of the layout
   pass as a film still from the scene's setting and look, with the portraits as references
   (`bake.py still --layout frame --source clip`). 60 to 140 s.
3. **Shot pass**: VACE again, the re-lit still pinned as frame 0, `pose` control, no reference
   sheet. Strength 1.0 when the still agrees with the previs; **0.5 when the previs geometry is
   crude** (at 1.0 the model copies the grey boxes back in as wooden crates).
4. **Finish**: SeedVR2 7B sharp (fp8) restores and upscales to 1080p, RIFE 4.9 interpolates
   16 fps to 48 fps, and ffmpeg takes every other frame for 24 fps (`bake.py finish`).

Timings on the A10G, per 5 s shot (81 frames at 832x480): VACE 185 to 265 s, Qwen still 60 to 140 s,
finish 360 s. About 15 minutes of g5.2xlarge per shot through every step.

## Results (4 shots of The Lamp Keeper)

`score_clips.py`: the Kimi K3.1 critic on frames at 1/3 and 2/3 of each clip, against the cast
portraits, the outfit for that shot, and the scene's place. Motion is the mean frame difference
0.5 s apart.

| variant | likeness | wardrobe | face | place ok | actors missing | motion |
|---|---|---|---|---|---|---|
| Luma Ray 2 (film3) | 3.8 | 3.9 | 4.1 | 3/4 | 2 | 7.2 |
| Wan 2.2 I2V, Luma's keyframes and prompt | 4.8 | 4.8 | 5.1 | 3/4 | 1 | 6.2 |
| VACE, pose + reference sheet | 6.7 | 6.8 | 4.8 | 3/4 | 1 | 4.7 |
| VACE, re-lit still pinned (final picks) | **7.6** | **8.0** | 4.4 | **4/4** | **0** | 7.4 |

Face is 0 for any shot where the actor faces away (sh_002_110, by design), which drags every row
down. The critic is noisy: the same clip scored up to 1 point apart between runs, so read
differences under 1 as ties.

**Wan I2V given exactly what Luma gets is about as good as Luma** (same look, acts the story beats,
same drift: Tobin walks out of 110, a different man in 060). So an open model can replace Luma
like for like on our own GPU; the gain comes from the control video, not from the model swap.

Per shot (final picks; `out/bake/variants/vace_pinned`):

- **sh_002_040** (two-hander, static): the best clip of the spike. Rainy night, the lamp as the
  practical, both actors right, framing exactly the previs. Faults: the duplicate Mara the
  reference sheet leaked in survived the re-light, and a wooden post grows from a Blender mullion.
- **sh_002_110** (static, back to camera): Luma lost Tobin entirely. VACE keeps him, and the
  control removed a second Tobin the re-light added, at the cost of a pop after frame 0.
- **sh_001_020** (track): at strength 0.5 a convincing coastal path, gate and lighthouse, with
  the camera move. Tobin stands rather than walks, because **the previs has no character
  blocking**: only the camera moves in `control.py`.
- **sh_002_060** (pan-tilt, two people): layout and move right. Without the reference sheet Mara
  turns into a younger woman as she grows in frame; with it (pinned + reference, strength 0.5)
  she keeps her age and braid.

What did not work: a layout pass with no reference sheet (sh_002_040, seed 7) came out as a
cartoon with Mara turned the wrong way, and its re-light then pinned a floating head. The
reference sheet is what keeps VACE photoreal; its cost is an occasional extra copy of a person,
which the re-light does not remove.

## Finishing

SeedVR2 at 1080p visibly sharpens hair, lens rings and rain over a plain upscale; the 24 fps
cut is smooth. The finished clips are `out/bake/<shot>/*_x1080_24fps.mp4`.

## What it takes to look like a film

- The look comes from the still and the model's prior; the continuity comes from the control.
  Keep them separate: a still sets the art direction, the previs sets the geometry.
- The previs must say "person" in a language the model knows (a skeleton, not a mannequin).
- The pinned still has to agree with the control, or the control wins with crude geometry.
- Next steps, in order of value:
  1. **Character blocking in the previs** (stand-ins that walk, turn and gesture along paths
     from the breakdown), with a gait in the skeleton. Without it nothing moves but the camera.
  2. **LTX-2.5 22B with the Layout-To-Render IC-LoRA**, made for exactly this (a 3D viewport
     animation plus a first frame that sets the art direction). The repo is gated: someone has to
     accept the LTX-2 community licence on Hugging Face and give us a read token.
  3. A g6e (L40S 48 GB): no swap, 720p or 1080p native passes, and no fp8 compromise.
  4. Identity: keep the reference sheet but crop it to faces, or a per-actor LoRA, so faces hold
     when a pinned frame is used.

## Round 2: blocked previs, every model from the same still (7 shots)

What changed:

- **Character blocking** (`python -m mediastudio.sets.blocking`): Ergo writes timed beats per
  actor (position, facing, gesture) for every shot from the script, the marks and the set;
  `state_at` samples them per frame. The previs (`film.control`) now moves the stand-ins, gives
  the OpenPose skeleton a walk cycle and gestures (hand out, point, look down...), and pans or
  tracks the camera to follow the actor who walks. Controls are rendered at 24 fps for the full
  shot length (`out/control24`). Depth no longer reads a missed ray (sky) as near.
- **One still per shot for everyone**: the re-lit still (`bake.py still`) is the first frame for
  all six models, with the same prompt (`bake.py shot_prompt`: who, outfit, the blocked action,
  the setting, the look). `race.sh` runs the GPU models, `luma_race.py` runs Luma from the same
  still, `race_dirs.sh` gathers the clips, `race_reel.sh` builds the comparison reel
  (`out/race/reel.mp4`, 3x2 grid per shot).
- **The critic judges the action too**: `score_clips.py --control out/control24` shows Kimi six
  frames across the clip with the blocking notes and asks for `action` (does the clip perform
  the blocked action, 0-10) and `physics` (bodies, hands, duplicates, sliding, 0-10).

| model | likeness | wardrobe | face | action | physics | motion | GPU s per shot (L40S) |
|---|---|---|---|---|---|---|---|
| **LTX-2.5 22B distilled, i2v** (1216x704, 24 fps, full shot length) | **8.07** | **8.43** | **7.57** | **6.71** | **8.71** | 7.4 | 150 to 250 |
| HunyuanVideo 1.5 720p i2v (1248x720, 5 s) | 7.32 | 7.50 | 7.14 | 6.29 | 8.43 | 8.2 | 325 to 765 |
| Wan 2.2 I2V A14B (832x480) | 7.57 | 8.21 | 6.86 | 6.29 | 8.71 | 7.2 | 100 to 205 |
| Wan 2.2 VACE, pinned still + blocked pose control | 7.07 | 6.79 | 6.21 | 5.57 | 6.00 | 7.7 | 105 to 180 |
| Luma Ray 2 on Bedrock, same still and prompt | 6.79 | 7.36 | 5.50 | 4.43 | 8.14 | 9.7 | (Bedrock) |
| Wan 2.2 Fun Control, still + blocked pose control | 5.82 | 6.29 | 5.36 | 4.29 | 8.71 | 4.2 | 100 to 280 |

Seven shots each, one seed, scores in `out/race/scores.json`. The critic is noisy (Luma's
likeness moved 1.4 points between two runs of the same clips), so read differences under about
1 point as ties: LTX, Hunyuan and Wan I2V are close; VACE, Luma and Fun Control are behind.

What we saw:

- **LTX-2.5 is the best all-rounder and the fastest of the good ones.** It renders the whole
  shot (up to 10 s) at 24 fps in one pass, with sound latents, and keeps faces and clothes from
  the still. Tobin holds out the notice on cue in sh_002_040; it walks Tobin away in sh_003_050.
  Its fault is camera wandering: in sh_002_140 it drifts off the actors to the lens.
- **HunyuanVideo 1.5 moves most naturally** (sh_002_040: Tobin reads, lifts and offers the
  letter, action 9, tied with LTX and Wan I2V) but is 3 to 5 times slower than LTX
  and also wanders (sh_002_140 ends on a close-up of the lamp).
- **Image-to-video models act; control models hold the frame.** VACE and Fun Control keep the
  previs camera and layout exactly (the pan following Tobin down the path in sh_003_050 is right
  only in these two), but they under-act: the skeleton gesture is too subtle a signal, so the
  hand-out in sh_002_040 never happens (Fun 2/10). VACE also lost or added people when the still
  and the control disagreed (physics 6.0).
- **Luma drifts most when given a still**: it pushes in or cuts to a close-up (sh_002_040,
  sh_003_050 became a close-up of a different man), scoring lowest on action despite the most
  motion.
- **The still decides a lot.** Every model inherits its faults: the duplicate Mara in
  sh_002_040 and the second man in sh_002_110 are in all six clips. The `--layout frame` re-light
  reframed sh_003_050 into a portrait; `--layout depth` kept the wide shot. Check the still's
  people count and framing before spending GPU time on it.
- sh_002_110 (Tobin lowers a notice in the first second, then holds) scored low for every model;
  the action is too small to judge from six frames.

Best clip per shot (LTX for 001_020, 002_020, 002_060, 003_050; Hunyuan for 002_040, 002_110;
Wan I2V for 002_140) finished with SeedVR2 at 1080p: `out/bake2/<shot>/*_x1080_24fps.mp4`.

## LTX-2.5 Layout-To-Render from the clay previs

The Layout-To-Render IC-LoRA turns a grey "clay" viewport animation plus a look still into a
shot. Each IC-LoRA repo on Hugging Face is gated on its own (accepting LTX-2.5 did not open it).

- **Control**: `film.control --clay 8 --no-depth --res 608x352` renders the lit grey previs at
  24 fps (`out/clay24g`, about 4.5 s a frame on the container's 4 CPUs). The mannequins are now
  jointed (`blender.pose_mannequin`): arms, legs and head follow the same blocking skeleton as
  the pose control, so walks and gestures are in the clay, and a hand held out or a point is
  aimed at the nearest other actor (`blocking.aim`).
- **Graph**: core ComfyUI only. Lightricks' own workflow needs their ComfyUI-LTXVideo node pack
  (`LTXAddVideoICLoRAGuide`, which puts the look still at RoPE position -1 as a reference);
  installing that third-party code on the machine was not allowed, so `graphs.ltx` uses the core
  IC-LoRA path instead: `LoraLoaderModelOnly` + `GetICLoRAParameters` + `LTXVAddGuide` (clay at
  frame 0) with the still pinned in place as frame 0, 8 steps at 1216x704, 170 to 300 s a shot.
  `bake.py ltx <shot> --still X --lora ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors
  --ltx-control clay`.

| shot | action | likeness | physics | vs the best race clip (action / likeness) |
|---|---|---|---|---|
| sh_001_020 (track, reads the notice) | 9 | 4.8 | 9 | LTX i2v 9 / 8.3 |
| sh_002_020 (walks in) | **8** | 8.3 | 9 | Luma 6 / 8.8 |
| sh_002_060 (offers the logbook, looks up) | 8 | 7.8 | 9 | LTX i2v 8 / 8.0 |
| sh_003_050 (posts the notice, walks away, pan) | **9** | 5.5 | 9 | LTX i2v 8 / 7.8 |
| sh_002_040 (hand-out) | 9* | 7.5 | 10 | Hunyuan 9 / 8.0 |
| sh_002_110 (lowers a notice) | 2 | 9.5 | 9 | Hunyuan 5 / 9.0 |
| sh_002_140 (fetches the lamp) | 3 | 6.8 | 5 | Wan I2V 6 / 7.3 |

- **It follows the blocking best of all the models**: in sh_003_050 Tobin turns to the
  gatepost, tucks the notice in and walks away while the camera pans with him, beat for beat;
  sh_002_020 and sh_002_060 play as blocked. It keeps the previs framing like VACE and acts like
  the i2v models.
- **Faces drift when the actor moves** (likeness 4.8 and 5.5 on the two headland shots): Tobin
  looks younger by mid-shot. Identity is the next problem to solve (LTX Ingredients LoRA, or a
  reference at RoPE -1 as Lightricks' workflow does).
- **Clay cannot carry props**: in sh_002_140 Mara goes round the plinth for the lamp and never
  comes back with it.
- *sh_002_040: the critic scored 9, but the clip does not show the hand-out (motion 0.56, and no
  reach in any frame we checked). In this over-the-shoulder framing Mara's head covers the
  reach even with the aimed arm. Treat that score as a critic error.

Finished at 1080p with SeedVR2 (action and physics both 8 or more, sh_002_040 left out):
sh_001_020, sh_002_020, sh_002_060, sh_003_050, cut into `out/race/layout_1080.mp4`.

Next:

1. **Identity under motion**: the LTX Ingredients IC-LoRA or a face reference outside the clip,
   so Layout-To-Render keeps the cast's faces.
2. Props in the previs (the lamp, the notice) as objects the mannequin's hand carries.
3. Lock the camera in the i2v prompt from the shot's camera move, to stop LTX and Hunyuan
   wandering when they run without a control.
4. Gate stills automatically: count people and compare the layout with the previs people mask
   before spending GPU time (sh_002_040's duplicate Mara is in every model's clip).

## Identity: LTX Ingredients, and Ingredients stacked with Layout-To-Render

Ingredients (`ltx-2.5-22b-ic-lora-ingredients-0.9`) takes a reference sheet per shot. Each
sheet is built with `sheet.py` and Qwen-Image-Edit 2511. It shows, for each character, a face
close-up and a turnaround (front, three-quarter, side and back) in the shot's wardrobe, plus the
empty place, all on black with no text. Clips are 768x448 and 121 frames (5 s), the size and
length the LoRA was trained at.

```
uv run python spikes/gpu-video/sheet.py turnaround <cid> <scene> <shot> --seed 8   # per character
uv run python spikes/gpu-video/sheet.py clean <shot> --still out/bake2/stills/<shot>.png --seed 8
uv run python spikes/gpu-video/sheet.py compose <shot> --seed 8
uv run python spikes/gpu-video/bake.py ltx <shot> --still out/bake2/stills/<shot>.png \
    --lora ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors --ltx-control sheet
uv run python spikes/gpu-video/bake.py ltx <shot> --still out/bake2/stills/<shot>.png --ltx-control stack
```

Two things had to change before it worked in core ComfyUI:

- **The sheet must sit outside the clip.** As a static guide video at frame 0 (`LTXVAddGuide`)
  the sheet was played as the first 2 s of the clip, then cut to the scene. It now goes in through
  `LTXVAddLatentGuide` at `latent_idx` -1, one latent frame before the clip, the core equivalent
  of the RoPE -1 reference in Lightricks' workflow.
- **No character names in the prompt.** LTX wrote "TOBIN" on screen as a caption. The target
  description now says "the man in the centre" instead (`unnamed()` in `bake.py`).

`--ltx-control stack` loads both LoRAs. It uses the clay as the guide video at frame 0 and the
sheet as the reference before frame 0, at the Ingredients size and length. A shot takes about
265 s on a g6.2xlarge (L4 24 GB), against 150 s for Ingredients alone.

The critic's scores for the seven shots, out of 10, are below.

| shot | Layout-To-Render action / face | Ingredients action / face | Stack action / face |
|---|---|---|---|
| sh_001_020 | 9 / 0 | 2 / 8 | **8 / 8** |
| sh_002_020 | 8 / 7.5 | 6 / 8 | 5 / 8.5 |
| sh_002_040 | 9* / 8.5 | 6 / 8.5 | **9 / 8** |
| sh_002_060 | 8 / 9 | 8 / 9 | 5 / 9 |
| sh_002_110 | 2 / 8.5 | 8 / 9 | 4 / 8 |
| sh_002_140 | 3 / 4 | **6 / 9** | 6 / 2.5 |
| sh_003_050 | 9 / 3.5 | 6 / 3.5 | **10** / 0 |

| mean | action | likeness | face | wardrobe | physics |
|---|---|---|---|---|---|
| Layout-To-Render | 6.86 | 7.14 | 5.86 | 8.43 | 8.57 |
| Ingredients | 6.00 | **8.25** | **7.86** | **8.64** | **9.14** |
| Stack | 6.71 | 7.43 | 6.29 | 8.50 | 8.71 |

Layout-To-Render was scored on its full clips, up to 10 s; the other two are 5 s. The reel cuts
all three to their first 5 s: `out/race/identity_reel.mp4`, with one row of three panels per shot.

What the frames show (checked by eye, not only from the critic's scores):

- **Ingredients keeps faces and clothes best but ignores the blocking when it can.** In
  sh_001_020 Tobin walks into a close-up instead of stepping once and reading. It is the best
  of the three in sh_002_140, where both faces hold and Mara stays in the shot.
- **The stack is the only method that shows the hand-out in sh_002_040**: Tobin holds the notice
  out to Mara. Layout-To-Render's 9 there was a critic error. In sh_001_020 the stack keeps both
  the blocking and the face, and in sh_003_050 it plays the full gatepost beat. Its face scores
  of 0 to 3.5 on that shot come from a small figure seen mostly from behind; the face is not
  visibly wrong.
- **The stack breaks in sh_002_140**: Mara smears into a ghost going round the plinth, and by
  the end Tobin has become a different, fair-haired man. When the clay hides an actor, the
  reference cannot hold them.
- Neither LoRA solves identity on its own. The stack trades about one point of action for about
  half a point of face against Layout-To-Render, and the trade varies from shot to shot. Pick the
  method per shot: stack for sh_001_020, sh_002_040 and sh_003_050, Ingredients for sh_002_140
  and sh_002_110, Layout-To-Render for sh_002_020 and sh_002_060.

Next for identity:

1. Lower the Ingredients strength in the stack (it is 1.0 for both LoRAs now) and try the
   sheet guide at 0.5 to 0.8, so the clay keeps the action.
2. Longer clips: Ingredients was trained at 121 frames. Try 241 frames, or chain two 5 s clips
   with the last frame as the next first frame.
3. Face restore per actor on the finished clip (masked by the previs people masks) where the
   figure is large enough.

### The stack with Ingredients at lower weight

`--ingredients W` sets the Ingredients LoRA weight in the stack; Layout-To-Render stays at 1.0.
A sweep on sh_002_140 and sh_002_060 gave these action scores (Ingredients weight 1.0 / 0.75 /
0.5): 6 / 7 / 2 on sh_002_140 and 5 / 7 / 6 on sh_002_060. At 0.5 the reference no longer
holds Mara, and the clay no longer drives Tobin. 0.75 was then run on all seven shots,
on a g6e.2xlarge (45 to 75 s a shot):

| shot | Layout-To-Render | Ingredients | Stack 1.0 | Stack 0.75 |
|---|---|---|---|---|
| sh_001_020 | 9 / 0 | 2 / 8 | 8 / 8 | **9 / 8** |
| sh_002_020 | **8 / 7.5** | 6 / 8 | 5 / 8.5 | 6 / 8 |
| sh_002_040 | 9* / 8.5 | 6 / 8.5 | **9 / 8** | 9 / 8 |
| sh_002_060 | **8 / 9** | 8 / 9 | 5 / 9 | 6 / 9 |
| sh_002_110 | 2 / 8.5 | **8 / 9** | 4 / 8 | 2 / 8.5 |
| sh_002_140 | 3 / 4 | **6 / 9** | 6 / 2.5 | 8 / 2 |
| sh_003_050 | 9 / 3.5 | 6 / 3.5 | 10 / 0 | 9 / 0 |
| **mean action / face** | 6.86 / 5.86 | 6.00 / **7.86** | 6.71 / 6.29 | **7.00** / 6.21 |

Each cell is action / face. Means for the stack at 0.75: likeness 7.36, wardrobe 8.43,
physics 8.71. The reel `out/race/stack_reel.mp4` has a 2x2 grid per shot showing the first
5 s of each method.

- **0.75 has the best action of the four, and its faces are the same as at 1.0.** It is the
  stack setting to keep.
- **sh_002_040:** both stacks show Tobin offering the notice. At 1.0 he reaches it out to
  Mara; at 0.75 he raises it between them, so the hand-out reads more clearly at 1.0.
- **sh_002_140 is an identity failure for both stacks.** The woman who brings the lamp round
  the plinth is young and fair-haired, not 67-year-old Mara, and Tobin walks out of shot.
  Ingredients alone keeps both faces here and is the take to use.
- **sh_002_110's still shows Tobin twice**: seated in the foreground and standing at the
  glass. Layout-To-Render and both stacks keep the duplicate. Ingredients loses it only by
  cutting to a close-up. Fix the still, not the model.

Best take per shot: stack 0.75 for sh_001_020 and sh_003_050; stack 1.0 for sh_002_040;
Layout-To-Render for sh_002_020 and sh_002_060; Ingredients for sh_002_110 and sh_002_140.

## Gating stills, and clips past 5 s

### gate_still.py: check a still against the previs before spending GPU time

```
uv run python spikes/gpu-video/gate_still.py sh_002_110=out/bake2/stills/sh_002_110.png ...
uv run python spikes/gpu-video/bake.py still <shot> --layout repair --source <still.png> --tries 4
uv run python spikes/gpu-video/bake.py still <shot> --layout clay --tries 4
```

The critic lists every person in the still and names each from the cast portraits. The still
passes when the people of the shot's previs mask are there, each once, and on the same side of
the frame and at the same distance as the mannequins in the first clay frame. A stand-in under
0.5 % of the first frame (a sliver at the edge) does not count as in the still. The check does
not judge which way people face: the critic misreads small mannequins.

On the seven stills it failed three, all real:

| shot | problem | fix |
|---|---|---|
| sh_002_110 | Tobin twice: seated in the foreground and standing at the glass | `--layout repair` |
| sh_002_040 | Mara twice: foreground back and far right background | `--layout repair` |
| sh_002_060 | two-shot, but the previs has Mara alone in the centre | `--layout clay`, cropped |

What worked and what did not:

- **Repair works by box, not by words.** The critic compares the still with the clay frame and
  boxes each extra person; the box is painted magenta and Qwen-Image-Edit fills the set back
  in (15 s). A text-only "remove the standing man" either changed nothing (4 seeds) or removed
  the wrong Tobin, which is why the gate also checks the layout.
- **Regenerating from the layout loses the framing.** From the grey key frame, the depth frame
  or the clay frame, the editor reframes over-the-shoulder shots as wide two-shots. From the
  depth frame it painted Mara's mannequin as a lamp (5 seeds with no usable still).
- **sh_002_060** took 18 seeds. It passed only with Tobin's sliver treated as out of frame
  (Mara alone, the staging line in the prompt). Even then Mara came out full-length, so seed
  92 was cropped to waist-up. The old stills are in `out/bake2/stills_dup`.

Reruns from the fixed stills (action / face; `out/race/repaired_reel.mp4`,
`scores_repaired.json`, `scores_repaired_060.json`):

| shot | Layout-To-Render | Ingredients | Stack 1.0 | Stack 0.75 |
|---|---|---|---|---|
| sh_002_110 | 4 / 0 | **7 / 7.5** | 2 / 4.5 | 2 / 4.5 |
| sh_002_040 | 5 / 6.5 | 8 / 8.5 | **10 / 4.5** | 9 / 6 |
| sh_002_060 | 4 / 9 | **7 / 8.5** | 2 / 8.5 | 2 / 8 |

- The duplicates are gone from every clip of sh_002_110 and sh_002_040.
- sh_002_110: only Layout-To-Render keeps Tobin seen from behind as blocked (hence face 0).
  Ingredients and the stacks turn him to face the camera.
- sh_002_060: the clips now follow the previs camera, and that camera never shows Tobin, so
  the two-person logbook beat cannot score. Only Ingredients brings him in, from the sheet.
  The fix is in the previs (the camera for this shot), not in the still.

### Past 5 s: one full-length run, not chained parts

`--full` runs a sheet or stack clip for the whole shot (up to 241 frames); `--chain` makes 5 s
parts, each from the last frame of the one before, and joins them.

- **Full-length runs hold up**: sh_003_050 (7 s) and sh_001_020 (8 s) with the stack at 0.75
  play cleanly to the end, action 10 and 8, in about the time of a 5 s clip (95 to 220 s on a
  busy g6e). Going past the 121 frames Ingredients was trained at did not hurt.
- **Chained parts show the join**: a corrupted or colour-flashed frame just after it, in both
  shots. Not worth fixing while `--full` works.
- sh_002_040 full (stack 1.0, 7 s) scored action 6: Tobin lowers the notice instead of holding
  it out, where the 5 s clip scored 10. sh_002_140 full (Ingredients, 6 s) scored 6 / 7: both
  faces hold and Mara works the lamp at the mechanism.

Scores are in `out/race/scores_full.json`; clips in `out/race/full/`.
