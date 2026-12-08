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
  quota is 8 vCPU in us-east-1; g6e capacity was not available, so everything here ran on a
  **g5.2xlarge (A10G 24 GB, 32 GB RAM)**.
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
