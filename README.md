# MediaStudio

A script-first film studio. A screenplay becomes a persistent 3D world; shots are blocked in
that world and rendered with Blender Cycles.

Pipeline: **Script -> World -> Blocking -> Render -> Cut -> Play**

The 3D scene is the source of truth. Characters, sets and props are built once and reused
across shots, so continuity comes from the world rather than from prompts.

This repo currently holds the first step: **script breakdown**. A screenplay goes in; a
structured list of characters, locations, props, scenes and shots comes out, each scene and
shot tied to the script lines it came from.

## Layout

```
src/mediastudio/breakdown/   script breakdown (schema, screenplay parser, Bedrock client, CLI)
src/mediastudio/sets/        set designer (schema, geometry, model call, Blender builder)
src/mediastudio/film/        key frames, prompts, look frames, clips and the cut
samples/                     sample screenplay, its breakdown and its sets
tests/                       unit tests (no AWS) and one live Bedrock test
web/index.html               static viewer: script on the left, scenes and shots on the right
infra/                       CloudFormation: video bucket (us-west-2), MediaConvert role
spikes/                      experiments
```

## Setup

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Run the breakdown

The breakdown calls Amazon Ergo on Amazon Bedrock (Converse API, `us-east-1`) with the AWS CLI
profile `media`. See `CLAUDE.md` for the account rules.

```
uv run python -m mediastudio.breakdown samples/the_lamp_keeper.fountain -o out/the_lamp_keeper.breakdown.json
```

It prints the counts and the token usage, and writes the JSON.

| Setting | Default | Override |
| --- | --- | --- |
| Model | `us.amazon.ergo-1.0` | `--model` or `MEDIASTUDIO_MODEL` |
| AWS profile | `media` | `MEDIASTUDIO_AWS_PROFILE` |
| Output token cap | 16000 | `--max-tokens` |

From Python:

```python
from mediastudio.breakdown import break_down

breakdown = break_down(open("samples/the_lamp_keeper.fountain").read())
```

## Build sets

The set designer reads one location from a breakdown (set notes, scenes, props, shots) and has the
model return a set as data: terrain, water, parts made of boxes, cylinders and spheres, rings and
rows of repeated parts, scattered rocks, lights, and a camera and character marks for every shot.
The answer is validated (every shot covered, every prop built, ids known) and sent back for repair
if it is not.

```bash
uv run python -m mediastudio.sets samples/the_lamp_keeper.breakdown.json \
    --script samples/the_lamp_keeper.fountain -o samples/sets
```

The model cannot look at pictures, so a framing pass stands in for its eyes. For every shot it
measures from the built geometry whether each character is in frame, how large, seen from the
front or the back, and what is between them and the lens. Shots that break the rules for their
shot size go back to the model with those numbers, three at a time, for up to three rounds; a new
set-up is kept only if it has fewer problems. It runs as part of the command above, or alone:

```bash
uv run python -m mediastudio.sets.framing samples/sets/loc_saltmarsh_headland.set.json \
    --breakdown samples/the_lamp_keeper.breakdown.json          # report only; add --fix to repair
```

It also checks composition (a face crossed by a rail, a foreground that crowds the frame, the
near shoulder in an over-the-shoulder) and sends the model a small text picture of each frame.
On the sample script 14 of 26 shots failed the first rules and all were repaired; with the
composition rules one shot (`sh_001_040`) still fails. The rules check
framing, not taste: a shot that passes can still be a dull or cluttered composition.

A second step builds the set in Blender, saves a `.blend`, renders a preview of every shot and
marks shots whose camera is blocked. It needs Blender's Python module, which needs Python 3.11:

```bash
uv venv --python 3.11 .venv-blender
uv pip install --python .venv-blender/bin/python bpy numpy pillow pydantic boto3
PYTHONPATH=src .venv-blender/bin/python -m mediastudio.sets.blender \
    samples/sets/loc_saltmarsh_headland.set.json \
    --breakdown samples/the_lamp_keeper.breakdown.json -o out/headland
```

`samples/sets/` holds the two sets Amazon Ergo designed for the sample script and their preview
sheets. Each took one model call of about 90 seconds and 35,000 to 45,000 output tokens.

## Make the film

`mediastudio.film` takes the breakdown and its built sets to a finished film, in eight
resumable stages:

1. **keys**: render each shot's first frame from its 3D set, and its last frame when the camera
   moves (the breakdown's camera move, such as "Slow push in", becomes a camera path).
2. **cast**: the model writes a cast bible: one fixed description per character (face, and
   clothes per scene), plus a short brief for shot prompts. Stability paints a reference
   portrait of each character over their previs close-up.
3. **prompts**: the framing measurements are turned into staging lines ("Mara: right of frame, in
   the foreground, with her back to the camera") and the model writes, per scene, an image prompt
   and a motion prompt for every shot, naming people by token (`[MARA]`) instead of describing
   them, and a short place phrase.
4. **looks**: Stability control-structure on Bedrock repaints each key frame as a film still.
   The prompt starts with the weighted place and time of day, then each token is replaced by
   the character's weighted brief. Up to four candidates per shot are scored by a vision model
   (Kimi K3.1 on Bedrock) twice: against the shot's staging, and against the reference
   portraits for face, wardrobe and place. A frame in the wrong kind of place scores at most 3.
   `--redo-below N` discards shots scoring under N and remakes them with fresh seeds.
   When the best frame is missing someone, each person is inpainted into their stand-in's
   mask (the keys stage renders one flat-colour mask per figure, `keys/masks.json`).
5. **clips**: Luma Ray 2 on Bedrock animates each still, from its first and last frame. The
   critic checks each clip's last frame against the portraits and the place; a clip that drifts
   (likeness down by 3 or more, or the place lost) is rendered again (`--clip-retries`). The
   attempt that keeps the place, then the closer likeness, is kept.
6. **cut**: ffmpeg trims every clip to its shot length and joins them after a title card.
7. **sound**: Amazon Polly (generative voices) speaks the script's dialogue, placed in its shots
   over a synthesized ambience bed per scene (gale, rain inside, calm sea); Amazon Transcribe
   listens to the mix and scores how much of each line it hears.
8. **finish**: AWS Elemental MediaConvert makes the deliverables in the artifacts bucket: an MP4
   normalised to -16 LKFS, a three-rung HLS ladder (720p, 540p, 360p) and poster frames. Its
   role comes from `infra/mediaconvert-role.yaml` (stack `mediastudio-mediaconvert`).

What made the look frames work, measured with the critic on the sample film:

- Long weighted character descriptions give consistent faces but paint portraits that ignore
  the shot. Short briefs keep the faces and leave room for the shot.
- The place phrase must come first: after the people, or at the end, the abstract previs
  shapes become streets, houses and workshops in daylight.
- Never list people in the negative prompt: "extra people" removes the cast too.

```bash
MEDIASTUDIO_BLENDER_PYTHON=.venv-blender/bin/python uv run python -m mediastudio.film \
    samples/the_lamp_keeper.breakdown.json --script samples/the_lamp_keeper.fountain \
    --sets samples/sets -o out/film --upload
```

Stages can be run on their own (`--stages sound,finish`), and `--shots` limits a run to some
shots. Voices default to Amy and Brian (British English); set them with `--voices MARA=Amy,TOBIN=Brian`.

## View a breakdown

```
python -m http.server 8000
```

Open <http://localhost:8000/web/>. The sample loads by itself; use the two file pickers to
load your own script and breakdown JSON. Hover or click a shot to highlight its script lines.

## Tests

```
uv run pytest            # unit tests, no AWS
uv run pytest -m live    # one real Bedrock call on the sample script
uv run ruff check
```

## Spikes

- [`spikes/splat-cycles`](spikes/splat-cycles/README.md): Gaussian splats rendered in Blender Cycles next to CG objects.
- [`spikes/set-compare`](spikes/set-compare/README.md): one Lamp Keeper shot rendered on a modelled set and on a splat set.
