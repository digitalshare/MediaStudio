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
samples/                     sample screenplay and its breakdown
tests/                       unit tests (no AWS) and one live Bedrock test
web/index.html               static viewer: script on the left, scenes and shots on the right
infra/                       AWS CDK stacks (placeholder)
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
