"""Have the model write, for every shot, the prompts for the look frame and for the clip."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from ..breakdown.bedrock import BedrockClient
from ..breakdown.schema import Breakdown

TOOL_NAME = "record_prompts"
MAX_TOKENS = 64000
MAX_ROUNDS = 2

SYSTEM_PROMPT = """\
You are the cinematographer on a short film. Each shot exists as a rough 3D previs frame: grey \
stand-in figures in a simple set. An image model will repaint each frame as a photographic film \
still, keeping its layout, and a video model will then animate that still for a few seconds. \
Neither model has seen the script, knows the characters' names, or remembers other shots. Write \
their prompts for every shot of the scene you are given.

image_prompt (40 to 80 words):
- Describe every person in frame physically, in the same words in every shot (age, hair, \
clothes), never by name. Image models drift everyone towards 30 to 45, so show age in visible \
features: an older person gets deep wrinkles, weathered skin and white or grey hair as well as \
the age in years. Use the staging lines: they say where each person is in the frame, how \
large, and whether we see their face or their back. Follow them exactly; a person with their \
back to the camera must be described that way.
- Then the setting and props that are in frame, the light (time of day, weather, practical \
light sources) and the shot (shot size, lens, angle).
- Start with the scene_look sentence's key words so all shots of the scene match, and end with \
"photorealistic film still, 35mm film grain".
- Describe only what is visible in this frame. No camera instructions, no text or captions.

motion_prompt (12 to 35 words): what moves during the shot (the action of the shot description, \
small natural movement, wind, rain, flame flicker, waves) and the camera: use the shot's \
camera_move, or "static locked-off camera" for Static. Describe people physically, not by name.

scene_look: one sentence fixing the scene's palette, light and weather, used by every shot.

setting: one short plain sentence saying where we are, for example "Inside the small round glass \
lantern room at the top of a lighthouse, at night." It is put in front of every image prompt, \
because the image model otherwise invents a place from the previs shapes (dark glass with \
light streaks becomes a city street).

avoid: a comma-separated list of things the image model might wrongly invent in this scene \
(for a remote headland: city, town, buildings, pavement, street lamps, cars). Never list \
anything the scene needs, and never people or crowds: that removes the cast as well."""


class ShotPrompt(BaseModel):
    shot_id: str
    image_prompt: str = Field(min_length=20, max_length=900)
    motion_prompt: str = Field(min_length=5, max_length=400)


class ScenePrompts(BaseModel):
    scene_look: str
    setting: str = Field(min_length=10, max_length=300)
    avoid: str = Field(max_length=400)
    shots: list[ShotPrompt]


def tool_config() -> dict[str, Any]:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": TOOL_NAME,
                    "description": "Record the scene look and the prompts for every shot.",
                    "inputSchema": {"json": ScenePrompts.model_json_schema()},
                }
            }
        ],
        "toolChoice": {"tool": {"name": TOOL_NAME}},
    }


def scene_brief(
    breakdown: Breakdown, scene_id: str, staging: dict[str, list[str]], script: str | None
) -> dict[str, Any]:
    scene = next(s for s in breakdown.scenes if s.id == scene_id)
    loc = next(x for x in breakdown.locations if x.id == scene.location_id)
    shots = [s for s in breakdown.shots if s.scene_id == scene_id]
    lines = script.splitlines() if script else []
    chars = {c for s in shots for c in s.character_ids} | set(scene.character_ids)
    return {
        "film": {"title": breakdown.title, "logline": breakdown.logline},
        "scene": {
            "slugline": scene.slugline,
            "time_of_day": scene.time_of_day,
            "summary": scene.summary,
            "script": "\n".join(lines[scene.script_line_start - 1 : scene.script_line_end])
            if lines
            else None,
        },
        "location": loc.model_dump(include={"name", "int_ext", "description", "set_notes"}),
        "characters": [
            c.model_dump(include={"name", "description"})
            for c in breakdown.characters
            if c.id in chars
        ],
        "props": [
            p.model_dump(include={"name", "description"})
            for p in breakdown.props
            if p.id in scene.prop_ids
        ],
        "shots": [
            {
                **s.model_dump(
                    include={
                        "id",
                        "shot_size",
                        "camera_angle",
                        "camera_move",
                        "lens_mm",
                        "description",
                        "duration_s",
                    }
                ),
                "staging": staging.get(s.id, []),
            }
            for s in shots
        ],
    }


def write_scene(
    breakdown: Breakdown,
    scene_id: str,
    staging: dict[str, list[str]],
    script: str | None,
    client: Any,
) -> tuple[ScenePrompts, dict[str, int]]:
    brief = scene_brief(breakdown, scene_id, staging, script)
    want = {s["id"] for s in brief["shots"]}
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": json.dumps(brief, indent=1)}]}
    ]
    usage: dict[str, int] = {}
    problem = ""
    for _ in range(MAX_ROUNDS):
        r = client.converse(
            messages=messages,
            system=SYSTEM_PROMPT,
            tool_config=tool_config(),
            max_tokens=MAX_TOKENS,
        )
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, int):
                usage[k] = usage.get(k, 0) + v
        tool = next(
            (
                b["toolUse"]
                for b in r.get("output", {}).get("message", {}).get("content", [])
                if b.get("toolUse", {}).get("name") == TOOL_NAME
            ),
            None,
        )
        if tool is None:
            problem = f"no {TOOL_NAME} call (stopReason={r.get('stopReason')})"
            continue
        try:
            out = ScenePrompts.model_validate(tool.get("input"))
        except ValidationError as exc:
            problem = str(exc)
        else:
            got = {s.shot_id for s in out.shots}
            if want <= got:
                out.shots = [s for s in out.shots if s.shot_id in want]
                return out, usage
            problem = f"missing shots: {sorted(want - got)}"
        messages += [
            r["output"]["message"],
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": tool["toolUseId"],
                            "content": [{"text": f"Rejected: {problem}. Call {TOOL_NAME} again."}],
                            "status": "error",
                        }
                    }
                ],
            },
        ]
    raise RuntimeError(f"{scene_id}: {problem}")


def write_all(
    breakdown: Breakdown,
    staging: dict[str, list[str]],
    script: str | None,
    client: Any | None = None,
) -> tuple[dict[str, ScenePrompts], dict[str, int]]:
    client = client or BedrockClient()
    ids = [s.id for s in breakdown.scenes]
    with ThreadPoolExecutor(max_workers=len(ids) or 1) as pool:
        results = list(pool.map(lambda i: write_scene(breakdown, i, staging, script, client), ids))
    usage: dict[str, int] = {}
    for _, u in results:
        for k, v in u.items():
            usage[k] = usage.get(k, 0) + v
    return {i: r for i, (r, _) in zip(ids, results, strict=True)}, usage
