"""Ask the model to design a set for one location of a breakdown."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..breakdown.bedrock import BedrockClient
from ..breakdown.schema import Breakdown
from .schema import MAX_ELEMENTS, SetSpec

# A full set is a long answer and the model reasons first: 32000 was not enough for the headland.
DEFAULT_MAX_TOKENS = 64000
TOOL_NAME = "record_set"
MAX_REPAIRS = 2

SYSTEM_PROMPT = f"""You are a production designer and layout artist building a film set in 3D \
from a screenplay breakdown. You describe the set as data; a builder turns it into geometry.

Rules of the set description:
- Metres. X is east, Y is north, Z is up. Put the set's main feature at the origin.
- Every position is the CENTRE OF THE BASE of the object, and its z is the height above the ground \
at that x, y. A part resting on the ground has z = 0. To stack parts, give each the height of the \
top of the part below it. On an interior set the floor is z = 0.
- Every shape fills the box given by size [x, y, z]. A cylinder is vertical; use top_scale for \
tapered towers and cones (0 = cone). Use hollow (wall thickness) on a box or cylinder to make a \
room or tube: walls only, no floor or ceiling, so add a floor part and leave the top open or add \
a roof part.
- Use ring for anything repeated round a circle (rail posts, glazing bars), row for \
things repeated along a line (fence posts), scatter for rocks and bushes, and light for \
practical lights. Give \
every light source in the script a light element as well as its visible part.
- Colours are linear RGB 0..1. Dark things are around 0.02 to 0.1, white paint about 0.8.
- Build at real-world scale: a person is 1.7 m tall, a door 2 m, a table 0.75 m high.
- Build only what the script and set notes call for, plus what the shots will see. Every prop used \
at this location must appear as a part (or light) carrying its prop_id. Use at most \
{MAX_ELEMENTS} elements; spend them where the cameras look.
- An exterior set needs terrain (and water if the script has sea, river or lake). An interior set \
has no terrain: build its floor, walls and anything seen through openings.

Rules of the shot set-ups:
- Give one set-up for every shot listed, with a camera and a mark for each character in the shot.
- Camera and look_at z are heights above the ground: eye level is about 1.6, a high angle is well \
above the subject looking down, a low angle is near the ground looking up.
- Choose the camera distance from the shot size and lens: an extreme wide shot shows the whole \
location, a close-up frames a face or object. The camera must be outside solid parts and, on an \
interior set, inside the room. It must have a clear line of sight to its subject.
- Marks are where the characters stand: on the ground (height 0) or on a raised floor (height = \
that floor's height above the ground).

Return the result by calling the record_set tool once."""


class SetError(RuntimeError):
    """The model did not return a usable set."""


@dataclass
class SetResult:
    spec: SetSpec
    usage: dict[str, int] = field(default_factory=dict)
    rounds: int = 1


def tool_config() -> dict[str, Any]:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": TOOL_NAME,
                    "description": "Record the complete set: terrain, elements and shot set-ups.",
                    "inputSchema": {"json": SetSpec.model_json_schema()},
                }
            }
        ],
        "toolChoice": {"tool": {"name": TOOL_NAME}},
    }


def location_brief(
    breakdown: Breakdown, location_id: str, script_text: str | None = None
) -> dict[str, Any]:
    """Everything about one location the designer needs, as plain data."""
    loc = next((x for x in breakdown.locations if x.id == location_id), None)
    if loc is None:
        raise SetError(f"No location '{location_id}' in the breakdown.")
    scenes = [s for s in breakdown.scenes if s.location_id == location_id]
    scene_ids = {s.id for s in scenes}
    shots = [s for s in breakdown.shots if s.scene_id in scene_ids]
    prop_ids = {p for s in scenes for p in s.prop_ids}
    char_ids = {c for s in scenes for c in s.character_ids} | {
        c for s in shots for c in s.character_ids
    }
    lines = script_text.splitlines() if script_text else []
    return {
        "location": loc.model_dump(),
        "scenes": [
            {
                **s.model_dump(include={"id", "number", "slugline", "time_of_day", "summary"}),
                "script": "\n".join(lines[s.script_line_start - 1 : s.script_line_end])
                if lines
                else None,
            }
            for s in scenes
        ],
        "props": [
            p.model_dump(include={"id", "name", "description"})
            for p in breakdown.props
            if p.id in prop_ids
        ],
        "characters": [
            c.model_dump(include={"id", "name", "description"})
            for c in breakdown.characters
            if c.id in char_ids
        ],
        "shots": [
            s.model_dump(
                include={
                    "id",
                    "scene_id",
                    "shot_size",
                    "camera_angle",
                    "camera_move",
                    "lens_mm",
                    "description",
                    "character_ids",
                }
            )
            for s in shots
        ],
    }


def _context(brief: dict[str, Any]) -> dict[str, set[str]]:
    return {
        "shot_ids": {s["id"] for s in brief["shots"]},
        "character_ids": {c["id"] for c in brief["characters"]},
        "prop_ids": {p["id"] for p in brief["props"]},
    }


def _validate(payload: Any, brief: dict[str, Any]) -> tuple[SetSpec | None, str]:
    try:
        spec = SetSpec.model_validate(payload, context=_context(brief))
    except ValidationError as exc:
        return None, "\n".join(
            f"- {'.'.join(str(p) for p in e['loc']) or '(set)'}: {e['msg']}"
            for e in exc.errors(include_url=False, include_context=False, include_input=False)
        )
    problems = []
    if spec.location_id != brief["location"]["id"]:
        problems.append(f"- location_id: must be '{brief['location']['id']}'")
    built = {getattr(el, "prop_id", None) for el in spec.elements}
    for prop in brief["props"]:
        if prop["id"] not in built:
            problems.append(
                f"- elements: prop '{prop['id']}' ({prop['name']}) is not built; add a part with this prop_id"  # noqa: E501
            )
    is_int = brief["location"]["int_ext"].upper().startswith("INT")
    if spec.interior != is_int:
        problems.append(
            f"- interior: this location is {brief['location']['int_ext']}, so interior must be {is_int}"  # noqa: E501
        )
    return (None, "\n".join(problems)) if problems else (spec, "")


def _tool_use(response: dict[str, Any]) -> dict[str, Any]:
    if response.get("stopReason") == "max_tokens":
        raise SetError(
            "The model ran out of output tokens before finishing the set. Raise max_tokens."
        )
    for block in response.get("output", {}).get("message", {}).get("content", []):
        tool_use = block.get("toolUse")
        if tool_use and tool_use.get("name") == TOOL_NAME:
            return tool_use
    raise SetError(f"The model did not call {TOOL_NAME} (stopReason={response.get('stopReason')}).")


def design_set(
    breakdown: Breakdown,
    location_id: str,
    script_text: str | None = None,
    *,
    client: Any | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> SetResult:
    """Design the set for one location. The model must call ``record_set``; its input is validated
    and, if it fails, the errors are sent back for up to two repair rounds."""
    client = client or BedrockClient()
    brief = location_brief(breakdown, location_id, script_text)
    if not brief["shots"]:
        raise SetError(f"Location '{location_id}' has no shots.")
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {
                    "text": "Design and block this location. Its breakdown:\n\n<location_brief>\n"
                    + json.dumps(brief, indent=1)
                    + "\n</location_brief>"
                }
            ],
        }
    ]
    usage: dict[str, int] = {}
    errors = ""
    for round_no in range(1, MAX_REPAIRS + 2):
        response = client.converse(
            messages=messages,
            system=SYSTEM_PROMPT,
            tool_config=tool_config(),
            max_tokens=max_tokens,
        )
        for key, value in (response.get("usage") or {}).items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
        tool_use = _tool_use(response)
        spec, errors = _validate(tool_use.get("input"), brief)
        if spec is not None:
            return SetResult(spec=spec, usage=usage, rounds=round_no)
        messages.append(response["output"]["message"])
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": tool_use["toolUseId"],
                            "content": [
                                {
                                    "text": "The set was rejected. Fix these problems and call record_set again with the complete corrected set:\n"  # noqa: E501
                                    + errors
                                }
                            ],
                            "status": "error",
                        }
                    }
                ],
            }
        )
    raise SetError(f"The set is still invalid after {MAX_REPAIRS} repair rounds:\n{errors}")
