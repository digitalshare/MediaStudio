"""Screenplay -> Breakdown via one forced tool call on Bedrock Converse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import ValidationError

from .bedrock import DEFAULT_MAX_TOKENS, BedrockClient
from .schema import Breakdown
from .screenplay import Screenplay, parse_screenplay

TOOL_NAME = "record_breakdown"

SYSTEM_PROMPT = """\
You are an experienced 1st assistant director and script supervisor breaking down a \
screenplay for production. Your breakdown drives a 3D pipeline: sets are built from the \
locations, characters and props become assets, and every shot is blocked in 3D and rendered.

Be faithful to the script. Record only what is on the page: do not invent characters, \
props, locations, actions, dialogue or backstory. Where the script is silent, leave it out \
rather than guess. Descriptions and set notes may organise and restate what the script says \
or directly implies, nothing more.

The script is given with a line number at the start of every line ("  12| text"). Line \
numbers are 1-based. Every scene and shot carries the inclusive range of script lines it \
comes from.

Scenes: one per scene heading, numbered in script order. A scene runs from its heading to \
the line before the next heading (or to the last line of its content).

Shots: a practical director's shot list that covers every scene and every beat of action \
and dialogue, in the order it would cut. Give each shot a size (EWS, WS, FS, MS, MCU, CU, \
ECU, OTS, POV, INSERT), an angle, a camera move, a lens suggestion where it matters, and an \
honest duration estimate. A shot's line range must sit inside its scene's line range.

IDs are stable lowercase slugs: char_<name>, loc_<place>, prop_<thing>, sc_001 (scene \
number, zero-padded to three digits), sh_001_010 (scene number, then shot number in steps \
of ten). Every id you reference must be defined in the same breakdown. A location that \
appears in several scenes is one location.

Return the result by calling the record_breakdown tool once."""


class BreakdownError(RuntimeError):
    """The model did not return a usable breakdown."""


class ConverseClient(Protocol):
    def converse(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tool_config: dict[str, Any] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> dict[str, Any]: ...


@dataclass
class BreakdownResult:
    breakdown: Breakdown
    usage: dict[str, int] = field(default_factory=dict)  # inputTokens/outputTokens/totalTokens
    rounds: int = 1  # 1 = first answer was valid, 2 = one repair round was needed


def tool_config() -> dict[str, Any]:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": TOOL_NAME,
                    "description": (
                        "Record the complete breakdown of the screenplay: characters, "
                        "locations, props, scenes and the shot list."
                    ),
                    "inputSchema": {"json": Breakdown.model_json_schema()},
                }
            }
        ],
        "toolChoice": {"tool": {"name": TOOL_NAME}},
    }


def _user_prompt(screenplay: Screenplay) -> str:
    return (
        f"Break down this screenplay. It has {screenplay.line_count} lines.\n\n"
        f"<script>\n{screenplay.numbered_text()}\n</script>"
    )


def _tool_use(response: dict[str, Any]) -> dict[str, Any]:
    stop_reason = response.get("stopReason")
    if stop_reason == "max_tokens":
        raise BreakdownError(
            "The model ran out of output tokens before finishing the breakdown "
            "(stopReason=max_tokens). Raise max_tokens or break the script into parts."
        )
    content = response.get("output", {}).get("message", {}).get("content", [])
    for block in content:
        tool_use = block.get("toolUse")
        if tool_use and tool_use.get("name") == TOOL_NAME:
            return tool_use
    raise BreakdownError(f"The model did not call {TOOL_NAME} (stopReason={stop_reason}).")


def _format_errors(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors(include_url=False, include_context=False, include_input=False):
        loc = ".".join(str(part) for part in err["loc"]) or "(breakdown)"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


def _validate(payload: Any, screenplay: Screenplay) -> tuple[Breakdown | None, str]:
    """Validate a tool input. Returns (breakdown, "") or (None, error list as text)."""
    try:
        breakdown = Breakdown.model_validate(payload, context={"line_count": screenplay.line_count})
    except ValidationError as exc:
        return None, _format_errors(exc)
    # Every scene heading the parser found must start a scene, so no scene is merged away.
    starts = {scene.script_line_start for scene in breakdown.scenes}
    missing = [slug for slug in screenplay.sluglines if slug.line not in starts]
    if missing:
        return None, "\n".join(
            f"- scenes: no scene starts at line {slug.line}, the scene heading '{slug.text}'"
            for slug in missing
        )
    return breakdown, ""


def _add_usage(total: dict[str, int], response: dict[str, Any]) -> None:
    for key, value in (response.get("usage") or {}).items():
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


def run_breakdown(
    script_text: str,
    *,
    client: ConverseClient | None = None,
    model: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> BreakdownResult:
    """Break a screenplay down and return the breakdown with token usage.

    The model is forced to call ``record_breakdown``; its input is validated against the
    schema, the id references, the script's line count and the scene headings found by the
    parser (each must start a scene). If validation fails, the errors
    are sent back once as a tool error and the corrected call is validated again.
    """
    screenplay = parse_screenplay(script_text)
    if not any(line.strip() for line in screenplay.lines):
        raise BreakdownError("The script is empty.")

    client = client or BedrockClient(model=model)
    tools = tool_config()
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": _user_prompt(screenplay)}]}
    ]
    usage: dict[str, int] = {}

    response = client.converse(
        messages=messages, system=SYSTEM_PROMPT, tool_config=tools, max_tokens=max_tokens
    )
    _add_usage(usage, response)
    tool_use = _tool_use(response)
    breakdown, errors = _validate(tool_use["input"], screenplay)
    if breakdown:
        return BreakdownResult(breakdown=breakdown, usage=usage, rounds=1)

    # One repair round: hand the validation errors back as the tool's (failed) result.
    messages.append(response["output"]["message"])
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": tool_use["toolUseId"],
                        "status": "error",
                        "content": [
                            {
                                "text": (
                                    "The breakdown was rejected by validation:\n"
                                    f"{errors}\n\n"
                                    f"Call {TOOL_NAME} again with the complete, corrected "
                                    "breakdown. Change only what is needed to fix these errors."
                                )
                            }
                        ],
                    }
                }
            ],
        }
    )
    response = client.converse(
        messages=messages, system=SYSTEM_PROMPT, tool_config=tools, max_tokens=max_tokens
    )
    _add_usage(usage, response)
    tool_use = _tool_use(response)
    breakdown, errors = _validate(tool_use["input"], screenplay)
    if not breakdown:
        raise BreakdownError(f"The breakdown was still invalid after one repair round:\n{errors}")
    return BreakdownResult(breakdown=breakdown, usage=usage, rounds=2)


def break_down(
    script_text: str,
    *,
    client: ConverseClient | None = None,
    model: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Breakdown:
    """Break a screenplay down into characters, locations, props, scenes and shots."""
    return run_breakdown(script_text, client=client, model=model, max_tokens=max_tokens).breakdown
