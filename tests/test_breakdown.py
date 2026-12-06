from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from mediastudio.breakdown.__main__ import main
from mediastudio.breakdown.breakdown import (
    SYSTEM_PROMPT,
    TOOL_NAME,
    BreakdownError,
    break_down,
    run_breakdown,
)
from mediastudio.breakdown.schema import Breakdown


def tool_response(payload: dict[str, Any], tool_use_id: str = "tu_1") -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": tool_use_id, "name": TOOL_NAME, "input": payload}}
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150},
    }


class FakeClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


def test_valid_first_answer(mini_script, valid_breakdown):
    client = FakeClient([tool_response(valid_breakdown)])
    result = run_breakdown(mini_script, client=client)

    assert isinstance(result.breakdown, Breakdown)
    assert result.rounds == 1
    assert result.usage == {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150}
    assert len(client.calls) == 1


def test_request_forces_the_tool_and_sends_numbered_script(mini_script, valid_breakdown):
    client = FakeClient([tool_response(valid_breakdown)])
    break_down(mini_script, client=client, max_tokens=1234)

    call = client.calls[0]
    assert call["system"] == SYSTEM_PROMPT
    assert call["max_tokens"] == 1234
    assert call["tool_config"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    spec = call["tool_config"]["tools"][0]["toolSpec"]
    assert spec["name"] == TOOL_NAME
    assert spec["inputSchema"]["json"] == Breakdown.model_json_schema()
    # No assistant prefill: the only message is the user turn.
    assert [m["role"] for m in call["messages"]] == ["user"]
    prompt = call["messages"][0]["content"][0]["text"]
    assert "It has 10 lines." in prompt
    assert "  1| INT. KITCHEN - NIGHT" in prompt
    assert "  8| EXT. GARDEN - DAY" in prompt


def test_repair_round(mini_script, valid_breakdown):
    bad = copy.deepcopy(valid_breakdown)
    bad["shots"][0]["scene_id"] = "sc_009"
    bad["shots"][1]["script_line_end"] = 40
    client = FakeClient([tool_response(bad, "tu_bad"), tool_response(valid_breakdown, "tu_ok")])

    result = run_breakdown(mini_script, client=client)

    assert result.rounds == 2
    assert result.usage == {"inputTokens": 200, "outputTokens": 100, "totalTokens": 300}
    assert result.breakdown.shots[0].scene_id == "sc_001"

    assert len(client.calls) == 2
    repair = client.calls[1]
    assert repair["tool_config"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    assert [m["role"] for m in repair["messages"]] == ["user", "assistant", "user"]
    assert repair["messages"][1]["content"][0]["toolUse"]["input"] == bad
    tool_result = repair["messages"][2]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "tu_bad"
    assert tool_result["status"] == "error"
    feedback = tool_result["content"][0]["text"]
    assert "scene_id references unknown id 'sc_009'" in feedback
    assert "past the end of the script (10 lines)" in feedback


def test_repair_round_reports_schema_errors_with_their_path(mini_script, valid_breakdown):
    bad = copy.deepcopy(valid_breakdown)
    del bad["shots"][1]["duration_s"]
    client = FakeClient([tool_response(bad), tool_response(valid_breakdown)])

    run_breakdown(mini_script, client=client)

    feedback = client.calls[1]["messages"][2]["content"][0]["toolResult"]["content"][0]["text"]
    assert "- shots.1.duration_s: Field required" in feedback


def test_merged_scenes_trigger_a_repair_round(mini_script, valid_breakdown):
    merged = copy.deepcopy(valid_breakdown)
    del merged["scenes"][1]
    merged["scenes"][0]["script_line_end"] = 10
    merged["shots"][1].update(id="sh_001_020", scene_id="sc_001", number=20)
    client = FakeClient([tool_response(merged), tool_response(valid_breakdown)])

    result = run_breakdown(mini_script, client=client)

    assert result.rounds == 2
    feedback = client.calls[1]["messages"][2]["content"][0]["toolResult"]["content"][0]["text"]
    assert "no scene starts at line 8, the scene heading 'EXT. GARDEN - DAY'" in feedback


def test_gives_up_after_one_repair_round(mini_script, valid_breakdown):
    bad = copy.deepcopy(valid_breakdown)
    bad["scenes"][0]["location_id"] = "loc_nowhere"
    client = FakeClient([tool_response(bad), tool_response(bad)])

    with pytest.raises(BreakdownError, match="still invalid after one repair round"):
        run_breakdown(mini_script, client=client)
    assert len(client.calls) == 2


def test_no_tool_call_is_an_error(mini_script):
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Sorry."}]}},
        "stopReason": "end_turn",
        "usage": {},
    }
    with pytest.raises(BreakdownError, match="did not call record_breakdown"):
        run_breakdown(mini_script, client=FakeClient([response]))


def test_truncated_output_is_an_error(mini_script, valid_breakdown):
    response = tool_response(valid_breakdown)
    response["stopReason"] = "max_tokens"
    with pytest.raises(BreakdownError, match="max_tokens"):
        run_breakdown(mini_script, client=FakeClient([response]))


def test_empty_script_is_rejected_before_any_call():
    client = FakeClient([])
    with pytest.raises(BreakdownError, match="empty"):
        run_breakdown("  \n\n", client=client)
    assert client.calls == []


def test_cli_writes_json_and_prints_summary(
    tmp_path, monkeypatch, capsys, mini_script, valid_breakdown
):
    script = tmp_path / "tea.fountain"
    script.write_text(mini_script, encoding="utf-8")
    out = tmp_path / "out" / "tea.json"
    client = FakeClient([tool_response(valid_breakdown)])
    seen: dict[str, Any] = {}

    def fake_bedrock_client(model=None, profile=None):
        seen["model"] = model
        client.model = model
        return client

    monkeypatch.setattr("mediastudio.breakdown.__main__.BedrockClient", fake_bedrock_client)

    assert main([str(script), "-o", str(out), "--model", "some-model"]) == 0

    assert seen["model"] == "some-model"
    written = json.loads(out.read_text(encoding="utf-8"))
    assert Breakdown.model_validate(written, context={"line_count": 10})
    printed = capsys.readouterr().out
    assert "scenes 2  characters 1  locations 2  props 1  shots 2" in printed
    assert "tokens in 100  out 50  total 150" in printed


def test_cli_reports_a_missing_script(tmp_path, capsys):
    assert main([str(tmp_path / "nope.fountain"), "-o", str(tmp_path / "o.json")]) == 1
    assert "error:" in capsys.readouterr().err
