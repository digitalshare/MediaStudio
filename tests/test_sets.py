from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mediastudio.breakdown.schema import Breakdown
from mediastudio.sets.generate import TOOL_NAME, SetError, design_set, location_brief
from mediastudio.sets.geometry import bounds, build_meshes, shape_mesh
from mediastudio.sets.schema import SetSpec, Shape

SAMPLES = Path(__file__).parent.parent / "samples"
HEADLAND = "loc_saltmarsh_headland"


@pytest.fixture(scope="module")
def breakdown() -> Breakdown:
    return Breakdown.model_validate_json((SAMPLES / "the_lamp_keeper.breakdown.json").read_text())


@pytest.fixture()
def headland() -> dict[str, Any]:
    return json.loads((SAMPLES / "sets" / f"{HEADLAND}.set.json").read_text())


def response(payload: dict[str, Any], stop: str = "tool_use") -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "tu", "name": TOOL_NAME, "input": payload}}],
            }
        },
        "stopReason": stop,
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }


class FakeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def converse(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


@pytest.mark.parametrize("name", [HEADLAND, "loc_lighthouse_lantern_room"])
def test_sample_sets_are_valid_and_build(name):
    spec = SetSpec.model_validate_json((SAMPLES / "sets" / f"{name}.set.json").read_text())
    meshes, ground = build_meshes(spec)
    assert len(meshes) > 10
    for m in meshes:
        assert np.isfinite(m.v).all() and len(m.f) and m.f.max() < len(m.v)
    lo, hi = bounds(meshes)
    assert (hi > lo).all()
    assert np.isfinite(ground.at(0.0, 0.0))


def test_shape_fills_its_size_box_and_sits_on_its_base():
    for kind in ("box", "cylinder", "sphere"):
        v, _ = shape_mesh(Shape(shape=kind, size=[2, 4, 6]))
        assert np.allclose(v.min(0), [-1, -2, 0], atol=0.05)
        assert np.allclose(v.max(0), [1, 2, 6], atol=0.05)


def test_brief_holds_only_this_location(breakdown):
    brief = location_brief(breakdown, HEADLAND, None)
    scene_ids = {s["id"] for s in brief["scenes"]}
    assert brief["shots"] and all(s["scene_id"] in scene_ids for s in brief["shots"])
    assert len(brief["shots"]) < len(breakdown.shots)


def test_valid_first_answer(breakdown, headland):
    client = FakeClient([response(headland)])
    result = design_set(breakdown, HEADLAND, client=client)
    assert result.rounds == 1 and result.spec.location_id == HEADLAND
    assert client.calls[0]["tool_config"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}


def test_missing_shot_is_sent_back_for_repair(breakdown, headland):
    bad = copy.deepcopy(headland)
    dropped = bad["shots"].pop()["shot_id"]
    client = FakeClient([response(bad), response(headland)])
    result = design_set(breakdown, HEADLAND, client=client)
    assert result.rounds == 2 and result.usage["totalTokens"] == 30
    feedback = client.calls[1]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert dropped in feedback


def test_wrong_interior_flag_and_unbuilt_prop_are_rejected(breakdown, headland):
    bad = copy.deepcopy(headland)
    bad["interior"], bad["terrain"], bad["water"] = True, None, None
    for el in bad["elements"]:
        el.pop("prop_id", None)
    client = FakeClient([response(bad)] * 3)
    with pytest.raises(SetError) as exc:
        design_set(breakdown, HEADLAND, client=client)
    assert "interior" in str(exc.value) and "prop" in str(exc.value)
    assert len(client.calls) == 3


def test_running_out_of_tokens_is_an_error(breakdown, headland):
    with pytest.raises(SetError, match="output tokens"):
        design_set(breakdown, HEADLAND, client=FakeClient([response(headland, stop="max_tokens")]))
