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


# ---- framing ----

from mediastudio.sets import framing  # noqa: E402
from mediastudio.sets.schema import ShotSetup  # noqa: E402

ROOM = {
    "location_id": "loc_room",
    "name": "ROOM",
    "interior": True,
    "summary": "An empty floor with one pillar.",
    "elements": [
        {
            "kind": "part",
            "id": "floor",
            "name": "floor",
            "position": [0, 0, -0.1],
            "shape": "box",
            "size": [20, 20, 0.1],
        },
        {
            "kind": "part",
            "id": "pillar",
            "name": "pillar",
            "position": [0, -2, 0],
            "shape": "box",
            "size": [1, 1, 3],
        },
    ],
    "shots": [],
}


def room_review(size: str, camera: dict, marks: list[dict], chars=("char_a",)):
    spec = SetSpec.model_validate(ROOM)
    reviewer = framing.Reviewer(spec)
    shot = type("Shot", (), {"shot_size": size, "character_ids": list(chars)})()
    reviewer.shots = {"s1": shot}
    return reviewer.review(
        ShotSetup.model_validate({"shot_id": "s1", "camera": camera, "marks": marks})
    )


A = {"character_id": "char_a", "position": [0, 0], "facing_deg": 90}


def test_ray_hits_the_nearest_named_part():
    reviewer = framing.Reviewer(SetSpec.model_validate(ROOM))
    t, name = reviewer.tris.cast(np.array([0, -8, 1.0]), np.array([0, 1.0, 0]))
    assert name == "pillar" and t == pytest.approx(5.5, abs=0.01)


def test_good_medium_shot_passes():
    r = room_review("MS", {"position": [2.3, 0, 1.57], "look_at": [0, 0, 1.57], "lens_mm": 50}, [A])
    assert r.issues == []
    assert r.seen[0].visible and r.seen[0].turned_deg < 5
    assert r.seen[0].scale == pytest.approx(1.7 * 50 / (20.25 * 2.3), rel=0.01)


def test_too_far_is_reported_with_the_distance_to_use():
    r = room_review("MCU", {"position": [9, 0, 1.57], "look_at": [0, 0, 1.57], "lens_mm": 50}, [A])
    assert len(r.issues) == 1 and "too small" in r.issues[0] and "about" in r.issues[0]


def test_back_of_head_is_reported():
    r = room_review(
        "MS", {"position": [-2.3, 0, 1.57], "look_at": [0, 0, 1.57], "lens_mm": 50}, [A]
    )
    assert any("back of" in i for i in r.issues)


def test_part_between_lens_and_head_is_named():
    r = room_review("WS", {"position": [0, -8, 1.57], "look_at": [0, 0, 1.57], "lens_mm": 24}, [A])
    assert r.seen[0].blocked_by == "pillar" and any("pillar" in i for i in r.issues)


def test_head_out_of_frame_and_blocked_lens():
    r = room_review(
        "MS", {"position": [2.3, 0, 1.57], "look_at": [2.3, 9, 1.57], "lens_mm": 50}, [A]
    )
    assert any("out of frame" in i for i in r.issues)
    r = room_review("WS", {"position": [0, -2.8, 1], "look_at": [0, 0, 1], "lens_mm": 24}, [A])
    assert any("blocked" in i for i in r.issues)


def test_sample_sets_pass_framing_except_the_known_shot(breakdown):
    # sh_001_040 looks over Mara's shoulder from the gallery; the model has not solved it yet
    failing = []
    for name in (HEADLAND, "loc_lighthouse_lantern_room"):
        spec = SetSpec.model_validate_json((SAMPLES / "sets" / f"{name}.set.json").read_text())
        failing += [r.shot_id for r in framing.review_set(spec, breakdown) if r.issues]
    assert set(failing) <= {"sh_001_040"}


def test_fix_loop_keeps_only_improvements(breakdown, headland):
    headland["shots"] = [s for s in headland["shots"] if s["shot_id"] != "sh_001_040"]
    spec = SetSpec.model_validate(headland)
    good = {s.shot_id: s.model_dump() for s in spec.shots}
    bad = copy.deepcopy(headland)
    broken = ["sh_001_020", "sh_001_050"]
    index = {s["shot_id"]: k for k, s in enumerate(bad["shots"])}
    for i in broken:
        cam = bad["shots"][index[i]]["camera"]
        cam["look_at"] = [cam["position"][0], cam["position"][1], 500]

    def answer(shots, stop="tool_use"):
        tool = {"toolUse": {"toolUseId": "t", "name": framing.TOOL_NAME, "input": {"shots": shots}}}
        return {
            "output": {"message": {"content": [tool]}},
            "stopReason": stop,
            "usage": {"totalTokens": 7},
        }

    # round 1 fixes one shot and returns the other unchanged; round 2 fixes the other
    client = FakeClient(
        [answer([good[broken[0]], bad["shots"][index[broken[1]]]]), answer([good[broken[1]]])]
    )
    result = framing.fix_framing(SetSpec.model_validate(bad), breakdown, client=client)
    assert {r.shot_id for r in result.before if r.issues} == set(broken)
    assert not any(r.issues for r in result.after)
    assert result.rounds == 2 and result.usage["totalTokens"] == 14
    assert result.spec.model_dump()["shots"] == spec.model_dump()["shots"]
    sent = client.calls[1]["messages"][0]["content"][0]["text"]
    assert broken[1] in sent and f'"id": "{broken[0]}"' not in sent
