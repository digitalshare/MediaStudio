from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from mediastudio.breakdown.schema import Breakdown
from mediastudio.film import prompts, staging
from mediastudio.film.moves import end_pose, parse
from mediastudio.sets import framing
from mediastudio.sets.schema import SetSpec

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture(scope="module")
def breakdown() -> Breakdown:
    return Breakdown.model_validate_json((SAMPLES / "the_lamp_keeper.breakdown.json").read_text())


@pytest.mark.parametrize(
    "text,kind,travels",
    [
        ("Static", "static", False),
        ("Rack focus", "static", False),
        ("Slow push in", "push", True),
        ("Handheld push in", "push", True),
        ("Dolly in", "push", True),
        ("Track backward", "pull", True),
        ("Lateral track, then settle", "track", True),
        ("Slow arc", "arc", True),
        ("Short pan", "pan", False),
        ("Pan to follow", "pan", False),
        ("Tilt up", "tilt", False),
        ("Tilt up as image fades", "tilt", False),
        ("Pan and tilt", "pan_tilt", False),
    ],
)
def test_every_sample_move_is_understood(text, kind, travels):
    m = parse(text)
    assert (m.kind, m.travels) == (kind, travels)


def test_sample_breakdown_has_no_unknown_moves(breakdown):
    for s in breakdown.shots:
        if parse(s.camera_move).kind == "static":
            assert s.camera_move in ("Static", "Rack focus")


EYE, TARGET = np.array([0.0, -10, 1.6]), np.array([0.0, 0, 1.6])


def test_push_and_pull_move_along_the_view():
    eye, tgt = end_pose(parse("Dolly in"), EYE, TARGET)
    assert np.allclose(eye, [0, -7.5, 1.6]) and np.allclose(tgt, TARGET)
    eye, _ = end_pose(parse("Track backward"), EYE, TARGET)
    assert np.allclose(eye, [0, -12.5, 1.6])


def test_pan_right_turns_clockwise_and_tilt_up_raises_the_view():
    eye, tgt = end_pose(parse("Short pan right"), EYE, TARGET)
    assert np.allclose(eye, EYE) and tgt[0] > 0  # looking north, a right pan turns east
    _, tgt = end_pose(parse("Tilt up"), EYE, TARGET)
    assert tgt[2] > TARGET[2] and np.linalg.norm(tgt - EYE) == pytest.approx(10)


def test_arc_keeps_distance_and_track_keeps_direction():
    eye, tgt = end_pose(parse("Slow arc"), EYE, TARGET)
    assert np.allclose(tgt, TARGET) and np.linalg.norm(eye - tgt) == pytest.approx(10)
    eye, tgt = end_pose(parse("Lateral track"), EYE, TARGET)
    assert np.allclose(tgt - eye, TARGET - EYE) and not np.allclose(eye, EYE)


def test_staging_lines_name_position_depth_and_facing(breakdown):
    spec = SetSpec.model_validate_json(
        (SAMPLES / "sets" / "loc_lighthouse_lantern_room.set.json").read_text()
    )
    reviewer = framing.Reviewer(spec, breakdown)
    setup = next(s for s in spec.shots if s.shot_id == "sh_002_100")
    lines = staging.describe(reviewer.review(setup), breakdown)
    assert lines[0].startswith("Mara:") and "facing the camera" in lines[0]
    ots = next(s for s in spec.shots if s.shot_id == "sh_002_040")
    lines = staging.describe(reviewer.review(ots), breakdown)
    assert len(lines) == 2 and "foreground" in lines[0]


class FakeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def converse(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


def answer(payload):
    tool = {"toolUse": {"toolUseId": "t", "name": prompts.TOOL_NAME, "input": payload}}
    return {
        "output": {"message": {"role": "assistant", "content": [tool]}},
        "stopReason": "tool_use",
        "usage": {"totalTokens": 9},
    }


def test_prompt_writer_repairs_a_missing_shot(breakdown):
    ids = [s.id for s in breakdown.shots if s.scene_id == "sc_003"]
    shot = {
        "image_prompt": "a lighthouse on a headland at dawn, film still",
        "motion_prompt": "waves",
    }
    partial = {
        "scene_look": "pale gold dawn",
        "setting": "On a remote headland.",
        "avoid": "city",
        "shots": [{"shot_id": ids[0], **shot}],
    }
    full = {
        "scene_look": "pale gold dawn",
        "setting": "On a remote headland.",
        "avoid": "city",
        "shots": [{"shot_id": i, **shot} for i in ids],
    }
    client = FakeClient([answer(partial), answer(full)])
    out, usage = prompts.write_scene(breakdown, "sc_003", {ids[0]: ["Mara: centre"]}, None, client)
    assert [s.shot_id for s in out.shots] == ids and usage["totalTokens"] == 18
    brief = json.loads(client.calls[0]["messages"][0]["content"][0]["text"])
    assert brief["shots"][0]["staging"] == ["Mara: centre"]
    assert "missing shots" in json.dumps(client.calls[1]["messages"][-1])


def test_people_descriptions_are_weighted():
    from mediastudio.film.look import emphasise_people

    p = "Rain. A grey-braided woman in her sixties stands by a man in his twenties."
    assert emphasise_people(p) == (
        "Rain. (A grey-braided woman in her sixties:1.5) stands by (a man in his twenties:1.5)."
    )


def test_critic_answer_parsing():
    from mediastudio.film.critic import parse

    assert parse('Sure. {"score": 7, "people_ok": true, "problems": "too wide"}') == {
        "score": 7.0,
        "people_ok": True,
        "problems": "too wide",
    }
    bad = parse("I cannot tell.")
    assert bad["score"] == 0.0 and not bad["people_ok"]


def test_avoid_list_never_removes_the_cast():
    from mediastudio.film.look import without_people

    got = without_people("city, extra people, crowds, street lamps, a second woman, cars")
    assert got == "city, street lamps, cars"


def test_person_mask_takes_one_stand_in_and_grows_it(tmp_path):
    import io

    from PIL import Image

    from mediastudio.film.look import person_mask

    a = np.zeros((72, 128, 3), np.uint8)
    a[20:50, 10:20] = (255, 0, 0)  # first person
    a[20:50, 90:100] = (0, 255, 0)  # second person
    a[0:5, :] = (60, 60, 60)  # grey: neither
    path = tmp_path / "people.png"
    Image.fromarray(a).save(path)
    m = np.asarray(Image.open(io.BytesIO(person_mask(path, (255, 0, 0), 2, (128, 72)))))[..., 0]
    assert m[30, 15] == 255 and m[30, 95] == 0 and m[2, 15] == 0
    assert m[30, 21] == 255  # grown by two pixels
    assert person_mask(path, (0, 0, 255), 2, (128, 72)) is None  # not in frame
