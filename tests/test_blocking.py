import json
import math
from pathlib import Path

from mediastudio.sets.blocking import (
    MAX_SPEED,
    ActorBlocking,
    Beat,
    Blocking,
    ShotBlocking,
    problems,
    state_at,
    still,
)
from mediastudio.sets.pose import REST, head_yaw_deg, skeleton
from mediastudio.sets.schema import SetSpec, ShotSetup

SAMPLES = Path(__file__).parent.parent / "samples" / "sets"


def _setup(*ids: str) -> ShotSetup:
    return ShotSetup.model_validate(
        {
            "shot_id": "sh_x",
            "camera": {"position": [0, -10, 1.6], "look_at": [0, 0, 1.6], "lens_mm": 35},
            "marks": [
                {"character_id": c, "position": [i, 0], "facing_deg": 90} for i, c in enumerate(ids)
            ],
        }
    )


def _walker() -> ActorBlocking:
    return ActorBlocking(
        character_id="tobin",
        beats=[
            Beat(at_s=0, position=(0, 0), facing_deg=0),
            Beat(at_s=4, position=(0, 4)),
            Beat(at_s=5, position=(0, 4), gesture="hand_out"),
        ],
    )


def test_walk_eases_in_and_out():
    a = _walker()
    start, mid, end = state_at(a, 0), state_at(a, 2), state_at(a, 4.5)
    assert (start.x, start.y) == (0, 0) and start.speed == 0
    assert math.isclose(mid.y, 2, abs_tol=1e-6)
    assert math.isclose(mid.speed, 1.5)  # peak of smoothstep: 1.5 x mean speed (1 m/s)
    assert math.isclose(mid.facing_deg, 0)
    assert (end.x, end.y) == (0, 4) and end.speed == 0
    assert math.isclose(end.walked, 4)


def test_gesture_blends_in_around_its_beat():
    a = _walker()
    assert state_at(a, 4.0).gestures["hand_out"] < 0.05
    assert 0.4 < state_at(a, 5.0).gestures["hand_out"] < 0.6
    assert state_at(a, 6.0).gestures["hand_out"] > 0.95


def test_body_faces_the_way_it_walks():
    a = ActorBlocking(
        character_id="mara",
        beats=[Beat(at_s=0, position=(0, 0)), Beat(at_s=3, position=(3, 0))],
    )
    assert math.isclose(state_at(a, 1.5).facing_deg, 90)


def test_still_holds_everyone_on_their_mark():
    blk = still(_setup("mara", "tobin"), "sh_x")
    s = state_at(blk.actors[1], 3.0)
    assert (s.x, s.y, s.facing_deg, s.speed) == (1, 0, 90, 0)
    assert problems(blk, _setup("mara", "tobin"), 5) == ""


def test_problems_catches_bad_blocking():
    blk = ShotBlocking(
        shot_id="sh_x",
        notes="",
        actors=[
            ActorBlocking(
                character_id="mara",
                beats=[Beat(at_s=1, position=(0, 0)), Beat(at_s=2, position=(10, 0))],
            ),
            ActorBlocking(character_id="ghost", beats=[Beat(at_s=0, position=(0, 0))]),
        ],
    )
    text = problems(blk, _setup("mara", "tobin"), 1.5)
    assert "missing actors: ['tobin']" in text
    assert "not in this shot: ['ghost']" in text
    assert "first beat must be at 0" in text
    assert "after the shot ends" in text
    assert f"faster than {MAX_SPEED}" in text


def test_skeleton_walks_and_gestures():
    assert skeleton(None) == REST
    a = _walker()
    walking = skeleton(state_at(a, 1.7))
    assert any(not math.isclose(walking[k][1], REST[k][1]) for k in (9, 10, 12, 13))
    reaching = skeleton(state_at(a, 7.0))
    assert reaching[4] != REST[4]  # the right wrist moved out
    assert head_yaw_deg(None) == 0


def test_sample_blockings_are_usable():
    for path in SAMPLES.glob("*.blocking.json"):
        blocking = Blocking.model_validate(json.loads(path.read_text()))
        spec = SetSpec.model_validate(
            json.loads(path.with_name(path.name.replace(".blocking", ".set")).read_text())
        )
        setups = {s.shot_id: s for s in spec.shots}
        assert blocking.shots
        for shot in blocking.shots:
            last = max(b.at_s for a in shot.actors for b in a.beats)
            assert problems(shot, setups[shot.shot_id], last) == "", (path.name, shot.shot_id)


def test_hand_out_reaches_to_the_other_actor():
    from mediastudio.sets.blocking import aim

    a = _walker()
    s = state_at(a, 7.0)  # at (0, 4), facing north (0 deg), hand held out
    left = aim(s, [(-3, 4)])  # someone due west: to his left
    assert math.isclose(left, 75)  # clamped
    assert math.isclose(aim(s, [(-1, 5)]), 45)
    assert aim(s, []) == 0
    s.aim_deg = 45
    reach = skeleton(s)[4]
    assert reach[0] < 0  # the right wrist swings across to his left
