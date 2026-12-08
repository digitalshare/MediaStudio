from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mediastudio.breakdown.schema import Breakdown
from mediastudio.film import cast as cast_mod
from mediastudio.film import prompts
from mediastudio.film.cast import Cast, image_prompt, motion_prompt, portrait_shot
from mediastudio.film.critic import parse_identity

SAMPLES = Path(__file__).parent.parent / "samples"


class FakeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def converse(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


@pytest.fixture(scope="module")
def breakdown() -> Breakdown:
    return Breakdown.model_validate_json((SAMPLES / "the_lamp_keeper.breakdown.json").read_text())


def outfit(scene, text):
    return {"scene_id": scene, "wardrobe": text}


MARA = {
    "character_id": "char_mara",
    "token": "MARA",
    "name": "Mara",
    "face": "A 67-year-old woman with deep wrinkles and a grey braid.",
    "short": "the old woman with the grey braid",
    "wardrobe": [
        outfit(s, "Dark oilskin jacket over a cream sweater.")
        for s in ("sc_001", "sc_002", "sc_003")
    ],
}
TOBIN = {
    "character_id": "char_tobin",
    "token": "TOBIN",
    "name": "Tobin",
    "face": "A 27-year-old man with short black hair.",
    "brief": "a 27-year-old man with short black hair",
    "short": "the young man with the satchel",
    "wardrobe": [
        outfit("sc_001", "Charcoal city coat."),
        {**outfit("sc_002", "Navy sweater, coat off."), "short": "a navy wool sweater"},
        outfit("sc_003", "Coat over one shoulder."),
    ],
}


def tool(name, payload):
    use = {"toolUse": {"toolUseId": "t", "name": name, "input": payload}}
    return {"output": {"message": {"role": "assistant", "content": [use]}}, "usage": {}}


def test_place_comes_first_and_tokens_become_weighted_briefs():
    cast = Cast.model_validate({"characters": [MARA, TOBIN]})
    p = "[MARA], back to camera, right; [TOBIN] holds out a notice. Brass and rain, 50mm."
    out = image_prompt(p, cast, "sc_002", "inside a lighthouse lantern room", "NIGHT")
    assert out.startswith("(inside a lighthouse lantern room, night:1.3). (A 67-year-old")
    # no brief: the full description; with a brief: only the brief and the outer garment
    assert "(A 67-year-old woman with deep wrinkles and a grey braid, wearing dark" in out
    assert "(a 27-year-old man with short black hair, in a navy wool sweater:1.2) holds" in out
    full = Cast.model_validate({"characters": [TOBIN]}).characters[0].describe("sc_002")
    assert full == "A 27-year-old man with short black hair, wearing navy sweater, coat off"
    assert "[" not in out


def test_place_alone_and_motion_uses_short_names():
    cast = Cast.model_validate({"characters": [MARA]})
    assert image_prompt("A dark lens.", cast, "sc_002", "in a lantern room") == (
        "(in a lantern room:1.3). A dark lens."
    )
    assert (
        motion_prompt("[MARA] turns away.", cast) == "the old woman with the grey braid turns away."
    )


def test_cast_writer_asks_again_for_missing_wardrobe(breakdown):
    short = {**TOBIN, "wardrobe": TOBIN["wardrobe"][:1]}
    client = FakeClient(
        [
            tool(cast_mod.TOOL_NAME, {"characters": [MARA, short]}),
            tool(cast_mod.TOOL_NAME, {"characters": [MARA, TOBIN]}),
        ]
    )
    out, _ = cast_mod.write_cast(breakdown, None, client)
    assert {c.token for c in out.characters} == {"MARA", "TOBIN"}
    assert "TOBIN has no wardrobe for ['sc_002', 'sc_003']" in json.dumps(
        client.calls[1]["messages"][-1]
    )


def test_scene_prompts_must_use_the_token_of_every_person_in_frame(breakdown):
    cast = Cast.model_validate({"characters": [MARA, TOBIN]})
    ids = [s.id for s in breakdown.shots if s.scene_id == "sc_003"]
    staging = {i: [] for i in ids}
    mara_shot = next(
        s.id for s in breakdown.shots if s.scene_id == "sc_003" and s.character_ids == ["char_mara"]
    )
    staging[mara_shot] = ["Mara: centre of frame, facing the camera."]

    def scene(text):
        return {
            "scene_look": "dawn",
            "setting": "On a remote headland.",
            "avoid": "city",
            "place": "on a remote headland",
            "shots": [
                {"shot_id": i, "image_prompt": text, "motion_prompt": "wind in the grass"}
                for i in ids
            ],
        }

    client = FakeClient(
        [
            tool(prompts.TOOL_NAME, scene("An old woman at the rail at dawn, film still")),
            tool(prompts.TOOL_NAME, scene("[MARA] at the rail at dawn, photorealistic film still")),
        ]
    )
    out, _ = prompts.write_scene(breakdown, "sc_003", staging, None, client, cast)
    assert out.place == "on a remote headland"
    assert f"{mara_shot} image_prompt lacks [MARA]" in json.dumps(client.calls[1]["messages"][-1])
    brief = json.loads(client.calls[0]["messages"][0]["content"][0]["text"])
    assert brief["cast"][0]["token"] == "[MARA]"
    assert "[MARA]" in client.calls[0]["system"]


def test_portrait_comes_from_the_tightest_shot_that_shows_the_face(breakdown):
    staging = {"sh_002_030": ["Mara: in profile"], "sh_002_100": ["Mara: facing the camera"]}
    assert portrait_shot(breakdown, "char_mara", staging) == "sh_002_100"


def test_identity_answer_parsing():
    r = parse_identity(
        'ok {"face": 8, "wardrobe": 3, "place_ok": false, "missing": ["Tobin"], "problems": "x"}'
    )
    assert r == {
        "face": 8.0,
        "wardrobe": 3.0,
        "identity": 3.0,
        "place_ok": False,
        "missing": ["Tobin"],
        "problems": "x",
    }
    assert parse_identity("no json")["identity"] == 0.0


def test_likeness_ignores_the_face_of_a_back_to_camera():
    from mediastudio.film.__main__ import likeness

    v = {"face": 0.0, "wardrobe": 7.0}
    assert likeness(v, ["Mara: right of frame, with her back to the camera."]) == 7.0
    assert likeness(v, ["Mara: centre, facing the camera."]) == 3.5


def test_clip_rank_prefers_the_right_place_over_a_closer_face():
    from mediastudio.film.__main__ import clip_rank

    wrong_place = {"place_ok": False, "likeness": 5.5}
    right_place = {"place_ok": True, "likeness": 3.0}
    assert clip_rank(right_place) > clip_rank(wrong_place)
    assert clip_rank({"place_ok": True, "likeness": 4.0}) > clip_rank(right_place)


def test_outfit_changes_from_a_shot_within_the_scene():
    from mediastudio.film.cast import Character

    c = Character(
        character_id="char_tobin",
        token="TOBIN",
        name="Tobin",
        face="A 26-year-old man with short black hair and a notched eyebrow.",
        brief="a 26-year-old man with short black hair",
        short="the young man",
        wardrobe=[
            {
                "scene_id": "sc_002",
                "wardrobe": "A grey wool overcoat, open.",
                "short": "a grey coat",
            },
            {
                "scene_id": "sc_002",
                "from_shot": "sh_002_120",
                "wardrobe": "A white shirt with rolled sleeves.",
                "short": "a white shirt",
            },
        ],
    )
    assert c.in_shot("sc_002", "sh_002_110").endswith("in a grey coat")
    assert c.in_shot("sc_002", "sh_002_120").endswith("in a white shirt")
    assert c.in_shot("sc_002", "sh_002_140").endswith("in a white shirt")
    assert c.in_shot("sc_002").endswith("in a grey coat")  # no shot: the scene's first outfit
