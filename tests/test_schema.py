import pytest
from pydantic import ValidationError

from mediastudio.breakdown.schema import Breakdown

CTX = {"line_count": 10}


def test_valid_breakdown(valid_breakdown):
    b = Breakdown.model_validate(valid_breakdown, context=CTX)
    assert [s.id for s in b.scenes] == ["sc_001", "sc_002"]
    assert b.shots[0].lens_mm == 35
    assert b.shots[1].lens_mm is None
    assert b.integrity_errors(10) == []


def test_round_trips_through_json(valid_breakdown):
    b = Breakdown.model_validate(valid_breakdown, context=CTX)
    again = Breakdown.model_validate_json(b.model_dump_json(), context=CTX)
    assert again == b


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["shots"][0].update(scene_id="sc_009"), "scene_id references unknown id"),
        (
            lambda d: d["shots"][0].update(character_ids=["char_bob"]),
            "shot sh_001_010: character_ids references unknown id 'char_bob'",
        ),
        (
            lambda d: d["scenes"][0].update(location_id="loc_attic"),
            "location_id references unknown id 'loc_attic'",
        ),
        (
            lambda d: d["scenes"][1].update(prop_ids=["prop_cup"]),
            "prop_ids references unknown id 'prop_cup'",
        ),
        (
            lambda d: d["scenes"][1].update(character_ids=["char_bob"]),
            "scene sc_002: character_ids references unknown id",
        ),
        (lambda d: d["props"][0].update(scenes=["sc_003"]), "prop prop_kettle: scenes references"),
        (
            lambda d: d["characters"][0].update(first_scene="sc_007"),
            "character char_ana: first_scene references unknown id 'sc_007'",
        ),
    ],
)
def test_bad_references_are_rejected(valid_breakdown, mutate, message):
    mutate(valid_breakdown)
    with pytest.raises(ValidationError, match=message):
        Breakdown.model_validate(valid_breakdown, context=CTX)


def test_line_range_past_end_of_script(valid_breakdown):
    valid_breakdown["scenes"][1]["script_line_end"] = 11
    valid_breakdown["shots"][1]["script_line_end"] = 11
    with pytest.raises(ValidationError, match="past the end of the script \\(10 lines\\)"):
        Breakdown.model_validate(valid_breakdown, context=CTX)
    # Without a line count the upper bound cannot be checked.
    Breakdown.model_validate(valid_breakdown)


def test_line_range_reversed(valid_breakdown):
    valid_breakdown["scenes"][0].update(script_line_start=6, script_line_end=1)
    with pytest.raises(ValidationError, match="script_line_start 6 is after script_line_end 1"):
        Breakdown.model_validate(valid_breakdown, context=CTX)


def test_line_numbers_are_one_based(valid_breakdown):
    valid_breakdown["shots"][0]["script_line_start"] = 0
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        Breakdown.model_validate(valid_breakdown, context=CTX)


def test_duplicate_ids_are_rejected(valid_breakdown):
    valid_breakdown["shots"][1]["id"] = "sh_001_010"
    with pytest.raises(ValidationError, match="duplicate id 'sh_001_010'"):
        Breakdown.model_validate(valid_breakdown, context=CTX)


@pytest.mark.parametrize(
    ("group", "bad_id"),
    [
        ("characters", "mara"),
        ("characters", "char_Mara"),
        ("locations", "lighthouse"),
        ("props", "prop-lamp"),
        ("scenes", "sc_1"),
        ("shots", "sh_1_10"),
    ],
)
def test_ids_must_be_slugs(valid_breakdown, group, bad_id):
    valid_breakdown[group][0]["id"] = bad_id
    with pytest.raises(ValidationError, match="should match pattern"):
        Breakdown.model_validate(valid_breakdown, context=CTX)


def test_all_integrity_errors_are_reported_together(valid_breakdown):
    valid_breakdown["shots"][0]["scene_id"] = "sc_009"
    valid_breakdown["shots"][1]["script_line_end"] = 99
    with pytest.raises(ValidationError) as excinfo:
        Breakdown.model_validate(valid_breakdown, context=CTX)
    text = str(excinfo.value)
    assert "sc_009" in text and "past the end" in text


def test_unknown_fields_are_rejected(valid_breakdown):
    valid_breakdown["shots"][0]["mood"] = "cosy"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Breakdown.model_validate(valid_breakdown, context=CTX)


def test_shot_lines_must_sit_inside_its_scene(valid_breakdown):
    valid_breakdown["shots"][0].update(script_line_start=6, script_line_end=8)
    with pytest.raises(ValidationError, match="lines 6-8 are outside scene sc_001 \\(lines 1-6\\)"):
        Breakdown.model_validate(valid_breakdown, context=CTX)
