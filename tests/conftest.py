from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCRIPT = REPO_ROOT / "samples" / "the_lamp_keeper.fountain"

MINI_SCRIPT = """\
INT. KITCHEN - NIGHT

ANA (30s) fills a KETTLE at the sink.

ANA
Tea?

EXT. GARDEN - DAY

Ana carries two cups out into the sun.
"""

VALID_BREAKDOWN: dict[str, Any] = {
    "title": "Tea",
    "logline": "Ana makes tea and takes it outside.",
    "characters": [
        {"id": "char_ana", "name": "ANA", "description": "30s.", "first_scene": "sc_001"}
    ],
    "locations": [
        {
            "id": "loc_kitchen",
            "name": "Kitchen",
            "int_ext": "INT",
            "description": "A kitchen at night.",
            "set_notes": "Sink under a window.",
        },
        {
            "id": "loc_garden",
            "name": "Garden",
            "int_ext": "EXT",
            "description": "A sunny garden.",
            "set_notes": "Open lawn, daylight.",
        },
    ],
    "props": [
        {"id": "prop_kettle", "name": "Kettle", "description": "A kettle.", "scenes": ["sc_001"]}
    ],
    "scenes": [
        {
            "id": "sc_001",
            "number": 1,
            "slugline": "INT. KITCHEN - NIGHT",
            "location_id": "loc_kitchen",
            "time_of_day": "NIGHT",
            "summary": "Ana fills the kettle and offers tea.",
            "character_ids": ["char_ana"],
            "prop_ids": ["prop_kettle"],
            "script_line_start": 1,
            "script_line_end": 6,
        },
        {
            "id": "sc_002",
            "number": 2,
            "slugline": "EXT. GARDEN - DAY",
            "location_id": "loc_garden",
            "time_of_day": "DAY",
            "summary": "Ana carries two cups outside.",
            "character_ids": ["char_ana"],
            "prop_ids": [],
            "script_line_start": 8,
            "script_line_end": 10,
        },
    ],
    "shots": [
        {
            "id": "sh_001_010",
            "scene_id": "sc_001",
            "number": 10,
            "shot_size": "MS",
            "camera_angle": "eye level",
            "camera_move": "static",
            "lens_mm": 35,
            "description": "Ana fills the kettle at the sink.",
            "character_ids": ["char_ana"],
            "duration_s": 4,
            "script_line_start": 3,
            "script_line_end": 3,
        },
        {
            "id": "sh_002_010",
            "scene_id": "sc_002",
            "number": 10,
            "shot_size": "WS",
            "camera_angle": "eye level",
            "camera_move": "track",
            "description": "Ana walks into the garden with two cups.",
            "character_ids": ["char_ana"],
            "duration_s": 5,
            "script_line_start": 10,
            "script_line_end": 10,
        },
    ],
}


@pytest.fixture
def valid_breakdown() -> dict[str, Any]:
    return copy.deepcopy(VALID_BREAKDOWN)


@pytest.fixture
def mini_script() -> str:
    return MINI_SCRIPT
