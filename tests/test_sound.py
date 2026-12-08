from __future__ import annotations

from pathlib import Path

import pytest

from mediastudio.breakdown.schema import Breakdown
from mediastudio.film import finish, listen, sound

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture(scope="module")
def breakdown() -> Breakdown:
    return Breakdown.model_validate_json((SAMPLES / "the_lamp_keeper.breakdown.json").read_text())


@pytest.fixture(scope="module")
def script() -> str:
    return (SAMPLES / "the_lamp_keeper.fountain").read_text()


def test_every_spoken_line_is_found_once_with_its_direction(breakdown, script):
    lines = sound.dialogue(breakdown, script)
    assert [(ln.shot_id, ln.character_id) for ln in lines][:3] == [
        ("sh_001_040", "char_tobin"),
        ("sh_002_040", "char_tobin"),
        ("sh_002_050", "char_mara"),
    ]
    assert len(lines) == 8
    assert lines[0].direction == "shouting up"
    assert lines[1].text.endswith("This station is …")
    assert len({ln.text for ln in lines}) == 8


def test_lines_start_in_their_shot_and_never_overlap(breakdown, script):
    lines = sound.dialogue(breakdown, script)
    for ln in lines:
        ln.seconds = 4.0
    starts = sound.timeline(breakdown, lines)
    assert starts["sh_001_010"] == sound.TITLE_S
    assert starts["_end"] == sound.TITLE_S + sum(s.duration_s for s in breakdown.shots)
    for a, b in zip(lines, lines[1:], strict=False):
        assert b.start >= a.start + a.seconds
    assert lines[0].start == pytest.approx(starts["sh_001_040"] + 0.3)


def test_beds_follow_the_slugline():
    assert sound.bed_for("INT. LIGHTHOUSE - LANTERN ROOM - NIGHT") == "rain_inside"
    assert sound.bed_for("EXT. SALTMARSH HEADLAND - DAWN") == "calm_sea"
    assert sound.bed_for("EXT. SALTMARSH HEADLAND - DUSK") == "gale"
    assert sound.default_voice("A 67-year-old woman with a braid") == "Amy"


def test_transcribe_words_are_compared_the_way_the_script_spells_them():
    assert listen.words("41 years, the 1st, Harbour") == listen.words(
        "Forty-one years, the first, Harbor"
    )
    transcript = {
        "results": {
            "items": [
                {"type": "pronunciation", "start_time": "10.2", "alternatives": [{"content": w}]}
                for w in ["Show", "me", "where", "it's", "seized"]
            ]
        }
    }
    [r] = listen.heard(
        [{"text": "Show me where it seized.", "start": 10.0, "seconds": 1.5}], transcript
    )
    assert r["match"] == 0.8 and r["heard"].startswith("Show me")


def test_finishing_job_has_a_download_a_ladder_and_posters():
    s = finish.job_settings("s3://b/film/run/film_sound.mp4", "s3://b/film/run/finished/")
    groups = {g["Name"]: g for g in s["OutputGroups"]}
    assert set(groups) == {"File", "HLS", "Posters"}
    heights = [o["VideoDescription"]["Height"] for o in groups["HLS"]["Outputs"]]
    assert heights == [720, 540, 360]
    for g in ("File", "HLS"):
        for o in groups[g]["Outputs"]:
            h264 = o["VideoDescription"]["CodecSettings"]["H264Settings"]
            assert h264["RateControlMode"] == "QVBR" and "Bitrate" not in h264
            assert h264["GopSize"] == 2 and h264["CodecProfile"] == "HIGH"
            norm = o["AudioDescriptions"][0]["AudioNormalizationSettings"]
            assert norm["TargetLkfs"] == finish.TARGET_LKFS
    assert groups["HLS"]["OutputGroupSettings"]["HlsGroupSettings"]["SegmentLength"] % 2 == 0
