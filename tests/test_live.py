"""Live test: calls Amazon Bedrock. Deselected by default; run with `uv run pytest -m live`."""

import pytest
from conftest import SAMPLE_SCRIPT

from mediastudio.breakdown import parse_screenplay, run_breakdown


@pytest.mark.live
def test_sample_breakdown_against_bedrock():
    script = SAMPLE_SCRIPT.read_text(encoding="utf-8")
    screenplay = parse_screenplay(script)

    result = run_breakdown(script)
    b = result.breakdown

    # run_breakdown already validated references and line ranges; check coverage here.
    assert len(b.scenes) == len(screenplay.sluglines) == 3
    assert [s.script_line_start for s in b.scenes] == [s.line for s in screenplay.sluglines]
    assert {c.name.upper() for c in b.characters} == {"MARA", "TOBIN"}
    assert {loc.int_ext for loc in b.locations} == {"INT", "EXT"}
    assert b.props
    assert {shot.scene_id for shot in b.shots} == {s.id for s in b.scenes}
    assert result.usage["outputTokens"] > 0
