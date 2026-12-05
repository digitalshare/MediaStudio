from conftest import SAMPLE_SCRIPT

from mediastudio.breakdown.screenplay import detect_slugline, parse_screenplay


def test_lines_are_numbered_from_one(mini_script):
    sp = parse_screenplay(mini_script)
    assert sp.line_count == 10
    numbered = sp.numbered_text().splitlines()
    assert len(numbered) == 10
    assert numbered[0] == "  1| INT. KITCHEN - NIGHT"
    assert numbered[1] == "  2| "
    assert numbered[9] == " 10| Ana carries two cups out into the sun."


def test_numbering_width_grows_with_script_length():
    sp = parse_screenplay("\n".join(f"line {i}" for i in range(1, 1201)))
    numbered = sp.numbered_text().splitlines()
    assert numbered[0] == "   1| line 1"
    assert numbered[-1] == "1200| line 1200"


def test_crlf_and_blank_lines_keep_their_numbers():
    sp = parse_screenplay("EXT. ROAD - DAY\r\n\r\n\r\nA car passes.\r\n")
    assert sp.lines == ["EXT. ROAD - DAY", "", "", "A car passes."]


def test_sluglines_detected(mini_script):
    sp = parse_screenplay(mini_script)
    assert [(s.line, s.int_ext, s.location, s.time_of_day) for s in sp.sluglines] == [
        (1, "INT", "KITCHEN", "NIGHT"),
        (8, "EXT", "GARDEN", "DAY"),
    ]


def test_slugline_variants():
    cases = {
        "INT. LIGHTHOUSE - LANTERN ROOM - NIGHT": ("INT", "LIGHTHOUSE - LANTERN ROOM", "NIGHT"),
        "EXT HARBOR - DAWN": ("EXT", "HARBOR", "DAWN"),
        "INT./EXT. CAR - DAY": ("INT/EXT", "CAR", "DAY"),
        "INT/EXT. CAR - DAY": ("INT/EXT", "CAR", "DAY"),
        "I/E TRUCK CAB - NIGHT": ("INT/EXT", "TRUCK CAB", "NIGHT"),
        "int. cellar": ("INT", "cellar", ""),
        "EXT. PIER - DAY #12#": ("EXT", "PIER", "DAY"),
        ".THE VOID - LATER": ("", "THE VOID", "LATER"),
    }
    for text, expected in cases.items():
        slug = detect_slugline(text, 1)
        assert slug is not None, text
        assert (slug.int_ext, slug.location, slug.time_of_day) == expected, text


def test_non_sluglines():
    for text in [
        "",
        "MARA",
        "Interior decorators arrive.",
        "INTERCUT WITH THE HARBOR",
        "EXTREMELY tired, he sits.",
        "...and then nothing.",
        "FADE IN:",
    ]:
        assert detect_slugline(text, 1) is None, text


def test_slugline_needs_a_blank_line_before_it():
    sp = parse_screenplay("MARA\nInt. she said, flatly.\n\nINT. ROOM - DAY\n")
    assert [s.line for s in sp.sluglines] == [4]


def test_sample_script_sluglines():
    sp = parse_screenplay(SAMPLE_SCRIPT.read_text(encoding="utf-8"))
    assert [(s.int_ext, s.time_of_day) for s in sp.sluglines] == [
        ("EXT", "DUSK"),
        ("INT", "NIGHT"),
        ("EXT", "DAWN"),
    ]
    for slug in sp.sluglines:
        assert sp.lines[slug.line - 1] == slug.text
