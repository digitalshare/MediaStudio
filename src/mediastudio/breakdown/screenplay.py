"""Light parser for plain-text / Fountain screenplays.

It does two things: numbers the lines (1-based, exactly as they appear in the file, so
numbers match what an editor or the web viewer shows) and finds scene headings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# INT. / EXT. / INT./EXT. / INT/EXT / I/E / EST., followed by a space or a dot.
_SLUG_RE = re.compile(
    r"^(?P<prefix>INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E|INT|EXT|EST)(?:\.\s*|\s+)(?P<rest>\S.*)$",
    re.IGNORECASE,
)
_SCENE_NUMBER_RE = re.compile(r"\s*#[^#]+#\s*$")


@dataclass(frozen=True)
class Slugline:
    line: int  # 1-based
    text: str
    int_ext: str  # "INT", "EXT" or "INT/EXT"; "" for a forced heading without a prefix
    location: str
    time_of_day: str


@dataclass(frozen=True)
class Screenplay:
    lines: list[str]
    sluglines: list[Slugline] = field(default_factory=list)

    @property
    def line_count(self) -> int:
        return len(self.lines)

    def numbered_text(self) -> str:
        """The script with every line prefixed by its right-aligned number: ``  12| text``."""
        width = max(3, len(str(self.line_count)))
        return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(self.lines, start=1))


def _int_ext(prefix: str) -> str:
    p = re.sub(r"[\s.]", "", prefix).upper()
    if p in {"INT/EXT", "EXT/INT", "I/E"}:
        return "INT/EXT"
    if p == "EST":
        return "EXT"
    return p


def _split_location(rest: str) -> tuple[str, str]:
    """Split ``LIGHTHOUSE - LANTERN ROOM - NIGHT`` into location and time of day."""
    rest = _SCENE_NUMBER_RE.sub("", rest).strip()
    parts = re.split(r"\s+[-–—]+\s+", rest)
    if len(parts) > 1:
        return " - ".join(parts[:-1]).strip(), parts[-1].strip()
    return rest, ""


def detect_slugline(line: str, number: int) -> Slugline | None:
    """Return a Slugline if ``line`` is a scene heading, else None."""
    text = line.strip()
    if not text:
        return None
    # Fountain forced scene heading: a single leading dot (".." or "..." is action).
    if text.startswith(".") and len(text) > 1 and text[1] != ".":
        location, tod = _split_location(text[1:].strip())
        m = _SLUG_RE.match(text[1:].strip())
        if m:
            location, tod = _split_location(m.group("rest"))
            return Slugline(number, text[1:].strip(), _int_ext(m.group("prefix")), location, tod)
        return Slugline(number, text[1:].strip(), "", location, tod)
    m = _SLUG_RE.match(text)
    if not m:
        return None
    location, tod = _split_location(m.group("rest"))
    return Slugline(number, text, _int_ext(m.group("prefix")), location, tod)


def parse_screenplay(text: str) -> Screenplay:
    """Split ``text`` into lines and detect sluglines.

    A scene heading must be preceded by a blank line (or be the first line), as in Fountain,
    so dialogue such as "Int. he said" in the middle of a paragraph is not picked up.
    """
    lines = text.splitlines()
    sluglines: list[Slugline] = []
    for i, line in enumerate(lines):
        if i > 0 and lines[i - 1].strip():
            continue
        slug = detect_slugline(line, i + 1)
        if slug:
            sluglines.append(slug)
    return Screenplay(lines=lines, sluglines=sluglines)
