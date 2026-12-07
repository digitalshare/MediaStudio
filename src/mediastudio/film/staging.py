"""Say in words who is where in a shot's frame, from the framing measurements.

Image models keep the layout of a previs frame but cannot tell which grey stand-in is whom, or
whether a stand-in faces the lens. These lines tell them.
"""

from __future__ import annotations

from ..breakdown.schema import Breakdown
from ..sets.framing import ShotReview


def _third(x: float) -> str:
    return "left of frame" if x < 0.38 else "right of frame" if x > 0.62 else "centre of frame"


def _facing(turned: float) -> str:
    if turned < 50:
        return "facing the camera"
    if turned < 130:
        return "in profile"
    return "with their back to the camera"


def describe(review: ShotReview, breakdown: Breakdown) -> list[str]:
    names = {c.id: c.name.title() for c in breakdown.characters}
    seen = [s for s in review.seen if s.in_frame or (s.screen and s.distance_m < 2.0)]
    if not seen:
        return ["No people in frame."]
    nearest = min(s.distance_m for s in seen)
    lines = []
    for s in sorted(seen, key=lambda s: s.distance_m):
        name = names.get(s.character_id, s.character_id)
        if not s.in_frame:
            lines.append(
                f"{name}: a shoulder and the back of the head fill the near edge of frame."
            )
            continue
        depth = (
            "in the foreground, close to the lens"
            if s.distance_m < 1.5 or (len(seen) > 1 and s.distance_m == nearest)
            else "far in the background"
            if s.scale is not None and s.scale < 0.25
            else "in the middle ground"
        )
        size = (
            "a tiny figure"
            if s.scale is not None and s.scale < 0.25
            else "seen full length"
            if s.scale is not None and s.scale < 1.1
            else "seen from the waist up"
            if s.scale is not None and s.scale < 2.6
            else "head and shoulders"
            if s.scale is not None and s.scale < 4.5
            else "face filling the frame"
        )
        lines.append(f"{name}: {_third(s.screen[0])}, {depth}, {size}, {_facing(s.turned_deg)}.")
    return lines
