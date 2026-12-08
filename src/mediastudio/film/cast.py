"""The cast bible: one fixed description per character, and a reference portrait.

Image models invent a new face for every shot. The film gets the same people in every shot by
(1) writing each character's face and clothes once and pasting that text, word for word and
weighted, wherever the shot prompt names them with a token such as [MARA], and (2) checking
every look frame against the character's reference portrait (see ``critic.Critic.identity``).
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from ..breakdown.schema import Breakdown

TOOL_NAME = "record_cast"
PERSON_WEIGHT = 1.2
PLACE_WEIGHT = 1.3

SYSTEM_PROMPT = """\
You are the casting director and costume designer of a short film. Image models will draw \
every shot separately and know nothing of the others, so they need one fixed description of \
each character, pasted word for word into every shot. Write it for every character.

face (25 to 45 words): begin with age and sex, as in "A 67-year-old woman", then visible \
signs of that age (image models drift everyone towards 30 to 45: an older person needs deep \
wrinkles, weathered skin and grey or white hair named outright), face shape, eyes, hair colour, \
length and style, build, one distinctive feature. Concrete visual words only; no personality, \
no name.

brief (8 to 16 words): the same person in a few words for shot prompts, where a long \
description would drown the rest of the shot: age and sex, hair, the one most recognisable \
feature. Example: "a 67-year-old woman with a long iron-grey braid and a deeply lined face".

short (4 to 8 words): how a video model should refer to them, for example "the old woman with \
the grey braid".

wardrobe: for every scene the character is in, 12 to 30 words naming each garment with its \
colour and material, the same garments in every scene unless the script changes them. Follow \
the script's details (an oilskin jacket stays an oilskin jacket). With it, "short": the outer \
garment in 3 to 8 words, for example "a long dark brown oilskin jacket".

Name garments in plain civilian words. Image models read some words as costume: "navy", \
"serge", "brass buttons", "naval" or "officer" paint a ship's uniform with gold braid, so use \
them only for a character who wears a uniform.

If a character changes clothes during a scene (takes a coat off, puts one on), give that \
scene two outfits: the first as before, and a second with "from_shot" set to the id of the \
first shot that shows the change. Leave from_shot empty otherwise.

token: the character's name in capitals, letters only."""


class Outfit(BaseModel):
    scene_id: str
    wardrobe: str = Field(min_length=10, max_length=300)
    short: str = Field(default="", max_length=80)
    from_shot: str = Field(
        default="", description="first shot of the scene in this outfit; empty from the start"
    )


class Character(BaseModel):
    character_id: str
    token: str = Field(pattern=r"^[A-Z]+$")
    name: str
    face: str = Field(min_length=20, max_length=400)
    brief: str = Field(default="", max_length=140)
    short: str = Field(min_length=4, max_length=80)
    wardrobe: list[Outfit]
    portrait: str | None = None

    def outfit(self, scene_id: str | None, shot_id: str = "") -> str:
        o = self._outfit(scene_id, shot_id)
        return o.wardrobe if o else ""

    def _outfit(self, scene_id: str | None, shot_id: str = "") -> Outfit | None:
        """The outfit worn in this scene and shot. Shot ids sort in film order, so the outfit
        with the latest ``from_shot`` not after ``shot_id`` is the one worn."""
        here = [o for o in self.wardrobe if o.scene_id == scene_id]
        if not here:
            return self.wardrobe[0] if self.wardrobe else None
        started = [o for o in here if not o.from_shot or (shot_id and o.from_shot <= shot_id)]
        return max(started or here[:1], key=lambda o: o.from_shot)

    def in_shot(self, scene_id: str | None, shot_id: str = "") -> str:
        """The few words a shot prompt gets: who they are and their outer garment."""
        o = self._outfit(scene_id, shot_id)
        if not self.brief:
            return self.describe(scene_id, shot_id)
        return (
            f"{self.brief.rstrip('. ')}, in {o.short.rstrip('. ')}" if o and o.short else self.brief
        )

    def describe(self, scene_id: str | None, shot_id: str = "") -> str:
        """The full description, for portraits and the critic."""
        wear = self.outfit(scene_id, shot_id)
        if not wear:
            return self.face
        return f"{self.face.rstrip('. ')}, wearing {wear[0].lower()}{wear[1:].rstrip('. ')}"


class Cast(BaseModel):
    """Record the fixed description of every character."""

    characters: list[Character]

    def by_token(self) -> dict[str, Character]:
        return {c.token: c for c in self.characters}

    def by_id(self) -> dict[str, Character]:
        return {c.character_id: c for c in self.characters}


TOKEN = re.compile(r"\[([A-Z]+)\]")


def image_prompt(
    prompt: str,
    cast: Cast,
    scene_id: str,
    place: str = "",
    time_of_day: str = "",
    shot_id: str = "",
) -> str:
    """Put the weighted place (and time of day) first, then the prompt with each token
    replaced by the character's brief, weighted.

    Measured on the sample film: with the place after the people, or at the end, the image
    model reads the previs shapes as streets, houses and workshops in daylight; with long
    weighted character descriptions it paints portraits and ignores the shot."""
    chars = cast.by_token()

    def sub(m: re.Match) -> str:
        c = chars.get(m.group(1))
        return f"({c.in_shot(scene_id, shot_id)}:{PERSON_WEIGHT})" if c else m.group(0)

    body = TOKEN.sub(sub, prompt)
    if not place:
        return body
    when = f", {time_of_day.lower()}" if time_of_day else ""
    return f"({place.rstrip('. ')}{when}:{PLACE_WEIGHT}). {body}"


def motion_prompt(prompt: str, cast: Cast) -> str:
    chars = cast.by_token()
    return TOKEN.sub(
        lambda m: chars[m.group(1)].short if m.group(1) in chars else m.group(0), prompt
    )


def brief(breakdown: Breakdown, script: str | None) -> dict[str, Any]:
    return {
        "film": {"title": breakdown.title, "logline": breakdown.logline},
        "script": script,
        "characters": [c.model_dump() for c in breakdown.characters],
        "scenes": [
            {
                "id": s.id,
                "slugline": s.slugline,
                "summary": s.summary,
                "characters": s.character_ids,
            }
            for s in breakdown.scenes
        ],
        "shots": [
            {"id": s.id, "scene_id": s.scene_id, "description": s.description}
            for s in breakdown.shots
        ],
    }


def write_cast(breakdown: Breakdown, script: str | None, client: Any) -> tuple[Cast, dict]:
    from .prompts import ask_tool

    want = {c.id for c in breakdown.characters}

    def check(out: Cast) -> str:
        got = {c.character_id for c in out.characters}
        missing = want - got
        problems = [f"missing characters: {sorted(missing)}"] if missing else []
        for c in out.characters:
            need = {s.id for s in breakdown.scenes if c.character_id in s.character_ids}
            have = {o.scene_id for o in c.wardrobe}
            if need - have:
                problems.append(f"{c.token} has no wardrobe for {sorted(need - have)}")
        return "; ".join(problems)

    return ask_tool(client, SYSTEM_PROMPT, brief(breakdown, script), Cast, TOOL_NAME, check)


def portrait_shot(
    breakdown: Breakdown, character_id: str, staging: dict[str, list[str]] | None = None
) -> str | None:
    """The tightest single-person shot of this character that shows the face: its previs key
    becomes the portrait's layout."""
    order = ["ECU", "CU", "MCU", "MS"]
    best = None
    for s in breakdown.shots:
        if s.character_ids != [character_id] or s.shot_size not in order:
            continue
        seen = " ".join((staging or {}).get(s.id, [])).lower()
        rank = order.index(s.shot_size) * 2 + ("back" in seen or "profile" in seen)
        if best is None or rank < best[0]:
            best = (rank, s.id)
    return best[1] if best else None
