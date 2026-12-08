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
PERSON_WEIGHT = 1.4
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

short (4 to 8 words): how a video model should refer to them, for example "the old woman with \
the grey braid".

wardrobe: for every scene the character is in, 12 to 30 words naming each garment with its \
colour and material, the same garments in every scene unless the script changes them. Follow \
the script's details (an oilskin jacket stays an oilskin jacket).

token: the character's name in capitals, letters only."""


class Outfit(BaseModel):
    scene_id: str
    wardrobe: str = Field(min_length=10, max_length=300)


class Character(BaseModel):
    character_id: str
    token: str = Field(pattern=r"^[A-Z]+$")
    name: str
    face: str = Field(min_length=20, max_length=400)
    short: str = Field(min_length=4, max_length=80)
    wardrobe: list[Outfit]
    portrait: str | None = None

    def outfit(self, scene_id: str | None) -> str:
        for o in self.wardrobe:
            if o.scene_id == scene_id:
                return o.wardrobe
        return self.wardrobe[0].wardrobe if self.wardrobe else ""

    def describe(self, scene_id: str | None) -> str:
        wear = self.outfit(scene_id)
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


def image_prompt(prompt: str, cast: Cast, scene_id: str, place: str = "") -> str:
    """Replace tokens with the weighted fixed descriptions and put the weighted place right
    after the people, ahead of everything else the prompt says."""
    chars = cast.by_token()
    last = None
    for m in TOKEN.finditer(prompt):
        if m.group(1) in chars:
            last = m
    if place:
        tag = f"({place.rstrip('. ')}:{PLACE_WEIGHT})."
        if last is None:
            prompt = f"{tag} {prompt}"
        else:
            end = re.search(r"[.;](\s|$)", prompt[last.end() :])
            cut = last.end() + end.end() if end else len(prompt)
            prompt = f"{prompt[:cut].rstrip()} {tag} {prompt[cut:].lstrip()}".strip()

    def sub(m: re.Match) -> str:
        c = chars.get(m.group(1))
        return f"({c.describe(scene_id)}:{PERSON_WEIGHT})" if c else m.group(0)

    return TOKEN.sub(sub, prompt)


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
