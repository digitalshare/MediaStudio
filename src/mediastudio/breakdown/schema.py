"""Pydantic models for a script breakdown.

IDs are stable slugs (``char_mara``, ``loc_lighthouse_gallery``, ``prop_oil_lamp``,
``sc_001``, ``sh_001_010``). Line numbers are 1-based lines of the input script, inclusive
on both ends, so a UI can show a shot next to the lines it came from.

Cross-reference and line-range checks run in ``Breakdown``'s model validator. The script
length is not part of the model, so pass it as validation context::

    Breakdown.model_validate(data, context={"line_count": 73})

Without a ``line_count`` the upper bound of line ranges is not checked. A shot's line range
must also sit inside its scene's line range.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

CharacterId = Annotated[str, Field(pattern=r"^char_[a-z0-9]+(?:_[a-z0-9]+)*$")]
LocationId = Annotated[str, Field(pattern=r"^loc_[a-z0-9]+(?:_[a-z0-9]+)*$")]
PropId = Annotated[str, Field(pattern=r"^prop_[a-z0-9]+(?:_[a-z0-9]+)*$")]
SceneId = Annotated[str, Field(pattern=r"^sc_\d{3}$")]
ShotId = Annotated[str, Field(pattern=r"^sh_\d{3}_\d{3}$")]
LineNo = Annotated[int, Field(ge=1, description="1-based line number in the input script.")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Character(_Model):
    id: CharacterId = Field(description="Stable slug, e.g. char_mara.")
    name: str = Field(description="Name as written in the script.")
    description: str = Field(description="Age, look, wardrobe and manner, only as on the page.")
    first_scene: SceneId = Field(description="Id of the first scene the character appears in.")


class Location(_Model):
    id: LocationId = Field(description="Stable slug, e.g. loc_lighthouse_gallery.")
    name: str
    int_ext: Literal["INT", "EXT", "INT/EXT"]
    description: str = Field(description="What the place is and how it feels, from the script.")
    set_notes: str = Field(
        description=(
            "Notes for building the 3D set: geometry, scale, materials, key set pieces, "
            "light sources, weather. Only what the script states or directly implies."
        )
    )


class Prop(_Model):
    id: PropId = Field(description="Stable slug, e.g. prop_oil_lamp.")
    name: str
    description: str
    scenes: list[SceneId] = Field(description="Ids of the scenes the prop appears in.")


class Scene(_Model):
    id: SceneId = Field(description="sc_ plus the zero-padded scene number, e.g. sc_001.")
    number: int = Field(ge=1)
    slugline: str = Field(description="Scene heading exactly as written in the script.")
    location_id: LocationId
    time_of_day: str = Field(description="E.g. DAY, NIGHT, DUSK, DAWN, CONTINUOUS.")
    summary: str
    character_ids: list[CharacterId]
    prop_ids: list[PropId]
    script_line_start: LineNo = Field(description="Line of the slugline.")
    script_line_end: LineNo = Field(description="Last line of the scene, inclusive.")


class Shot(_Model):
    id: ShotId = Field(description="sh_<scene number>_<shot number>, e.g. sh_001_010.")
    scene_id: SceneId
    number: int = Field(ge=1, description="Shot number within the scene: 10, 20, 30, ...")
    shot_size: str = Field(description="EWS, WS, FS, MS, MCU, CU, ECU, OTS, POV, INSERT, ...")
    camera_angle: str = Field(description="E.g. eye level, low angle, high angle, overhead.")
    camera_move: str = Field(description="E.g. static, pan, tilt, dolly in, track, handheld.")
    lens_mm: float | None = Field(default=None, gt=0, description="Suggested focal length.")
    description: str = Field(description="What the camera sees in this shot.")
    character_ids: list[CharacterId]
    duration_s: float = Field(gt=0, description="Estimated screen duration in seconds.")
    script_line_start: LineNo
    script_line_end: LineNo = Field(description="Last script line covered, inclusive.")


class Breakdown(_Model):
    title: str
    logline: str = Field(description="One or two sentences.")
    characters: list[Character]
    locations: list[Location]
    props: list[Prop]
    scenes: list[Scene]
    shots: list[Shot]

    def integrity_errors(self, line_count: int | None = None) -> list[str]:
        """Return every broken reference, duplicate id and bad line range as a message."""
        errors: list[str] = []

        groups = {
            "characters": self.characters,
            "locations": self.locations,
            "props": self.props,
            "scenes": self.scenes,
            "shots": self.shots,
        }
        for group, items in groups.items():
            for item_id, n in Counter(item.id for item in items).items():
                if n > 1:
                    errors.append(f"{group}: duplicate id '{item_id}' ({n} times)")

        char_ids = {c.id for c in self.characters}
        loc_ids = {loc.id for loc in self.locations}
        prop_ids = {p.id for p in self.props}
        scene_ids = {s.id for s in self.scenes}

        def check_refs(owner: str, field: str, refs: list[str], known: set[str]) -> None:
            for ref in refs:
                if ref not in known:
                    errors.append(f"{owner}: {field} references unknown id '{ref}'")

        def check_lines(owner: str, start: int, end: int) -> None:
            if start > end:
                errors.append(f"{owner}: script_line_start {start} is after script_line_end {end}")
            if line_count is not None and end > line_count:
                errors.append(
                    f"{owner}: script_line_end {end} is past the end of the script "
                    f"({line_count} lines)"
                )

        for c in self.characters:
            check_refs(f"character {c.id}", "first_scene", [c.first_scene], scene_ids)
        for p in self.props:
            check_refs(f"prop {p.id}", "scenes", p.scenes, scene_ids)
        for s in self.scenes:
            owner = f"scene {s.id}"
            check_refs(owner, "location_id", [s.location_id], loc_ids)
            check_refs(owner, "character_ids", s.character_ids, char_ids)
            check_refs(owner, "prop_ids", s.prop_ids, prop_ids)
            check_lines(owner, s.script_line_start, s.script_line_end)
        scenes_by_id = {s.id: s for s in self.scenes}
        for sh in self.shots:
            owner = f"shot {sh.id}"
            check_refs(owner, "scene_id", [sh.scene_id], scene_ids)
            check_refs(owner, "character_ids", sh.character_ids, char_ids)
            check_lines(owner, sh.script_line_start, sh.script_line_end)
            scene = scenes_by_id.get(sh.scene_id)
            if scene and not (
                scene.script_line_start <= sh.script_line_start
                and sh.script_line_end <= scene.script_line_end
            ):
                errors.append(
                    f"{owner}: lines {sh.script_line_start}-{sh.script_line_end} are outside "
                    f"scene {scene.id} (lines {scene.script_line_start}-{scene.script_line_end})"
                )

        return errors

    @model_validator(mode="after")
    def _check_integrity(self, info: ValidationInfo) -> Breakdown:
        line_count = (info.context or {}).get("line_count")
        errors = self.integrity_errors(line_count)
        if errors:
            raise ValueError("; ".join(errors))
        return self
