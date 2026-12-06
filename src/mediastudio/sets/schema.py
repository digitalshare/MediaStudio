"""The set description: what the model writes and the builder turns into a 3D scene.

Conventions the model is told and the builder follows:
- metres; X east, Y north, Z up; the origin is the set's main feature.
- every ``position`` is the centre of the object's base, and its z is the height above the ground
  at that x, y (so things stack by height and nothing needs the terrain's absolute height).
- every shape is described by the box it fills: ``size`` is [x, y, z] extents.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Color = tuple[float, float, float]
Pos = Annotated[float, Field(ge=-600, le=600)]
SetId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=60)]
Size = Annotated[float, Field(gt=0, le=600)]

MAX_ELEMENTS = 160


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Material(_Model):
    color: Color = Field((0.5, 0.5, 0.5), description="Linear RGB, each 0..1.")
    roughness: float = Field(0.8, ge=0, le=1)
    metallic: float = Field(0.0, ge=0, le=1)
    emission: float = Field(0.0, ge=0, le=200, description="Glow strength; 0 = not glowing.")
    glass: bool = Field(False, description="Transparent glass.")


class Shape(_Model):
    shape: Literal["box", "cylinder", "sphere"] = Field(
        description="cylinder is vertical; sphere is an ellipsoid filling the size box."
    )
    size: tuple[Size, Size, Size] = Field(description="[x, y, z] extents in metres.")
    top_scale: float = Field(
        1.0, ge=0, le=3, description="Cylinder only: top radius / base radius. 0 = cone."
    )
    hollow: float = Field(
        0.0,
        ge=0,
        le=5,
        description="Box or cylinder only: wall thickness in metres. >0 makes walls with no "
        "floor or ceiling (a room or a tube). 0 = solid.",
    )
    rotation_deg: Vec3 = Field((0, 0, 0), description="Rotation about X, Y, Z in degrees.")
    material: Material = Field(default_factory=Material)


class Part(Shape):
    kind: Literal["part"] = "part"
    id: SetId
    name: str = Field(max_length=80)
    position: tuple[Pos, Pos, Pos] = Field(description="Base centre; z = height above ground.")
    prop_id: str | None = Field(None, description="Breakdown prop this part is, if any.")


class Ring(_Model):
    """Copies of one shape evenly around a circle: rail posts, glazing bars, columns."""

    kind: Literal["ring"] = "ring"
    id: SetId
    name: str = Field(max_length=80)
    center: tuple[Pos, Pos, Pos] = Field(description="Circle centre; z = height above ground.")
    radius: Size
    count: int = Field(ge=2, le=200)
    item: Shape = Field(description="The repeated shape; it is turned to face outward.")


class Row(_Model):
    """Copies of one shape along a ground polyline: fence posts, bollards, stones."""

    kind: Literal["row"] = "row"
    id: SetId
    name: str = Field(max_length=80)
    points: list[Vec2] = Field(min_length=2, max_length=40)
    spacing: Size
    item: Shape


class Scatter(_Model):
    """Irregular blobs dropped on the ground inside a circle: rocks, boulders, bushes."""

    kind: Literal["scatter"] = "scatter"
    id: SetId
    name: str = Field(max_length=80)
    center: Vec2
    radius: Size
    count: int = Field(ge=1, le=300)
    size_min: Size
    size_max: Size
    material: Material = Field(default_factory=Material)
    seed: int = 0


class Light(_Model):
    """A practical light source in the set: a lamp flame, a stove glow, a window."""

    kind: Literal["light"] = "light"
    id: SetId
    name: str = Field(max_length=80)
    position: tuple[Pos, Pos, Pos] = Field(description="z = height above ground.")
    color: Color = (1.0, 0.6, 0.3)
    power_w: float = Field(100, gt=0, le=20000)
    prop_id: str | None = None


Element = Annotated[Part | Ring | Row | Scatter | Light, Field(discriminator="kind")]


class Hill(_Model):
    center: Vec2
    radius: Size
    height: float = Field(ge=-60, le=120, description="Negative makes a hollow.")


class Coast(_Model):
    """The land ends in a drop on one side of the set."""

    side: Literal["north", "east", "south", "west"]
    distance: float = Field(gt=0, le=500, description="Metres from the origin to the edge.")
    drop: float = Field(gt=0, le=200, description="How far the ground falls beyond the edge.")
    rock_color: Color = (0.05, 0.05, 0.055)


class GroundPath(_Model):
    """A strip painted on the terrain: a track, road or worn path."""

    name: str = Field(max_length=80)
    points: list[Vec2] = Field(min_length=2, max_length=40)
    width: Size
    color: Color


class Terrain(_Model):
    size: tuple[Size, Size] = Field(description="[x, y] extent in metres, centred on the origin.")
    color: Color = (0.15, 0.2, 0.08)
    color_variation: Color = Field((0.25, 0.22, 0.1), description="Second colour mixed in patches.")
    roughness_m: float = Field(0.4, ge=0, le=10, description="Height of small bumps.")
    rise_toward_deg: float | None = Field(
        None, description="Compass bearing the ground climbs toward (0 = north, 90 = east)."
    )
    rise_m: float = Field(0, ge=0, le=200, description="Total climb across the terrain.")
    hills: list[Hill] = Field(default_factory=list, max_length=12)
    coasts: list[Coast] = Field(default_factory=list, max_length=4)
    paths: list[GroundPath] = Field(default_factory=list, max_length=8)


class Water(_Model):
    level: float = Field(description="Water surface height relative to the ground at the origin.")
    color: Color = (0.1, 0.12, 0.14)


class Camera(_Model):
    position: tuple[Pos, Pos, Pos] = Field(description="z = height above ground at that x, y.")
    look_at: tuple[Pos, Pos, Pos] = Field(description="z = height above ground at that x, y.")
    lens_mm: float = Field(ge=8, le=400)


class Mark(_Model):
    """Where a character stands for a shot."""

    character_id: str
    position: Vec2
    height: float = Field(0, ge=-50, le=200, description="Feet height above the ground there.")
    facing_deg: float = Field(0, description="Compass bearing the character faces.")


class ShotSetup(_Model):
    shot_id: str
    camera: Camera
    marks: list[Mark] = Field(default_factory=list, max_length=12)


class SetSpec(_Model):
    location_id: str
    name: str
    interior: bool = Field(description="True for an enclosed set lit by its own practicals.")
    summary: str = Field(max_length=600, description="What was built and the main design choices.")
    terrain: Terrain | None = Field(None, description="Omit for an interior; the floor is z = 0.")
    water: Water | None = None
    elements: list[Element] = Field(min_length=1, max_length=MAX_ELEMENTS)
    shots: list[ShotSetup]

    def integrity_errors(
        self,
        shot_ids: set[str] | None = None,
        character_ids: set[str] | None = None,
        prop_ids: set[str] | None = None,
    ) -> list[str]:
        """Problems pydantic's field checks cannot see. Empty list = sound."""
        errors: list[str] = []
        seen: set[str] = set()
        for i, el in enumerate(self.elements):
            if el.id in seen:
                errors.append(f"elements.{i}.id: duplicate id '{el.id}'")
            seen.add(el.id)
            prop = getattr(el, "prop_id", None)
            if prop and prop_ids is not None and prop not in prop_ids:
                errors.append(f"elements.{i}.prop_id: unknown prop '{prop}'")
            shape = el if isinstance(el, Part) else getattr(el, "item", None)
            if shape is not None and shape.hollow and shape.shape == "sphere":
                errors.append(f"elements.{i}: hollow applies to box and cylinder only")
            if shape is not None and shape.hollow * 2 >= min(shape.size[0], shape.size[1]):
                errors.append(f"elements.{i}: hollow wall is thicker than the shape")
        done: set[str] = set()
        for i, shot in enumerate(self.shots):
            if shot.shot_id in done:
                errors.append(f"shots.{i}.shot_id: duplicate '{shot.shot_id}'")
            done.add(shot.shot_id)
            if shot_ids is not None and shot.shot_id not in shot_ids:
                errors.append(f"shots.{i}.shot_id: '{shot.shot_id}' is not a shot at this location")
            c = shot.camera
            if sum((a - b) ** 2 for a, b in zip(c.position, c.look_at, strict=True)) < 0.01:
                errors.append(f"shots.{i}.camera: position and look_at are the same point")
            for j, mark in enumerate(shot.marks):
                if character_ids is not None and mark.character_id not in character_ids:
                    errors.append(f"shots.{i}.marks.{j}: unknown character '{mark.character_id}'")
        if shot_ids is not None:
            for missing in sorted(shot_ids - done):
                errors.append(f"shots: no camera set-up for shot '{missing}'")
        if self.interior and self.terrain is not None:
            errors.append("terrain: an interior set must not have terrain")
        if self.water is not None and self.terrain is None:
            errors.append("water: water needs terrain")
        return errors

    @model_validator(mode="after")
    def _check(self, info) -> SetSpec:
        ctx = info.context or {}
        errors = self.integrity_errors(
            ctx.get("shot_ids"), ctx.get("character_ids"), ctx.get("prop_ids")
        )
        if errors:
            raise ValueError("; ".join(errors))
        return self
