"""Build a SetSpec in Blender and render a preview frame for every shot.

Needs Blender's Python module (``bpy``, Python 3.11) and Pillow, which the rest of the package does
not: run it from an environment that has them.

usage: python -m mediastudio.sets.blender <set.json> --breakdown <breakdown.json> -o <dir>
           [--res 640x360] [--samples 48] [--shots id,id] [--no-blend]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..breakdown.schema import Breakdown
from .geometry import Mesh, bounds, build_meshes
from .schema import SetSpec

# sky horizon / zenith colour, sky strength, key light colour, strength and direction it comes from
LIGHTING = {
    "DUSK": (
        (1.0, 0.42, 0.16),
        (0.05, 0.09, 0.22),
        0.55,
        (1.0, 0.5, 0.25),
        2.2,
        (-0.93, -0.25, 0.10),
        0.0,
    ),
    "DAWN": (
        (1.0, 0.72, 0.42),
        (0.16, 0.24, 0.42),
        0.7,
        (1.0, 0.8, 0.55),
        2.0,
        (0.9, -0.3, 0.14),
        0.0,
    ),
    "NIGHT": (
        (0.03, 0.05, 0.10),
        (0.004, 0.007, 0.02),
        0.7,
        (0.55, 0.65, 1.0),
        0.12,
        (0.5, -0.4, 0.75),
        1.5,
    ),
    "DAY": (
        (0.75, 0.85, 1.0),
        (0.18, 0.35, 0.8),
        1.0,
        (1.0, 0.96, 0.9),
        4.0,
        (-0.4, -0.5, 0.75),
        0.0,
    ),
}


def _preset(time_of_day: str | None) -> str:
    t = (time_of_day or "").upper()
    for key in ("DUSK", "DAWN", "NIGHT"):
        if (
            key in t
            or (key == "DUSK" and ("EVENING" in t or "SUNSET" in t))
            or (key == "DAWN" and "SUNRISE" in t)
        ):
            return key
    return "DAY"


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.world = bpy.data.worlds.new("World")
    scene.view_settings.view_transform = "Standard"
    return scene


def set_lighting(scene, time_of_day: str | None, interior: bool):
    horizon, zenith, sky, key_color, key_w, key_from, exposure = LIGHTING[_preset(time_of_day)]
    w = scene.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (*horizon, 1)
    e[1].position, e[1].color = 0.45, (*zenith, 1)
    nt.links.new(ramp.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    # an interior sees only a little of the sky; its practical lights do the work
    bg.inputs["Strength"].default_value = sky * (0.25 if interior else 1.0)
    sun = bpy.data.objects.get("KeyLight")
    if sun is None:
        sun = bpy.data.objects.new("KeyLight", bpy.data.lights.new("KeyLight", "SUN"))
        scene.collection.objects.link(sun)
    sun.data.color, sun.data.angle = key_color, 0.05
    sun.data.energy = key_w * (0.15 if interior else 1.0)
    d = -np.array(key_from, float)
    sun.rotation_euler = Vector(d / np.linalg.norm(d)).to_track_quat("-Z", "Y").to_euler()
    scene.view_settings.exposure = exposure + (1.0 if interior else 0.0)


def _material(mesh: Mesh, cache: dict):
    m = mesh.material
    key = (
        m.color,
        m.roughness,
        m.metallic,
        m.emission,
        m.glass,
        mesh.colors is not None,
        mesh.gloss,
    )
    if key in cache:
        return cache[key]
    mat = bpy.data.materials.new(mesh.name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*m.color, 1)
    b.inputs["Roughness"].default_value = m.roughness
    b.inputs["Metallic"].default_value = m.metallic
    if mesh.colors is not None:
        at = mat.node_tree.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "albedo"
        mat.node_tree.links.new(at.outputs["Color"], b.inputs["Base Color"])
    if m.emission > 0:
        b.inputs["Emission Color"].default_value = (*m.color, 1)
        b.inputs["Emission Strength"].default_value = m.emission
    if m.glass:
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = min(m.roughness, 0.08)
    cache[key] = mat
    return mat


def add_mesh(mesh: Mesh, cache: dict):
    me = bpy.data.meshes.new(mesh.name)
    v = np.ascontiguousarray(mesh.v, np.float32)
    f = np.ascontiguousarray(mesh.f, np.int32)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(f) * 3)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 3, 3))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3))
    me.update()
    me.validate()
    if mesh.colors is not None:
        al = me.attributes.new("albedo", "FLOAT_COLOR", "POINT")
        rgba = np.concatenate([mesh.colors, np.ones((len(v), 1))], 1).astype(np.float32)
        al.data.foreach_set("color", rgba.ravel())
    if mesh.smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.materials.append(_material(mesh, cache))
    ob = bpy.data.objects.new(mesh.name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def add_camera(name, eye, target, lens_mm):
    cam = bpy.data.cameras.new(name)
    cam.lens, cam.sensor_width, cam.clip_start, cam.clip_end = lens_mm, 36, 0.05, 5000
    ob = bpy.data.objects.new(name, cam)
    eye, target = np.array(eye, float), np.array(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([0, 1.0, 0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(right, fwd), -fwd, eye
    ob.matrix_world = Matrix(m.tolist())
    bpy.context.scene.collection.objects.link(ob)
    return ob


def add_mannequin(name, pos, facing_deg, color):
    """A plain figure, 1.7 m tall, with a nose so its facing reads."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(radius=0.19, depth=1.42, location=(0, 0, 0.71))
    parts.append(bpy.context.object)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, location=(0, 0, 1.57))
    parts.append(bpy.context.object)
    bpy.ops.mesh.primitive_cube_add(size=0.07, location=(0, 0.14, 1.57))
    parts.append(bpy.context.object)
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for p in parts:
        p.data.materials.append(mat)
        p.parent = root
    root.location = pos
    root.rotation_euler = (0, 0, -np.radians(facing_deg))  # bearing: 0 = north (+Y), 90 = east
    return [root, *parts]


CHARACTER_COLORS = [
    (0.10, 0.14, 0.22),
    (0.30, 0.24, 0.08),
    (0.25, 0.08, 0.08),
    (0.08, 0.22, 0.12),
    (0.2, 0.1, 0.25),
]


def build(spec: SetSpec, breakdown: Breakdown | None = None):
    """Create the whole set in the current Blender scene. Returns (scene, ground, shot table)."""
    scene = reset()
    meshes, ground = build_meshes(spec)
    cache: dict = {}
    for mesh in meshes:
        add_mesh(mesh, cache)
    for el in spec.elements:
        if el.kind == "light":
            x, y, z = el.position
            ob = bpy.data.objects.new(el.id, bpy.data.lights.new(el.id, "POINT"))
            ob.location = (x, y, ground.at(x, y) + z)
            ob.data.color, ob.data.energy, ob.data.shadow_soft_size = el.color, el.power_w, 0.05
            scene.collection.objects.link(ob)
    scenes = {s.id: s for s in breakdown.scenes} if breakdown else {}
    shots = {s.id: s for s in breakdown.shots} if breakdown else {}
    chars = {c.id: i for i, c in enumerate(breakdown.characters)} if breakdown else {}
    table = []
    for setup in spec.shots:
        c = setup.camera
        eye = (
            c.position[0],
            c.position[1],
            ground.at(c.position[0], c.position[1]) + c.position[2],
        )
        tgt = (c.look_at[0], c.look_at[1], ground.at(c.look_at[0], c.look_at[1]) + c.look_at[2])
        cam = add_camera(f"cam_{setup.shot_id}", eye, tgt, c.lens_mm)
        people = []
        for mark in setup.marks:
            x, y = mark.position
            color = CHARACTER_COLORS[chars.get(mark.character_id, 0) % len(CHARACTER_COLORS)]
            people += add_mannequin(
                f"{setup.shot_id}_{mark.character_id}",
                (x, y, ground.at(x, y) + mark.height),
                mark.facing_deg,
                color,
            )
        for ob in people:
            ob.hide_render = ob.hide_viewport = True
        shot = shots.get(setup.shot_id)
        tod = scenes[shot.scene_id].time_of_day if shot and shot.scene_id in scenes else None
        table.append(
            {
                "shot_id": setup.shot_id,
                "camera": cam,
                "people": people,
                "time_of_day": tod,
                "shot": shot,
            }
        )
    return scene, ground, meshes, table


def clear_distance(scene, camera, max_dist=1000.0) -> float:
    """How far the camera sees along its axis before it hits something (stand-ins included)."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    m = camera.matrix_world
    hit, loc, *_ = scene.ray_cast(dg, m.translation, -(m.to_3x3().col[2]), distance=max_dist)
    return round((loc - m.translation).length, 2) if hit else max_dist


def render(scene, path, res, samples):
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.filepath = str(path)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return round(time.time() - t, 1)


def contact_sheet(rows, out_path, res, columns=4):
    from PIL import Image, ImageDraw, ImageFont

    w, h = res
    font = ImageFont.load_default(size=max(14, h // 16))
    n = len(rows)
    sheet = Image.new(
        "RGB", (w * min(columns, n), h * ((n + columns - 1) // columns)), (12, 12, 14)
    )
    for k, (path, label) in enumerate(rows):
        im = Image.open(path).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, d.textlength(label, font=font) + 16, font.size + 12], fill=(0, 0, 0))
        d.text((8, 5), label, fill=(255, 255, 255), font=font)
        sheet.paste(im, ((k % columns) * w, (k // columns) * h))
    sheet.save(out_path, quality=90)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mediastudio.sets.blender")
    ap.add_argument("set", type=Path)
    ap.add_argument("--breakdown", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--res", default="640x360")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--shots", help="comma-separated shot ids; default all")
    ap.add_argument("--no-blend", action="store_true")
    a = ap.parse_args(argv)
    spec = SetSpec.model_validate_json(a.set.read_text(encoding="utf-8"))
    breakdown = (
        Breakdown.model_validate_json(a.breakdown.read_text(encoding="utf-8"))
        if a.breakdown
        else None
    )
    res = tuple(map(int, a.res.split("x")))
    a.output.mkdir(parents=True, exist_ok=True)

    scene, ground, meshes, table = build(spec, breakdown)
    report = {
        "location_id": spec.location_id,
        "triangles": int(sum(len(m.f) for m in meshes)),
        "shots": [],
    }
    rows = []

    # overview: a three-quarter view of everything that was built
    built = [m for m in meshes if m.name not in ("terrain", "water")] or meshes
    lo, hi = bounds(built)
    if spec.interior and table:  # the room is where the cameras are; ignore backdrops outside it
        eyes = np.array([list(row["camera"].location) for row in table])
        lo, hi = eyes.min(0) - [2, 2, 0], eyes.max(0) + [2, 2, 1.5]
        lo[2] = min(lo[2], ground.at(0.0, 0.0))
    centre, span = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    first_tod = table[0]["time_of_day"] if table else None
    clip = 0.05
    if spec.interior:  # look down into the room, cutting away everything above 60% of its height
        eye = centre + np.array([0.3, -0.55, 1.0]) * span * 0.9
        cut = lo[2] + 0.6 * (hi[2] - lo[2])
        clip = float((eye[2] - cut) * np.linalg.norm(eye - centre) / (eye[2] - centre[2]))
    else:
        eye = centre + np.array([0.75, -1.0, 0.55]) * span * 0.75
    scene.camera = add_camera("cam_overview", eye, centre, 28)
    scene.camera.data.clip_start = clip
    set_lighting(scene, "DAY" if spec.interior else first_tod, False)
    render(scene, a.output / "overview.png", res, a.samples)
    rows.append((a.output / "overview.png", "overview"))

    wanted = set(a.shots.split(",")) if a.shots else None
    for row in table:
        if wanted and row["shot_id"] not in wanted:
            continue
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = False
        scene.camera = row["camera"]
        clear = clear_distance(scene, row["camera"])
        set_lighting(scene, row["time_of_day"], spec.interior)
        path = a.output / f"{row['shot_id']}.png"
        secs = render(scene, path, res, a.samples)
        for ob in row["people"]:
            ob.hide_render = ob.hide_viewport = True
        shot = row["shot"]
        label = row["shot_id"] + (
            f"  {shot.shot_size}  {shot.lens_mm:g}mm" if shot and shot.lens_mm else ""
        )
        label += "  BLOCKED" if clear < 0.6 else ""
        rows.append((path, label))
        report["shots"].append(
            {
                "shot_id": row["shot_id"],
                "render_s": secs,
                "time_of_day": row["time_of_day"],
                "clear_m": clear,
                "blocked": clear < 0.6,
            }
        )
    contact_sheet(rows, a.output / "contact_sheet.jpg", res)
    if not a.no_blend:
        for row in table:
            for ob in row["people"]:
                ob.hide_render = ob.hide_viewport = False
        bpy.ops.wm.save_as_mainfile(
            filepath=str((a.output / f"{spec.location_id}.blend").resolve())
        )
    (a.output / "report.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps({k: v for k, v in report.items() if k != "shots"}),
        len(report["shots"]),
        "shots rendered",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
