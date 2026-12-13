"""Build a SetSpec in Blender and render a preview frame for every shot.

Needs Blender's Python module (``bpy``, Python 3.11) and Pillow, which the rest of the package does
not: run it from an environment that has them.

usage: python -m mediastudio.sets.blender <set.json> --breakdown <breakdown.json> -o <dir>
           [--res 640x360] [--samples 48] [--shots id,id] [--no-blend]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..breakdown.schema import Breakdown
from .geometry import Mesh, bounds, build_meshes
from .schema import SetSpec
from .sheet import contact_sheet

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
    if os.environ.get("MEDIASTUDIO_CYCLES_GPU"):  # "OPTIX" or "CUDA" on an NVIDIA machine
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = os.environ["MEDIASTUDIO_CYCLES_GPU"]
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type != "CPU"
        scene.cycles.device = "GPU"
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


# Limb segments of a mannequin: (from keypoint, to keypoint, radius), COCO-18 numbering as in
# ``pose.REST``. Each is a unit cylinder stretched between the two points every frame.
SEGMENTS = (
    (2, 3, 0.05),  # right upper arm
    (3, 4, 0.045),  # right forearm
    (5, 6, 0.05),
    (6, 7, 0.045),
    (8, 9, 0.075),  # right thigh
    (9, 10, 0.07),  # right shin
    (11, 12, 0.075),
    (12, 13, 0.07),
)


def add_mannequin(name, pos, facing_deg, color):
    """A plain human figure, 1.7 m tall: legs, a torso flatter front to back, shoulders, arms,
    a head and a nose so its facing reads. Image models take a figure from its silhouette, so
    it needs a human outline, not a post. Arms and legs are jointed at the elbow and knee, and
    ``pose_mannequin`` bends them (and turns the head) to a skeleton from ``pose.skeleton``."""
    from .pose import REST

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
    parts = []

    def cyl(r, depth, loc, scale=(1, 1, 1), top=None):
        if top is None:
            bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, location=loc, vertices=20)
        else:
            bpy.ops.mesh.primitive_cone_add(
                radius1=r, radius2=top, depth=depth, location=loc, vertices=20
            )
        ob = bpy.context.object
        ob.scale = scale
        parts.append(ob)
        return ob

    for a, b, r in SEGMENTS:
        ob = cyl(r, 1.0, (0, 0, 0))
        ob.rotation_mode = "QUATERNION"
        ob["seg"] = (a, b)
    for x in (-0.25, 0.25):  # elbows and knees: a ball fills the joint when it bends
        for z, r in ((1.08, 0.05), (0.43, 0.075)):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x if z > 1 else x * 0.4, 0, z))
            ob = bpy.context.object
            ob["joint"] = (3 if x > 0 else 6) if z > 1 else (9 if x > 0 else 12)
            parts.append(ob)
    torso = cyl(0.16, 0.62, (0, 0, 1.1), scale=(1, 0.62, 1), top=0.2)  # wider at the chest
    neck = cyl(0.06, 0.08, (0, 0, 1.44))
    for ob in (torso, neck):
        ob["body"] = tuple(ob.location)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.115, location=(0, 0, 1.57))
    bpy.context.object.scale = (0.9, 1, 1.15)
    bpy.context.object["head"] = True
    parts.append(bpy.context.object)
    bpy.ops.mesh.primitive_cube_add(size=0.06, location=(0, 0.12, 1.56))
    bpy.context.object["nose"] = True
    parts.append(bpy.context.object)
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for p in parts:
        p.data.materials.append(mat)
        p.parent = root
    pose_mannequin(root, REST)
    root.location = pos
    root.rotation_euler = (0, 0, -np.radians(facing_deg))  # bearing: 0 = north (+Y), 90 = east
    return [root, *parts]


def pose_mannequin(root, pts: dict) -> None:
    """Bend a mannequin from ``add_mannequin`` to the keypoints ``pts`` (its own frame, as
    ``pose.skeleton`` gives them): limbs stretch between their joints, the body bobs with the
    neck, and the head and nose follow the ears and nose points."""
    from mathutils import Vector

    bob = pts[1][2] - 1.42
    for ob in root.children:
        if "seg" in ob:
            a, b = (Vector(pts[k]) for k in ob["seg"])
            d = b - a
            ob.location = (a + b) / 2
            ob.rotation_quaternion = d.to_track_quat("Z", "Y")
            ob.scale = (1, 1, max(d.length, 1e-3))
        elif "joint" in ob:
            ob.location = pts[ob["joint"]]
        elif "body" in ob:
            x, y, z = ob["body"]
            ob.location = (x, y, z + bob)
        elif "head" in ob:
            ears = (Vector(pts[16]) + Vector(pts[17])) / 2
            ob.location = ears + Vector((0, -0.02, -0.01))
        elif "nose" in ob:
            ob.location = Vector(pts[0]) + Vector((0, 0.01, 0))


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
                "eye": eye,
                "target": tgt,
                "people": people,
                "time_of_day": tod,
                "shot": shot,
            }
        )
    return scene, ground, meshes, table


def previs_style():
    """Make a set readable as structure for an image model, which takes shapes from the key
    frame and light and mood from the prompt: stand-ins in a light grey that reads against dark
    rooms, a fine bump on rough matte surfaces so stone does not read as smooth concrete, and
    frosted glass so a glass object shows its form instead of the dark behind it. (Stand-ins
    are lightened per shot with ``figures_lit``.)"""
    for mat in bpy.data.materials:
        if not mat.use_nodes or "Principled BSDF" not in mat.node_tree.nodes:
            continue
        nt = mat.node_tree
        b = nt.nodes["Principled BSDF"]
        glass = b.inputs["Transmission Weight"].default_value > 0.5
        if glass:
            b.inputs["Transmission Weight"].default_value = 0.55
            b.inputs["Roughness"].default_value = 0.3
            continue
        if (
            b.inputs["Roughness"].default_value >= 0.6
            and b.inputs["Metallic"].default_value < 0.5
            and b.inputs["Emission Strength"].default_value == 0
            and "bump" not in nt.nodes
        ):
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 18.0
            noise.inputs["Detail"].default_value = 8.0
            bump = nt.nodes.new("ShaderNodeBump")
            bump.name = "bump"
            bump.inputs["Strength"].default_value = 0.35
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])


def figures_lit(people, color=(0.32, 0.3, 0.28)):
    for ob in people:
        for slot in getattr(ob, "material_slots", []):
            if slot.material:
                bsdf = slot.material.node_tree.nodes["Principled BSDF"]
                bsdf.inputs["Base Color"].default_value = (*color, 1)


def headlight(scene, eye, power_w, target=None, back_m=1.5):
    """A soft light just behind the camera so every shape in the key frame is readable; set
    back so a stand-in close to the lens is not blown out to a white blob (which the image
    model paints as a lamp)."""
    ob = bpy.data.objects.get("Headlight")
    if ob is None:
        ob = bpy.data.objects.new("Headlight", bpy.data.lights.new("Headlight", "POINT"))
        scene.collection.objects.link(ob)
    if target is not None:
        d = np.array(eye, float) - np.array(target, float)
        eye = tuple(np.array(eye, float) + d / (np.linalg.norm(d) or 1) * back_m)
    ob.location = eye
    ob.data.energy, ob.data.shadow_soft_size = power_w, 1.5
    return ob


def _flat(name, rgb):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def people_mask(scene, path, people_by_id: dict, res):
    """Render a flat mask with Cycles (no GPU needed): each character's stand-in in its own pure
    colour, everything else black but still hiding what is behind it, and no lights or sky.
    Returns {character_id: (r, g, b)} in 0..255."""
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    black = _flat("mask_black", (0, 0, 0))
    saved = {}
    for ob in scene.objects:
        if ob.type == "MESH" and not ob.hide_render:
            saved[ob.name] = [sl.material for sl in ob.material_slots]
            for sl in ob.material_slots:
                sl.material = black
    colors = {}
    for k, (cid, obs) in enumerate(people_by_id.items()):
        rgb = palette[k % len(palette)]
        colors[cid] = rgb
        mat = _flat(f"mask_{k}", tuple(c / 255 for c in rgb))
        for ob in obs:
            for sl in getattr(ob, "material_slots", []):
                sl.material = mat
    lights = [ob for ob in scene.objects if ob.type == "LIGHT" and not ob.hide_render]
    for ob in lights:
        ob.hide_render = True
    world = scene.world
    scene.world = bpy.data.worlds.get("mask_world") or bpy.data.worlds.new("mask_world")
    scene.world.use_nodes = False
    scene.world.color = (0, 0, 0)
    keep = (
        scene.view_settings.exposure,
        scene.cycles.samples,
        scene.cycles.use_denoising,
        scene.cycles.filter_width,
    )
    scene.view_settings.exposure = 0
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.filter_width = 1, False, 0.01
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    (
        scene.view_settings.exposure,
        scene.cycles.samples,
        scene.cycles.use_denoising,
        scene.cycles.filter_width,
    ) = keep
    scene.world = world
    for ob in lights:
        ob.hide_render = False
    for name, mats in saved.items():
        for sl, m in zip(scene.objects[name].material_slots, mats, strict=True):
            sl.material = m
    return colors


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
