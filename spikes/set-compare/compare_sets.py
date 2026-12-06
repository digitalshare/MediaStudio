"""Render shot sh_001_010 of "The Lamp Keeper" twice: on the modelled set and on a splat version of
the same set, at the scripted dusk and relit for night.

The splat set stands in for a capture. It is made by baking the dusk lighting into the modelled set
and scattering surface-aligned Gaussians over it, so like a real capture it has its lighting frozen in.

usage: python compare_sets.py [--res 960x540] [--scale 1.0] [--out out]
"""
import argparse, json, sys, time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "splat-cycles"))
import cycles_splat as cs  # noqa: E402
import splatlib as sl  # noqa: E402
import lamp_keeper_set as lk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="960x540")
ap.add_argument("--scale", type=float, default=1.0, help="multiplies splat density")
ap.add_argument("--geo-samples", type=int, default=96)
ap.add_argument("--splat-samples", type=int, default=12)
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
W, H = map(int, a.res.split("x"))
stats = {"resolution": [W, H]}

LIGHT = {  # the two lighting set-ups: scripted dusk, and a night relight
    "dusk": dict(horizon=(1.0, 0.42, 0.16), zenith=(0.05, 0.09, 0.22), sky=0.55, sun=(1.0, 0.5, 0.25), sun_w=2.2,
                 sun_dir=(-0.93, -0.25, 0.10), lamp_w=250),
    "night": dict(horizon=(0.03, 0.05, 0.10), zenith=(0.004, 0.007, 0.02), sky=0.7, sun=(0.55, 0.65, 1.0), sun_w=0.12,
                  sun_dir=(0.5, -0.4, 0.75), lamp_w=1500),
}


def set_lighting(scene, name):
    L = LIGHT[name]
    w = scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); N = nt.nodes.new
    tc = N("ShaderNodeTexCoord"); sep = N("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = N("ShaderNodeValToRGB"); nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (*L["horizon"], 1); e[1].position, e[1].color = 0.45, (*L["zenith"], 1)
    bg = N("ShaderNodeBackground"); bg.inputs["Strength"].default_value = L["sky"]; nt.links.new(ramp.outputs[0], bg.inputs[0])
    o = N("ShaderNodeOutputWorld"); nt.links.new(bg.outputs[0], o.inputs[0])
    sun = bpy.data.objects.get("Sun")
    if sun is None:
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); scene.collection.objects.link(sun)
    sun.data.color = L["sun"]; sun.data.energy = L["sun_w"]; sun.data.angle = 0.05
    d = -np.array(L["sun_dir"], float); d /= np.linalg.norm(d)        # direction the light travels
    from mathutils import Vector
    sun.rotation_euler = Vector(d).to_track_quat("-Z", "Y").to_euler()
    lamp = bpy.data.objects.get("OilLampLight")
    if lamp: lamp.data.energy = L["lamp_w"]


def material(name, roughness):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = roughness
    at = m.node_tree.nodes.new("ShaderNodeAttribute"); at.attribute_name = "albedo"
    m.node_tree.links.new(at.outputs["Color"], b.inputs["Base Color"])
    return m


def add_part(p, mats):
    me = bpy.data.meshes.new(p.name)
    me.vertices.add(len(p.v)); me.vertices.foreach_set("co", p.v.ravel())
    me.loops.add(len(p.f) * 3); me.loops.foreach_set("vertex_index", p.f.ravel())
    me.polygons.add(len(p.f)); me.polygons.foreach_set("loop_start", np.arange(0, len(p.f) * 3, 3)); me.polygons.foreach_set("loop_total", np.full(len(p.f), 3))
    me.update(); me.validate()
    al = me.attributes.new("albedo", "FLOAT_COLOR", "POINT")
    al.data.foreach_set("color", np.concatenate([p.albedo, np.ones((len(p.v), 1), np.float32)], 1).ravel())
    me.attributes.new("baked", "FLOAT_COLOR", "POINT")
    me.materials.append(mats["gloss" if p.gloss else "matte"])
    if p.name in ("terrain", "tower", "rocks", "lantern_glass", "lantern_roof"):
        me.polygons.foreach_set("use_smooth", np.ones(len(p.f), bool))
    ob = bpy.data.objects.new(p.name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def bake(objs):
    """Bake the current lighting into each object's 'baked' vertex colours; return them."""
    scene = bpy.context.scene
    scene.render.bake.target = "VERTEX_COLORS"; scene.cycles.samples = 48
    res = {}
    for ob in objs:
        for o in bpy.context.view_layer.objects: o.select_set(False)
        ob.select_set(True); bpy.context.view_layer.objects.active = ob
        ob.data.color_attributes.active_color = ob.data.color_attributes["baked"]
        bpy.ops.object.bake(type="COMBINED")
        c = np.zeros(len(ob.data.vertices) * 4, np.float32); ob.data.attributes["baked"].data.foreach_get("color", c)
        res[ob.name] = c.reshape(-1, 4)[:, :3].copy()
    return res


def to_splats(parts, baked, scale):
    """Scatter surface-aligned Gaussians over the set, coloured by the baked lighting."""
    g = np.random.default_rng(0); P = []
    for p in parts:
        v0, v1, v2 = (p.v[p.f[:, k]].astype(np.float64) for k in range(3))
        nrm = np.cross(v1 - v0, v2 - v0); area = np.linalg.norm(nrm, axis=1) / 2
        dens = p.density * scale
        n = max(50, int(area.sum() * dens))
        t = g.choice(len(p.f), n, p=area / area.sum())
        u, w = g.uniform(size=n), g.uniform(size=n); flip = u + w > 1; u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        bc = np.stack([1 - u - w, u, w], 1)
        xyz = (bc[:, :, None] * np.stack([v0[t], v1[t], v2[t]], 1)).sum(1)
        col = (bc[:, :, None] * baked[p.name][p.f[t]]).sum(1)
        nz = nrm[t] / (np.linalg.norm(nrm[t], axis=1, keepdims=True) + 1e-12)
        ref = np.where(np.abs(nz[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
        tx = np.cross(ref, nz); tx /= np.linalg.norm(tx, axis=1, keepdims=True); ty = np.cross(nz, tx)
        sig = 0.75 / np.sqrt(dens) * g.uniform(0.8, 1.25, (n, 2))
        P.append((xyz, np.concatenate([sig, 0.12 * sig[:, :1]], 1), sl.mat_to_quat(np.stack([tx, ty, nz], 2)), np.full(n, 0.97), np.clip(col, 0, None)))
    return sl.Splats(*[np.concatenate(k) for k in zip(*P)])


def stand_in(name, pos, color, height=1.75):
    """A grey mannequin so the frame has its actors' scale and position."""
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=height - 0.3, location=(pos[0], pos[1], pos[2] + (height - 0.3) / 2))
    body = bpy.context.object; body.name = name
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(pos[0], pos[1], pos[2] + height - 0.14))
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1); m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    for o in (body, bpy.context.object): o.data.materials.append(m)


def render(scene, name, samples):
    cs.configure(scene, W, H, samples=samples, transparent_bounces=256, view="Standard")
    scene.cycles.use_denoising = True; scene.view_settings.exposure = 0.0
    return round(cs.render(scene, out / f"{name}.png"), 1)


# ---------- build the modelled set and bake both lightings into it ----------
scene = cs.reset_scene()
parts = lk.build(); A = lk.anchors()
mats = {"matte": material("SetMatte", 0.9), "gloss": material("SetGloss", 0.12)}
objs = [add_part(p, mats) for p in parts]
stats["set_triangles"] = int(sum(len(p.f) for p in parts))
set_lighting(scene, "dusk"); t = time.time(); baked_dusk = bake(objs); stats["bake_s"] = round(time.time() - t, 1)
set_lighting(scene, "night"); baked_night = bake(objs)
grade = np.concatenate(list(baked_night.values())).mean(0) / np.concatenate(list(baked_dusk.values())).mean(0)
stats["night_grade"] = [round(float(x), 4) for x in grade]

# ---------- the shot: camera from the breakdown (EWS, high angle, 24 mm), actors and the oil lamp ----------
tb = np.array(A["tower_base"])
R, eye = sl.look_at(tb + (-9, -50, 10.5), tb + (1.5, -6, 5.6))
cam = cs.add_camera(R, eye, 0.5); cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36; cam.data.lens = 24
stand_in("Tobin", A["gate_front"], (0.10, 0.12, 0.16))
stand_in("Mara", (A["gallery"][0] - 0.7, A["gallery"][1], A["gallery"][2] - 0.1), (0.25, 0.22, 0.08), height=1.6)
lp = np.array(A["gallery"]) + (0, -0.15, 1.1)
light = bpy.data.objects.new("OilLampLight", bpy.data.lights.new("OilLampLight", "POINT")); scene.collection.objects.link(light)
light.location = lp.tolist(); light.data.color = (1.0, 0.55, 0.2); light.data.shadow_soft_size = 0.06
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, location=lp.tolist())
gm = bpy.data.materials.new("LampGlow"); gm.use_nodes = True; nt = gm.node_tree; nt.nodes.clear()
em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (1.0, 0.5, 0.15, 1); em.inputs["Strength"].default_value = 60
nt.links.new(em.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"]); bpy.context.object.data.materials.append(gm)

# ---------- A: modelled geometry ----------
for name in ("dusk", "night"):
    set_lighting(scene, name); stats[f"geo_{name}_s"] = render(scene, f"geo_{name}", a.geo_samples)

# ---------- B: the splat set (dusk lighting frozen in) ----------
splats = to_splats(parts, baked_dusk, a.scale); stats["splats"] = len(splats)
for o in objs: o.hide_render = True
for name in ("dusk", "night"):
    set_lighting(scene, name)
    s = splats if name == "dusk" else sl.Splats(splats.xyz, splats.scale, splats.quat, splats.opacity, splats.rgb * grade)
    ob = cs.add_splats(s, color_mode="raw", proxy="disc", name=f"SetSplats_{name}")
    stats[f"splat_{name}_s"] = render(scene, f"splat_{name}", a.splat_samples)
    bpy.data.objects.remove(ob, do_unlink=True)
(out / "stats.json").write_text(json.dumps(stats, indent=2)); print(json.dumps(stats))
