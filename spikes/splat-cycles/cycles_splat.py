"""Render Gaussian splats in Blender Cycles by ray-tracing each Gaussian.

Every Gaussian becomes one instanced icosphere scaled to 3 sigma. The material evaluates the
Gaussian analytically along the ray (peak response at the ray's closest approach to the centre,
the same idea as 3D Gaussian ray tracing) and mixes Emission with Transparent by that alpha, so
Cycles' own ordered ray traversal does the front-to-back compositing. Because the splats are real
scene geometry, they show up in reflections, refractions, depth of field and motion blur, and they
light and shadow other objects.
"""
from __future__ import annotations

import bpy
import numpy as np
from mathutils import Matrix

from splatlib import Splats, mat_to_euler_xyz, quat_to_mat, srgb_to_linear

SIGMA_CUT = 3.0  # proxy radius in standard deviations


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    world = bpy.data.worlds.new("World"); scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    return scene


def enable_gpu(scene):
    """Use OptiX/CUDA if a GPU is present. Returns the device type used, or None."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                return kind
        except Exception:
            pass
    return None


def splat_material(color_mode="linear", proxy="ellipsoid"):
    """color_mode 'linear': splat colours converted to scene-linear (correct next to CG objects).
    color_mode 'raw': colours passed through untouched; render with the Raw view transform to get
    the exact 3DGS look (blending in display space) for a splat-only pass."""
    mat = bpy.data.materials.new(f"Splat_{color_mode}")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    N = nt.nodes.new; L = nt.links.new

    geo = N("ShaderNodeNewGeometry")
    p = N("ShaderNodeVectorTransform"); p.vector_type = "POINT"; p.convert_from = "WORLD"; p.convert_to = "OBJECT"
    L(geo.outputs["Position"], p.inputs[0])
    v = N("ShaderNodeVectorTransform"); v.vector_type = "VECTOR"; v.convert_from = "WORLD"; v.convert_to = "OBJECT"
    L(geo.outputs["Incoming"], v.inputs[0])
    vn = N("ShaderNodeVectorMath"); vn.operation = "NORMALIZE"; L(v.outputs[0], vn.inputs[0])
    pp = N("ShaderNodeVectorMath"); pp.operation = "DOT_PRODUCT"; L(p.outputs[0], pp.inputs[0]); L(p.outputs[0], pp.inputs[1])
    pv = N("ShaderNodeVectorMath"); pv.operation = "DOT_PRODUCT"; L(p.outputs[0], pv.inputs[0]); L(vn.outputs[0], pv.inputs[1])
    pv2 = N("ShaderNodeMath"); pv2.operation = "MULTIPLY"; L(pv.outputs["Value"], pv2.inputs[0]); L(pv.outputs["Value"], pv2.inputs[1])
    d2 = N("ShaderNodeMath"); d2.operation = "SUBTRACT"; L(pp.outputs["Value"], d2.inputs[0]); L(pv2.outputs[0], d2.inputs[1])
    if proxy == "disc":
        # the hit point already lies in the Gaussian's main plane: use its in-plane distance
        flat = N("ShaderNodeVectorMath"); flat.operation = "MULTIPLY"; L(p.outputs[0], flat.inputs[0]); flat.inputs[1].default_value = (1, 1, 0)
        d2 = N("ShaderNodeVectorMath"); d2.operation = "DOT_PRODUCT"; L(flat.outputs[0], d2.inputs[0]); L(flat.outputs[0], d2.inputs[1])
    # object space is the unit sphere = SIGMA_CUT sigmas, so exponent = -0.5 * SIGMA_CUT^2 * d^2
    ex = N("ShaderNodeMath"); ex.operation = "MULTIPLY"; L(d2.outputs["Value"], ex.inputs[0]); ex.inputs[1].default_value = -0.5 * SIGMA_CUT ** 2
    g = N("ShaderNodeMath"); g.operation = "EXPONENT"; L(ex.outputs[0], g.inputs[0])

    op = N("ShaderNodeAttribute"); op.attribute_type = "INSTANCER"; op.attribute_name = "opacity"
    col = N("ShaderNodeAttribute"); col.attribute_type = "INSTANCER"; col.attribute_name = "col"
    a = N("ShaderNodeMath"); a.operation = "MULTIPLY"; L(g.outputs[0], a.inputs[0]); L(op.outputs["Fac"], a.inputs[1])
    amin = N("ShaderNodeMath"); amin.operation = "MINIMUM"; L(a.outputs[0], amin.inputs[0]); amin.inputs[1].default_value = 0.99
    front = N("ShaderNodeMath"); front.operation = "SUBTRACT"; front.inputs[0].default_value = 1.0
    if proxy == "ellipsoid":   # count each Gaussian once: its front shell only
        L(geo.outputs["Backfacing"], front.inputs[1])
    else:
        front.inputs[1].default_value = 0.0
    alpha = N("ShaderNodeMath"); alpha.operation = "MULTIPLY"; L(amin.outputs[0], alpha.inputs[0]); L(front.outputs[0], alpha.inputs[1])

    em = N("ShaderNodeEmission"); L(col.outputs["Vector"], em.inputs["Color"])
    tr = N("ShaderNodeBsdfTransparent")
    mix = N("ShaderNodeMixShader"); L(alpha.outputs[0], mix.inputs[0]); L(tr.outputs[0], mix.inputs[1]); L(em.outputs[0], mix.inputs[2])
    out = N("ShaderNodeOutputMaterial"); L(mix.outputs[0], out.inputs["Surface"])
    return mat


def _instancer_nodes(mat, subdiv, proxy="ellipsoid"):
    ng = bpy.data.node_groups.new("SplatInstancer", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes.new; L = ng.links.new
    gi = N("NodeGroupInput"); go = N("NodeGroupOutput")
    m2p = N("GeometryNodeMeshToPoints"); L(gi.outputs[0], m2p.inputs["Mesh"])
    if proxy == "disc":
        ico = N("GeometryNodeMeshCircle"); ico.fill_type = "NGON"; ico.inputs["Vertices"].default_value = 12; ico.inputs["Radius"].default_value = 1.0
    else:
        ico = N("GeometryNodeMeshIcoSphere"); ico.inputs["Radius"].default_value = 1.0; ico.inputs["Subdivisions"].default_value = subdiv
    sm = N("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat; L(ico.outputs["Mesh"], sm.inputs["Geometry"])
    rot = N("GeometryNodeInputNamedAttribute"); rot.data_type = "FLOAT_VECTOR"; rot.inputs["Name"].default_value = "rot_euler"
    e2r = N("FunctionNodeEulerToRotation"); L(rot.outputs["Attribute"], e2r.inputs[0])
    scl = N("GeometryNodeInputNamedAttribute"); scl.data_type = "FLOAT_VECTOR"; scl.inputs["Name"].default_value = "scale3"
    iop = N("GeometryNodeInstanceOnPoints")
    L(m2p.outputs["Points"], iop.inputs["Points"]); L(sm.outputs["Geometry"], iop.inputs["Instance"])
    L(e2r.outputs[0], iop.inputs["Rotation"]); L(scl.outputs["Attribute"], iop.inputs["Scale"])
    L(iop.outputs["Instances"], go.inputs[0])
    return ng


def add_splats(s: Splats, color_mode="linear", subdiv=2, name="Splats", proxy="ellipsoid"):
    """Add a splat cloud to the current scene as a geometry-nodes instancer object.

    proxy "ellipsoid": a 3 sigma shell per Gaussian, exact for any shape, two surface hits per ray.
    proxy "disc": a flat disc in each Gaussian's two widest axes (a surfel). One hit per ray and it
    sits where the Gaussian is, so overlapping splats sort by true depth; it ignores the thinnest axis.
    """
    n = len(s)
    rotm = quat_to_mat(s.quat); scale = s.scale
    if proxy == "disc":
        order = np.argsort(-scale, axis=1)                       # widest two axes first
        rotm = np.take_along_axis(rotm, order[:, None, :], axis=2)
        flip = np.linalg.det(rotm) < 0; rotm[flip, :, 2] *= -1   # keep it a proper rotation
        scale = np.take_along_axis(scale, order, axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(n)
    mesh.vertices.foreach_set("co", s.xyz.astype(np.float32).ravel())
    # the icosphere's faces sit inside the unit sphere; pad so the 3 sigma shell is covered
    pad = 1.035 if proxy == "disc" else {1: 1.26, 2: 1.07, 3: 1.02}.get(subdiv, 1.0)
    def attr(name_, typ, field, values):
        a = mesh.attributes.new(name_, typ, "POINT"); a.data.foreach_set(field, np.ascontiguousarray(values, np.float32).ravel())
    attr("scale3", "FLOAT_VECTOR", "vector", scale * SIGMA_CUT * pad)
    attr("rot_euler", "FLOAT_VECTOR", "vector", mat_to_euler_xyz(rotm))
    attr("opacity", "FLOAT", "value", s.opacity)
    attr("col", "FLOAT_VECTOR", "vector", srgb_to_linear(s.rgb) if color_mode == "linear" else s.rgb)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = splat_material(color_mode, proxy)
    if pad != 1.0:  # keep the Gaussian itself unchanged: rescale the exponent for the padded proxy
        for node in mat.node_tree.nodes:
            if node.type == "MATH" and node.operation == "MULTIPLY" and abs(node.inputs[1].default_value + 0.5 * SIGMA_CUT ** 2) < 1e-6:
                node.inputs[1].default_value = -0.5 * (SIGMA_CUT * pad) ** 2
    mod = obj.modifiers.new("SplatInstancer", "NODES")
    mod.node_group = _instancer_nodes(mat, subdiv, proxy)
    return obj


def add_camera(R, eye, fov_y, name="Camera"):
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit = "VERTICAL"; cam.angle_y = fov_y
    cam.clip_start = 0.05; cam.clip_end = 1000
    obj = bpy.data.objects.new(name, cam)
    m = np.eye(4); m[:3, 0] = R[0]; m[:3, 1] = R[1]; m[:3, 2] = -R[2]; m[:3, 3] = eye   # Blender cameras look down -Z
    obj.matrix_world = Matrix(m.tolist())
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.scene.camera = obj
    return obj


def configure(scene, w, h, samples=16, transparent_bounces=512, view="Standard"):
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = view; scene.view_settings.look = "None"
    c = scene.cycles
    c.samples = samples; c.use_adaptive_sampling = False; c.use_denoising = False
    c.transparent_max_bounces = transparent_bounces
    c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 3
    c.min_transparent_bounces = transparent_bounces   # no Russian roulette inside the splat stack
    c.caustics_reflective = c.caustics_refractive = False


def render(scene, path):
    import time
    scene.render.filepath = str(path)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t
