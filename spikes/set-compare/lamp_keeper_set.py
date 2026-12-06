"""The Saltmarsh Headland set from "The Lamp Keeper" (loc_saltmarsh_headland), built as plain
triangle meshes in numpy. Units are metres, Z is up, the lighthouse stands at the origin, the chalk
path climbs to it from the south and the sea lies to the east and north.

Every part carries a per-vertex albedo and a splat density (Gaussians per square metre) so the same
data can become Blender geometry or a splat cloud.
"""
from __future__ import annotations

import numpy as np

SEA_Z = -1.0
rng = np.random.default_rng(7)
_ph = rng.uniform(0, 6.28, (8, 2)); _fr = rng.uniform(0.03, 0.35, (8, 2)); _am = 1 / (1 + np.arange(8))


def noise(x, y):
    """Cheap smooth noise in roughly -1..1."""
    return sum(a * np.sin(x * f[0] + p[0] + 1.7 * np.sin(y * f[1] * 0.7)) * np.cos(y * f[1] + p[1])
               for a, f, p in zip(_am, _fr, _ph)) / _am.sum() * 2


def smooth(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def path_x(y):
    return 5.0 * np.sin(y / 14.0) + 2.0 * np.sin(y / 6.0 + 1.0) * smooth((-y - 6) / 20)


def cliff(x, y):
    c1 = smooth((x - (22 + 6 * np.sin(y / 13) + 3 * np.sin(y / 5.3))) / 9)
    c2 = smooth((y - (30 + 4 * np.sin(x / 9))) / 9)
    return 1 - (1 - c1) * (1 - c2)


def ground(x, y):
    land = 8 * (1 / (1 + np.exp(-(y + 40) / 13))) + 0.5 * noise(x, y) + 0.15 * noise(x * 4, y * 4)
    c = cliff(x, y)
    return land * (1 - c) + (-5.0) * c


class Part:
    def __init__(self, name, v, f, albedo, density, gloss=False):
        self.name, self.v, self.f = name, np.asarray(v, np.float32), np.asarray(f, np.int32)
        self.albedo = np.broadcast_to(np.asarray(albedo, np.float32), self.v.shape).copy()
        self.density, self.gloss = density, gloss


def grid(xs, ys):
    X, Y = np.meshgrid(xs, ys); nx, ny = len(xs), len(ys)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + nx + 1], 1), np.stack([i, i + nx + 1, i + nx], 1)])
    return X.ravel(), Y.ravel(), f


def box(c, size, rotz=0.0):
    s = np.array(size) / 2
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
    cz, sz = np.cos(rotz), np.sin(rotz)
    v = v @ np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]]) + np.array(c)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


def tube(r0, r1, z0, z1, seg=64, rings=2, cap_top=False, cap_bottom=False):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    t = np.linspace(0, 1, rings)
    r = r0 + (r1 - r0) * t; z = z0 + (z1 - z0) * t
    v = np.stack([np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel(), np.repeat(z, seg)], 1)
    f = []
    for k in range(rings - 1):
        i = k * seg + np.arange(seg); j = k * seg + (np.arange(seg) + 1) % seg
        f += [np.stack([i, j, j + seg], 1), np.stack([i, j + seg, i + seg], 1)]
    f = np.concatenate(f)
    for cap, k, zc in ((cap_bottom, 0, z0), (cap_top, rings - 1, z1)):
        if cap:
            ci = len(v); v = np.vstack([v, [0, 0, zc]])
            i = k * seg + np.arange(seg); j = k * seg + (np.arange(seg) + 1) % seg
            f = np.vstack([f, np.stack([i, j, np.full(seg, ci)], 1)])
    return v, f


def blob(c, r, seed, seg=20, rings=12):
    g = np.random.default_rng(seed)
    th = np.linspace(0.05, np.pi - 0.05, rings); a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    T, A = np.meshgrid(th, a, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(A), np.sin(T) * np.sin(A), np.cos(T)], -1).reshape(-1, 3)
    rr = r * (1 + 0.25 * np.sin(d @ g.normal(size=3) * 3 + g.uniform(0, 6)) + 0.12 * np.sin(d @ g.normal(size=3) * 7))
    v = d * rr[:, None] * np.array([1, 1, 0.7]) + np.array(c)
    f = []
    for k in range(rings - 1):
        i = k * seg + np.arange(seg); j = k * seg + (np.arange(seg) + 1) % seg
        f += [np.stack([i, j, j + seg], 1), np.stack([i, j + seg, i + seg], 1)]
    return v, np.concatenate(f)


def merge(name, items, density, gloss=False):
    vs, fs, cs, n = [], [], [], 0
    for (v, f), col in items:
        vs.append(v); fs.append(f + n); n += len(v)
        cs.append(np.broadcast_to(np.asarray(col, np.float32), v.shape))
    return Part(name, np.vstack(vs), np.vstack(fs), np.vstack(cs), density, gloss)


def build() -> list[Part]:
    parts = []
    # --- terrain: wind-flattened grass, the chalk path, dark rock at the cliffs
    x, y, f = grid(np.arange(-80, 80.01, 0.5), np.arange(-95, 60.01, 0.5))
    z = ground(x, y)
    n1 = noise(x * 2.3, y * 2.3) * 0.5 + 0.5; n2 = noise(x * 9, y * 3) * 0.5 + 0.5      # streaks: flattened by wind
    grass = np.outer(1 - n1, [0.10, 0.15, 0.05]) + np.outer(n1, [0.24, 0.23, 0.10])
    grass *= (0.75 + 0.5 * n2)[:, None]
    onpath = (y < -2.5) * smooth(1 - (np.abs(x - path_x(y)) - 0.8) / 0.9)
    col = grass * (1 - onpath[:, None]) + np.outer(onpath, [0.80, 0.79, 0.72]) * (0.85 + 0.3 * n2)[:, None]
    rock = smooth((cliff(x, y) - 0.12) / 0.25)
    col = col * (1 - rock[:, None]) + np.outer(rock, [0.025, 0.025, 0.03]) * (0.6 + 0.8 * n1)[:, None]
    parts.append(Part("terrain", np.stack([x, y, z], 1), f, col, 22))

    # --- sea: flat slate water with grey surf where it meets the rocks
    x, y, f = grid(np.arange(-140, 200.01, 2.0), np.arange(-150, 200.01, 2.0))
    surf = smooth((cliff(x, y) - 0.55) / 0.3) * (0.5 + 0.5 * noise(x * 3, y * 3))
    col = np.outer(1 - surf, [0.10, 0.12, 0.14]) + np.outer(surf, [0.55, 0.57, 0.58])
    parts.append(Part("sea", np.stack([x, y, np.full_like(x, SEA_Z)], 1), f, col, 1.5, gloss=True))

    # --- black rocks in the surf
    g = np.random.default_rng(3); rocks = []
    for k in range(22):
        yy = g.uniform(-70, 26); xx = 22 + 6 * np.sin(yy / 13) + g.uniform(7, 20)
        rocks.append((blob((xx, yy, SEA_Z + g.uniform(-0.3, 0.5)), g.uniform(1.0, 3.2), k), [0.02, 0.02, 0.025]))
    parts.append(merge("rocks", rocks, 40))

    # --- the lighthouse: squat stone tower, flaking white paint, gallery rail, dark lantern
    b = float(ground(np.array(0.0), np.array(0.0))) - 0.4
    v, f = tube(3.4, 2.7, b, b + 9.4, seg=96, rings=40)
    a = np.arctan2(v[:, 1], v[:, 0]); h = v[:, 2] - b
    flake = smooth((noise(a * 14, h * 3.1) + 0.6 * noise(a * 40, h * 9) - 0.25) / 0.25) * 0.85 + smooth((1.2 - h) / 1.2) * 0.6
    flake = np.clip(flake, 0, 1)
    col = np.outer(1 - flake, [0.78, 0.77, 0.73]) + np.outer(flake, [0.22, 0.21, 0.19])
    parts.append(Part("tower", v, f, col, 260))
    top = b + 9.4
    items = [(tube(3.95, 3.95, top, top + 0.3, cap_top=True, cap_bottom=True), [0.30, 0.29, 0.27]),
             (box((0, -3.3, b + 1.2), (1.1, 0.5, 2.2)), [0.06, 0.04, 0.03])]                      # door, south side
    parts.append(merge("deck_door", items, 300))
    items = []
    for k in range(24):                                                                           # gallery rail
        a = 2 * np.pi * k / 24
        items.append((box((3.8 * np.cos(a), 3.8 * np.sin(a), top + 0.85), (0.07, 0.07, 1.1), a), [0.08, 0.08, 0.08]))
    for zz in (top + 1.4, top + 0.9):
        v, f = tube(3.84, 3.84, zz - 0.035, zz + 0.035, seg=96); v2, f2 = tube(3.76, 3.76, zz - 0.035, zz + 0.035, seg=96)
        items += [((v, f), [0.08, 0.08, 0.08]), ((v2, f2), [0.08, 0.08, 0.08])]
    lz = top + 0.3
    for k in range(12):                                                                           # lantern glazing bars
        a = 2 * np.pi * k / 12
        items.append((box((1.95 * np.cos(a), 1.95 * np.sin(a), lz + 1.3), (0.09, 0.09, 2.6), a), [0.10, 0.11, 0.10]))
    items.append((tube(0.12, 0.02, lz + 4.1, lz + 4.9, seg=12), [0.10, 0.11, 0.10]))               # finial
    parts.append(merge("ironwork", items, 2500))
    parts.append(merge("lantern_roof", [(tube(2.35, 0.1, lz + 2.6, lz + 4.1, seg=48, rings=6), [0.05, 0.07, 0.06])], 300))
    parts.append(merge("lantern_glass", [(tube(1.9, 1.9, lz, lz + 2.6, seg=64, rings=8), [0.015, 0.02, 0.025])], 300, gloss=True))

    # --- the rusted iron gate across the path, with a gatepost gap
    gy = -31.0; gx = float(path_x(np.array(gy))); gz = float(ground(np.array(gx), np.array(gy)))
    rust = [0.26, 0.09, 0.035]; items = []
    for sx in (-1.0, 1.0):
        items.append((box((gx + sx * 1.0, gy, gz + 0.85), (0.22, 0.22, 1.9)), [0.20, 0.19, 0.17]))
    for k in range(9):
        items.append((box((gx - 0.8 + 0.2 * k, gy, gz + 0.85), (0.035, 0.035, 1.45)), rust))
    for zz in (0.2, 1.5):
        items.append((box((gx, gy, gz + zz), (1.8, 0.05, 0.06)), rust))
    for sx, n in ((-1, 8), (1, 8)):                                                                # leaning fence either side
        for k in range(1, n):
            xx = gx + sx * (1.0 + 2.2 * k); zz = float(ground(np.array(xx), np.array(gy)))
            items.append((box((xx, gy + 0.1 * k * sx, zz + 0.55), (0.12, 0.12, 1.2), 0.2 * k), [0.13, 0.11, 0.09]))
    parts.append(merge("gate", items, 2500))
    return parts


def anchors():
    """Named positions the shot needs: where the stand-in actors and the oil lamp go."""
    b = float(ground(np.array(0.0), np.array(0.0))) - 0.4
    gy = -32.2; gx = float(path_x(np.array(gy)))
    return {"tower_base": (0, 0, b), "gallery": (0.6, -3.55, b + 9.7),
            "gate_front": (gx, gy, float(ground(np.array(gx), np.array(gy))))}
