"""Turn a SetSpec into triangle meshes with numpy. No Blender here, so it is testable anywhere."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import Material, Part, Ring, Row, Scatter, SetSpec, Shape, Terrain

_RNG = np.random.default_rng(11)
_PH = _RNG.uniform(0, 6.28, (7, 2))
_FR = _RNG.uniform(0.04, 0.4, (7, 2))
_AM = 1 / (1 + np.arange(7))


def noise(x, y):
    """Cheap smooth noise in roughly -1..1."""
    total = sum(
        a * np.sin(x * f[0] + p[0] + 1.7 * np.sin(y * f[1] * 0.7)) * np.cos(y * f[1] + p[1])
        for a, f, p in zip(_AM, _FR, _PH, strict=True)
    )
    return total / _AM.sum() * 2


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Mesh:
    name: str
    v: np.ndarray  # (N,3) float
    f: np.ndarray  # (M,3) int, triangles
    material: Material | None = None
    colors: np.ndarray | None = None  # (N,3) per-vertex colour; overrides material.color
    smooth: bool = False
    gloss: bool = False


class Ground:
    """Height of the ground at any point. Flat zero when the set has no terrain."""

    def __init__(self, terrain: Terrain | None):
        self.t = terrain

    def _coast(self, x, y):
        c = np.zeros(np.broadcast(x, y).shape)
        drop = np.zeros_like(c)
        for coast in self.t.coasts:
            along, across = (y, x) if coast.side in ("east", "west") else (x, y)
            sign = 1 if coast.side in ("east", "north") else -1
            edge = (
                coast.distance
                + 0.12 * coast.distance * np.sin(along / 13.0)
                + 2 * np.sin(along / 5.3)
            )
            k = smooth((sign * across - edge) / max(6.0, 0.6 * coast.drop))
            drop = np.where(k > c, coast.drop, drop)
            c = np.maximum(c, k)
        return c, drop

    def __call__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if self.t is None:
            return np.zeros(np.broadcast(x, y).shape)
        t = self.t
        h = t.roughness_m * (0.7 * noise(x, y) + 0.3 * noise(x * 4, y * 4))
        if t.rise_toward_deg is not None and t.rise_m:
            a = np.radians(t.rise_toward_deg)
            d = x * np.sin(a) + y * np.cos(a)
            span = abs(t.size[0] * np.sin(a)) + abs(t.size[1] * np.cos(a))
            h = h + t.rise_m * smooth(d / span + 0.5)
        for hill in t.hills:
            r2 = (x - hill.center[0]) ** 2 + (y - hill.center[1]) ** 2
            h = h + hill.height * np.exp(-r2 / (2 * (hill.radius / 2) ** 2))
        if t.coasts:
            c, drop = self._coast(x, y)
            h = h * (1 - c) - drop * c
        return h

    def at(self, x: float, y: float) -> float:
        return float(self(np.array(x), np.array(y)))


def _grid(xs, ys):
    gx, gy = np.meshgrid(xs, ys)
    nx, ny = len(xs), len(ys)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + nx + 1], 1), np.stack([i, i + nx + 1, i + nx], 1)])
    return gx.ravel(), gy.ravel(), f


def _dist_to_polyline(x, y, pts):
    best = np.full(x.shape, np.inf)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:], strict=True):
        dx, dy = bx - ax, by - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        best = np.minimum(best, np.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def terrain_mesh(t: Terrain, ground: Ground) -> Mesh:
    step = max(0.5, max(t.size) / 360)
    x, y, f = _grid(
        np.arange(-t.size[0] / 2, t.size[0] / 2 + step / 2, step),
        np.arange(-t.size[1] / 2, t.size[1] / 2 + step / 2, step),
    )
    z = ground(x, y)
    n1 = noise(x * 2.3, y * 2.3) * 0.5 + 0.5
    n2 = noise(x * 9, y * 3) * 0.5 + 0.5
    col = np.outer(1 - n1, t.color) + np.outer(n1, t.color_variation)
    col *= (0.8 + 0.4 * n2)[:, None]
    for path in t.paths:
        d = _dist_to_polyline(x, y, path.points)
        k = smooth(1 - (d - path.width / 2) / max(0.5, path.width * 0.4))
        col = col * (1 - k[:, None]) + np.outer(k, path.color) * (0.85 + 0.3 * n2)[:, None]
    if t.coasts:
        c, _ = ground._coast(x, y)
        k = smooth((c - 0.12) / 0.25)
        rock = np.array(t.coasts[0].rock_color)
        col = col * (1 - k[:, None]) + np.outer(k, rock) * (0.6 + 0.8 * n1)[:, None]
    return Mesh("terrain", np.stack([x, y, z], 1), f, Material(roughness=0.95), col, smooth=True)


def water_mesh(spec: SetSpec, ground: Ground) -> Mesh:
    t = spec.terrain
    z = ground.at(0, 0) + spec.water.level
    ext = max(t.size) * 1.6
    x, y, f = _grid(np.linspace(-ext, ext, 120), np.linspace(-ext, ext, 120))
    col = np.tile(np.array(spec.water.color), (len(x), 1))
    if t.coasts:  # pale surf where the water meets the drop
        c, _ = ground._coast(x, y)
        k = (smooth((c - 0.5) / 0.3) * (0.5 + 0.5 * noise(x * 3, y * 3)))[:, None]
        col = col * (1 - k) + np.array([0.55, 0.57, 0.58]) * k
    return Mesh(
        "water",
        np.stack([x, y, np.full_like(x, z)], 1),
        f,
        Material(roughness=0.1),
        col,
        gloss=True,
    )


# ---------- unit shapes: each fills x,y in -0.5..0.5 and z in 0..1 ----------
def _box():
    v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.0, 1.0)])
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return v, np.array(f)


def _tube(r0, r1, seg, cap_bottom=True, cap_top=True):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    v = np.vstack([np.c_[ring * r0, np.zeros(seg)], np.c_[ring * r1, np.ones(seg)]])
    i = np.arange(seg)
    j = (i + 1) % seg
    f = [np.stack([i, j, j + seg], 1), np.stack([i, j + seg, i + seg], 1)]
    for cap, off, zc in ((cap_bottom, 0, 0.0), (cap_top, seg, 1.0)):
        if cap:
            ci = len(v)
            v = np.vstack([v, [0, 0, zc]])
            f.append(np.stack([i + off, j + off, np.full(seg, ci)], 1))
    return v, np.concatenate(f)


def _sphere(seg=28, rings=14):
    th = np.linspace(0, np.pi, rings)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    tt, aa = np.meshgrid(th, a, indexing="ij")
    v = np.stack(
        [0.5 * np.sin(tt) * np.cos(aa), 0.5 * np.sin(tt) * np.sin(aa), 0.5 - 0.5 * np.cos(tt)], -1
    )
    f = []
    for k in range(rings - 1):
        i = k * seg + np.arange(seg)
        j = k * seg + (np.arange(seg) + 1) % seg
        f += [np.stack([i, j, j + seg], 1), np.stack([i, j + seg, i + seg], 1)]
    return v.reshape(-1, 3), np.concatenate(f)


def _join(pieces):
    vs, fs, n = [], [], 0
    for v, f in pieces:
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    return np.vstack(vs), np.vstack(fs)


def shape_mesh(s: Shape) -> tuple[np.ndarray, np.ndarray]:
    """The shape at the origin, base centre at (0,0,0), scaled and rotated but not placed."""
    sx, sy, sz = s.size
    if s.shape == "box":
        if s.hollow:
            w = s.hollow
            walls = []
            for cx, cy, wx, wy in (
                (0, (sy - w) / 2, sx, w), (0, -(sy - w) / 2, sx, w),
                ((sx - w) / 2, 0, w, sy - 2 * w), (-(sx - w) / 2, 0, w, sy - 2 * w),
            ):  # fmt: skip
                bv, bf = _box()
                walls.append((bv * [wx, wy, sz] + [cx, cy, 0], bf))
            v, f = _join(walls)
        else:
            v, f = _box()
            v = v * [sx, sy, sz]
    elif s.shape == "cylinder":
        seg = 48 if max(sx, sy) > 0.4 else 12
        if s.hollow:
            inner = max(0.02, 1 - 2 * s.hollow / min(sx, sy))
            ov, of = _tube(0.5, 0.5 * s.top_scale, seg, False, False)
            iv, if_ = _tube(0.5 * inner, 0.5 * inner * s.top_scale, seg, False, False)
            v, f = _join([(ov, of), (iv, if_[:, ::-1])])
        else:
            v, f = _tube(0.5, 0.5 * s.top_scale, seg)
        v = v * [sx, sy, sz]
    else:
        v, f = _sphere()
        v = v * [sx, sy, sz]
    return v @ _rot(s.rotation_deg).T, f


def _rot(deg):
    rx, ry, rz = np.radians(deg)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


def _blob(size, seed):
    g = np.random.default_rng(seed)
    v, f = _sphere(18, 10)
    d = v - [0, 0, 0.5]
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    r = (
        1
        + 0.25 * np.sin(d @ g.normal(size=3) * 3 + g.uniform(0, 6))
        + 0.12 * np.sin(d @ g.normal(size=3) * 7)
    )
    return (d * 0.5 * r[:, None]) * [size, size, size * 0.7], f


def build_meshes(spec: SetSpec) -> tuple[list[Mesh], Ground]:
    ground = Ground(spec.terrain)
    meshes: list[Mesh] = []
    if spec.terrain is not None:
        meshes.append(terrain_mesh(spec.terrain, ground))
        if spec.water is not None:
            meshes.append(water_mesh(spec, ground))
    for el in spec.elements:
        if isinstance(el, Part):
            v, f = shape_mesh(el)
            x, y, z = el.position
            meshes.append(
                Mesh(
                    el.id, v + [x, y, ground.at(x, y) + z], f, el.material, smooth=el.shape != "box"
                )
            )
        elif isinstance(el, Ring):
            pieces = []
            cz = ground.at(el.center[0], el.center[1]) + el.center[2]
            v0, f0 = shape_mesh(el.item)
            for k in range(el.count):
                a = 2 * np.pi * k / el.count
                p = [el.center[0] + el.radius * np.cos(a), el.center[1] + el.radius * np.sin(a), cz]
                pieces.append((v0 @ _rot((0, 0, np.degrees(a))).T + p, f0))
            v, f = _join(pieces)
            meshes.append(Mesh(el.id, v, f, el.item.material))
        elif isinstance(el, Row):
            pts = np.array(el.points, float)
            seg = np.diff(pts, axis=0)
            lens = np.hypot(seg[:, 0], seg[:, 1])
            dist = np.arange(0, lens.sum() + 1e-6, el.spacing)
            cum = np.concatenate([[0], np.cumsum(lens)])
            v0, f0 = shape_mesh(el.item)
            pieces = []
            for d in dist[:400]:
                k = min(np.searchsorted(cum, d, side="right") - 1, len(seg) - 1)
                p = pts[k] + seg[k] * ((d - cum[k]) / max(lens[k], 1e-9))
                yaw = np.degrees(np.arctan2(seg[k][1], seg[k][0]))
                pieces.append((v0 @ _rot((0, 0, yaw)).T + [p[0], p[1], ground.at(p[0], p[1])], f0))
            v, f = _join(pieces)
            meshes.append(Mesh(el.id, v, f, el.item.material))
        elif isinstance(el, Scatter):
            g = np.random.default_rng(el.seed)
            pieces = []
            for k in range(el.count):
                r = el.radius * np.sqrt(g.uniform())
                a = g.uniform(0, 2 * np.pi)
                x, y = el.center[0] + r * np.cos(a), el.center[1] + r * np.sin(a)
                size = g.uniform(el.size_min, el.size_max)
                v, f = _blob(size, el.seed * 1000 + k)
                pieces.append((v + [x, y, ground.at(x, y) + size * 0.2], f))
            v, f = _join(pieces)
            meshes.append(Mesh(el.id, v, f, el.material, smooth=True))
    return meshes, ground


def bounds(meshes: list[Mesh], skip=("terrain", "water")) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of the built parts (not the terrain or water)."""
    vs = [m.v for m in meshes if m.name not in skip] or [m.v for m in meshes]
    allv = np.vstack(vs)
    return allv.min(0), allv.max(0)
