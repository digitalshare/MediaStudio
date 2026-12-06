"""Numpy helpers for the splat spike: 3DGS .ply IO, a synthetic splat scene,
a small reference rasteriser (the standard 3DGS image-space method) and PSNR.

No Blender dependency, so the reference image is independent of Cycles.
"""
from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814


# ---------- colour ----------
def srgb_to_linear(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# ---------- rotations ----------
def quat_to_mat(q):
    """(N,4) wxyz -> (N,3,3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def mat_to_quat(m):
    """(N,3,3) -> (N,4) wxyz. Assumes proper rotations."""
    t = np.trace(m, axis1=1, axis2=2)
    w = np.sqrt(np.maximum(0, 1 + t)) / 2
    x = np.copysign(np.sqrt(np.maximum(0, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2, m[:, 2, 1] - m[:, 1, 2])
    y = np.copysign(np.sqrt(np.maximum(0, 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2, m[:, 0, 2] - m[:, 2, 0])
    z = np.copysign(np.sqrt(np.maximum(0, 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2, m[:, 1, 0] - m[:, 0, 1])
    return np.stack([w, x, y, z], axis=1)


def mat_to_euler_xyz(m):
    """(N,3,3) -> (N,3) Blender XYZ euler (R = Rz @ Ry @ Rx)."""
    sy = -m[:, 2, 0]
    y = np.arcsin(np.clip(sy, -1, 1))
    x = np.arctan2(m[:, 2, 1], m[:, 2, 2])
    z = np.arctan2(m[:, 1, 0], m[:, 0, 0])
    return np.stack([x, y, z], axis=1)


# ---------- splat container ----------
class Splats:
    """Activated Gaussian parameters (world space)."""

    def __init__(self, xyz, scale, quat, opacity, rgb):
        self.xyz = np.asarray(xyz, np.float32)        # (N,3) centres
        self.scale = np.asarray(scale, np.float32)    # (N,3) sigma per axis
        self.quat = np.asarray(quat, np.float32)      # (N,4) wxyz
        self.opacity = np.asarray(opacity, np.float32)  # (N,) 0..1
        self.rgb = np.asarray(rgb, np.float32)        # (N,3) display (sRGB) colour, SH degree 0

    def __len__(self):
        return len(self.xyz)

    def subset(self, idx):
        return Splats(self.xyz[idx], self.scale[idx], self.quat[idx], self.opacity[idx], self.rgb[idx])


def load_ply(path) -> Splats:
    """Read a standard INRIA-format 3DGS .ply (binary little endian). Higher SH bands are ignored."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, typ, name = line.split()
                names.append((name, {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[typ]))
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype=np.dtype(names), count=n)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1)
    scale = np.exp(np.stack([data[f"scale_{i}"] for i in range(3)], 1))
    quat = np.stack([data[f"rot_{i}"] for i in range(4)], 1)
    opacity = 1 / (1 + np.exp(-data["opacity"]))
    rgb = np.clip(0.5 + SH_C0 * np.stack([data[f"f_dc_{i}"] for i in range(3)], 1), 0, 1)
    return Splats(xyz, scale, quat, opacity, rgb)


def load_splat(path) -> Splats:
    """Read the compact .splat format used by web viewers (32 bytes per Gaussian)."""
    dt = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    d = np.fromfile(path, dtype=dt)
    quat = (d["rot"].astype(np.float32) - 128) / 128
    return Splats(d["xyz"], d["scale"], quat, d["rgba"][:, 3] / 255.0, d["rgba"][:, :3] / 255.0)


def load_any(path) -> Splats:
    return load_splat(path) if str(path).endswith(".splat") else load_ply(path)


def save_ply(path, s: Splats):
    """Write a degree-0 INRIA-format 3DGS .ply."""
    n = len(s)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(k, "<f4") for k in names])
    arr["x"], arr["y"], arr["z"] = s.xyz.T
    fdc = (s.rgb - 0.5) / SH_C0
    for i in range(3):
        arr[f"f_dc_{i}"] = fdc[:, i]
        arr[f"scale_{i}"] = np.log(s.scale[:, i])
    o = np.clip(s.opacity, 1e-4, 1 - 1e-4)
    arr["opacity"] = np.log(o / (1 - o))
    for i in range(4):
        arr[f"rot_{i}"] = s.quat[:, i]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n).encode())
        f.write("".join(f"property float {k}\n" for k in names).encode())
        f.write(b"end_header\n")
        arr.tofile(f)


def synth_scene(n=50_000, seed=0) -> Splats:
    """A torus knot of thin, surface-aligned Gaussians over a checkered floor. Z is up."""
    rng = np.random.default_rng(seed)
    nk = int(n * 0.7)
    t = rng.uniform(0, 2 * np.pi, nk)
    p, q = 2, 3
    def knot(t):
        r = 1.0 + 0.45 * np.cos(q * t)
        return np.stack([r * np.cos(p * t), r * np.sin(p * t), 0.45 * np.sin(q * t) + 1.1], 1)
    c = knot(t)
    tan = knot(t + 1e-3) - c
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0])
    b1 = np.cross(tan, up); b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    b2 = np.cross(tan, b1)
    phi = rng.uniform(0, 2 * np.pi, nk)
    tube = 0.22
    nrm = np.cos(phi)[:, None] * b1 + np.sin(phi)[:, None] * b2
    xyz_k = c + tube * nrm
    tb = np.cross(nrm, tan)
    rot_k = np.stack([tan, tb, nrm], axis=2)          # columns: local x,y,z; z = surface normal
    scale_k = np.stack([rng.uniform(.02, .05, nk), rng.uniform(.012, .03, nk), rng.uniform(.003, .006, nk)], 1)
    hue = (t / (2 * np.pi) + 0.15 * np.sin(phi)) % 1.0
    rgb_k = np.clip(np.stack([np.abs(hue * 6 - 3) - 1, 2 - np.abs(hue * 6 - 2), 2 - np.abs(hue * 6 - 4)], 1), 0, 1)
    rgb_k = 0.15 + 0.8 * rgb_k * (0.75 + 0.25 * np.cos(phi)[:, None])
    op_k = rng.uniform(0.35, 0.95, nk)

    nf = n - nk
    r = 2.6 * np.sqrt(rng.uniform(0, 1, nf)); a = rng.uniform(0, 2 * np.pi, nf)
    xyz_f = np.stack([r * np.cos(a), r * np.sin(a), rng.normal(0, .004, nf)], 1)
    rot_f = np.tile(np.eye(3), (nf, 1, 1))
    scale_f = np.stack([rng.uniform(.03, .06, nf), rng.uniform(.03, .06, nf), np.full(nf, .004)], 1)
    chk = ((np.floor(xyz_f[:, 0] / .5) + np.floor(xyz_f[:, 1] / .5)) % 2)[:, None]
    rgb_f = chk * np.array([.82, .8, .74]) + (1 - chk) * np.array([.16, .17, .2])
    op_f = rng.uniform(0.6, 0.95, nf)

    rot = np.concatenate([rot_k, rot_f])
    return Splats(np.concatenate([xyz_k, xyz_f]), np.concatenate([scale_k, scale_f]), mat_to_quat(rot),
                  np.concatenate([op_k, op_f]), np.concatenate([rgb_k, rgb_f]))


# ---------- camera ----------
def look_at(eye, target, up=(0, 0, 1)):
    """Return (R, eye): rows of R are the camera right, up and forward axes in world space."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, f]), eye


# ---------- reference rasteriser ----------
def rasterise(s: Splats, R, eye, fov_y, w, h, blend="srgb", dilation=0.0):
    """Standard 3DGS image-space rendering: EWA projection + sorted front-to-back alpha blending.

    blend="srgb" blends display colours directly (what 3DGS training does);
    blend="linear" blends in linear light and encodes at the end (what a path tracer does).
    Returns float32 (h,w,3) display-referred sRGB in 0..1.
    """
    fy = (h / 2) / np.tan(fov_y / 2); fx = fy
    cam = (s.xyz - eye) @ R.T                         # x right, y up, z forward
    tx, ty = (w / 2) / fx, (h / 2) / fy               # tan of the half field of view
    z_ = np.maximum(cam[:, 2], 1e-6)
    # cull like the official rasteriser: behind the near plane or well outside the view
    keep = (cam[:, 2] > 0.2) & (np.abs(cam[:, 0] / z_) < 1.3 * tx) & (np.abs(cam[:, 1] / z_) < 1.3 * ty)
    idx = np.nonzero(keep)[0]
    cam = cam[idx]
    Rw = quat_to_mat(s.quat[idx])
    M = Rw * s.scale[idx][:, None, :]
    cov = M @ M.transpose(0, 2, 1)
    x, y, z = cam.T
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = fx / z; J[:, 0, 2] = -fx * x / z ** 2
    J[:, 1, 1] = -fy / z; J[:, 1, 2] = fy * y / z ** 2
    T = J @ R
    c2 = T @ cov @ T.transpose(0, 2, 1)
    c2[:, 0, 0] += dilation; c2[:, 1, 1] += dilation
    det = c2[:, 0, 0] * c2[:, 1, 1] - c2[:, 0, 1] ** 2
    ok = det > 1e-12
    inv = np.zeros_like(c2)
    inv[ok, 0, 0] = c2[ok, 1, 1] / det[ok]; inv[ok, 1, 1] = c2[ok, 0, 0] / det[ok]
    inv[ok, 0, 1] = inv[ok, 1, 0] = -c2[ok, 0, 1] / det[ok]
    u = fx * x / z + w / 2; v = h / 2 - fy * y / z
    rad = 3 * np.sqrt(np.maximum(c2[:, 0, 0], c2[:, 1, 1]))
    col = s.rgb[idx] if blend == "srgb" else srgb_to_linear(s.rgb[idx])
    op = s.opacity[idx]
    img = np.zeros((h, w, 3)); Tr = np.ones((h, w))
    for i in np.argsort(z):
        if not ok[i]:
            continue
        x0, x1 = int(max(0, np.floor(u[i] - rad[i]))), int(min(w, np.ceil(u[i] + rad[i]) + 1))
        y0, y1 = int(max(0, np.floor(v[i] - rad[i]))), int(min(h, np.ceil(v[i] + rad[i]) + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        dx = (np.arange(x0, x1) + 0.5 - u[i])[None, :]; dy = (np.arange(y0, y1) + 0.5 - v[i])[:, None]
        m = inv[i]
        e = m[0, 0] * dx * dx + 2 * m[0, 1] * dx * dy + m[1, 1] * dy * dy
        a = np.minimum(0.99, op[i] * np.exp(-0.5 * e))
        a[e > 9] = 0                                   # 3 sigma cut-off, same as the Cycles proxy
        t = Tr[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += (t * a)[..., None] * col[i]
        Tr[y0:y1, x0:x1] = t * (1 - a)
    if blend == "linear":
        img = linear_to_srgb(img)
    return np.clip(img, 0, 1).astype(np.float32)


def psnr(a, b):
    mse = float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1 / mse)
