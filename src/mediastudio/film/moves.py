"""Turn a breakdown's camera move ("Slow push in", "Pan to follow", ...) into a camera path.

Pure numpy, so both the Blender key frame renderer and the tests can use it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Move:
    kind: str  # static, push, pull, pan, tilt, pan_tilt, track, arc, crane
    travels: bool  # the camera itself changes position (not only where it points)
    amount: float  # fraction of the distance or of the field of view, degrees, or metres
    sign: float = 1.0


def parse(move: str) -> Move:
    m = (move or "").lower()
    left = -1.0 if "left" in m else 1.0
    if "pan" in m and "tilt" in m:
        return Move("pan_tilt", False, 0.25)
    if "push" in m or "dolly in" in m or "creep" in m or "move in" in m:
        return Move("push", True, 0.15 if "handheld" in m or "slow" in m else 0.25)
    if "pull" in m or "dolly out" in m or "track back" in m or "backward" in m:
        return Move("pull", True, 0.25)
    if "arc" in m or "orbit" in m:
        return Move("arc", True, 20.0, left)
    if "track" in m or "truck" in m or "crab" in m:
        return Move("track", True, 0.1, left)
    if "crane" in m or "boom" in m:
        return Move("crane", True, 2.0, -1.0 if "down" in m else 1.0)
    if "tilt" in m:
        return Move("tilt", False, 0.3, -1.0 if "down" in m else 1.0)
    if "pan" in m:
        return Move("pan", False, 0.5 if "follow" in m else 0.3, left)
    return Move("static", False, 0.0)


def _rot_z(v: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def end_pose(move: Move, eye, target, lens_mm: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
    """Where the camera is and what it looks at when the move ends. Pans and tilts turn by a
    fraction of the lens's field of view, so the subject stays in frame on a long lens."""
    hfov = np.degrees(2 * np.arctan(18.0 / lens_mm))
    vfov = np.degrees(2 * np.arctan(18.0 / lens_mm / (16 / 9)))
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = target - eye
    dist = float(np.linalg.norm(d))
    fwd = d / max(dist, 1e-9)
    right = np.cross(fwd, [0, 0, 1.0])
    right = right / (np.linalg.norm(right) + 1e-9)
    k = move.kind
    if k == "push":
        return eye + d * move.amount, target
    if k == "pull":
        return eye - d * move.amount, target
    if k == "track":
        shift = right * move.sign * max(0.5, move.amount * dist)
        return eye + shift, target + shift
    if k == "arc":  # orbit round what it looks at; positive = anticlockwise seen from above
        return target - _rot_z(d, move.sign * move.amount), target
    if k == "crane":
        up = np.array([0, 0, move.sign * move.amount])
        return eye + up, target + up * 0.5
    if k in ("pan", "tilt", "pan_tilt"):
        v = d
        if k in ("pan", "pan_tilt"):  # pan right turns clockwise seen from above
            v = _rot_z(v, -move.sign * move.amount * hfov)
        if k in ("tilt", "pan_tilt"):
            horiz = float(np.hypot(v[0], v[1]))
            pitch = np.arctan2(v[2], horiz) + np.radians(move.sign * move.amount * vfov)
            scale = dist * np.cos(pitch) / max(horiz, 1e-9)
            v = np.array([v[0] * scale, v[1] * scale, dist * np.sin(pitch)])
        return eye, eye + v
    return eye, target
