"""An OpenPose (COCO 18) skeleton for a stand-in that walks and gestures.

Pure Python, in the stand-in's own frame: metres, facing +Y, its right hand on +X, feet at z = 0
(see ``blender.add_mannequin``). ``skeleton(state)`` bends the rest pose for a
``blocking.State``: a walk cycle driven by the distance walked (legs swing from the hips, knees
bend on the swing, arms counter-swing, the body bobs), then gestures blended in by weight.
"""

from __future__ import annotations

import math

from .blocking import STRIDE, WALK_SPEED, State

Point = tuple[float, float, float]

REST: dict[int, Point] = {
    0: (0, 0.11, 1.56),  # nose
    1: (0, 0, 1.42),  # neck
    2: (0.22, 0, 1.38),
    3: (0.25, 0, 1.08),
    4: (0.25, 0, 0.8),  # right shoulder, elbow, wrist
    5: (-0.22, 0, 1.38),
    6: (-0.25, 0, 1.08),
    7: (-0.25, 0, 0.8),  # left
    8: (0.1, 0, 0.84),
    9: (0.1, 0, 0.43),
    10: (0.1, 0, 0.04),  # right hip, knee, ankle
    11: (-0.1, 0, 0.84),
    12: (-0.1, 0, 0.43),
    13: (-0.1, 0, 0.04),  # left
    14: (0.04, 0.1, 1.6),
    15: (-0.04, 0.1, 1.6),  # right eye, left eye
    16: (0.1, 0.02, 1.58),
    17: (-0.1, 0.02, 1.58),  # right ear, left ear
}
FACE = {0, 14, 15}
HEAD = {0, 14, 15, 16, 17}
NECK = REST[1]

# Arm poses for gestures: (elbow, wrist) for the right arm (left mirrored where both move).
ARMS: dict[str, dict[int, Point]] = {
    "hand_out": {3: (0.24, 0.24, 1.22), 4: (0.18, 0.5, 1.24)},
    "point": {3: (0.24, 0.28, 1.32), 4: (0.22, 0.58, 1.42)},
    "raise_hand": {3: (0.36, 0.06, 1.6), 4: (0.3, 0.1, 1.86)},
    "both_hands_forward": {
        3: (0.22, 0.14, 1.08),
        4: (0.1, 0.34, 1.1),
        6: (-0.22, 0.14, 1.08),
        7: (-0.1, 0.34, 1.1),
    },
    "hands_on_rail": {
        3: (0.26, 0.12, 1.1),
        4: (0.2, 0.36, 0.96),
        6: (-0.26, 0.12, 1.1),
        7: (-0.2, 0.36, 0.96),
    },
}
# Head poses: rotation of the head points about the neck (pitch down +, yaw left +), radians.
HEADS: dict[str, tuple[float, float]] = {
    "look_down": (0.55, 0.0),
    "look_up": (-0.5, 0.0),
    "look_left": (0.0, 1.05),
    "look_right": (0.0, -1.05),
}


def _rot_x(p: Point, pivot: Point, a: float) -> Point:
    """Rotate about an axis along X through pivot: positive a swings forward (+Y) and up."""
    y, z = p[1] - pivot[1], p[2] - pivot[2]
    c, s = math.cos(a), math.sin(a)
    return (p[0], pivot[1] + y * c - z * s, pivot[2] + y * s + z * c)


def _head(p: Point, pitch: float, yaw: float) -> Point:
    x, y, z = (p[0] - NECK[0], p[1] - NECK[1], p[2] - NECK[2])
    c, s = math.cos(pitch), math.sin(pitch)  # pitch down: forward and lower
    y, z = y * c + z * s * 0.35, z - y * s
    c, s = math.cos(yaw), math.sin(yaw)  # yaw left: towards -X
    x, y = x * c - y * s, x * s + y * c
    return (NECK[0] + x, NECK[1] + y, NECK[2] + z)


def _yaw(p: Point, pivot: Point, a: float) -> Point:
    """Turn about a vertical axis through pivot: positive a turns forward (+Y) to the left (-X)."""
    x, y = p[0] - pivot[0], p[1] - pivot[1]
    c, s = math.cos(a), math.sin(a)
    return (pivot[0] + x * c - y * s, pivot[1] + x * s + y * c, p[2])


AIMED = {"hand_out", "point"}  # gestures that reach towards someone (State.aim_deg)


def _mix(a: Point, b: Point, w: float) -> Point:
    return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w)


def skeleton(state: State | None) -> dict[int, Point]:
    """The 18 keypoints for this moment of the blocking (the rest pose when ``state`` is
    None)."""
    pts = dict(REST)
    if state is None:
        return pts
    amount = min(state.speed / WALK_SPEED, 1.0)
    if amount > 0.02:
        phase = 2 * math.pi * state.walked / STRIDE
        swing = 0.42 * amount * math.sin(phase)
        for hip, knee, ankle, sign in ((8, 9, 10, 1), (11, 12, 13, -1)):
            a = sign * swing  # right leg forward when sin > 0
            pts[knee] = _rot_x(REST[knee], REST[hip], a)
            pts[ankle] = _rot_x(REST[ankle], REST[hip], a)
            # the knee bends while the leg swings through (moving forward)
            bend = 0.7 * amount * max(0.0, sign * math.cos(phase))
            pts[ankle] = _rot_x(pts[ankle], pts[knee], -bend)
        for shoulder, elbow, wrist, sign in ((2, 3, 4, -1), (5, 6, 7, 1)):
            a = sign * swing * 0.8  # arms counter the legs
            pts[elbow] = _rot_x(REST[elbow], REST[shoulder], a)
            pts[wrist] = _rot_x(REST[wrist], REST[shoulder], a * 1.3)
        bob = 0.025 * amount * abs(math.cos(phase))
        pts = {k: (p[0], p[1], p[2] + bob) if k not in (10, 13) else p for k, p in pts.items()}
    for name, w in state.gestures.items():
        if w <= 0:
            continue
        for k, p in ARMS.get(name, {}).items():
            if name in AIMED and state.aim_deg:
                p = _yaw(p, REST[2], math.radians(state.aim_deg))
            pts[k] = _mix(pts[k], p, w)
        if name in HEADS:
            pitch, yaw = HEADS[name]
            for k in HEAD:
                pts[k] = _mix(pts[k], _head(pts[k], pitch, yaw), w)
    return pts


def faces_away(head_bearing_deg: float, view_bearing_deg: float) -> bool:
    """True when a head facing ``head_bearing_deg`` is seen from behind by a camera looking along
    ``view_bearing_deg``: its face points are then hidden."""
    d = (head_bearing_deg - view_bearing_deg + 180) % 360 - 180
    return abs(d) < 80


def head_yaw_deg(state: State | None) -> float:
    """How far the head is turned from the body (left positive), for the face test."""
    if state is None:
        return 0.0
    yaw = 0.0
    for name, w in state.gestures.items():
        if name in HEADS:
            yaw += math.degrees(HEADS[name][1]) * w
    return yaw
