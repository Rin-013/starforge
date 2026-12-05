# SPDX-License-Identifier: Apache-2.0

"""A MotionSource that proves the axes: a fixed tour of poses, each held, with eased moves between them.

Read it with the stage: when she faces the camera her LEFT arm is on the viewer's right, a turn to her left
shows the viewer her right side, and +X engine (her right) is the viewer's left.
"""

from __future__ import annotations

import numpy as np

from starforge_core.schema import quat_from_axis_angle, quat_mul, quat_normalize
from starforge_live.contract import LiveFrame

BONES = (
    "hips", "spine", "chest", "neck", "head",
    "leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm",
    "leftUpperLeg", "leftLowerLeg", "rightUpperLeg", "rightLowerLeg",
)
HIPS_HEIGHT = 0.952  # metres above the floor at rest, for the avatar this was made with
HOLD = 1.0  # seconds each pose is held
MOVE = 0.7  # seconds of eased move between poses

_X, _Y, _Z = np.eye(3, dtype=np.float32)


def _q(axis: np.ndarray, deg: float) -> np.ndarray:
    return quat_from_axis_angle(axis, np.radians(deg))


_DOWN = {"leftUpperArm": _q(_Y, -75), "rightUpperArm": _q(_Y, 75)}  # arms from T-pose to her sides


def _pose(name: str, rot: dict[str, np.ndarray], root: tuple[float, float] = (0.0, 0.0)) -> tuple:
    q = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(BONES), 1))
    for bone, r in rot.items():
        q[BONES.index(bone)] = r
    return name, q, np.array([root[0], root[1], HIPS_HEIGHT], dtype=np.float32)


_FRONT = _pose("front", _DOWN)
POSES = (
    _pose("t_pose", {}),
    _pose("arms_down", _DOWN),
    # left arm swung forward (about up) then lifted 30 degrees (about her right axis)
    _pose("left_arm_forward", {**_DOWN, "leftUpperArm": quat_mul(_q(_X, 30), _q(_Z, -90))}),
    _pose("right_knee_up", {**_DOWN, "rightUpperLeg": _q(_X, 80), "rightLowerLeg": _q(_X, -90)}),
    _pose("head_left", {**_DOWN, "neck": _q(_Z, 25), "head": _q(_Z, 35)}),
    _pose("turn_left", {**_DOWN, "hips": _q(_Z, 90)}),
    _FRONT,
    _pose("right_1m", _DOWN, (1.0, 0.0)),
    _FRONT,
    _pose("toward_camera_1m", _DOWN, (0.0, 1.0)),
    _FRONT,
)
PERIOD = len(POSES) * (HOLD + MOVE)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    theta = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    s = np.sin(theta)
    small = s < 1e-5
    wa = np.where(small, 1 - t, np.sin((1 - t) * theta) / np.where(small, 1, s))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1, s))
    return quat_normalize(wa * a + wb * b)


def pose_at(t: float) -> tuple[str, np.ndarray, np.ndarray]:
    """(name of the pose held or being left, rotations, hips position) at time t; the tour loops."""
    t = t % PERIOD
    i, u = int(t // (HOLD + MOVE)), t % (HOLD + MOVE)
    name, q0, p0 = POSES[i]
    if u <= HOLD:
        return name, q0, p0
    _, q1, p1 = POSES[(i + 1) % len(POSES)]
    s = (u - HOLD) / MOVE
    s = s * s * (3 - 2 * s)
    return name, _slerp(q0, q1, s), (p0 + (p1 - p0) * s).astype(np.float32)


class PoseCheck:
    """MotionSource: the pose tour. {"type": "hold", "pose": name} stands still in one pose (for settling checks);
    other commands are ignored."""

    bones = BONES

    def __init__(self) -> None:
        self.time = 0.0
        self.held: tuple | None = None

    def step(self, dt: float) -> LiveFrame:
        self.time += dt
        _, q, p = self.held or pose_at(self.time)
        return LiveFrame(self.time, p, q)

    def command(self, cmd: dict) -> None:
        if cmd.get("type") == "hold":
            self.held = next(pose for pose in POSES if pose[0] == cmd["pose"])
