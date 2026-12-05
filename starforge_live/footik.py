# SPDX-License-Identifier: Apache-2.0

"""Leg IK and rotation helpers for the live rig: analytic two-bone solve with a knee hint, bone aiming, and the
hips-height limit that keeps every planted foot reachable (so a planted foot never slides)."""

from __future__ import annotations

import math

import numpy as np

MAX_REACH = 0.999  # the IK never straightens a leg past this fraction of its length (a knee never locks)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_pow(m: np.ndarray, t: float) -> np.ndarray:
    """The rotation `m` scaled to the fraction `t` of its angle (same axis)."""
    angle = math.acos(min(max((m[0, 0] + m[1, 1] + m[2, 2] - 1.0) * 0.5, -1.0), 1.0))
    if angle < 1e-7:
        return np.eye(3)
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2.0 * math.sin(angle))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    a = t * angle
    return np.eye(3) + math.sin(a) * k + (1.0 - math.cos(a)) * (k @ k)


def quats_from_matrices(m: np.ndarray) -> np.ndarray:
    """xyzw unit quaternions (w >= 0) of rotation matrices (..., 3, 3)."""
    d = np.diagonal(m, axis1=-2, axis2=-1)  # each component's magnitude from the diagonal, its sign from the skew part
    s = np.array([[1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, 1.0, 1.0]])
    q = 0.5 * np.sqrt(np.maximum(1.0 + d @ s.T, 0.0))
    q[..., :3] = np.copysign(q[..., :3], np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def basis(direction: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Orthonormal frame (columns): `direction`, then `front` made perpendicular to it, then their cross product."""
    d = direction / math.sqrt(float(direction @ direction))
    f = front - d * float(d @ front)
    f = f / math.sqrt(float(f @ f))
    m = np.empty((3, 3))
    m[:, 0], m[:, 1] = d, f
    m[:, 2] = (d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0])
    return m


def aim(rest: np.ndarray, direction: np.ndarray, front: np.ndarray) -> np.ndarray:
    """World rotation (3x3) taking a bone's rest frame (`basis` of its rest direction and rest front) to the frame of
    `direction` and `front`: the bone points along `direction`, its front as close to `front` as it can."""
    return basis(direction, front) @ rest.T


def two_bone_ik(hip: np.ndarray, upper: float, lower: float, target: np.ndarray, pole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knee and ankle for an ankle target; the knee bends toward `pole` (any component along the leg is ignored).

    The reach is clamped to [|upper - lower| + 1 mm, MAX_REACH * (upper + lower)], so the knee never locks and never
    folds through; inside that range the ankle lands exactly on the target.
    """
    v = target - hip
    d = float(np.linalg.norm(v))
    u = v / d
    d_c = min(max(d, abs(upper - lower) + 1e-3), MAX_REACH * (upper + lower))
    n = pole - u * float(u @ pole)
    n /= np.linalg.norm(n)
    cos_a = (upper * upper + d_c * d_c - lower * lower) / (2.0 * upper * d_c)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    knee = hip + upper * (cos_a * u + sin_a * n)
    return knee, hip + d_c * u


def max_hips_height(hips_z: float, hip_joint: np.ndarray, ankle: np.ndarray, leg: float, reach: float) -> float:
    """Highest hips height at which an ankle stays within `reach * leg` of its hip joint (hip joint given at hips_z)."""
    dxy2 = float((hip_joint[0] - ankle[0]) ** 2 + (hip_joint[1] - ankle[1]) ** 2)
    r = reach * leg
    return hips_z - (hip_joint[2] - ankle[2]) + math.sqrt(max(r * r - dxy2, 0.0))


def smin(a: float, b: float, k: float) -> float:
    """C1 smooth minimum, never above min(a, b); blends within k of the crossing."""
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25
