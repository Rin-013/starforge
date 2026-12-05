"""Leg IK and rotation helpers: exact reach, knee toward the hint, no lock, matrix to quaternion."""
import math

import numpy as np

from starforge_core.schema import quat_rotate_vec
from starforge_live.footik import MAX_REACH, aim, basis, max_hips_height, quats_from_matrices, rot_pow, rot_x, rot_y, rot_z, two_bone_ik


def test_two_bone_ik_reaches_bends_toward_the_hint_and_never_locks():
    hip, up, lo = np.array([0.0, 0.0, 0.88]), 0.3855, 0.3998
    pole = np.array([0.0, 1.0, 0.0])
    for target in (np.array([0.05, 0.2, 0.15]), np.array([-0.02, -0.25, 0.3]), np.array([0.0, 0.0, 0.5])):
        knee, ankle = two_bone_ik(hip, up, lo, target, pole)
        assert np.allclose(ankle, target, atol=1e-9)
        assert abs(np.linalg.norm(knee - hip) - up) < 1e-9 and abs(np.linalg.norm(ankle - knee) - lo) < 1e-9
        line = (ankle - hip) / np.linalg.norm(ankle - hip)
        assert (knee - hip - line * ((knee - hip) @ line)) @ pole > 0.0  # knee bends forward
    knee, ankle = two_bone_ik(hip, up, lo, np.array([0.0, 0.0, -1.0]), pole)  # out of reach
    assert abs(np.linalg.norm(ankle - hip) - MAX_REACH * (up + lo)) < 1e-9 and knee[1] > hip[1]


def test_max_hips_height_puts_the_ankle_at_reach():
    hip_off, ankle = np.array([0.064, 0.0, -0.072]), np.array([0.05, 0.3, 0.1])
    z = max_hips_height(0.95, np.array([0.0, 0.0, 0.95]) + hip_off, ankle, 0.785, 0.995)
    assert abs(np.linalg.norm(np.array([0.0, 0.0, z]) + hip_off - ankle) - 0.995 * 0.785) < 1e-9


def test_aim_basis_and_quaternions():
    rest = basis(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
    m = aim(rest, np.array([0.0, 1.0, -1.0]), np.array([0.0, 1.0, 1.0]))
    assert np.allclose(m @ [0, 0, -1], np.array([0, 1, -1]) / math.sqrt(2)) and np.allclose(m.T @ m, np.eye(3))
    rng = np.random.default_rng(0)
    for _ in range(50):  # local rotations up to 150 degrees, the range the gait produces
        r = rot_z(rng.uniform(-1, 1)) @ rot_x(rng.uniform(-1, 1)) @ rot_y(rng.uniform(-1, 1))
        q = quats_from_matrices(r[None])[0]
        v = rng.normal(size=3)
        assert np.allclose(quat_rotate_vec(q, v), r @ v, atol=1e-9)
    half = rot_pow(rot_z(1.0), 0.5)
    assert np.allclose(half, rot_z(0.5))
