"""Pure quaternion / vector math and two-bone IK for the stage performance controller.

No ``bpy`` here: this module imports and unit-tests under plain Python (stdlib + numpy).

Conventions
-----------
* Quaternions are ``[w, x, y, z]`` (numpy float arrays or lists), unit length.
* Vectors are 3-element numpy arrays. Frames are right-handed, Z up (the actor frame of the
  stage contract: +X = actor's right, +Y = forward, +Z = up).
* ``qmul(a, b)`` applies ``b`` first, then ``a`` (column-vector convention: ``R(a) @ R(b)``).

Two-bone IK
-----------
``solve_two_bone(root, l_upper, l_lower, target, pole)`` returns the elbow/knee and end positions
of a chain of the given segment lengths anchored at ``root`` that reaches ``target`` (clamped to
the reachable shell ``[|l1-l2|, l1+l2]``) with the middle joint in the half-plane of ``pole``.

``two_bone_ik(root, mid, end, target, pole)`` is the rotation form required by the contract. It
takes the *current* joint positions and returns ``(q_upper, q_lower)``:

* ``q_upper`` is a world-frame delta for the upper bone (rotates about ``root``);
* ``q_lower`` is the lower bone's delta in the *parent-local* sense (expressed in the frame
  before ``q_upper`` is applied), so that

  ``new_mid = root + R(q_upper) (mid - root)``
  ``new_end = new_mid + R(q_upper) R(q_lower) (end - mid)``

  which is exactly how the controller composes ``Q_child = Q_parent * q_local``.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------------------------------------
# vectors
# ---------------------------------------------------------------------------------------------

def vec(v: Iterable[float]) -> np.ndarray:
    return np.asarray(list(v), dtype=float).reshape(3)


def norm(v: np.ndarray) -> float:
    return float(math.sqrt(float(np.dot(v, v))))


def normalize(v: np.ndarray, fallback: Sequence[float] | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = norm(v)
    if n < EPS:
        if fallback is None:
            return np.zeros(3)
        return normalize(vec(fallback))
    return v / n


def cross(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """``np.cross`` of two 3-vectors, the same bits: numpy's general version costs 20 times more per call, and
    posing one frame needs thousands."""
    ax, ay, az = map(float, a)
    bx, by, bz = map(float, b)
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def any_perpendicular(v: np.ndarray) -> np.ndarray:
    v = normalize(v, (1, 0, 0))
    other = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    return normalize(cross(v, other))


def project_perp(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = normalize(axis)
    return v - np.dot(v, axis) * axis


def vslerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation of two directions (unit result). Extrapolates for t outside 0..1."""
    a = normalize(a, (0, 0, 1))
    b = normalize(b, (0, 0, 1))
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    ang = math.acos(d)
    if ang < 1e-6:
        return normalize(a + (b - a) * t, a)
    if math.pi - ang < 1e-4:
        # antiparallel: rotate about any perpendicular axis
        axis = any_perpendicular(a)
        return qrot(quat_axis_angle(axis, ang * t), a)
    s = math.sin(ang)
    return normalize(a * (math.sin((1 - t) * ang) / s) + b * (math.sin(t * ang) / s), a)


# ---------------------------------------------------------------------------------------------
# quaternions [w, x, y, z]
# ---------------------------------------------------------------------------------------------

def qidentity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0])


def qnormalize(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if n < EPS:
        return qidentity()
    q = q / n
    return q


def qcanon(q: Sequence[float]) -> np.ndarray:
    """Unit quaternion with non-negative w (same rotation)."""
    q = qnormalize(q)
    return -q if q[0] < 0 else q


def qmul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def qmul_all(*qs: Sequence[float]) -> np.ndarray:
    out = qidentity()
    for q in qs:
        out = qmul(out, q)
    return out


def qconj(q: Sequence[float]) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


qinv = qconj  # unit quaternions only


def qrot(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Rotate vector v by unit quaternion q."""
    # v + w t + u x t, t = 2 (u x v), written out per axis (see cross)
    w, ux, uy, uz = map(float, q)
    vx, vy, vz = map(float, v)
    tx, ty, tz = 2.0 * (uy * vz - uz * vy), 2.0 * (uz * vx - ux * vz), 2.0 * (ux * vy - uy * vx)
    return np.array([vx + w * tx + (uy * tz - uz * ty), vy + w * ty + (uz * tx - ux * tz),
                     vz + w * tz + (ux * ty - uy * tx)])


def quat_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    axis = normalize(vec(axis))
    if norm(axis) < EPS:
        return qidentity()
    h = 0.5 * angle
    s = math.sin(h)
    return np.array([math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s])


def quat_from_rotvec(rv: Sequence[float]) -> np.ndarray:
    rv = np.asarray(rv, dtype=float)
    ang = norm(rv)
    if ang < 1e-12:
        return qnormalize([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]])
    return quat_axis_angle(rv / ang, ang)


def quat_to_rotvec(q: Sequence[float]) -> np.ndarray:
    q = qcanon(q)
    v = q[1:]
    s = norm(v)
    if s < 1e-12:
        return 2.0 * v
    ang = 2.0 * math.atan2(s, float(q[0]))
    return v * (ang / s)


def quat_angle(q: Sequence[float]) -> float:
    q = qcanon(q)
    return 2.0 * math.atan2(norm(q[1:]), float(q[0]))


def quat_between(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Shortest-arc rotation taking direction a to direction b."""
    a = normalize(vec(a))
    b = normalize(vec(b))
    if norm(a) < EPS or norm(b) < EPS:
        return qidentity()
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1 - 1e-12:
        return qidentity()
    if d < -1 + 1e-9:
        return quat_axis_angle(any_perpendicular(a), math.pi)
    axis = cross(a, b)
    q = np.array([1.0 + d, axis[0], axis[1], axis[2]])
    return qnormalize(q)


def qslerp(a: Sequence[float], b: Sequence[float], t: float) -> np.ndarray:
    """Slerp along the shortest arc; t may leave 0..1 (extrapolation, used for overshoot)."""
    a = qnormalize(a)
    b = qnormalize(b)
    if float(np.dot(a, b)) < 0:
        b = -b
    delta = qmul(qconj(a), b)
    rv = quat_to_rotvec(delta)
    return qnormalize(qmul(a, quat_from_rotvec(rv * t)))


def qpow(q: Sequence[float], t: float) -> np.ndarray:
    return quat_from_rotvec(quat_to_rotvec(q) * t)


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return qcanon(q)


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = qnormalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def frame_from(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Orthonormal 3x3 frame (columns) whose first axis is ``primary`` and second lies in the
    plane of ``primary``/``secondary``."""
    a = normalize(primary, (1, 0, 0))
    b = normalize(project_perp(secondary, a), any_perpendicular(a))
    c = cross(a, b)
    return np.column_stack([a, b, c])


def quat_align(prim_from, sec_from, prim_to, sec_to) -> np.ndarray:
    """Rotation taking frame (prim_from, sec_from) onto (prim_to, sec_to); primaries match
    exactly, secondaries as closely as possible."""
    f0 = frame_from(vec(prim_from), vec(sec_from))
    f1 = frame_from(vec(prim_to), vec(sec_to))
    return quat_from_matrix(f1 @ f0.T)


def swing_twist(q: Sequence[float], axis: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Decompose q = swing * twist with twist about ``axis`` (unit)."""
    q = qcanon(q)
    axis = normalize(vec(axis))
    p = np.dot(q[1:], axis) * axis
    twist = np.array([q[0], p[0], p[1], p[2]])
    if np.linalg.norm(twist) < 1e-9:
        twist = qidentity()
    else:
        twist = qnormalize(twist)
    swing = qmul(q, qconj(twist))
    return qnormalize(swing), twist


def euler_deg_to_quat(pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Actor-frame Euler angles in degrees, applied yaw (Z) * pitch (X) * roll (Y).

    * pitch > 0 bends forward / looks down (rotation about +X by -pitch);
    * yaw   > 0 turns toward the actor's left (counter-clockwise from above, about +Z);
    * roll  > 0 tilts the top toward the actor's right (about +Y by +roll).
    """
    qy = quat_axis_angle((0, 0, 1), math.radians(yaw))
    qp = quat_axis_angle((1, 0, 0), -math.radians(pitch))
    qr = quat_axis_angle((0, 1, 0), math.radians(roll))
    return qmul(qy, qmul(qp, qr))


def rotz(deg: float) -> np.ndarray:
    return quat_axis_angle((0, 0, 1), math.radians(deg))


def normalized_to_basis(q_actor, k_actor_to_arm, rest_rot):
    """Convert a normalized actor-frame local rotation to a pose-bone basis rotation.

    ``k_actor_to_arm`` rotates actor-frame axes into armature axes; ``rest_rot`` is the bone's
    rest orientation in armature space. Blender composes ``W_b = W_p Rest_p^-1 Rest_b Basis_b``;
    with ``W_b = Qa_b Rest_b`` and ``Qa_b = Qa_p qa_b`` this gives
    ``Basis_b = Rest_b^-1 qa_b Rest_b`` where ``qa_b = K q_actor K^-1``.
    """
    qa = qmul(qmul(k_actor_to_arm, q_actor), qconj(k_actor_to_arm))
    return qnormalize(qmul(qmul(qconj(rest_rot), qa), rest_rot))


# ---------------------------------------------------------------------------------------------
# two-bone IK
# ---------------------------------------------------------------------------------------------

def solve_two_bone(root, l_upper: float, l_lower: float, target, pole, *, max_reach: float = 0.9995):
    """Positions of a two-bone chain reaching ``target``.

    Returns ``(mid, end, reached)``. ``end`` equals ``target`` when it is reachable (inside
    ``[|l1-l2|, l1+l2]`` scaled by ``max_reach``); otherwise the chain points at the target and
    stops on the reachable shell (``reached`` False). The middle joint bends toward ``pole``.
    """
    root = vec(root)
    target = vec(target)
    pole = vec(pole)
    a, b = float(l_upper), float(l_lower)
    to = target - root
    dist = norm(to)
    u = normalize(to, (0, 0, -1))
    lo = abs(a - b) + 1e-6
    hi = (a + b) * max_reach
    d = min(max(dist, lo), hi)
    reached = abs(d - dist) < 1e-9
    v = project_perp(pole - root, u)
    if norm(v) < 1e-9:
        v = any_perpendicular(u)
    v = normalize(v)
    cos_a = (a * a + d * d - b * b) / (2.0 * a * d)
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    mid = root + a * (cos_a * u + sin_a * v)
    end = root + d * u
    return mid, end, reached


def two_bone_ik(root, mid, end, target, pole):
    """Rotations that move the chain (root, mid, end) so ``end`` reaches ``target``.

    See the module docstring for the composition convention. Returns ``(q_upper, q_lower)``.
    The bend plane of the result contains ``pole``; the upper bone's twist is chosen so the
    chain's existing bend plane maps onto the new one (or minimal swing when it was straight).
    """
    root, mid, end = vec(root), vec(mid), vec(end)
    l1 = norm(mid - root)
    l2 = norm(end - mid)
    new_mid, new_end, _ = solve_two_bone(root, l1, l2, target, pole)
    a_old = mid - root
    b_old = end - mid
    a_new = new_mid - root
    b_new = new_end - new_mid
    n_old = cross(a_old, b_old)
    n_new = cross(a_new, b_new)
    if norm(n_old) > 1e-6 * l1 * l2 and norm(n_new) > 1e-6 * l1 * l2:
        q_upper = quat_align(a_old, cross(n_old, a_old), a_new, cross(n_new, a_new))
    else:
        q_upper = quat_between(a_old, a_new)
    # lower: in the pre-upper frame, take b_old onto R(q_upper)^-1 b_new
    b_local_target = qrot(qconj(q_upper), b_new)
    q_lower = quat_between(b_old, b_local_target)
    return qnormalize(q_upper), qnormalize(q_lower)


# ---------------------------------------------------------------------------------------------
# analytic second-order (spring-damper) responses, pure functions of time
# ---------------------------------------------------------------------------------------------

def spring_ramp_response(tau, omega: float, zeta: float):
    """Response of x'' + 2 zeta omega x' + omega^2 x = omega^2 u to the unit ramp u = tau (tau>=0),
    starting at rest. Vectorised over ``tau``; zero for tau <= 0."""
    zeta = min(max(float(zeta), 0.05), 0.985)
    omega = max(float(omega), 1e-3)
    tau = np.asarray(tau, dtype=float)
    tp = np.maximum(tau, 0.0)
    wd = omega * math.sqrt(1.0 - zeta * zeta)
    e = np.exp(-zeta * omega * tp)
    r = tp - 2 * zeta / omega + e * ((2 * zeta / omega) * np.cos(wd * tp)
                                     + ((2 * zeta * zeta - 1) / wd) * np.sin(wd * tp))
    return np.where(tau > 0, r, 0.0)


def spring_filter_pwl(knots: Sequence[tuple[float, float]], t: float, omega: float, zeta: float) -> float:
    """Spring-damper output at time ``t`` driven by the piecewise-linear signal through
    ``knots`` [(time, value), ...] (value held constant before the first and after the last
    knot). Exact superposition of ramp responses; a pure function of ``t``."""
    if not knots:
        return 0.0
    ts = [float(k[0]) for k in knots]
    vs = [float(k[1]) for k in knots]
    base = vs[0]
    out = base
    prev_slope = 0.0
    for i in range(len(ts)):
        if i + 1 < len(ts):
            dt = ts[i + 1] - ts[i]
            slope = (vs[i + 1] - vs[i]) / dt if dt > 1e-9 else 0.0
            if dt <= 1e-9 and vs[i + 1] != vs[i]:
                # a jump: approximate by a very fast ramp
                dt = 1e-3
                slope = (vs[i + 1] - vs[i]) / dt
                ts[i + 1] = ts[i] + dt
        else:
            slope = 0.0
        ds = slope - prev_slope
        if ds != 0.0 and t > ts[i]:
            out += ds * float(spring_ramp_response(t - ts[i], omega, zeta))
        prev_slope = slope
    return out


def pwl(knots: Sequence[tuple[float, float]], t: float) -> float:
    """Plain piecewise-linear evaluation (held at the ends)."""
    if not knots:
        return 0.0
    if t <= knots[0][0]:
        return float(knots[0][1])
    for (t0, v0), (t1, v1) in zip(knots, knots[1:]):
        if t <= t1:
            if t1 - t0 < 1e-12:
                return float(v1)
            return float(v0 + (v1 - v0) * (t - t0) / (t1 - t0))
    return float(knots[-1][1])


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)
