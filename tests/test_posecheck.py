"""The pose-check source: each pose means what its name says, in engine axes. No browser."""
import numpy as np

from starforge_core.schema import quat_mul, quat_rotate_vec
from starforge_live import posecheck
from starforge_live.contract import LiveFrame

B = posecheck.BONES
RIGHT, FRONT, UP = np.eye(3)


def _held(name):
    i = [p[0] for p in posecheck.POSES].index(name)
    _, q, p = posecheck.pose_at(i * (posecheck.HOLD + posecheck.MOVE) + 0.5 * posecheck.HOLD)
    return q, p


def _dir(q, bone, rest):
    return quat_rotate_vec(q[B.index(bone)], np.asarray(rest, np.float32))


def test_t_pose_is_identity_and_arms_down_hang_down():
    q, p = _held("t_pose")
    assert np.allclose(q, [0, 0, 0, 1]) and np.allclose(p, [0, 0, posecheck.HIPS_HEIGHT])
    q, _ = _held("arms_down")
    assert _dir(q, "leftUpperArm", -RIGHT)[2] < -0.9  # her left arm rests along -X in T-pose
    assert _dir(q, "rightUpperArm", RIGHT)[2] < -0.9


def test_left_arm_forward_and_right_knee_up():
    q, _ = _held("left_arm_forward")
    d = _dir(q, "leftUpperArm", -RIGHT)
    assert d[1] > 0.8 and d[2] > 0.3  # forward and a little up
    assert _dir(q, "rightUpperArm", RIGHT)[2] < -0.9  # the other arm stays down
    q, _ = _held("right_knee_up")
    thigh = _dir(q, "rightUpperLeg", -UP)
    shin = quat_rotate_vec(quat_mul(q[B.index("rightUpperLeg")], q[B.index("rightLowerLeg")]), -UP)
    assert thigh[1] > 0.9 and shin[2] < -0.9  # thigh forward, shin hanging down
    assert np.allclose(q[B.index("leftUpperLeg")], [0, 0, 0, 1])


def test_turns_go_to_her_left():
    q, _ = _held("head_left")
    face = quat_rotate_vec(quat_mul(q[B.index("neck")], q[B.index("head")]), FRONT)
    assert face[0] < -0.7  # facing toward -X, her left
    q, _ = _held("turn_left")
    assert np.allclose(_dir(q, "hips", FRONT), -RIGHT, atol=1e-5)


def test_root_moves_right_and_toward_camera():
    assert np.allclose(_held("right_1m")[1], [1, 0, posecheck.HIPS_HEIGHT])
    assert np.allclose(_held("toward_camera_1m")[1], [0, 1, posecheck.HIPS_HEIGHT])


def test_step_is_smooth_and_loops():
    src = posecheck.PoseCheck()
    frames = [src.step(1 / 60) for _ in range(int(posecheck.PERIOD * 60) + 60)]
    assert isinstance(frames[0], LiveFrame) and frames[0].rotations.shape == (len(B), 4)
    q = np.stack([f.rotations for f in frames])
    p = np.stack([f.root_position for f in frames])
    assert np.abs(np.sum(q[1:] * q[:-1], -1)).min() > 0.995  # no jump between ticks, wrap included
    assert np.abs(np.diff(p, axis=0)).max() < 0.05
    assert np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-5)


def test_hold_stands_still_in_the_named_pose():
    src = posecheck.PoseCheck()
    src.command({"type": "hold", "pose": "arms_down"})
    frames = [src.step(1 / 60) for _ in range(300)]
    _, q, p = next(pose for pose in posecheck.POSES if pose[0] == "arms_down")
    assert all(np.allclose(f.rotations, q) and np.allclose(f.root_position, p) for f in frames)
    src.command({"type": "walk_to", "x": 1.0, "y": 0.0})  # ignored
    assert np.allclose(src.step(1 / 60).rotations, q)
