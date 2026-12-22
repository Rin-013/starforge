"""Looser arms (starforge.live.arms): what is loosened, what is left alone, and that it is done from the past only."""
import dataclasses
import math

import numpy as np
import pytest

from starforge.live.arms import Arms, loosen
from starforge.live.footik import quats_from_matrices, rot_x, rot_y
from starforge.live.retarget import Clip, joint_positions, matrices

FPS, DEG = 30.0, math.pi / 180.0
BODY = ("hips", "spine", "chest", "neck", "head", *(f"{s}{b}" for s in ("left", "right") for b in (
    "UpperLeg", "LowerLeg", "Foot", "Toes", "Shoulder", "UpperArm", "LowerArm", "Hand")))


def stiff(rig, seconds=5.0, stop=3.0, speed=1.1, raised=None, low=0.0, fps=FPS):
    """She sets off, walks at `speed` until `stop`, then stands. Her arms are carried 25 degrees out and bent 35 at the elbow,
    and hardly swing. `raised(t)`: how far (0 to 1) her right arm is up beside her head. `low`: hips lowered (m)."""
    n = round(seconds * fps) + 1
    t = np.arange(n) / fps
    pace = speed * np.clip(np.minimum(t, stop - t) / 0.4, 0.0, 1.0)
    y = np.concatenate([[0.0], np.cumsum(pace[1:]) / fps])
    names = tuple(b for b in rig.names if b in BODY)
    m = np.tile(np.eye(3), (n, len(names), 1, 1))
    for f in range(n):
        thigh = 25.0 * DEG * (pace[f] / max(speed, 1e-9)) * math.sin(2 * math.pi * 0.95 * t[f])
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            up = 0.0 if raised is None or side == "left" else raised(t[f])
            m[f, names.index(f"{side}UpperLeg")] = rot_x(-sgn * thigh)
            m[f, names.index(f"{side}UpperArm")] = rot_x(sgn * 0.2 * thigh - 8.0 * DEG) @ rot_y(sgn * (65.0 - 125.0 * up) * DEG)
            m[f, names.index(f"{side}LowerArm")] = rot_y(sgn * 25.0 * DEG) @ np.array(
                [[math.cos(35 * DEG), -sgn * math.sin(35 * DEG), 0], [sgn * math.sin(35 * DEG), math.cos(35 * DEG), 0], [0, 0, 1.0]])
    root = np.stack([0 * y, y, np.full(n, rig.rest_world[0, 2] - low)], 1).astype(np.float32)
    return Clip(names, fps, root, quats_from_matrices(m).astype(np.float32), np.ones((n, 2), bool))


def forward(clip, rig, side, a="UpperArm", b="LowerArm"):
    """Degrees the bone points forward of straight down."""
    p = joint_positions(clip, rig)
    d = p[:, clip.bones.index(side + b)] - p[:, clip.bones.index(side + a)]
    return np.degrees(np.arctan2(d[:, 1], -d[:, 2]))


def body(clip):
    return clip.quats[:, [clip.bones.index(b) for b in BODY]]


def test_only_the_arms_are_written_and_fingers_are_added(her_rig):
    clip = stiff(her_rig)
    out = loosen(clip, her_rig)
    kept = [b for b in clip.bones if not b.endswith(("Arm", "Hand"))]
    for b in kept:
        assert np.array_equal(out.quats[:, out.bones.index(b)], clip.quats[:, clip.bones.index(b)]), b
    assert np.array_equal(out.root, clip.root) and np.array_equal(out.planted, clip.planted)
    assert out.bones == her_rig.subset(out.bones).names and "leftIndexProximal" in out.bones
    assert np.allclose(np.linalg.norm(out.quats, axis=-1), 1.0, atol=1e-5)


def test_walking_the_arms_swing_against_their_legs_and_the_forearm_follows_later(her_rig):
    clip = stiff(her_rig)
    out, walk = loosen(clip, her_rig), slice(30, 75)
    for side in ("left", "right"):
        was, arm = forward(clip, her_rig, side)[walk], forward(out, her_rig, side)[walk]
        leg = forward(out, her_rig, side, "UpperLeg", "LowerLeg")[walk]
        assert np.ptp(arm) > 25.0 > 15.0 > np.ptp(was)
        assert np.corrcoef(arm, leg)[0, 1] < -0.9
        fore = forward(out, her_rig, side, "LowerArm", "Hand")
        late = [np.corrcoef(forward(out, her_rig, side)[walk], fore[30 + k:75 + k])[0, 1] for k in range(6)]
        assert np.argmax(late) >= 1
        assert np.ptp(fore[walk] - arm) > 10.0  # the elbow bends and opens


def test_after_a_stop_an_arm_swings_past_where_it_comes_to_rest_and_settles_there(her_rig):
    out = loosen(stiff(her_rig), her_rig)
    for side in ("left", "right"):
        arm = forward(out, her_rig, side)
        rest = arm[-1]
        assert 0.5 < np.abs(arm[92:120] - rest).max() < 20.0
        assert np.abs(arm[-15:] - rest).max() < 0.3


def test_standing_the_arms_come_nearer_the_body_and_the_elbows_open(her_rig):
    clip = stiff(her_rig, speed=0.0)
    out = loosen(clip, her_rig)
    was, now = joint_positions(clip, her_rig)[-1], joint_positions(out, her_rig)[-1]
    for side in ("left", "right"):
        elbow = [abs(p[c.bones.index(side + "LowerArm"), 0]) for p, c in ((was, clip), (now, out))]
        assert elbow[1] < elbow[0] - 0.03
        assert abs(out.quats[-1, out.bones.index(side + "LowerArm"), 3]) > abs(clip.quats[-1, clip.bones.index(side + "LowerArm"), 3])


def test_an_arm_that_is_up_is_left_alone_and_the_other_still_loosened(her_rig):
    clip = stiff(her_rig, raised=lambda t: 1.0)
    out = loosen(clip, her_rig)
    for b in ("rightUpperArm", "rightLowerArm", "rightHand"):
        assert np.array_equal(out.quats[:, out.bones.index(b)], clip.quats[:, clip.bones.index(b)])
    assert not np.array_equal(out.quats[:, out.bones.index("leftUpperArm")], clip.quats[:, clip.bones.index("leftUpperArm")])


def test_a_wave_out_of_a_stand_keeps_its_shape_and_nothing_pops(her_rig):
    rise = lambda t: float(np.interp(t, [1.0, 1.6, 3.0, 3.6], [0, 1, 1, 0]))  # noqa: E731
    clip = stiff(her_rig, speed=0.0, raised=lambda t: rise(t) ** 2 * (3 - 2 * rise(t)))
    out = loosen(clip, her_rig)
    k = [out.bones.index(b) for b in ("rightUpperArm", "rightLowerArm", "rightHand")]
    j = [clip.bones.index(b) for b in ("rightUpperArm", "rightLowerArm", "rightHand")]
    assert np.array_equal(out.quats[72:88, k], clip.quats[72:88, j])  # the top of the wave is the clip's own
    acc = [np.abs(np.diff(joint_positions(c, her_rig)[:, c.bones.index("rightHand")], 2, axis=0)).max() for c in (clip, out)]
    assert acc[1] < 1.6 * acc[0]


@pytest.mark.parametrize("how", [dict(low=0.3), dict(speed=3.0, stop=9.0)])
def test_a_body_that_neither_walks_nor_stands_is_left_alone(her_rig, how):
    clip = stiff(her_rig, **how)
    out = loosen(clip, her_rig)
    n = 0 if "low" in how else 60  # a run shows itself once she is up to speed
    assert np.array_equal(body(out)[n:], body(clip)[n:])
    if "low" in how:
        assert out is clip


def test_each_frame_comes_from_the_past_only_and_the_same_at_any_rate(her_rig):
    clip = stiff(her_rig)
    whole = loosen(clip, her_rig)
    cut = Clip(clip.bones, clip.fps, clip.root[:61], clip.quats[:61], clip.planted[:61])
    assert np.array_equal(body(loosen(cut, her_rig)), body(whole)[:61])
    fast = loosen(stiff(her_rig, fps=60.0), her_rig)
    a, b = forward(whole, her_rig, "left"), forward(fast, her_rig, "left")[::2]
    assert np.abs(a - b)[15:].max() < 3.0


def test_the_first_frame_is_already_at_rest(her_rig):
    clip = stiff(her_rig, speed=0.0)
    arms = Arms(her_rig, clip.bones)
    a, b = (arms.step(1 / FPS, clip.root[t], clip.quats[t], clip.planted[t]) for t in (0, 1))
    turned = matrices(a) @ np.swapaxes(matrices(b), -1, -2)
    assert np.degrees(np.arccos(((np.trace(turned, axis1=1, axis2=2) - 1) / 2).clip(-1, 1))).max() < 0.1


def test_an_arm_rests_at_her_outline_and_its_forearm_hangs_in_from_the_elbow(her_rig):
    around, z = np.meshgrid(np.linspace(0.0, 2.0 * math.pi, 48), np.linspace(0.7, 0.9, 11))  # a wide skirt
    skin = np.stack([0.18 * np.cos(around), 0.13 * np.sin(around), z], -1).reshape(-1, 3)
    rig = dataclasses.replace(her_rig, hip_skin=skin, arm_radius=0.02, thigh_radius=0.06)
    clip = stiff(rig)
    for c, clear in ((loosen(clip, her_rig), False), (loosen(clip, rig), True)):
        p, own = joint_positions(c, her_rig), c.bones.index
        deep = []  # how far inside the skirt the middle of a forearm comes (m)
        for side in ("left", "right"):
            elbow, hand = p[:, own(side + "LowerArm")], p[:, own(side + "Hand")]
            arm = np.linspace(elbow, hand, 9, axis=1) - (clip.root - her_rig.rest_world[0])[:, None]
            inside = 1.0 - np.linalg.norm(arm[..., :2] / [0.18, 0.13], axis=-1)
            deep.append(0.13 * inside[(arm[..., 2] > 0.7) & (arm[..., 2] < 0.9)].max())
            if clear:
                upper = np.degrees(np.arcsin(abs((elbow - p[:, own(side + "UpperArm")])[-1, 0]) / 0.213))
                fore = np.degrees(np.arcsin(abs((hand - elbow)[-1, 0]) / 0.243))
                assert fore < upper - 5.0, (upper, fore)
        assert (max(deep) < 0.01) == clear, deep  # it gives: her sleeve sinks in by at most three centimetres


def test_a_hanging_hand_droops_from_its_wrist_and_turns_its_palm_to_the_thigh(her_rig):
    clip = stiff(her_rig, speed=0.0)
    turned = clip.quats.copy()
    for side, sgn in (("left", -1.0), ("right", 1.0)):  # thumbs in by 50 degrees, as a generated arm comes
        k = clip.bones.index(side + "Hand")
        turned[:, k] = quats_from_matrices(matrices(clip.quats[:, k]) @ rot_x(sgn * 50.0 * DEG))
    clip = dataclasses.replace(clip, quats=turned)
    thumb = []
    for c in (clip, loosen(clip, her_rig)):
        world, sub = {}, her_rig.subset(c.bones)
        for k, m in enumerate(matrices(c.quats[-1])):
            world[k] = m if sub.parents[k] < 0 else world[sub.parents[k]] @ m
        thumb.append([world[c.bones.index(s + "Hand")][:, 1] for s in ("left", "right")])
    for was, now in zip(*thumb):
        assert now[1] > was[1] + 0.1  # further to her front


def test_the_resting_hand_curls_from_the_index_to_the_little_finger(her_rig):
    out = loosen(stiff(her_rig, speed=0.0), her_rig)
    bend = [2.0 * np.degrees(np.arccos(abs(out.quats[-1, out.bones.index(f"left{f}Proximal"), 3])))
            for f in ("Index", "Middle", "Ring", "Little")]
    assert bend == sorted(bend) and 10.0 < bend[0] and bend[-1] < 45.0


def test_a_hand_rests_beside_the_leg_under_a_soft_skirt_and_leaves_room_for_the_cloth(her_rig):
    around, z = np.meshgrid(np.linspace(0.0, 2.0 * math.pi, 48), np.linspace(0.7, 0.95, 11))
    skin = np.stack([0.15 * np.cos(around), 0.13 * np.sin(around), z], -1).reshape(-1, 3)  # it gives way to the leg
    rig = dataclasses.replace(her_rig, hip_skin=skin, arm_radius=0.02, thigh_radius=0.08)
    clip = stiff(rig)
    out = loosen(clip, rig)
    p, own = joint_positions(out, rig), out.bones.index
    for side in ("left", "right"):
        hip, knee = p[:, own(side + "UpperLeg")], p[:, own(side + "LowerLeg")]
        for bone, room in (("MiddleProximal", 0.045), ("MiddleDistal", 0.03)):
            hand = p[:, own(side + bone)]
            along = np.clip(np.sum((hand - hip) * (knee - hip), 1) / np.sum((knee - hip) ** 2, 1), 0.0, 1.0)
            far = np.linalg.norm(hand - hip - along[:, None] * (knee - hip), axis=1)
            assert far[100:].min() > 0.08 + room, (side, bone)
        upper = p[-1, own(side + "LowerArm")] - p[-1, own(side + "UpperArm")]
        assert np.degrees(np.arcsin(abs(upper[0]) / np.linalg.norm(upper))) < 24.0  # and the arms are no wide A


def test_the_first_swing_is_smaller_than_the_ones_after_it_and_a_stop_throws_no_hand_forward(her_rig):
    out = loosen(stiff(her_rig, seconds=6.0, stop=5.0), her_rig)
    reach = np.array([forward(out, her_rig, side, "UpperArm", "Hand") for side in ("left", "right")])
    assert reach[0, 6:36].max() < reach[:, 60:120].max() - 4.0  # her left arm goes first
    assert reach[1, 151:].max() < 16.0  # the other arm, which is on its way back as she stops
