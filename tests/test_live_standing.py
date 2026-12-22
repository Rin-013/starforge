"""A motion that comes to a stand (starforge.live.standing.Settle): she rises, lives, keeps her feet, and walks on."""
import math

import numpy as np
from test_live_arms import stiff

from starforge.live.footik import quats_from_matrices, rot_x
from starforge.live.playback import Playback, finished
from starforge.live.retarget import Clip, joint_positions, matrices
from starforge.live.standing import LIFT, Settle

FPS = 30.0


def crouched(rig, bend=20.0, seconds=6.0, stop=3.0, fps=FPS):
    """She walks until `stop`, then is held still with both knees bent by `bend` degrees, her feet flat on the floor."""
    clip = stiff(rig, seconds, stop, fps=fps)
    p = {n: rig.rest_world[rig.index(n)].astype(float) for n in ("leftUpperLeg", "leftLowerLeg", "leftFoot")}
    half = math.radians(bend / 2)
    m = matrices(clip.quats)
    still = np.arange(len(m)) >= round(stop * fps)
    for s in ("left", "right"):
        for bone, a in (("UpperLeg", half), ("LowerLeg", -2 * half), ("Foot", half)):
            m[still, clip.bones.index(s + bone)] = rot_x(a)
    legs = [p["leftLowerLeg"] - p["leftUpperLeg"], p["leftFoot"] - p["leftLowerLeg"]]
    low = sum(d[2] - (rot_x(a) @ d)[2] for d, a in zip(legs, (half, -half)))
    clip.root[still, 2] += low
    return Clip(clip.bones, fps, clip.root, quats_from_matrices(m).astype(np.float32), np.repeat(still[:, None], 2, 1))


def settled(clip, rig, seed=0):
    s = Settle(rig, clip.bones, seed)
    out = [s.step(1.0 / clip.fps, clip.root[t], clip.quats[t], clip.planted[t]) for t in range(len(clip.root))]
    return Clip(clip.bones, clip.fps, np.array([o[0] for o in out]), np.array([o[1] for o in out]), clip.planted)


def knees(clip, rig):
    p, own = joint_positions(clip, rig), clip.bones.index
    out = []
    for s in ("left", "right"):
        a, b = p[:, own(s + "LowerLeg")] - p[:, own(s + "UpperLeg")], p[:, own(s + "Foot")] - p[:, own(s + "LowerLeg")]
        out.append(np.degrees(np.arccos(np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))))
    return np.array(out)


def test_a_walk_is_untouched_and_after_it_she_rises_onto_one_leg_within_a_second(her_rig):
    clip = crouched(her_rig)
    out = settled(clip, her_rig)
    assert np.array_equal(out.root[:90], clip.root[:90].astype(float)) and np.array_equal(out.quats[:90], clip.quats[:90].astype(float))
    was, now = knees(clip, her_rig), knees(out, her_rig)
    assert was[:, 100:].min() > 15.0
    assert now[:, 120].min() < 10.0 and now[:, 120:].max() < was[:, 100:].min()
    assert 0.005 < (out.root[120:, 2] - clip.root[120:, 2]).min()


def test_her_feet_stand_still_but_for_small_lifted_steps(her_rig):
    clip = crouched(her_rig, seconds=60.0)
    ball = joint_positions(settled(clip, her_rig), her_rig)[90:, [clip.bones.index(s + "Toes") for s in ("left", "right")]]
    up = ball[..., 2] - ball[0, :, 2]
    down = (up[1:] < 1e-4) & (up[:-1] < 1e-4)
    assert np.linalg.norm(np.diff(ball[..., :2], axis=0), axis=-1)[down].max() < 1e-3  # a foot on the floor stays there
    assert 0.8 * LIFT < up.max() < 1.05 * LIFT and not (up > 1e-4).all(axis=1).any()  # one foot at a time
    assert 1 <= sum(np.sum(np.diff((up[:, s] > 1e-4).astype(int)) == 1) for s in (0, 1)) < 12  # now and then
    assert np.linalg.norm(ball[-1] - ball[0], axis=-1).max() < 0.15


def test_a_foot_she_put_down_anew_stays_there_until_the_motion_lifts_it(her_rig):
    clip = crouched(her_rig, seconds=40.0)
    k = [clip.bones.index(s + "Toes") for s in ("left", "right")]
    moving = Clip(clip.bones, clip.fps, clip.root.copy(), clip.quats, clip.planted.copy())
    moving.root[900:] += np.linspace(0.0, 0.05, len(clip.root) - 900)[:, None] * [1.0, 0.0, 0.0]  # held still no more
    moving.planted[900:] = [True, False]
    out = joint_positions(settled(moving, her_rig), her_rig)[:, k]
    own = joint_positions(moving, her_rig)[:, k]
    assert np.linalg.norm(out[899] - own[899], axis=-1).max() > 0.01  # she had moved a foot
    assert np.linalg.norm(np.diff(out[895:, 0] - own[895:, 0], axis=0), axis=-1).max() < 2e-3  # the one that stands holds
    assert np.abs(out[-1, 1] - own[-1, 1]).max() < 2e-3  # the one in the air is the motion's own again


def test_standing_she_breathes_and_shifts_her_weight_the_same_for_the_same_seed(her_rig):
    clip = crouched(her_rig, seconds=20.0)
    out = settled(clip, her_rig)
    head = joint_positions(out, her_rig)[150:, out.bones.index("head")]
    assert np.ptp(out.root[150:, 0]) > 0.02 and np.ptp(head, axis=0).max() > 0.005
    assert min(np.ptp(head[k:k + 90], axis=0).max() for k in range(0, len(head) - 90, 30)) > 0.001  # never frozen
    assert np.linalg.norm(np.diff(out.root[90:], 2, axis=0), axis=1).max() * FPS ** 2 < 2.0  # and never jolted
    assert np.array_equal(out.quats, settled(clip, her_rig).quats)
    assert not np.array_equal(out.quats, settled(clip, her_rig, seed=1).quats)


def test_her_weight_goes_onto_one_leg_within_four_seconds_of_a_stop(her_rig):
    clip = crouched(her_rig, seconds=9.0)
    for seed in range(4):
        out = settled(clip, her_rig, seed)
        across, bent = out.root[:, 0] - clip.root[:, 0], knees(out, her_rig)
        assert abs(across[210]) > 0.015
        assert np.linalg.norm(np.diff(out.root[105:], 2, axis=0), axis=1).max() * FPS ** 2 < 1.0  # softly
        assert bent[:, 180:].min(axis=0).max() < 14.0  # the leg she stands on is straight, whatever the other does


def test_each_frame_comes_from_the_past_only(her_rig):
    clip = crouched(her_rig)
    cut = Clip(clip.bones, clip.fps, clip.root[:120], clip.quats[:120], clip.planted[:120])
    assert np.array_equal(settled(cut, her_rig).quats, settled(clip, her_rig).quats[:120])


def test_a_crouch_that_is_meant_is_left_alone(her_rig):
    clip = crouched(her_rig, bend=70.0)
    assert np.array_equal(settled(clip, her_rig).root, clip.root.astype(float))


def test_a_clip_that_has_ended_lives_on_and_the_next_one_takes_over_without_a_jump(her_rig):
    clip = crouched(her_rig, seconds=4.5)
    play = Playback([clip, clip], her_rig)
    frames = [play.step(1 / 60) for _ in range(60 * 14)]
    root = np.array([f.root_position for f in frames])
    assert np.linalg.norm(np.diff(root[60 * 10:], axis=0), axis=1).max() > 1e-5  # the last clip is over since 9 s
    own = play.bones.index
    turn = np.array([[f.rotations[own(b)] for b in ("spine", "chest", "neck", "head")] for f in frames])
    step = np.degrees(2 * np.arccos(np.abs(np.sum(turn[1:] * turn[:-1], -1)).clip(0, 1))).max()
    assert step < 1.0
    assert np.linalg.norm(np.diff(root, axis=0), axis=1).max() < 1.1 * 1.15 / 60


def test_a_finished_clip_is_what_playback_shows_and_is_not_finished_twice(her_rig, tmp_path):
    raw = crouched(her_rig, seconds=4.5)
    clip = finished(raw, her_rig, hold=2.0)
    play = Playback([raw], her_rig)
    shown = [play.step(1 / 30) for _ in range(len(clip.root))]
    assert len(clip.root) >= len(raw.root) + 60 and set(clip.bones) == set(play.bones)
    assert np.allclose(clip.root, [f.root_position for f in shown])
    clip.save(tmp_path / "c.npz")
    again = Playback([Clip.load(tmp_path / "c.npz")], her_rig)
    frames = [again.step(1 / 30) for _ in range(len(clip.root) + 90)]
    assert again.bones == clip.bones
    assert np.allclose([f.rotations for f in frames[:len(clip.root)]], clip.quats, atol=1e-6)
    root = np.array([f.root_position for f in frames])
    assert np.linalg.norm(np.diff(root[-60:], axis=0), axis=1).max() > 1e-5  # after its end she lives on
    assert np.linalg.norm(np.diff(root[len(clip.root) - 10:], axis=0), axis=1).max() < 0.17 / 30


def test_no_time_passes_in_a_step_of_none(her_rig):
    play = Playback([crouched(her_rig)], her_rig)
    a = play.step(1 / 60)
    assert play.step(0.0) is a
