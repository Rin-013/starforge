# SPDX-License-Identifier: Apache-2.0
"""Motion clips in the stage controller (starforge/stage/motion.py). The live stage's own arithmetic is the witness: a
clip must put every joint of the same body where the live stage puts it."""
import numpy as np
import pytest

from starforge.core import cache_validation
from starforge.core.authoring import POSE_LIBRARY, author_from_spec
from starforge.core.schema import JOINT_INDEX, VRM_BONE_MAP, forward_kinematics_canonical, save_motion_cache
from starforge.live.locomotion import LocomotionController
from starforge.live.retarget import Clip, joint_positions, planted_frames
from starforge.live.rig import HUMANOID_ORDER
from starforge.stage import motion
from starforge.stage.controller import PerformanceController

FPS = 30.0


@pytest.fixture(scope="module")
def walk(her_rig):
    """Eight seconds of the coded gait as a clip: she stands, walks off to one side, turns, comes part way back."""
    room = {"walkable": {"min": [-6.0, -6.0], "max": [6.0, 6.0]}, "obstacles": [], "spots": {}}
    ctl, frames = LocomotionController(her_rig, room, 0), []
    for k in range(int(8 * FPS)):
        if k in (15, 130):
            ctl.command({"type": "walk_to", "x": 1.6 if k == 15 else 0.9, "y": 1.2 if k == 15 else -0.6})
        frames.append(ctl.step(1.0 / FPS))
    body = ctl.gait.body
    clip = Clip(body, FPS, np.stack([f.root_position for f in frames]),
                np.stack([f.rotations[:len(body)] for f in frames]), np.zeros((len(frames), 2), bool))
    ball = joint_positions(clip, her_rig)
    for s, name in enumerate(("leftToes", "rightToes")):
        clip.planted[:, s] = planted_frames(ball[:, body.index(name)], float(her_rig.rest_world[her_rig.index(name), 2]), FPS)
    return clip


def stage(rig, cues, size=1.0, mark=None):
    mark = mark or {"position": [0, 0, 0], "facing_deg": 0.0, "seat": "stand"}
    from starforge.stage.controller import _Rig
    at = _Rig.__new__(_Rig)
    f = np.radians(mark["facing_deg"])
    at.P, at.right, at.fwd, at.up = (np.array(mark["position"], float), np.array([np.cos(f), np.sin(f), 0]),
                                     np.array([-np.sin(f), np.cos(f), 0]), np.array([0, 0, 1.0]))
    skeleton = {n: {"head": at.to_world(p * size)} for n, p in zip(rig.names, rig.rest_world)}
    return PerformanceController([{"id": "ada", "mark": mark, "skeleton": skeleton}],
                                 {"duration": 30.0, "motion_cues": cues}, targets={})


def joints(ctl, t):
    p, r = ctl.evaluate(t)["ada"], ctl.rigs[0]
    _, pos = r.fk({b: np.array(q) for b, q in p["bones"].items()}, p["root"]["offset"], p["root"]["yaw_deg"])
    return pos


def cue(ref, **more):
    return {"actor": "ada", "time": 1.0, "clip": ref, "layer": "full", "blend_in": 0.0, "blend_out": 0.0, **more}


def saved(clip, tmp_path):
    clip.save(tmp_path / "walk.npz")
    return str(tmp_path / "walk.npz")


def test_a_clip_puts_every_joint_where_the_live_stage_does(her_rig, walk, tmp_path):
    ctl = stage(her_rig, [cue(saved(walk, tmp_path))])
    want = joint_positions(walk, her_rig)
    first = np.array([walk.root[0, 0], walk.root[0, 1], 0.0])
    a = np.radians(ctl.motion.cues["ada"][0].yaw[0])
    back = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    worst = 0.0
    for f in range(0, len(walk.quats), 7):
        got = joints(ctl, 1.0 + f / FPS)
        for i, b in enumerate(walk.bones):
            worst = max(worst, float(np.linalg.norm(got[b] - got["hips"] - back @ (want[f, i] - want[f, 0]))))
        # the actor starts on their mark, the clip somewhere in its room
        away = got["hips"] - ctl.rigs[0].J["hips"] * [1, 1, 0] - back @ (want[f, 0] - first)
        assert np.linalg.norm(away) < 0.02, f"frame {f}: hips {away}"
    assert np.linalg.norm(walk.root[-1, :2] - walk.root[0, :2]) > 1.0, "the take does not go anywhere"
    assert worst < 1e-3


@pytest.mark.parametrize("size", [1.0, 1.25])
def test_planted_feet_stand_on_the_floor_and_do_not_slide(her_rig, walk, tmp_path, size):
    ctl = stage(her_rig, [cue(saved(walk, tmp_path))], size=size)
    assert ctl.motion.cues["ada"][0].scale == pytest.approx(size, abs=0.005)
    floor = ctl.rigs[0].J["leftToes"][2]
    ball = joint_positions(walk, her_rig)[:, [walk.bones.index("leftToes"), walk.bones.index("rightToes")]]
    own = np.linalg.norm(np.diff(ball[..., :2], axis=0), axis=-1)  # what the take's own feet slide
    before = None
    for f in range(len(walk.quats)):
        pos = joints(ctl, 1.0 + f / FPS)
        lowest = min(pos[b][2] - ctl.rigs[0].J[b][2] for b in ("leftFoot", "rightFoot", "leftToes", "rightToes"))
        assert lowest > -0.02 * size
        for s, b in enumerate(("leftToes", "rightToes")):
            if before is not None and walk.planted[f, s] and walk.planted[f - 1, s]:
                assert np.linalg.norm((pos[b] - before[b])[:2]) < (own[f - 1, s] + 0.001) * size
                assert abs(pos[b][2] - floor) < abs(ball[f, s, 2] - ball[..., 2].min()) * size + 0.01
        before = pos


def test_the_actor_stays_where_the_clip_leaves_them(her_rig, walk, tmp_path):
    ctl = stage(her_rig, [cue(saved(walk, tmp_path), blend_out=0.4)])
    end = ctl.motion.cues["ada"][0].end
    on, after = joints(ctl, end)["hips"], joints(ctl, end + 3.0)["hips"]
    assert np.linalg.norm((on - after)[:2]) < 0.08
    assert np.linalg.norm(after[:2]) > 1.0


def test_a_cue_comes_and_goes_without_a_jump(her_rig, walk, tmp_path):
    ref = saved(walk, tmp_path)
    for layer in ("full", "upper_body", "head"):
        ctl = stage(her_rig, [cue(ref, layer=layer, blend_in=0.3, blend_out=0.4)])
        end = ctl.motion.cues["ada"][0].end
        for t0 in (1.0, end, end + 0.4):
            path = [joints(ctl, t0 + d / 240.0) for d in range(-6, 7)]
            assert max(np.linalg.norm(b[j] - a[j]) for a, b in zip(path, path[1:]) for j in a) < 0.02, (layer, t0)


def test_layers_leave_the_rest_of_the_body_alone(her_rig, walk, tmp_path):
    ref = saved(walk, tmp_path)
    plain = stage(her_rig, []).evaluate(3.0)["ada"]
    upper = stage(her_rig, [cue(ref, layer="upper_body")]).evaluate(3.0)["ada"]
    head = stage(her_rig, [cue(ref, layer="head")]).evaluate(3.0)["ada"]
    changed = lambda p: {b for b in p["bones"] if not np.allclose(p["bones"][b], plain["bones"][b])}  # noqa: E731
    assert changed(head) <= {"neck", "head"} and changed(head)
    assert not {b for b in changed(upper) if "Leg" in b or "Foot" in b or "Toes" in b or b == "hips"}
    assert "leftUpperArm" in changed(upper)
    assert upper["root"] == plain["root"] == head["root"]


def test_a_mark_turns_the_whole_walk(her_rig, walk, tmp_path):
    ref = saved(walk, tmp_path)
    mark = {"position": [2.0, -1.0, 0.0], "facing_deg": 90.0, "seat": "stand"}
    a, b = stage(her_rig, [cue(ref)]), stage(her_rig, [cue(ref)], mark=mark)
    assert np.allclose(joints(a, 6.0)["head"], joints(b, 6.0)["head"], atol=1e-6)


def test_the_core_s_hanging_arms_become_the_stage_s(her_rig, tmp_path, monkeypatch):
    """A motion cache rests with its arms down. Every limb must point where the core's own arithmetic points it."""
    core = author_from_spec({"duration": 3.0, "cues": [{"time": 0.5, "pose": "arms_up", "hold_sec": 1.5}]}, fps=24)
    save_motion_cache(core, tmp_path / "cache")
    monkeypatch.setattr(cache_validation.load_motion_cache, "__kwdefaults__", {"project_root": tmp_path})
    ctl = stage(her_rig, [cue(str(tmp_path / "cache"))])
    want, _ = forward_kinematics_canonical(core.root_position, core.joint_local_quat)
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    down = {"left_lower_arm": "left_upper_arm", "left_hand": "left_lower_arm", "right_lower_arm": "right_upper_arm",
            "right_hand": "right_lower_arm", "left_foot": "left_lower_leg", "head": "neck"}
    for f in (0, 24, 40):
        got = joints(ctl, 1.0 + f / 24.0)
        for tip, joint in down.items():
            a = unit(want[f, JOINT_INDEX[tip]] - want[f, JOINT_INDEX[joint]])
            b = unit(got[VRM_BONE_MAP[tip]] - got[VRM_BONE_MAP[joint]])
            assert np.degrees(np.arccos(np.clip(a @ b, -1, 1))) < 12.0, (f, tip, a, b)


def test_a_pose_and_its_mirror(her_rig):
    pose = lambda **k: {"actor": "ada", "time": 1.0, "blend_in": 0.0, "hold": 2.0, **k}  # noqa: E731
    a = joints(stage(her_rig, [pose(pose="point_left")]), 2.0)
    b = joints(stage(her_rig, [pose(pose="point_left", mirror=True)]), 2.0)
    hand = {s: a[f"{s}Hand"] - a[f"{s}UpperArm"] for s in ("left", "right")}
    back = {s: (b[f"{s}Hand"] - b[f"{s}UpperArm"]) * [-1, 1, 1] for s in ("left", "right")}
    assert np.allclose(hand["left"], back["right"], atol=0.03) and np.allclose(hand["right"], back["left"], atol=0.03)
    assert not np.allclose(hand["left"], back["left"], atol=0.05)


def test_every_library_pose_loads(her_rig):
    for name in POSE_LIBRARY:
        m = motion.load_pose(name)
        assert set(m.bones) <= set(HUMANOID_ORDER) and np.allclose(np.linalg.norm(m.quats, axis=-1), 1.0)
