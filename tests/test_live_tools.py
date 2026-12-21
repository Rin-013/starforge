# SPDX-License-Identifier: Apache-2.0
"""The data folder tools (tools/soften_acts.py, tools/level_heads.py) on synthetic takes over the test rig."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from conftest import glb_bytes, vrm_doc
from test_live_clipwalk import clips  # noqa: F401  (a fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import level_heads  # noqa: E402
import soften_acts  # noqa: E402

from starforge_live.retarget import Clip, joint_positions  # noqa: E402


def about(axis, degrees):
    half = np.radians(np.asarray(degrees, float))[..., None] / 2.0
    return np.concatenate([np.sin(half) * np.asarray(axis, float), np.cos(half)], axis=-1)


def test_soften_keeps_only_the_hold_and_times_the_way_in_and_out_from_the_take(her_rig, clips):
    """A take that stands 0.3 s, raises the arm over 0.5 s, holds it 1.0 s, lowers it over 0.6 s and then stands 0.6 s
    with the forearm still bent (a performer's own rest): held() keeps it from where the hand starts to move to where it
    stops (the still stand before and after left out), and gives the seconds of its way up and way down."""
    idle = clips["idle_1"]
    fps = idle.fps
    t = np.arange(int(3.0 * fps) + 1) / fps
    up = np.clip((t - 0.3) / 0.5, 0, 1) * np.clip((2.4 - t) / 0.6, 0, 1)
    up = up * up * (3 - 2 * up)
    q = np.repeat(idle.quats[:1].astype(float), len(t), 0)
    ua, la = idle.bones.index("leftUpperArm"), idle.bones.index("leftLowerArm")
    q[:, ua] = soften_acts.qmul(q[:, ua], about([0, 1, 0], -80.0 * up))
    q[:, la] = soften_acts.qmul(q[:, la], about([0, 0, 1], 30.0 + 70.0 * up))
    c = Clip(idle.bones, fps, np.repeat(idle.root[:1], len(t), 0), q.astype(np.float32), np.ones((len(t), 2), bool))
    cut, enter, leave = soften_acts.held(c, "left", idle, her_rig)
    seconds = (len(cut.quats) - 1) / fps
    assert 1.9 < seconds < 2.2 and 0.2 < enter < 0.45 and 0.3 < leave < 0.55, (seconds, enter, leave)
    assert np.allclose(cut.quats[0], c.quats[int(0.3 * fps)], atol=0.05) and np.allclose(cut.quats[-1], c.quats[int(2.4 * fps)], atol=0.05)


def pitch(c: Clip, rig, bone: str, axis: int = 1) -> np.ndarray:
    """World pitch (degrees, down negative) of the front of `bone` per frame (with axis 0: its sideways tilt)."""
    _, w = level_heads.worlds(c, rig.subset(c.bones).parents, c.quats.astype(float))
    return np.degrees(np.arcsin(np.clip(w[c.bones.index(bone)][:, 2, axis], -1.0, 1.0)))


def test_level_heads_stands_each_take_in_her_own_posture_and_keeps_its_motion(her_rig, clips, tmp_path):
    """A take recorded on another body stands bent over (its spine 12 and its neck 6 degrees further forward than
    her idle, its head turned up to look level), then walks off and comes to a stand. On the stage she went from her
    upright idle into that bend within a third of a second of setting off: a bow. The tool stands every take that
    stands at its start or end in her own posture (her idle's), each bone of her back, neck and head with its pitch
    in the room moved by one angle for the whole take, so the take's own bending as it walks stays, and where each
    faces and how it tilts sideways are the take's; through the first half second of the walk her neck and head stay
    within a few degrees of how she stands."""
    idle, walk = clips["idle_1"], clips["walk"]
    q = walk.quats.astype(float)
    for bone, degrees in (("spine", -12.0), ("neck", -6.0), ("head", 18.0)):
        k = walk.bones.index(bone)
        q[:, k] = soften_acts.qmul(q[:, k], about([1, 0, 0], degrees))
    bent = replace(walk, quats=q.astype(np.float32))
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    idle.save(src / "idle_1.npz")
    bent.save(src / "start.npz")
    (tmp_path / "her.vrm").write_bytes(glb_bytes(vrm_doc(0)))
    level_heads.main([str(src), str(out), str(tmp_path / "her.vrm")])
    made = Clip.load(out / "start.npz")
    stand, off = slice(0, int(0.8 * walk.fps)), slice(int(1.0 * walk.fps), int(1.5 * walk.fps))
    for bone in ("spine", "chest", "neck", "head"):
        hers = float(np.median(pitch(idle, her_rig, bone)))
        assert abs(np.median(pitch(made, her_rig, bone)[stand]) - hers) < 2.0, bone
        if bone in ("neck", "head"):
            assert np.abs(pitch(made, her_rig, bone)[off] - hers).max() < 4.0, bone
    for bone in ("spine", "chest"):  # one offset each: the take's own motion is kept
        shift = pitch(made, her_rig, bone) - pitch(bent, her_rig, bone)
        assert np.ptp(shift) < 0.5, bone
    for bone in ("chest", "head"):  # no sideways tilt is added
        assert np.abs(pitch(made, her_rig, bone, 0) - pitch(bent, her_rig, bone, 0)).max() < 1.5, bone
    assert np.allclose(made.root, bent.root) and np.allclose(made.quats[:, :1], bent.quats[:, :1], atol=1e-6)  # hips


def test_soften_holds_a_take_s_apex_calmly_for_as_long_as_asked(her_rig, clips):
    """A take that raises the arm over 0.5 s, keeps it up 0.8 s while the hand waves to and fro (40 degrees at 2.5 a
    second) and the arm drifts slowly, and lowers it over 0.6 s. Held for 1.6 s: the way up and down stay the take's,
    the hand stays up at least 1.6 s, its wave is stilled to a few degrees while the arm's own slow drift goes on (not
    a frozen pose), and no frame turns a bone faster than the take's own way up does (no seam)."""
    idle = clips["idle_1"]
    fps = idle.fps
    t = np.arange(int(2.5 * fps) + 1) / fps
    up = np.clip(np.minimum((t - 0.3) / 0.5, (2.2 - t) / 0.6), 0, 1)
    up = up * up * (3 - 2 * up)
    q = np.repeat(idle.quats[:1].astype(float), len(t), 0)
    ua, la, ha = (idle.bones.index("left" + b) for b in ("UpperArm", "LowerArm", "Hand"))
    q[:, ua] = soften_acts.qmul(q[:, ua], about([0, 1, 0], -(80.0 + 8.0 * np.sin(2 * np.pi * 0.6 * t)) * up))
    q[:, la] = soften_acts.qmul(q[:, la], about([0, 0, 1], 30.0 + 60.0 * up))
    q[:, ha] = soften_acts.qmul(q[:, ha], about([1, 0, 0], 20.0 * up * np.sin(2 * np.pi * 2.5 * t)))
    c = Clip(idle.bones, fps, np.repeat(idle.root[:1], len(t), 0), q.astype(np.float32), np.ones((len(t), 2), bool))
    plan = (1.0, 0.0, 9.0, 0.5, 0.0, None, 1.6)  # no reach, elbow or pace change, no added life: the hold alone
    made = soften_acts.soften("raise", c, "left", plan, idle, her_rig)
    p = joint_positions(replace(made, root=np.repeat(idle.root[:1], len(made.quats), 0)), her_rig)
    h = p[:, idle.bones.index("leftHand"), 2]
    high = np.flatnonzero(h >= h.min() + 0.85 * np.ptp(h))
    assert (high[-1] - high[0]) / fps >= 1.6 - 1e-6 and len(high) == high[-1] - high[0] + 1
    mid = slice(high[0] + int(0.4 * fps), high[-1] - int(0.4 * fps))
    wave = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(made.quats[mid, ha] * made.quats[mid.start, ha], -1)), 0, 1)))
    assert wave.max() < 6.0, wave.max()
    top = slice(high[0], high[-1] + 1)
    drift = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(made.quats[top, ua] * made.quats[high[0], ua], -1)), 0, 1)))
    assert drift.max() > 2.0, drift.max()
    step = lambda x: np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(x[1:] * x[:-1], -1)), 0, 1)))
    rise = slice(int(0.3 * fps), int(0.8 * fps))
    assert step(made.quats[:, [ua, la]].astype(float)).max() <= step(c.quats[rise][:, [ua, la]].astype(float)).max() + 0.2
    assert np.allclose(made.quats[:int(0.5 * fps)], c.quats[:int(0.5 * fps)], atol=1e-3)  # the way up is the take's
