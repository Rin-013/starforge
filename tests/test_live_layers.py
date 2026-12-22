# SPDX-License-Identifier: Apache-2.0
"""Body layers (starforge/live/layers.py): acts on the torso, the arms and the head over a walking base, and the head's
look. The base is the clip controller on the clips recorded from the coded gait (test_live_clipwalk); the acts are
synthetic clips made here."""
import json
import math

import numpy as np
import pytest
from test_live_clipwalk import FPS, ROOM, clips  # noqa: F401  (clips is a fixture)

from starforge.live import clipwalk
from starforge.live.clipwalk import ClipController
from starforge.live.contract import LiveFrame
from starforge.live.footik import quats_from_matrices, rot_x, rot_y, rot_z
from starforge.live.gait import smoothstep
from starforge.live.layers import AHEAD, CHANNELS, DROP, EYES, MAX_YAW, OMEGA, SWAY, Act, Layered, load_acts
from starforge.live.locomotion import LocomotionController
from starforge.live.retarget import Clip, matrices

DT = 1.0 / FPS


@pytest.fixture(autouse=True)
def _arms_of_the_base(monkeypatch):
    """What an act does is measured against the same body without it: here it holds nothing, for a hold is let go when an
    act calls the arm (test_live_holds)."""
    monkeypatch.setattr(clipwalk.Carriage, "step", lambda *_: None)


KEPT = math.degrees(float(np.linalg.norm(EYES))) + 1.0  # degrees: her head turns toward a point, leaving her eyes no more than they keep
ARM_L = ("leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand")
ARM_R = tuple(n.replace("left", "right") for n in ARM_L)


def about(axis, degrees):
    """xyzw quaternions (..., 4) turning `degrees` about a unit axis."""
    half = np.radians(np.asarray(degrees, float))[..., None] / 2.0
    return np.concatenate([np.sin(half) * np.asarray(axis, float), np.cos(half)], axis=-1)


def clip_of(poses: dict, seconds: float, fps: float = 30.0) -> Clip:
    """A clip of the named bones (plus hips at rest, whose root is ignored), each pose a function of time (s) -> xyzw."""
    t = np.arange(int(round(seconds * fps)) + 1) / fps
    bones = ("hips",) + tuple(poses)
    quats = np.stack([about([0, 0, 1], 0.0 * t)] + [poses[b](t) for b in poses], axis=1).astype(np.float32)
    return Clip(bones, fps, np.zeros((len(t), 3), np.float32), quats, np.ones((len(t), 2), bool))


def _wave(side: float):
    """The arm raised high (about her front axis) and the forearm waving to and fro."""
    return {f"{'left' if side < 0 else 'right'}UpperArm": lambda t: about([0, 1, 0], -side * (70.0 + 0 * t)),
            f"{'left' if side < 0 else 'right'}LowerArm": lambda t: about([0, 0, 1], -side * (40.0 + 30.0 * np.sin(2 * np.pi * 1.5 * t)))}


ACTS = {
    "wave": Act(clip_of(_wave(-1.0), 2.0), ("arm_left",), "She waves with her left hand."),
    "clap": Act(clip_of({"leftUpperArm": lambda t: about([0, 0, 1], -60.0 - 10.0 * np.sin(2 * np.pi * 2 * t)),
                         "rightUpperArm": lambda t: about([0, 0, 1], 60.0 + 10.0 * np.sin(2 * np.pi * 2 * t))}, 1.5),
                ("arm_left", "arm_right"), "She claps."),
    "nod": Act(clip_of({"head": lambda t: about([1, 0, 0], -15.0 * np.sin(2 * np.pi * t))}, 1.0), ("head",), "She nods."),
    "lean": Act(clip_of({"spine": lambda t: about([0, 1, 0], 10.0 + 0 * t), "chest": lambda t: about([0, 1, 0], 8.0 + 0 * t)}, 1.0),
                ("torso",), "She leans to her right."),
}


def test_standing_balance_is_bounded_releases_and_keeps_contacts(her_rig, clips):
    from starforge.live.retarget import joint_positions
    act = clip_of(_wave(-1), 2.)
    act.root[:, 0] = .06  # deliberately beyond the local limit
    body = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM,
                   {"wave": Act(act, ("arm_left",), "wave", balance=True)})
    plain = ClipController(her_rig, ROOM, clips)
    body.command({"type": "act", "name": "wave"})
    offsets, poses, refs = [], [], []
    for k in range(130):
        if k == 46:
            body.command({"type": "stop_act", "name": "wave"})
        a, b = body.step(DT), plain.step(DT)
        poses.append(a)
        refs.append(b)
        offsets.append(a.root_position[0] - b.root_position[0])
    assert .035 < max(offsets) <= .04001
    assert abs(offsets[-1]) < 1e-6 and np.max(np.abs(np.diff(offsets))) < .01

    def toes(frames):
        clip = Clip(body.bones, FPS, np.stack([f.root_position for f in frames]),
                    np.stack([f.rotations for f in frames]), np.ones((len(frames), 2), bool))
        return joint_positions(clip, her_rig)[:, [body.bones.index(n) for n in ("leftToes", "rightToes")]]
    assert np.max(np.abs(toes(poses) - toes(refs))) < .001


def test_support_follows_captured_chest_without_moving_the_legs(her_rig, clips):
    arm = clip_of({**_wave(-1), "chest": lambda t: about([0, 0, 1], 30*np.sin(t*1.8))}, 2.)
    bank = {"wave": Act(arm, ("arm_left",), "wave", support=.6)}
    body = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, bank)
    plain = ClipController(her_rig, ROOM, clips)
    body.command({"type": "act", "name": "wave"})
    chest = body.bones.index("chest")
    fixed = [i for i,n in enumerate(body.bones) if n == "hips" or "Leg" in n or "Foot" in n]
    angles = []
    for k in range(150):
        if k == 55:
            body.command({"type": "stop_act", "name": "wave"})
        a,b = body.step(DT), plain.step(DT)
        assert np.array_equal(a.root_position,b.root_position)
        assert np.array_equal(a.rotations[fixed],b.rotations[fixed])
        angles.append(float(angle(a.rotations[chest].astype(float),b.rotations[chest].astype(float))))
    assert 5 < max(angles) < 6.1
    assert abs(angles[55] - angles[54]) < 1 and angles[-1] < .1


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees between xyzw quaternions."""
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)))


def run(rig, clips, script, seconds, layered=True, seed=0):
    """The clip controller (wrapped when `layered`) for `seconds`, sent script [(time, command)]; frames, the source."""
    base = ClipController(rig, ROOM, clips, seed)
    src = Layered(base, rig, ROOM, ACTS) if layered else base
    todo, frames = sorted(script, key=lambda s: s[0]), []
    for k in range(int(round(seconds * FPS))):
        while todo and todo[0][0] <= k * DT + 1e-9:
            src.command(todo.pop(0)[1])
        frames.append(src.step(DT))
    return np.stack([f.root_position for f in frames]), np.stack([f.rotations for f in frames]).astype(float), src


WALK = (0.0, {"type": "walk_to", "x": 0.6, "y": 1.8})
# a wave starts as she walks, a clap cuts it on the left arm and takes the right, a stop ends the clap, a second wave
# plays to its end; a nod and a lean ride along
SCRIPT = [WALK, (0.5, {"type": "act", "name": "wave", "id": 1}), (1.2, {"type": "act", "name": "clap", "id": 2}),
          (1.4, {"type": "act", "name": "lean", "id": 3}), (2.0, {"type": "stop_act", "name": "clap"}),
          (2.5, {"type": "act", "name": "wave", "id": 4}), (2.6, {"type": "act", "name": "nod", "id": 5})]
SECONDS = 5.5


@pytest.fixture(scope="module")
def plain(her_rig, clips):
    return run(her_rig, clips, [WALK], SECONDS, layered=False)


@pytest.fixture(scope="module")
def acted(her_rig, clips):
    return run(her_rig, clips, SCRIPT, SECONDS)


def rows(src, names):
    return [src.bones.index(n) for n in names if n in src.bones]


def test_root_hips_and_legs_are_exactly_the_bases(plain, acted):
    """(a) With acts running over her walk, the root, the hips and both legs are the base's own, frame for frame."""
    root, quat, src = acted
    legs = rows(src, ["hips"] + [f"{s}{b}" for s in ("left", "right") for b in ("UpperLeg", "LowerLeg", "Foot", "Toes")])
    assert np.linalg.norm(plain[0][-1, :2] - plain[0][0, :2]) > 0.5  # the base walked
    assert np.array_equal(root, plain[0]) and np.array_equal(quat[:, legs], plain[1][:, legs])
    layered = rows(src, [n for names in CHANNELS.values() for n in names])
    assert angle(quat[:, layered], plain[1][:, layered]).max() > 60.0  # and the acts did show


def test_every_change_of_source_is_smooth_and_the_arm_follows_the_clip(her_rig, plain, acted):
    """(b) Starting, cutting, stopping and ending an act never moves a bone more than a bound between two frames, and
    the arm is on the clip within 0.35 s.

    The bound: a bone's output is exp(x) * s, s the pose it follows and x the offset left by a change. s moves at most S
    (the fastest any base row or act clip turns, measured); x starts at the rate the output had less the rate of s (at
    most 2 S) and decays as a critically damped spring, whose own rate never exceeds |v0| + OMEGA |x0| / e, |x0| at
    most G (the widest angle between the poses a bone switches between, measured) plus a frame of motion. So a frame
    moves a bone at most dt (S + 2 S + OMEGA (G + 2 S dt) / e). A cut with no blend would jump by up to G."""
    _, quat, src = acted
    layered = rows(src, [n for names in CHANNELS.values() for n in names])
    speed = [angle(plain[1][1:, layered], plain[1][:-1, layered]).max() * FPS]
    gap = 0.0
    for act in ACTS.values():
        q = act.clip.quats.astype(float)
        speed.append(angle(q[1:], q[:-1]).max() * act.clip.fps)
        for k, b in enumerate(act.clip.bones[1:], 1):
            base = plain[1][:, src.bones.index(b)]
            gap = max(gap, float(angle(base[:, None], q[None, :, k]).max()))
    s = max(speed)
    bound = DT * (3.0 * s + OMEGA * (gap + 2.0 * s * DT) / math.e)
    moved = angle(quat[1:, layered], quat[:-1, layered])
    print(f"S = {s:.0f} deg/s, G = {gap:.0f} deg, bound = {bound:.1f} deg per frame, largest move = {moved.max():.1f} deg")
    assert gap > 100.0 and moved.max() < bound < 0.25 * gap
    # 0.35 s after the first wave started, its arm is within a few degrees of the clip's own pose
    k = int(round((0.5 + 0.35) * FPS))
    arm = rows(src, ARM_L[1:3])
    want = np.stack([about([0, 1, 0], 70.0), about([0, 0, 1], 40.0 + 30.0 * math.sin(2 * math.pi * 1.5 * 0.35))])
    assert angle(quat[k, arm], want).max() < 5.0, angle(quat[k, arm], want)


def test_an_act_on_one_arm_leaves_the_other_arm_as_the_base_has_it(plain, acted):
    """(c) While the first wave holds her left arm alone, her right arm, torso and head are the base's exactly."""
    _, quat, src = acted
    k0, k1 = int(0.5 * FPS), int(1.2 * FPS)
    others = rows(src, CHANNELS["arm_right"] + CHANNELS["torso"] + CHANNELS["head"])
    assert np.array_equal(quat[k0:k1, others], plain[1][k0:k1, others])
    assert angle(quat[k1 - 1, rows(src, ARM_L)], plain[1][k1 - 1, rows(src, ARM_L)]).max() > 60.0


def test_events_tell_truly_what_became_of_each_act(her_rig, clips):
    """(d) started then done for an act that plays out; cut when another act takes its channel or a stop ends it;
    refused for an unknown name; never done for a cut act, even when the rest of it plays out on its other channel."""
    src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
    told = []

    def go(seconds, *commands):
        for c in commands:
            src.command(c)
        for _ in range(int(round(seconds * FPS))):
            src.step(DT)
        told.extend((e["id"], e["name"], e["status"]) for e in src.take_events())

    go(1.2, {"type": "act", "name": "nod", "id": "a"})  # plays out (1 s)
    go(0.5, {"type": "act", "name": "clap", "id": "b"})
    go(1.2, {"type": "act", "name": "wave", "id": "c"})  # takes the left arm; the clap's right arm plays out
    go(0.2, {"type": "act", "name": "lean", "id": "d"}, {"type": "stop_act", "name": "lean"},
       {"type": "act", "name": "dance", "id": "e"})
    go(0.1, {"type": "stop_act", "name": "dance"}, {"type": "act", "name": "wave", "id": "f"})
    assert told == [("a", "nod", "started"), ("a", "nod", "done"), ("b", "clap", "started"), ("c", "wave", "started"),
                    ("b", "clap", "cut"), ("d", "lean", "started"), ("d", "lean", "cut"), ("e", "dance", "refused"),
                    ("c", "wave", "cut"), ("f", "wave", "started")]
    state = src.state()
    assert state["arm_left"]["act"] == "wave" and state["arm_left"]["id"] == "f" and 0.0 < state["arm_left"]["progress"] < 0.1
    assert state["arm_right"] == {"act": None, "id": None, "progress": 0.0} and state["look"] is None
    src.command({"type": "look", "spot": "window"})
    assert src.state()["look"] == "window"
    src.command({"type": "look", "spot": "nowhere"})  # an unknown spot changes nothing
    assert src.state()["look"] == "window"
    src.command({"type": "look", "at": [1, 2, 1.5]})
    assert src.state()["look"] == [1.0, 2.0, 1.5]
    src.command({"type": "reset"})
    assert src.take_events() == [{"id": "f", "name": "wave", "status": "cut"}] and src.state()["look"] is None


def test_stopped_arm_keeps_momentum_then_yields_to_new_gesture(her_rig, clips):
    body = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
    base = ClipController(her_rig, ROOM, clips)
    body.command(dict(type="act", name="wave", id=1))
    arm = body.bones.index("leftUpperArm")
    other = rows(body, ARM_R)
    offsets = []
    cut = int(FPS)
    for i in range(2 * cut):
        if i == cut:
            body.command(dict(type="stop_act", name="wave"))
            assert [e["status"] for e in body.take_events()] == ["started", "cut"]
        if i == cut + round(.3 * FPS):
            body.command(dict(type="act", name="wave", id=2))
        a, b = body.step(DT), base.step(DT)
        assert np.array_equal(a.rotations[other], b.rotations[other])
        offsets.append(angle(a.rotations[arm].astype(float), b.rotations[arm].astype(float)))
    # After 200 ms the arm is still descending. A replacement wave regains
    # the high pose without inheriting the slow return.
    held = offsets[cut-1]
    assert held > 45
    assert .32 * held < offsets[cut + round(.2 * FPS)] < .72 * held
    assert abs(offsets[-1] - held) < 10


def test_a_partly_cut_act_is_told_when_it_leaves_her_body(her_rig, clips):
    """When a new act takes only some of an old act's channels, the old act plays on in the others and state() shows it
    there; its one end is told when it leaves her body, as cut, whether its rest played out or was stopped."""
    for stop in (False, True):
        src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
        src.command({"type": "act", "name": "clap", "id": "b"})
        src.step(DT)
        src.command({"type": "act", "name": "wave", "id": "a"})
        src.step(DT)
        assert src.take_events() == [{"id": "b", "name": "clap", "status": "started"}, {"id": "a", "name": "wave", "status": "started"}]
        assert src.state()["arm_right"]["act"] == "clap" and src.state()["arm_left"]["act"] == "wave"
        if stop:
            src.command({"type": "stop_act", "name": "clap"})
        for _ in range(int(1.6 * FPS)):
            src.step(DT)
        assert src.take_events() == [{"id": "b", "name": "clap", "status": "cut"}]
        assert src.state()["arm_right"]["act"] is None


def test_an_act_table_names_each_act_s_channels_once_and_says_what_it_is(tmp_path):
    ACTS["wave"].clip.save(tmp_path / "wave.npz")
    for entry in ({"channels": []}, {"channels": ["arm_left", "arm_left"]}, {"channels": ["legs"]}):
        (tmp_path / "acts.json").write_text(json.dumps({"wave": {"clip": "wave.npz", "description": "x", **entry}}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_acts(tmp_path)
    (tmp_path / "acts.json").write_text(json.dumps({"wave": {"clip": "wave.npz", "channels": ["arm_left"]}}), encoding="utf-8")
    with pytest.raises(KeyError):
        load_acts(tmp_path)


def test_odd_commands_change_nothing_and_never_break_a_step(her_rig, clips):
    """A look point that is not three finite numbers changes nothing, like an unknown spot; an act whose id is not a
    plain value is refused (state() holds only plain values); a step of no time, even as an act starts or is cut,
    never makes her pose NaN."""
    src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
    src.command({"type": "look", "spot": "window"})
    for bad in ([1.0, 2.0], "abc", [1, 2, "x"], None, [1, 2, float("nan")], [1, 2, 3, 4]):
        src.command({"type": "look", "at": bad})
        assert src.state()["look"] == "window", bad
        src.step(DT)
    src.command({"type": "act", "name": "wave", "id": [1, 2]})
    assert src.take_events() == [{"id": [1, 2], "name": "wave", "status": "refused"}] and src.state()["arm_left"]["act"] is None
    for k in range(60):
        if k == 10:
            src.command({"type": "act", "name": "wave", "id": 1})
        if k == 30:
            src.command({"type": "act", "name": "clap", "id": 2})
        frame = src.step(0.0 if k in (10, 30) else DT)
        assert np.isfinite(frame.rotations).all(), k


def test_reset_lets_go_of_the_acts_without_a_jump(her_rig):
    """Over a base whose own reset keeps her pose (the coded gait), a reset with a wave and a look running moves no bone
    more in that frame than the base moves it."""
    def go(layered):
        src = Layered(LocomotionController(her_rig, ROOM), her_rig, ROOM, ACTS) if layered else LocomotionController(her_rig, ROOM)
        out = []
        for k in range(int(1.5 * FPS)):
            if k == int(0.2 * FPS) and layered:
                src.command({"type": "act", "name": "wave", "id": 1})
                src.command({"type": "look", "at": [-1.0, 2.0, 1.4]})
            if k == int(1.0 * FPS):
                src.command({"type": "reset"})
            out.append(src.step(DT).rotations.astype(float))
        return np.stack(out), src
    (acted, src), (plain, _) = go(True), go(False)
    k = int(1.0 * FPS)
    moved, base = angle(acted[k], acted[k - 1]), angle(plain[k], plain[k - 1])
    assert moved.max() < base.max() + 8.0, (moved.max(), base.max(), src.bones[int(np.argmax(moved))])


def yaw_point(src, rig, degrees, far=2.0):
    """A room point `far` metres from her head at `degrees` of yaw against her chest (positive to her left), level."""
    frame = src.step(DT)
    front, pos, chest = head_front(rig, src.bones, frame.rotations.astype(float))
    pos = pos + frame.root_position
    a = math.radians(degrees)
    return (pos + chest @ np.array([-math.sin(a), math.cos(a), 0.0]) * far).tolist()


def test_she_turns_her_head_to_the_side_the_target_is_on(her_rig, clips):
    """Looking far to one side and then far to the other, past the clamp, she turns to the new side; the same after the
    look was cleared. Only a target near straight behind her keeps her head on the side it is on."""
    probe = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
    left, right = yaw_point(probe, her_rig, -100.0), yaw_point(probe, her_rig, 130.0)
    for script in ([(0.0, {"type": "look", "at": left}), (1.5, {"type": "look", "at": right})],
                   [(0.0, {"type": "look", "at": left}), (1.5, {"type": "look"}), (3.0, {"type": "look", "at": right})]):
        out, _ = look_run(her_rig, clips, script, script[-1][0] + 1.5)
        front, _, chest, _ = out[-1]
        f = chest.T @ front
        assert math.degrees(math.atan2(-f[0], f[1])) > math.degrees(MAX_YAW) - 10.0


def test_the_look_holds_its_point_over_a_head_act(her_rig, clips):
    """A nod while she looks at a point: the look sets where her head points, so she stays on the point through the
    nod; once the look is cleared the head is the act's and the base's again."""
    point = np.array([-1.2, 2.4, 1.6])
    out, _ = look_run(her_rig, clips, [(0.0, {"type": "look", "at": point.tolist()}), (1.5, {"type": "act", "name": "nod"}),
                                       (2.6, {"type": "look"}), (3.0, {"type": "act", "name": "nod"})], 4.0)
    off = [math.degrees(math.acos(min(float(f @ ((point - p) / np.linalg.norm(point - p))), 1.0))) for f, p, _, _ in out]
    nod = off[int(1.5 * FPS):int(2.5 * FPS)]
    assert off[int(1.4 * FPS)] < KEPT and max(nod) < KEPT and max(nod) - min(nod) < 3.0, (off[int(1.4 * FPS)], min(nod), max(nod))
    pitch = [math.degrees(math.asin(f[2])) for f, _, _, _ in out[int(3.0 * FPS):]]
    assert max(pitch) - min(pitch) > 15.0  # after the look is cleared the nod shows


def head_front(rig, bones, rotations):
    """World front (+Y) of the head and its position, by forward kinematics of a frame."""
    sub = rig.subset(tuple(bones))
    m = matrices(rotations[[bones.index(n) for n in sub.names]])
    world, pos = [None] * len(sub.names), [None] * len(sub.names)
    for i, p in enumerate(sub.parents):
        world[i] = m[i] if p < 0 else world[p] @ m[i]
        pos[i] = np.zeros(3) if p < 0 else pos[p] + world[p] @ sub.offsets[i]
    h = sub.index("head")
    return world[h][:, 1], pos[h], world[sub.index("chest")]


def look_run(rig, clips, script, seconds, room=ROOM):
    src = Layered(ClipController(rig, room, clips), rig, room, ACTS)
    out, todo = [], sorted(script, key=lambda s: s[0])
    for k in range(int(round(seconds * FPS))):
        while todo and todo[0][0] <= k * DT + 1e-9:
            src.command(todo.pop(0)[1])
        f = src.step(DT)
        front, pos, chest = head_front(rig, src.bones, f.rotations.astype(float))
        out.append((front, pos + f.root_position, chest, f.rotations.astype(float)))
    return out, src


def test_she_looks_at_a_point_holds_at_the_clamp_and_eases_back(her_rig, clips):
    """(e) A reachable point: her head turns toward it, leaving her eyes no more than they keep. A point behind her: she turns her head
    as far as it goes (MAX_YAW against where her chest heads, which leaves her chest SWAY each way) and holds there.
    Never a jump between frames, and when the look is cleared her head is the base's again."""
    point = np.array([-1.2, 2.4, 1.6])  # ahead to her left, a little above her eyes
    behind = np.array([0.05, -3.0, 1.3])
    out, src = look_run(her_rig, clips, [(0.5, {"type": "look", "at": point.tolist()}), (2.5, {"type": "look", "at": behind.tolist()}),
                                         (5.0, {"type": "look"})], 9.0)
    plain = run(her_rig, clips, [], 9.0, layered=False)[1]
    front, pos = out[int(2.4 * FPS)][:2]
    to = (point - pos) / np.linalg.norm(point - pos)
    assert math.degrees(math.acos(min(float(front @ to), 1.0))) < KEPT
    yaws = []
    for front, _, chest, _ in out[int(3.5 * FPS):int(5.0 * FPS)]:
        f = chest.T @ front
        yaws.append(math.degrees(math.atan2(-f[0], f[1])))
    assert np.abs(np.abs(yaws) - math.degrees(MAX_YAW)).max() < math.degrees(SWAY) and (np.sign(yaws) == np.sign(yaws[0])).all(), (min(yaws), max(yaws))
    head = rows(src, ["neck", "head"])
    rot = np.stack([o[3] for o in out])
    moved = angle(rot[1:, head], rot[:-1, head]).max()
    assert moved < 6.0, moved  # degrees per frame; a snap to the clamp would be 70
    assert np.array_equal(rot[-30:, head], plain[-30:, head])  # eased back: the base's own head


def test_a_spot_is_looked_at_from_her_eye_height(her_rig, clips):
    out, _ = look_run(her_rig, clips, [(0.0, {"type": "look", "spot": "centre"})], 2.0)
    front, pos = out[-1][:2]
    spot = np.array([*ROOM["spots"]["centre"]["pos"], pos[2]])
    to = (spot - pos) / np.linalg.norm(spot - pos)
    assert math.degrees(math.acos(min(float(front @ to), 1.0))) < 3.0


def test_a_spot_that_says_what_is_looked_at_there_is_looked_at_there(her_rig, clips):
    """A spot is where she stands; what she looks at there (a desk top, a bed) is the spot's own "look" point."""
    thing = np.array([-1.0, 2.0, 0.9])
    room = ROOM | {"spots": ROOM["spots"] | {"centre": ROOM["spots"]["centre"] | {"look": thing.tolist()}}}
    out, _ = look_run(her_rig, clips, [(0.0, {"type": "look", "spot": "centre"})], 2.0, room)
    front, pos = out[-1][:2]
    to = (thing - pos) / np.linalg.norm(thing - pos)
    assert math.degrees(math.acos(min(float(front @ to), 1.0))) < KEPT


class Recorder:
    """A base that stands still and keeps every command it is given."""

    bones = ("hips", "spine", "chest", "neck", "head") + ARM_L + ARM_R

    def __init__(self):
        self.got = []

    def step(self, dt):
        return LiveFrame(0.0, np.array([0.0, 0.0, 0.952], np.float32), np.tile(np.float32([0, 0, 0, 1]), (len(self.bones), 1)))

    def command(self, cmd):
        self.got.append(cmd)


def test_commands_it_does_not_know_reach_the_base(her_rig):
    """(f) Every other command goes to the base unchanged; reset goes to both; acts and looks stay with the layers."""
    base = Recorder()
    src = Layered(base, her_rig, ROOM, ACTS)
    for cmd in ({"type": "walk_to", "x": 1.0, "y": 0.5}, {"type": "act", "name": "wave"}, {"type": "look", "spot": "bed"},
                {"type": "stop_act", "name": "wave"}, {"type": "go", "spot": "desk"}, {"type": "reset"}, {"type": "whatever", "n": 3}):
        src.command(cmd)
    assert base.got == [{"type": "walk_to", "x": 1.0, "y": 0.5}, {"type": "go", "spot": "desk"}, {"type": "reset"},
                        {"type": "whatever", "n": 3}]
    assert src.bones == base.bones and src.step(DT).rotations.shape == (len(base.bones), 4)


def test_walker_wraps_only_where_the_data_folder_holds_acts(her_rig, clips, tmp_path, monkeypatch):
    """(g) Without an acts folder walker() returns what it returned before (the coded gait, or the clip controller
    where clips are); with acts/acts.json it returns that walker inside Layered, the acts loaded from the table."""
    import starforge.live.server as server
    monkeypatch.setattr(server, "load_config", lambda: {"avatar": "unused.vrm", "data": str(tmp_path)})
    monkeypatch.setattr(clipwalk, "load_rig", lambda path: her_rig)
    monkeypatch.setattr(clipwalk, "load_room", lambda: ROOM)
    assert type(clipwalk.walker()) is LocomotionController
    (tmp_path / "clips").mkdir()
    for name, clip in clips.items():
        clip.save(tmp_path / "clips" / f"{name}.npz")
    assert type(clipwalk.walker()) is ClipController
    folder = tmp_path / "acts"
    folder.mkdir()
    ACTS["wave"].clip.save(folder / "wave.npz")
    (folder / "acts.json").write_text(json.dumps({"wave": {"clip": "wave.npz", "channels": ["arm_left"],
                                                           "description": "She waves with her left hand."}}), encoding="utf-8")
    src = clipwalk.walker()
    assert type(src) is Layered and type(src.base) is ClipController and src.bones == src.base.bones
    table = load_acts(folder)
    assert list(table) == ["wave"] and table["wave"].channels == ("arm_left",)
    assert np.array_equal(table["wave"].clip.quats, ACTS["wave"].clip.quats)
    src.command({"type": "act", "name": "wave", "id": 7})
    src.step(DT)
    assert src.take_events() == [{"id": 7, "name": "wave", "status": "started"}]


class Turner(Recorder):
    """A base that stands and turns on the spot at `rate` degrees per second."""

    def __init__(self, rate):
        super().__init__()
        self.rate, self.t = rate, 0.0

    def step(self, dt):
        self.t += dt
        frame = super().step(dt)
        frame.rotations[0] = about([0, 0, 1], self.rate * self.t)
        return frame


def test_her_head_stays_on_the_target_while_her_body_turns(her_rig):
    """While her body turns under a look, her head keeps on the point instead of being carried round and catching up."""
    src = Layered(Turner(60.0), her_rig, ROOM, ACTS)
    point = np.array(yaw_point(src, her_rig, 40.0))
    src.command({"type": "look", "at": point.tolist()})
    off = []
    for _ in range(int(1.3 * FPS)):
        f = src.step(DT)
        front, pos, _ = head_front(her_rig, src.bones, f.rotations.astype(float))
        to = point - (pos + f.root_position)
        off.append(math.degrees(math.acos(min(float(front @ to / np.linalg.norm(to)), 1.0))))
    assert max(off[int(0.8 * FPS):]) < KEPT, max(off[int(0.8 * FPS):])


class Mover(Recorder):
    """A base that stands and moves bones as functions of time: {bone: seconds -> xyzw}."""

    def __init__(self, poses):
        super().__init__()
        self.poses, self.t = poses, 0.0

    def step(self, dt):
        self.t += dt
        frame = super().step(dt)
        for b, q in self.poses.items():
            frame.rotations[self.bones.index(b)] = q(self.t)
        return frame


def head_turn(rig, src, frame):
    """Her head's yaw, pitch and roll against her chest and its yaw in the room (degrees; yaw positive to her left)."""
    sub = rig.subset(tuple(src.bones))
    m = matrices(frame.rotations.astype(float)[[src.bones.index(n) for n in sub.names]])
    world = [None] * len(sub.names)
    for i, p in enumerate(sub.parents):
        world[i] = m[i] if p < 0 else world[p] @ m[i]
    head, chest = world[sub.index("head")], world[sub.index("chest")]
    h = chest.T @ head
    return (math.degrees(math.atan2(-h[0, 1], h[1, 1])), math.degrees(math.asin(h[2, 1])), math.degrees(math.asin(h[2, 0])),
            math.degrees(math.atan2(-head[0, 1], head[1, 1])))


def test_over_a_head_act_the_look_turns_her_head_by_its_clamp_and_keeps_the_act_s_roll(her_rig):
    """An act holds her head turned 20 degrees, chin up 25 and tilted 10 while the base's own head (not shown) sways;
    she looks at a point past the clamp. Her head is turned exactly to the clamp and level with the point, the act's
    tilt still shows, and nothing of the base's unseen sway comes through."""
    sway = Mover({"head": lambda t: about([0, 0, 1], 10.0 * math.sin(2 * math.pi * t))})
    held = quats_from_matrices(rot_z(math.radians(20.0)) @ rot_x(math.radians(25.0)) @ rot_y(math.radians(10.0)))
    glance = Act(clip_of({"head": lambda t: np.tile(held, (len(t), 1))}, 4.0), ("head",), "She glances up.")
    src = Layered(sway, her_rig, ROOM, {"glance": glance})
    point = yaw_point(src, her_rig, 100.0)
    src.command({"type": "act", "name": "glance", "id": 1})
    src.command({"type": "look", "at": point})
    turns = np.array([head_turn(her_rig, src, src.step(DT)) for _ in range(int(3.0 * FPS))])[int(1.5 * FPS):]
    yaw, pitch, roll = turns[:, 0], turns[:, 1], turns[:, 2]
    assert np.abs(yaw - math.degrees(MAX_YAW)).max() < 1.0, (yaw.min(), yaw.max())
    assert np.abs(pitch).max() < 2.0 and np.abs(np.abs(roll) - 10.0).max() < 1.5, (pitch.min(), pitch.max(), roll.min(), roll.max())


def test_her_head_keeps_still_in_the_room_while_her_chest_sways_under_a_look_past_the_clamp(her_rig):
    """Her chest sways 6 degrees each way as in a stride while she looks at a point past the clamp: her head keeps
    still in the room instead of riding the sway, and stays within the clamp and the sway of her chest."""
    src = Layered(Mover({"spine": lambda t: about([0, 0, 1], 6.0 * math.sin(2 * math.pi * 0.9 * t))}), her_rig, ROOM, ACTS)
    point = yaw_point(src, her_rig, 120.0)
    src.command({"type": "look", "at": point})
    turns = np.array([head_turn(her_rig, src, src.step(DT)) for _ in range(int(5.5 * FPS))])[int(3.0 * FPS):]
    room = turns[:, 3]
    assert room.max() - room.min() < 2.0, (room.min(), room.max())
    assert np.abs(turns[:, 0]).max() < math.degrees(MAX_YAW + SWAY) + 0.5, np.abs(turns[:, 0]).max()


def test_a_chest_bent_forward_does_not_bow_her_head_under_a_look(her_rig):
    """Her chest is bent 15 degrees forward (as in a start or a stop) while she looks at a level point ahead, and at one
    past the clamp on her left: her head stays level instead of bowing with her chest while her eyes look up."""
    for degrees in (0.0, 100.0):
        src = Layered(Mover({"chest": lambda t: about([1, 0, 0], -15.0 + 0 * t)}), her_rig, ROOM, ACTS)
        frame = src.step(DT)
        pos = head_front(her_rig, src.bones, frame.rotations.astype(float))[1] + frame.root_position
        a = math.radians(degrees)
        src.command({"type": "look", "at": (pos + 2.0 * np.array([-math.sin(a), math.cos(a), 0.0])).tolist()})
        pitch = [math.degrees(math.asin(head_front(her_rig, src.bones, src.step(DT).rotations.astype(float))[0][2]))
                 for _ in range(int(3.0 * FPS))][int(2.0 * FPS):]
        assert max(abs(p) for p in pitch) < 2.0, (degrees, min(pitch), max(pitch))


def test_a_look_far_round_over_a_chest_bent_forward_keeps_her_head_upright(her_rig):
    """Her chest is bent 15 degrees forward (as in a start) while she looks at a level point far round on her left:
    her head turns about the room's upright, not about her bent chest's, so it does not tilt to one side."""
    src = Layered(Mover({"chest": lambda t: about([1, 0, 0], -15.0 + 0 * t)}), her_rig, ROOM, ACTS)
    frame = src.step(DT)
    pos = head_front(her_rig, src.bones, frame.rotations.astype(float))[1] + frame.root_position
    a = math.radians(100.0)
    src.command({"type": "look", "at": (pos + 2.0 * np.array([-math.sin(a), math.cos(a), 0.0])).tolist()})
    sub = her_rig.subset(tuple(src.bones))
    tilt = []
    for _ in range(int(3.0 * FPS)):
        m = matrices(src.step(DT).rotations.astype(float)[[src.bones.index(n) for n in sub.names]])
        world = [None] * len(sub.names)
        for i, p in enumerate(sub.parents):
            world[i] = m[i] if p < 0 else world[p] @ m[i]
        tilt.append(math.degrees(math.asin(world[sub.index("head")][2, 0])))  # her head's side axis against the level
    tilt = tilt[int(2.0 * FPS):]
    assert max(abs(r) for r in tilt) < 2.0, (min(tilt), max(tilt))


def test_her_head_turns_no_further_round_than_a_person_s(her_rig):
    """She looks at a point far round on her right while her body turns 30 degrees to her left and then stands, so
    where her chest heads is left SWAY behind her chest: her head turns no further than a person's does against her
    chest (about 70 degrees), and stays level."""
    src = Layered(Mover({"hips": lambda t: about([0, 0, 1], 60.0 * min(max(t - 0.5, 0.0), 0.5))}), her_rig, ROOM, ACTS)
    point = yaw_point(src, her_rig, -100.0)
    src.command({"type": "look", "at": point})
    turns = np.array([head_turn(her_rig, src, src.step(DT)) for _ in range(int(3.0 * FPS))])[int(2.0 * FPS):]
    yaw, pitch, roll = turns[:, 0], turns[:, 1], turns[:, 2]
    assert -70.0 <= yaw.min() and yaw.max() < -45.0, (yaw.min(), yaw.max())
    assert np.abs(pitch).max() < 2.0 and np.abs(roll).max() < 2.0, (pitch.min(), pitch.max(), roll.min(), roll.max())


def test_her_gaze_is_the_point_she_looks_at_and_nothing_once_she_lets_go(her_rig):
    src = Layered(Mover({}), her_rig, ROOM, ACTS)
    src.step(DT)
    assert src.gaze is None
    src.command({"type": "look", "at": [1.0, 2.0, 1.5]})
    src.step(DT)
    assert np.allclose(src.gaze, [1.0, 2.0, 1.5])
    src.command({"type": "look"})
    src.step(DT)
    assert src.gaze is None  # her eyes let go at once; her head eases back


def test_a_held_target_behind_her_keeps_her_head_on_one_side(her_rig):
    """A target just behind her on her right: she turns her head right. Her body then turns left under the look until
    the target is behind her on her left side; her head stays on the right, with no swing across her front."""
    src = Layered(Mover({"hips": lambda t: about([0, 0, 1], 20.0 * min(max(t - 1.0, 0.0), 2.0))}), her_rig, ROOM, ACTS)
    point = yaw_point(src, her_rig, -170.0)
    src.command({"type": "look", "at": point})
    yaw = np.array([head_turn(her_rig, src, src.step(DT))[0] for _ in range(int(4.0 * FPS))])[int(0.8 * FPS):]
    assert yaw.max() < 10.0 - math.degrees(MAX_YAW), (yaw.min(), yaw.max())


def trunk_and_head(rig, src, frame):
    """Her chest's yaw and pitch in the room, and her head's yaw and pitch against her chest (degrees)."""
    sub = rig.subset(tuple(src.bones))
    m = matrices(frame.rotations.astype(float)[[src.bones.index(n) for n in sub.names]])
    world = [None] * len(sub.names)
    for i, p in enumerate(sub.parents):
        world[i] = m[i] if p < 0 else world[p] @ m[i]
    chest, head = world[sub.index("chest")], world[sub.index("head")]
    h = (chest.T @ head)[:, 1]
    return np.degrees([math.atan2(-chest[0, 1], chest[1, 1]), math.asin(chest[2, 1]), math.atan2(-h[0], h[1]), math.asin(h[2])])


def look_at(rig, yaw, pitch, seconds=2.5):
    """A still body looks at a point 2 m away, `yaw` and `pitch` degrees off her front: every frame's trunk_and_head."""
    src = Layered(Mover({}), rig, ROOM, ACTS)
    frame = src.step(DT)
    _, pos, _ = head_front(rig, src.bones, frame.rotations.astype(float))
    y, p = math.radians(yaw), math.radians(pitch)
    src.command({"type": "look", "at": (pos + frame.root_position + 2.0 * np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])).tolist()})
    return np.array([trunk_and_head(rig, src, src.step(DT)) for _ in range(int(seconds * FPS))])


def test_a_look_is_shared_by_its_size(her_rig):
    """A small look is mostly her eyes; past about 25 degrees her head takes most of it; a wide one turns her chest by
    a quarter to two fifths of it, and a low one bends it, so her head never hangs at its limit. Her eyes keep at most what they keep
    of a look her head can reach, and a quarter turn (past her head's limit) leaves them under 15 degrees."""
    shares = {}
    for yaw in (10.0, 30.0, 60.0, 90.0, -90.0):
        last = look_at(her_rig, yaw, 0.0)[-1]
        shares[yaw] = (last[0] / yaw, last[2] / yaw, yaw - last[0] - last[2])  # chest, head, left for her eyes
    print({k: np.round(v, 2).tolist() for k, v in shares.items()})
    assert shares[10.0][1] < 0.4 and shares[30.0][1] > 0.5  # a small look is mostly her eyes, a bigger one her head's
    assert abs(shares[10.0][0]) < 0.01 and abs(shares[30.0][0]) < 0.05  # and her chest stays (nearly) out of it
    for yaw in (90.0, -90.0):
        assert 0.25 <= shares[yaw][0] <= 0.4 and abs(shares[yaw][2]) < 15.0, shares[yaw]  # (her head at its limit)
    for yaw, (_, _, eyes) in list(shares.items())[:3]:
        assert abs(eyes) <= math.degrees(EYES[0]) + 0.5 and eyes * yaw > 0.0, (yaw, eyes)
    low = look_at(her_rig, 0.0, -45.0)[-1]
    assert -0.3 * 45.0 <= low[1] <= -0.15 * 45.0, low  # her chest bends to a low look
    assert low[3] > -35.0 + 5.0 and -45.0 - low[1] - low[3] >= -math.degrees(EYES[1]) - 0.5, low


def test_her_eyes_go_first_her_head_follows_and_her_trunk_last(her_rig):
    """Her eyes are told the point on the step the look starts; 50 ms later her head has made under a tenth of its
    turn; her chest comes to nine tenths of its turn after her head does."""
    src = Layered(Mover({}), her_rig, ROOM, ACTS)
    src.step(DT)
    point = yaw_point(src, her_rig, 90.0)
    src.command({"type": "look", "at": point})
    turns = []
    for k in range(int(2.5 * FPS)):
        turns.append(trunk_and_head(her_rig, src, src.step(DT)))
        if k == 0:
            assert np.allclose(src.gaze, point)
    turns = np.array(turns)
    head = turns[:, 0] + turns[:, 2]  # her head's yaw in the room
    assert head[int(0.05 * FPS)] < 0.1 * head[-1]
    first = [int(np.argmax(np.abs(v) >= 0.9 * abs(v[-1]))) for v in (head, turns[:, 0])]
    print("head and chest at nine tenths (ms):", [round(1000 * k * DT) for k in first])
    assert first[0] < first[1]


def test_a_look_is_aimed_from_her_eyes(her_rig):
    """Where the rig has eyes, a spot with nothing named to look at is looked at level with her eyes, not her head joint."""
    eyes = her_rig.rest_world[her_rig.index("head")] + np.array([0.0, 0.03, 0.06], np.float32)
    rig = type(her_rig)(her_rig.names + ("leftEye", "rightEye"), np.append(her_rig.parents, [her_rig.index("head")] * 2).astype(np.int32),
                        np.vstack([her_rig.offsets, [[-0.03, 0.03, 0.06], [0.03, 0.03, 0.06]]]).astype(np.float32),
                        np.vstack([her_rig.rest_world, [eyes - [0.03, 0, 0], eyes + [0.03, 0, 0]]]).astype(np.float32), her_rig.vrm_version)
    for r, height in ((her_rig, her_rig.rest_world[her_rig.index("head"), 2]), (rig, eyes[2])):
        src = Layered(Mover({}), r, ROOM, ACTS)
        src.command({"type": "look", "spot": "centre"})
        src.step(DT)
        assert abs(src.gaze[2] - height) < 1e-4, (src.gaze, height)


def test_walking_at_nothing_her_eyes_go_ahead_along_her_way(her_rig, clips):
    """Looking at nothing she stands with no gaze (the page aims her eyes then). Walking, her eyes go AHEAD metres along
    the way her hips go and DROP below her eye height, moving on in jumps; standing again, no gaze."""
    src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, ACTS)
    roots, gazes = [], []
    for k in range(int(9.0 * FPS)):
        if k == int(0.5 * FPS):
            src.command(WALK[1])
        roots.append(src.step(DT).root_position.astype(float))
        gazes.append(None if src.gaze is None else np.array(src.gaze))
    roots = np.array(roots)
    assert gazes[int(0.4 * FPS)] is None and gazes[-1] is None
    half = int(0.25 * FPS)
    walking = [k for k in range(2 * half, len(roots) - half) if min(np.linalg.norm(roots[k + half, :2] - roots[k - half, :2]),
                                                                np.linalg.norm(roots[k, :2] - roots[k - 2 * half, :2])) > 0.6 * 2 * half * DT]
    assert len(walking) > FPS
    for k in walking:
        way = roots[k + half, :2] - roots[k - half, :2]
        to = gazes[k][:2] - roots[k, :2]
        assert abs(np.linalg.norm(to) - AHEAD) < 0.4 and np.degrees(np.arccos(to @ way / np.linalg.norm(to) / np.linalg.norm(way))) < 20.0, k
        assert abs(gazes[k][2] - (roots[k, 2] + src.eye_up - DROP)) < 0.1, k
    jumps = sum(1 for a, b in zip(gazes, gazes[1:]) if a is not None and b is not None and not np.array_equal(a, b))
    print("eye jumps while walking:", jumps, "over", len(walking), "walking frames")
    assert jumps < len(walking) / 4


def test_an_act_opens_its_hand_as_far_as_the_table_says_and_never_moves_the_fingers_by_its_clip(her_rig, clips, tmp_path):
    """An act whose `hand` is 0 opens the hand of the arm it holds (eased in and out); the other hand is the base's
    exactly; once it is over the hand is the base's again. An act without `hand` leaves her curl as it is, even where
    its clip holds fingers of its own. The table refuses a hand that is not a number from 0 to 1."""
    fingers = {f"left{f}Proximal": (lambda t: np.tile(about([0, 1, 0], 40.0), (len(t), 1))) for f in ("Index", "Little")}
    acts = {"open": Act(clip_of(_wave(-1.0), 2.0), ("arm_left",), "She waves.", 0.0),
            "own": Act(clip_of(_wave(-1.0) | fingers, 2.0), ("arm_left",), "She waves.")}
    base = run(her_rig, clips, [], 4.0, layered=False)[1]
    bones = ClipController(her_rig, ROOM, clips).bones
    left, right = ([k for k, n in enumerate(bones) if n.startswith(side) and any(f in n for f in ("Index", "Middle", "Ring", "Little", "Thumb"))]
                   for side in ("left", "right"))
    for name, opened in (("open", True), ("own", False)):
        src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, acts)
        quat = []
        for k in range(int(4.0 * FPS)):
            if k == int(0.5 * FPS):
                src.command({"type": "act", "name": name, "id": 1})
            quat.append(src.step(DT).rotations.astype(float))
        quat = np.stack(quat)
        straight = angle(quat[:, left], np.array([0.0, 0.0, 0.0, 1.0]))  # how far each finger is from straight
        assert np.array_equal(quat[:, right], base[:, right]) and np.array_equal(quat[-30:, left], base[-30:, left])
        if opened:
            assert straight[int(1.5 * FPS):int(2.4 * FPS)].max() < 1.0
            assert angle(quat[1:, left], quat[:-1, left]).max() < 0.11 * straight[0].max()  # a tick opens a ninth of the curl at most
        else:
            assert np.allclose(quat[:, left], base[:, left], atol=1e-6)
    ACTS["wave"].clip.save(tmp_path / "wave.npz")
    for hand, ok in ((0.3, True), (1, True), (1.5, False), ("open", False)):
        (tmp_path / "acts.json").write_text(json.dumps({"wave": {"clip": "wave.npz", "channels": ["arm_left"], "description": "x", "hand": hand}}), encoding="utf-8")
        if ok:
            assert load_acts(tmp_path)["wave"].hand == hand
        else:
            with pytest.raises(ValueError):
                load_acts(tmp_path)


def _raise(enter: float = 0.5, leave: float = 0.6) -> Act:
    """A captured raise on another body: its arm rises from that body's rest (not hers) over 0.5 s, holds 1.5 s with a
    small flutter of the forearm, comes down over 0.6 s and ends in that rest again."""
    up = lambda t: np.clip(np.minimum(t / 0.5, (2.6 - t) / 0.6), 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(np.minimum(t / 0.5, (2.6 - t) / 0.6), 0.0, 1.0))
    return Act(clip_of({"leftUpperArm": lambda t: about([0, 1, 0], 20.0 + 55.0 * up(t)),
                        "leftLowerArm": lambda t: about([0, 0, 1], -(30.0 + 65.0 * up(t) + 4.0 * up(t) * np.sin(2 * np.pi * 1.2 * t)))}, 2.6),
               ("arm_left",), "She holds a hand up.", 1.0, enter, leave)


def _play(her_rig, clips, act, sends, seconds):
    src = Layered(ClipController(her_rig, ROOM, clips), her_rig, ROOM, {"raise": act})
    quat, told = [], []
    for k in range(int(round(seconds * FPS))):
        if k in sends:
            src.command({"type": "act", "name": "raise", "id": k})
        quat.append(src.step(DT).rotations.astype(float))
        told += [(e["status"], k) for e in src.take_events()]
    return np.stack(quat), told, src


def test_a_captured_act_starts_and_ends_in_her_own_pose_and_keeps_its_route_between(her_rig, clips):
    """A take that starts and ends in another body's rest, with `enter` and `leave` over its way up and way down: its
    first frame shown is the pose she showed, its way up is the take's own turned by what is left of what parted her
    pose from its first frame (that turn dying away), its hold is the take's exactly, its way down comes into what the base has her do
    and ends in it, still moving toward it to the end (no pose held on the way down), then done. Nothing jumps: no
    frame moves a bone further than the take's own way and the fade's (its share's fastest change across the widest
    gap it fades over) do in a frame."""
    act = _raise()
    base = run(her_rig, clips, [], 4.5, layered=False)[1]
    k0 = int(0.5 * FPS)
    quat, told, src = _play(her_rig, clips, act, (k0,), 4.5)
    arm = rows(src, ("leftUpperArm", "leftLowerArm"))
    q = act.clip.quats[:, 1:3].astype(float)
    fps = act.clip.fps
    at = lambda s: k0 + int(round(s * FPS))
    take = lambda s: q[int(round(s * fps))]
    assert angle(quat[k0, arm], quat[k0 - 1, arm]).max() < 2.0  # it starts where she is, not in the take's rest
    assert angle(take(0.0), base[k0, arm]).max() > 10.0  # (which is not hers)
    for s in np.arange(0.0, 0.5, 0.1):  # on the way up: the take's own, off by what is left of her first offset
        left = 1.0 - smoothstep(s / act.enter)
        assert (np.abs(angle(quat[at(s), arm], take(s)) - left * angle(quat[k0 - 1, arm], take(0.0))) < 2.0).all(), s
    for s in (0.6, 1.0, 1.5, 1.9):  # the hold is the take's
        assert angle(quat[at(s), arm], take(s)).max() < 1.0, s
    down = quat[at(2.0):at(2.6), arm]
    left = angle(down, base[at(2.0):at(2.6), arm]).max(axis=1)
    assert (np.diff(left) < 0.0).all(), np.round(left, 1)  # the way down never stops short of her own pose
    assert angle(quat[at(2.6) + 1:, arm], base[at(2.6) + 1:, arm]).max() < 1.5
    assert [s for s, _ in told] == ["started", "done"] and abs(told[1][1] - at(2.6)) <= 2
    gap = max(float(angle(quat[k0 - 1, arm][None], q[:int(0.5 * fps)]).max()), float(angle(base[at(2.6), arm][None], q[int(2.0 * fps):]).max()))
    bound = DT * (angle(q[1:], q[:-1]).max() * fps + 1.5 * gap / min(act.enter, act.leave)) + 0.5
    assert angle(quat[1:, arm], quat[:-1, arm]).max() < bound < 0.25 * gap


def test_an_act_sent_again_while_it_holds_holds_on_without_a_drop(her_rig, clips):
    """The same act sent again in the middle of its hold goes on from the start of its hold, from the pose her arm
    shows: every frame stays within a few degrees of a pose of the hold, never dropped toward the take's rest; sent
    again on its way down, it rises back to the hold. Before, it started over from its clip's first frame."""
    act = _raise()
    held = act.clip.quats[int(0.5 * act.clip.fps):int(2.0 * act.clip.fps) + 1, 1:3].astype(float)
    for again, look in ((1.6, (1.4, 2.8)), (2.4, (2.9, 3.6))):
        quat, told, src = _play(her_rig, clips, act, (int(0.2 * FPS), int(again * FPS)), 4.0)
        arm = rows(src, ("leftUpperArm", "leftLowerArm"))
        span = quat[int(look[0] * FPS):int(look[1] * FPS), arm]
        near = angle(span[:, None], held[None]).max(axis=2).min(axis=1)  # to the nearest pose of the hold
        assert near.max() < 5.0, (again, near.max())
        assert [s for s, _ in told][:3] == ["started", "cut", "started"]


def test_an_act_table_may_give_the_seconds_of_the_way_in_and_out(tmp_path):
    ACTS["wave"].clip.save(tmp_path / "wave.npz")
    for extra, ok in (({}, True), ({"enter": 0.5, "leave": 0.6}, True), ({"enter": -1}, False), ({"leave": "slow"}, False)):
        (tmp_path / "acts.json").write_text(json.dumps({"wave": {"clip": "wave.npz", "channels": ["arm_left"], "description": "x", **extra}}), encoding="utf-8")
        if ok:
            act = load_acts(tmp_path)["wave"]
            assert (act.enter, act.leave) == (extra.get("enter", 0.0), extra.get("leave", 0.0))
        else:
            with pytest.raises(ValueError):
                load_acts(tmp_path)


def test_a_captured_act_s_way_down_keeps_the_take_s_own_pace(her_rig, clips):
    """On its way down a captured act is the take's own way down, turned by what parts the take's last frame (the
    other body's rest) from her pose, that offset faded in over `leave`: no bone moves faster than the take's own way
    down and that offset's fade together. Before, the fade ran from the take toward her pose across the whole raised
    arm, so the two speeds added and the arm fell rather than lowered."""
    act = _raise()
    base = run(her_rig, clips, [], 4.5, layered=False)[1]
    k0 = int(0.5 * FPS)
    quat, told, src = _play(her_rig, clips, act, (k0,), 4.5)
    arm = rows(src, ("leftUpperArm", "leftLowerArm"))
    q, fps = act.clip.quats[:, 1:3].astype(float), act.clip.fps
    down = slice(k0 + int(round((2.6 - act.leave) * FPS)), k0 + int(round(2.6 * FPS)))
    own = angle(q[int((2.6 - act.leave) * fps) + 1:], q[int((2.6 - act.leave) * fps):-1]).max(axis=0) * fps  # deg/s
    gap = angle(base[down.stop, arm], q[-1])  # what parts the take's rest from her pose, per bone
    steps = angle(quat[down.start + 1:down.stop + 1, arm], quat[down.start:down.stop, arm])
    assert (steps <= DT * (own + 1.5 * gap / act.leave) + 0.3).all(), (np.round(steps.max(axis=0), 2), np.round(DT * (own + 1.5 * gap / act.leave), 2))
