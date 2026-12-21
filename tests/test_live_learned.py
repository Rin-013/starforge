# SPDX-License-Identifier: Apache-2.0
"""The learned walker (starforge_live/learned.py) on the synthetic rig. Its model files are written here with random
weights in the trained model's layout (the networks' sizes cut down), so no private asset is needed: these tests say
nothing about how a trained model walks, only that the walker steps it, steers it, keeps it in its room and puts its
feet down as it says."""
import math
import time

import numpy as np
import pytest
from test_live_clipwalk import FPS, OPEN, ROOM, clips  # noqa: F401  (clips is a fixture)

from starforge_live import clipwalk
from starforge_live.clipwalk import ClipController
from starforge_live.layers import Layered
from starforge_live.learned import LearnedWalker, six
from starforge_live.locomotion import LocomotionController
from starforge_live.match import REACH
from starforge_live.retarget import Clip, joint_positions

BONES = ("hips", "spine", "chest", "neck", "head", "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes", "rightUpperLeg",
         "rightLowerLeg", "rightFoot", "rightToes", "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
         "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand")
LOWER, UPPER, BALLS = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12], [3, 4, 13, 14, 15, 16, 17, 18, 19, 20], [8, 12]


def model_file(path, rig, spread=1.0, vel=(0.0, 0.0, 0.3), turn=(0.0, 0.5), seed=0, style=None):
    """A walk.npz of random weights: lower 103 -> 32 -> 32 -> 73, upper 148 -> 32 -> 60. Its outputs are its means
    plus `spread` times random numbers of about the given scale: rotation changes 0.02, hips height 1 cm, root motion
    `vel` (mean x, mean y, spread; m/s), turn `turn` (mean, spread; rad/s), contact logits 2 +- 4 (mostly standing)."""
    rng = np.random.default_rng(seed)
    live = rig.subset(BONES)
    at = [live.names.index(b) for b in BONES]
    parents = np.array([-1 if live.parents[i] < 0 else BONES.index(live.names[live.parents[i]]) for i in at], np.int32)
    offsets = live.offsets[at].astype(np.float32)
    mats = np.tile(np.eye(3), (21, 1, 1))
    pos, world = np.zeros((21, 3)), [None] * 21
    height = float(live.rest_world[at[0], 2])
    for i, p in enumerate(parents):
        world[i] = mats[i] if p < 0 else world[p] @ mats[i]
        pos[i] = [0.0, 0.0, height] if p < 0 else pos[p] + world[p] @ offsets[i]
    stand = np.concatenate([six(mats[LOWER]).reshape(-1), [height, 0.0, 0.0, 0.0, 0.0], pos[BALLS].reshape(-1), np.zeros(6), [1.0, 1.0]])
    d = {"bones": np.array(BONES), "parents": parents, "offsets": offsets, "lower": np.array(LOWER, np.int32),
         "upper": np.array(UPPER, np.int32), "balls": np.array(BALLS, np.int32), "fps": np.float32(30.0),
         "goal_arcs": np.array([0.5, 1.0, 2.0], np.float32), "goal_cap": np.float32(3.0),
         "styles": np.array(["one", "two", "three"]), "stand_state": stand.astype(np.float32),
         "stand_u6": six(mats[UPPER]).reshape(-1).astype(np.float32), "version": np.array("walk-a/1")}
    for name, sizes in (("lower", [85 + 15 + 3, 32, 32, 73]), ("upper", [85 + 60 + 3, 32, 60])):
        for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            d[f"{name}_w{k}"] = (rng.normal(size=(a, b)) / math.sqrt(a)).astype(np.float32)
            d[f"{name}_b{k}"] = (0.1 * rng.normal(size=b)).astype(np.float32)
    d["lin_mean"], d["lin_std"] = np.zeros(103, np.float32), np.ones(103, np.float32)
    d["uin_mean"], d["uin_std"] = np.zeros(148, np.float32), np.ones(148, np.float32)
    d["lout_mean"] = np.concatenate([np.zeros(66), [height, vel[0], vel[1], 0.0, turn[0], 2.0, 2.0]]).astype(np.float32)
    d["lout_std"] = (spread * np.concatenate([np.full(66, 0.02), [0.01, vel[2], vel[2], 0.05, turn[1], 4.0, 4.0]])).astype(np.float32)
    d["uout_mean"], d["uout_std"] = np.zeros(60, np.float32), np.full(60, 0.02 * spread, np.float32)
    if style is not None:
        d["style"] = np.array(style, np.float32)
    np.savez(path, **d)
    return path


LO = np.array([-0.4, -0.01, -1.0, -0.8, -2.0, -1.4] + [-1.0] * 6 + [0.0, -1.0, -1.0])  # a box like the data's
HI = np.array([0.4, 0.62, 1.0, 1.1, 2.0, 2.1] + [1.0] * 6 + [3.0, 1.0, 1.0])


def steer_file(path, gain=1.0, seed=0, lo=LO, hi=HI, base=(1.0, 0.0, 0.0), axes=((-1.0, 1.0, 0.0),), hidden=256):
    """A steer.npz of random weights in the practice world's layout: observation (85 + 15 + 2 + the action) -> hidden
    -> hidden -> action (15 goal changes, one number per style axis), tanh between; `gain` scales the weights."""
    rng = np.random.default_rng(seed)
    nact = 15 + len(axes)
    sizes = [85 + 15 + 2 + nact, hidden, hidden, nact]
    d = {"obs_mean": 0.1 * rng.normal(size=sizes[0]), "obs_std": rng.uniform(0.5, 2.0, sizes[0]), "ctl_lo": lo,
         "ctl_hi": hi, "style_base": base, "style_axes": axes}
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        d[f"pi_w{k}"], d[f"pi_b{k}"] = gain * rng.normal(size=(a, b)) / math.sqrt(a), 0.1 * gain * rng.normal(size=b)
    np.savez(path, **{k: np.asarray(v, np.float32) for k, v in d.items()})
    return path


def steered(folder, model, **steer):
    """A data folder's learned/ with `model` as walk.npz and a steer.npz beside it; returns the walk.npz path."""
    folder.mkdir()
    (folder / "walk.npz").write_bytes(model.read_bytes())
    steer_file(folder / "steer.npz", **steer)
    return folder / "walk.npz"


# The practice world the policy is trained in is private code (World.goal, World.obs, World.controls and load_policy
# of its walkworld.py). These two functions are its arithmetic for one copy, written out again: keep them in step with
# it (docs/live.md, "A steering policy").
def practice_world_observation(S, way_a, target, tface, pos, yaw, along, arcs, cap, prev_a):
    """Her observation on a straight way from way_a to target that ends facing tface: her state, the 15 goal numbers,
    the target in her frame, the last action."""
    d = target - way_a
    L = float(np.linalg.norm(d))
    u = d / L
    head = math.atan2(-u[0], u[1])
    along = max(along, float(np.clip(np.dot(pos - way_a, u), 0.0, L)))
    c, s = math.cos(yaw), math.sin(yaw)
    g = np.zeros(15)
    for i, a in enumerate(arcs):
        at = along + a
        v = way_a + u * min(at, L) - pos
        g[2 * i], g[2 * i + 1] = c * v[0] + s * v[1], c * v[1] - s * v[0]
        h = (tface if at >= L else head) - yaw
        g[6 + 2 * i], g[7 + 2 * i] = math.sin(h), math.cos(h)
    g[12] = min(L - along, cap)
    g[13], g[14] = math.sin(tface - yaw), math.cos(tface - yaw)
    v = target - pos
    return np.concatenate([S, g, [c * v[0] + s * v[1], c * v[1] - s * v[0]], prev_a])


def practice_world_controls(obs, d):
    """The policy's mean action on `obs` and what the world gives the model for it: the goal numbers and the style
    (the first style 1 - b, the second b, b the last number's positive part)."""
    x = np.clip((obs - d["obs_mean"]) / d["obs_std"], -10, 10)
    k = 0
    while f"pi_w{k}" in d:
        x = x @ d[f"pi_w{k}"] + d[f"pi_b{k}"]
        k += 1
        if f"pi_w{k}" in d:
            x = np.tanh(x)
    a = np.clip(x, -1.0, 1.0)
    goal = np.clip(obs[85:100] + a[:15] * (d["ctl_hi"] - d["ctl_lo"]) / 2, d["ctl_lo"], d["ctl_hi"])
    b = max(a[15], 0.0)
    return goal, np.array([1.0 - b, b, 0.0]), a


@pytest.fixture(scope="module")
def models(her_rig, tmp_path_factory):
    folder = tmp_path_factory.mktemp("learned")
    return {"random": model_file(folder / "random.npz", her_rig),
            "still": model_file(folder / "still.npz", her_rig, spread=0.0),
            "shuffling": model_file(folder / "shuffling.npz", her_rig, vel=(0.0, 0.0, 0.0), turn=(0.0, 0.0)),  # stays put
            "striding": model_file(folder / "striding.npz", her_rig, vel=(0.0, 1.5, 0.3), turn=(0.4, 0.5))}


def run(ctl, seconds, script=(), rng=None):
    """Ticks at 60 Hz; `script` is (when, command); with `rng` a random command now and then as well. Returns the
    frames and, per tick, the floor point each foot keeps (nan where it keeps none)."""
    todo, frames, locks, wait = sorted(script, key=lambda s: s[0]), [], [], 1.0
    lo, hi = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"])
    for k in range(int(seconds * FPS)):
        while todo and todo[0][0] <= k / FPS:
            ctl.command(todo.pop(0)[1])
        if rng is not None:
            wait -= 1.0 / FPS
            if wait <= 0.0:
                pick = rng.random()
                if pick < 0.5:
                    x, y = rng.uniform(lo - 0.4, hi + 0.4)
                    ctl.command({"type": "walk_to", "x": float(x), "y": float(y)})
                else:
                    spots = sorted(ROOM["spots"])
                    ctl.command({"type": "go", "spot": spots[rng.integers(len(spots))]} if pick < 0.85 else {"type": "stop"})
                wait = rng.uniform(0.2, 3.0) if rng.random() < 0.5 else rng.uniform(6.0, 14.0)
        frames.append(ctl.step(1.0 / FPS))
        locks.append([np.full(3, np.nan) if p is None else p.copy() for p in ctl.lock])
    return frames, np.array(locks)


def depth(xy, room=ROOM):
    """How far each hips point lies inside the floor the planner keeps her hips off (m; 0 where it is free)."""
    from starforge_live.locomotion import MARGIN
    lo, hi = np.array(room["walkable"]["min"]), np.array(room["walkable"]["max"])
    out = np.maximum(np.maximum(lo - xy, xy - hi).max(axis=1), 0.0)
    for o in room["obstacles"]:
        a, b = np.array(o["min"]) - MARGIN, np.array(o["max"]) + MARGIN
        out = np.maximum(out, np.maximum(np.minimum(xy - a, b - xy).min(axis=1), 0.0))
    return out


def test_frames_have_the_stage_layout_and_play_the_files_style(her_rig, clips, models, tmp_path):
    ctl, clip = LearnedWalker(her_rig, ROOM, models["random"]), ClipController(her_rig, ROOM, clips)
    assert ctl.bones == clip.bones  # the body in rig order, then the fingers
    f = ctl.step(1.0 / FPS)
    assert f.root_position.shape == (3,) and f.rotations.shape == (len(ctl.bones), 4)
    assert np.allclose(np.linalg.norm(f.rotations, axis=-1), 1.0, atol=1e-5)
    assert np.array_equal(ctl.style, [1.0, 0.0, 0.0])  # without a style in the file, its first
    styled = LearnedWalker(her_rig, ROOM, model_file(tmp_path / "styled.npz", her_rig, style=[0.0, 1.0, 0.0]))
    assert np.array_equal(styled.style, [0.0, 1.0, 0.0])
    layered = Layered(ctl, her_rig, ROOM, {})  # the stage wraps it as it wraps the other walkers
    assert layered.step(1.0 / FPS).rotations.shape == (len(ctl.bones), 4)


def test_goal_numbers_say_where_the_way_goes_in_her_frame(her_rig, models):
    ctl = LearnedWalker(her_rig, OPEN, models["still"])
    x, y = ctl.pos
    stay = [0.0, 0.0] * 3 + [0.0, 1.0] * 3 + [0.0, 0.0, 1.0]
    assert np.allclose(ctl.goal(), stay, atol=1e-9)  # nothing to do: the way is where she stands, as she faces
    ctl.command({"type": "walk_to", "x": x, "y": y + 2.0})  # straight ahead
    g = ctl.goal()
    assert np.allclose(g, [0.0, 0.5, 0.0, 1.0, 0.0, 2.0] + [0.0, 1.0] * 3 + [2.0, 0.0, 1.0], atol=0.02), g
    ctl.command({"type": "walk_to", "x": x + 0.8, "y": y})  # to her right, nearer than the last point: it stays there
    g = ctl.goal()
    assert np.allclose(g[2:4], g[4:6]) and np.allclose(g[8:12], [g[13], g[14]] * 2)  # held at the end, its facing
    assert np.allclose(g[4:6], [0.8, 0.0], atol=0.02) and 0.8 - 1e-6 < g[12] < 3.0
    ctl.command({"type": "go", "spot": "here"})  # a spot with its facing: 90 degrees to her left
    assert np.allclose(ctl.goal()[13:], [1.0, 0.0], atol=1e-9)
    ctl.command({"type": "stop"})  # stationary: cancel any queued way
    assert ctl.goal()[12] == 0 and np.array_equal(ctl.way[0][-1], ctl.pos)
    ctl.command({"type": "walk_to", "x": x, "y": y + 2})
    ctl.state[67:69] = [0, 1.6]
    ctl.command({"type": "stop"})  # a stand straight ahead, within reach of her stride, facing as she faces
    g = ctl.goal()
    assert g[12] == pytest.approx(REACH, abs=0.02) and np.allclose(g[13:], [0.0, 1.0]) and np.allclose(g[4:6], [0.0, REACH], atol=0.02)
    braking = ctl.way
    ctl.command({"type": "stop"})
    assert ctl.way is braking
    ctl.command({"type": "dance"})  # what it does not know changes nothing
    ctl.command({"type": "go", "spot": "nowhere"})
    assert np.allclose(ctl.goal(), g)


def test_a_way_that_would_swing_out_of_the_room_leaves_toward_the_goal_instead(her_rig, models):
    """Facing a wall a step away, told to walk to a point behind her: a curve from her heading swings out through
    the wall (one did, and she walked into it until the next command), so her way leaves toward the point and the
    model turns her first, as the clip controller turns on the spot."""
    from starforge_live.clipwalk import CUT
    ctl = LearnedWalker(her_rig, ROOM, models["still"])
    ctl.pos, ctl.yaw = np.array([-2.3, 1.0]), math.pi / 2  # facing -x, 0.3 m from the wall
    ctl.command({"type": "walk_to", "x": 0.5, "y": 1.0})
    curve = ctl.way[0]
    assert curve[:, 0].min() > ROOM["walkable"]["min"][0] - CUT and depth(curve).max() <= CUT + 1e-9, curve[:, 0].min()
    assert ctl.goal()[7] < -0.9  # the way heads back behind her


def test_every_command_steps_on(her_rig, models):
    ctl = LearnedWalker(her_rig, ROOM, models["random"])
    script = [(0.5, {"type": "go", "spot": "desk"}), (3.0, {"type": "walk_to", "x": 0.6, "y": 1.6}), (5.0, {"type": "stop"}),
              (6.0, {"type": "go", "spot": "bed"}), (7.0, {"type": "dance"}), (8.0, {"type": "reset"}),
              (8.5, {"type": "walk_to", "x": 9.0, "y": 9.0}), (10.0, {"type": "go", "spot": "nowhere"})]
    frames, _ = run(ctl, 12.0, script)
    q = np.stack([f.rotations for f in frames])
    assert np.isfinite(q).all() and np.isfinite([f.root_position for f in frames]).all()
    assert np.allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-5)


def test_a_foot_that_stands_stays_on_its_floor_point(her_rig, models):
    ctl = LearnedWalker(her_rig, ROOM, models["shuffling"])
    frames, locks = run(ctl, 30.0, rng=np.random.default_rng(3))
    body = Clip(ctl.bones, FPS, np.stack([f.root_position for f in frames]), np.stack([f.rotations for f in frames]),
                np.zeros((len(frames), 2), bool))
    pos = joint_positions(body, her_rig)
    leg = ctl.footing.upper + ctl.footing.lower
    for s, side in enumerate(("left", "right")):
        held = ~np.isnan(locks[:, s, 0])
        assert 0.2 < held.mean() < 0.98, held.mean()  # the feet stand and lift
        gap = np.linalg.norm(pos[held, ctl.bones.index(side + "Toes")] - locks[held, s], axis=1)
        # wherever the leg is short of its full reach (footik.MAX_REACH) the foot is on its point; at its reach the
        # hips are still sinking toward it (footlayer.SINK, a spring that lags a steady pull) and it may be pulled along
        reach = np.linalg.norm(pos[held, ctl.bones.index(side + "Foot")] - pos[held, ctl.bones.index(side + "UpperLeg")], axis=1) / leg < 0.998
        assert reach.sum() > 100 and gap[reach].max() < 0.0005, (side, reach.sum(), gap[reach].max())
        assert len({tuple(p) for p in locks[held, s]}) > 1  # and it lands again somewhere else


def test_she_never_walks_into_the_walls_or_the_furniture(her_rig, models):
    ctl = LearnedWalker(her_rig, ROOM, models["striding"])  # a model that strides on and circles whatever it is told
    frames, _ = run(ctl, 60.0, rng=np.random.default_rng(5))
    xy = np.stack([f.root_position[:2] for f in frames]).astype(float)
    assert depth(xy).max() < 0.03, depth(xy).max()
    assert np.ptp(xy, axis=0).min() > 1.0  # and she did go about


def test_reset_puts_her_back_standing_where_she_began(her_rig, models):
    ctl = LearnedWalker(her_rig, ROOM, models["random"])
    home = ctl.step(1.0 / FPS).root_position.copy()
    run(ctl, 4.0, [(0.0, {"type": "go", "spot": "desk"})])
    assert np.linalg.norm(ctl.pos - home[:2]) > 0.05  # she is under way
    ctl.command({"type": "reset"})
    f = ctl.step(1.0 / FPS)
    assert np.allclose(f.root_position, home, atol=1e-6) and ctl.yaw == 0.0
    assert all(np.linalg.norm(p[:2] - home[:2]) < 0.2 for p in ctl.lock)  # standing on both feet, under her
    assert np.allclose(ctl.goal(), [0.0, 0.0] * 3 + [0.0, 1.0] * 3 + [0.0, 0.0, 1.0], atol=1e-9)


def test_a_minute_with_nothing_to_do_she_stands_where_she_stood(her_rig, models):
    ctl = LearnedWalker(her_rig, ROOM, models["still"])  # a model that has only learned to stand
    frames, locks = run(ctl, 60.0)
    root = np.stack([f.root_position for f in frames]).astype(float)
    q = np.stack([f.rotations for f in frames]).astype(float)
    assert np.abs(root - root[0]).max() < 1e-6 and np.abs(q[:, :21] - q[0, :21]).max() < 1e-6
    assert not np.isnan(locks).any() and np.abs(locks - locks[0]).max() == 0.0  # both feet keep their floor points
    assert np.allclose(ctl.goal(), [0.0, 0.0] * 3 + [0.0, 1.0] * 3 + [0.0, 0.0, 1.0], atol=1e-9)


@pytest.mark.parametrize("steer", [False, True])
def test_3600_ticks_of_random_commands_stay_finite_in_the_room_and_in_time(her_rig, models, tmp_path, steer):
    ctl = LearnedWalker(her_rig, ROOM, steered(tmp_path / "learned", models["random"]) if steer else models["random"])
    assert (ctl.policy is not None) == steer
    lo, hi, rng, roots, took = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"]), np.random.default_rng(9), [], []
    spots, wait = sorted(ROOM["spots"]), 1.0
    for _ in range(3600):
        wait -= 1.0 / FPS
        if wait <= 0.0:
            pick = rng.random()
            if pick < 0.5:
                x, y = rng.uniform(lo - 0.4, hi + 0.4)
                ctl.command({"type": "walk_to", "x": float(x), "y": float(y)})
            else:
                ctl.command({"type": "go", "spot": spots[rng.integers(len(spots))]} if pick < 0.85 else {"type": "stop"})
            wait = rng.uniform(0.2, 3.0)
        t0 = time.perf_counter()
        f = ctl.step(1.0 / FPS)
        took.append(time.perf_counter() - t0)
        assert np.isfinite(f.rotations).all() and np.isfinite(f.root_position).all()
        roots.append(f.root_position[:2].astype(float))
    assert depth(np.array(roots)).max() < 0.03
    assert np.median(took) * 1000 < 2.0, np.median(took) * 1000


def test_walker_plays_the_learned_model_only_where_the_data_folder_holds_one(her_rig, clips, models, tmp_path, monkeypatch):
    import starforge_live.server as server
    monkeypatch.setattr(server, "load_config", lambda: {"avatar": "unused.vrm", "data": str(tmp_path)})
    monkeypatch.setattr(clipwalk, "load_rig", lambda path: her_rig)
    monkeypatch.setattr(clipwalk, "load_room", lambda: ROOM)
    assert type(clipwalk.walker()) is LocomotionController
    (tmp_path / "clips").mkdir()
    for name, clip in clips.items():
        clip.save(tmp_path / "clips" / f"{name}.npz")
    assert type(clipwalk.walker()) is ClipController
    (tmp_path / "learned").mkdir()
    (tmp_path / "learned" / "walk_a1.npz").write_bytes(models["random"].read_bytes())  # under another name: not played
    assert type(clipwalk.walker()) is ClipController
    (tmp_path / "learned" / "steer.npz").write_bytes(steer_file(tmp_path / "steer.npz").read_bytes())  # no walk.npz yet
    assert type(clipwalk.walker()) is ClipController
    (tmp_path / "learned" / "walk.npz").write_bytes(models["random"].read_bytes())
    assert type(clipwalk.walker()) is LearnedWalker and clipwalk.walker().policy is not None
    (tmp_path / "learned" / "steer.npz").rename(tmp_path / "learned" / "steer_1.npz")  # under another name: not played
    assert type(clipwalk.walker()) is LearnedWalker and clipwalk.walker().policy is None


def test_the_policy_sees_her_as_the_practice_world_shows_her_and_its_controls_reach_the_model(her_rig, models, tmp_path):
    """One made-up state, last action and straight way, through the walker and through the practice world's
    arithmetic (practice_world_observation, practice_world_controls): the same observation, action, goal numbers and
    stride style. The upper network receives the base style independently."""
    ctl = LearnedWalker(her_rig, OPEN, steered(tmp_path / "learned", models["random"], seed=2))
    rng = np.random.default_rng(4)
    S, prev = rng.normal(size=85), rng.uniform(-1.0, 1.0, 16)
    way_a, target, tface, yaw = np.array([0.3, -0.2]), np.array([1.5, 1.4]), 2.1, 0.7  # 2 m long: her 2 m point is past it
    u = (target - way_a) / 2.0
    curve = way_a + u * 0.05 * np.arange(41)[:, None]
    pos = way_a + 0.6 * u + 0.07 * np.array([-u[1], u[0]])  # 0.6 m along it, 7 cm to its left
    ctl.way = (curve, np.full(41, math.atan2(-u[0], u[1])), 0.05 * np.arange(41), tface)
    ctl.along, ctl.pos, ctl.yaw, ctl.state, ctl.act = 0.0, pos, yaw, S, prev
    g = ctl.goal()
    want = practice_world_observation(S, way_a, target, tface, pos, yaw, 0.0, [0.5, 1.0, 2.0], 3.0, prev)
    assert np.allclose(ctl.observe(g), want, atol=1e-9), np.abs(ctl.observe(g) - want).max()
    goal, style, act = practice_world_controls(want, dict(np.load(tmp_path / "learned" / "steer.npz")))
    assert 0.0 < style[1] < 1.0 and np.abs(act).max() == 1.0  # the style is a blend; some numbers are at their bound
    seen = {}
    for name in ("lower_net", "upper_net"):
        net = getattr(ctl, name)
        setattr(ctl, name, lambda x, net=net, name=name: seen.setdefault(name, x) is not None and net(x))
    ctl._advance()
    assert np.allclose(ctl.act, act, atol=1e-6)
    assert np.allclose(seen["lower_net"], np.concatenate([S, goal, style]), atol=1e-6)
    assert np.allclose(seen["upper_net"][-3:], ctl.policy.base, atol=1e-6)
    assert not np.allclose(style, ctl.policy.base)
    ctl.command({"type": "reset"})
    assert not ctl.act.any()  # she starts again with no last action, as an episode does


def test_the_policys_controls_stay_within_the_files_ranges(her_rig, models, tmp_path):
    ctl = LearnedWalker(her_rig, ROOM, steered(tmp_path / "learned", models["random"], gain=50.0))  # wild: at its bounds
    seen = []
    net = ctl.lower_net
    ctl.lower_net = lambda x: seen.append(x) or net(x)
    frames, _ = run(ctl, 10.0, rng=np.random.default_rng(2))
    x = np.array(seen)
    assert np.isfinite([f.rotations for f in frames]).all()
    assert (x[:, 85:100] >= LO - 1e-6).all() and (x[:, 85:100] <= HI + 1e-6).all()  # (the file holds float32)
    b = x[:, 101]
    assert np.allclose(x[:, 100], 1.0 - b) and (b >= 0.0).all() and (b <= 1.0).all() and not x[:, 102].any()
    assert 0.0 < (b > 0.0).mean() < 1.0  # it does use the second style, and not always


def test_a_policy_that_does_nothing_leaves_her_walker_as_it_was(her_rig, models, tmp_path):
    """No action: the planner's goal numbers within the file's ranges and the style the file says with no action. Ranges
    wider than any goal number and that style the model's own: frame for frame the walker without a policy."""
    wide = steered(tmp_path / "learned", models["random"], gain=0.0, lo=np.full(15, -1e3), hi=np.full(15, 1e3))
    script = [(0.5, {"type": "go", "spot": "desk"}), (4.0, {"type": "walk_to", "x": 0.6, "y": 1.6}), (7.0, {"type": "stop"})]
    a, _ = run(LearnedWalker(her_rig, ROOM, wide), 10.0, script)
    b, _ = run(LearnedWalker(her_rig, ROOM, models["random"]), 10.0, script)
    assert np.array_equal([f.rotations for f in a], [f.rotations for f in b])
    assert np.array_equal([f.root_position for f in a], [f.root_position for f in b])


def test_upper_feedback_recovers_at_rest_without_changing_the_lower_body(her_rig, models):
    walker = LearnedWalker(her_rig, ROOM, models["still"])
    # A persistent half-degree error on each update would invert her head in 12 s.
    angle = math.radians(0.5)
    roll = np.array([[1, 0, 0], [0, math.cos(angle), -math.sin(angle)], [0, math.sin(angle), math.cos(angle)]])
    def drift(x):
        delta = np.zeros_like(walker.u6)
        delta[:6] = (walker.u6[:6].reshape(2, 3) @ roll.T).ravel() - walker.u6[:6]
        return delta
    walker.upper_net = drift
    for _ in range(450):
        walker._advance()
        assert np.linalg.norm(walker.u6[:6] - walker.stand[1][:6]) < 0.15
    assert np.array_equal(walker.pos, walker.home)


def test_contacts_change_with_the_displayed_pose(her_rig, models):
    walker = LearnedWalker(her_rig, ROOM, models["still"])
    walker.was = (*walker.was[:2], np.array([True, False]))
    walker.now = (*walker.now[:2], np.array([False, True]))
    walker.step(0)
    assert walker.lock[0] is not None and walker.lock[1] is None
    walker.step(0.5 / walker.fps)
    assert walker.lock[0] is None and walker.lock[1] is not None


def test_a_policy_made_for_another_model_is_refused(her_rig, models, tmp_path):
    with pytest.raises(ValueError, match="steer"):
        LearnedWalker(her_rig, ROOM, steered(tmp_path / "learned", models["random"], base=(1.0, 0.0), axes=((-1.0, 1.0),)))
