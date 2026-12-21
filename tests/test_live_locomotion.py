"""The live locomotion measured on a synthetic rig with the avatar's proportions: planted feet, floor, knees,
arrival, obstacles, smoothness, gait numbers, determinism, idle variety and step time. No private asset."""
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from starforge.core.schema import forward_kinematics_canonical, quat_rotate_vec
from starforge.live.locomotion import MARGIN, LocomotionController, Planner

ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOM = {  # a second room shaped like the stage's, so nothing may depend on the default numbers
    "walkable": {"min": [-2.6, -2.0], "max": [2.6, 2.1]},
    "obstacles": [
        {"name": "bed", "min": [1.25, -2.5], "max": [3.0, -0.25]},
        {"name": "side_table", "min": [0.9, -2.5], "max": [1.3, -2.05]},
        {"name": "desk", "min": [-3.0, -2.5], "max": [-1.55, -1.25]},
        {"name": "plant_window", "min": [-1.55, -2.5], "max": [-1.1, -2.0]},
        {"name": "tank", "min": [-3.0, -0.3], "max": [-2.4, 0.5]},
        {"name": "shelf", "min": [2.55, 0.2], "max": [3.0, 1.45]},
        {"name": "plant_front", "min": [2.3, 1.65], "max": [3.0, 2.5]},
    ],
    "spots": {
        "centre": {"pos": [0.0, 0.4], "facing_deg": 0},
        "desk": {"pos": [-2.25, -0.95], "facing_deg": 180},
        "window": {"pos": [-0.2, -1.8], "facing_deg": 180},
        "bed": {"pos": [0.85, -1.2], "facing_deg": -90},
        "tank": {"pos": [-2.0, 0.1], "facing_deg": 90},
        "shelf": {"pos": [2.0, 0.8], "facing_deg": -90},
    },
}
PLAIN_ROOM = {  # the room these takes were measured in (the stage's room.json has since filled up with furniture)
    "walkable": {"min": [-2.6, -2.0], "max": [2.6, 2.1]},
    "obstacles": [
        {"name": "bed", "min": [1.2, -2.5], "max": [3.0, -0.3]},
        {"name": "desk", "min": [-3.0, -2.5], "max": [-1.3, -1.6]},
    ],
    "spots": {
        "centre": {"pos": [0.0, 0.4], "facing_deg": 0},
        "desk": {"pos": [-2.1, -1.2], "facing_deg": 180},
        "window": {"pos": [0.0, -1.9], "facing_deg": 180},
        "bed": {"pos": [0.8, -1.2], "facing_deg": -90},
    },
}
ROOMS = {"default": PLAIN_ROOM, "stage": STAGE_ROOM}
FPS = 60.0
# Smoothness bounds from the measured maxima of the `walk` take below (start, sharp turns, a command mid-stride,
# stop, turn on the spot): legs, feet and toes peaked at 719 deg/s (a toe-off in a sharp turn; about 400 deg/s on a
# straight walk), the upper body at 216 deg/s (hips yaw in a turn), the hips position at 11.6 m/s^2. A pop (a jump
# within one frame) shows up far above these.
MAX_LEG_SPEED_DEG = 800.0
MAX_BODY_SPEED_DEG = 250.0
MAX_HIPS_ACCEL = 20.0  # m/s^2


class Take:
    """A recorded run: frames, FK world positions and rotations, the gait's contact flags."""

    def __init__(self, rig, room, script, seconds, seed=0):
        ctl = LocomotionController(rig, room, seed)
        todo = sorted(script, key=lambda s: s[0])
        frames, contacts, swing, yaw = [], [], [], []
        for k in range(int(round(seconds * FPS))):
            while todo and todo[0][0] <= k / FPS:
                ctl.command(todo.pop(0)[1])
            frames.append(ctl.step(1.0 / FPS))
            contacts.append([ctl.gait.contacts[s] for s in ("left", "right")])
            swing.append([ctl.gait.swinging[s] for s in ("left", "right")])
            yaw.append(ctl.yaw)
        self.ctl, self.frames = ctl, frames
        self.contacts, self.swing, self.yaw = np.array(contacts), np.array(swing), np.array(yaw)
        self.t = np.array([f.time for f in frames])
        self.root = np.stack([f.root_position for f in frames]).astype(np.float64)
        self.quat = np.stack([f.rotations for f in frames]).astype(np.float64)
        sub = rig.subset(ctl.bones)
        self.ix = {n: i for i, n in enumerate(ctl.bones)}
        self.pos, self.rot = forward_kinematics_canonical(self.root, self.quat, sub.parents, sub.offsets)
        self.pos, self.rot = self.pos.astype(np.float64), self.rot.astype(np.float64)
        self.legs = ctl.gait.legs
        self.toes_rest_z = {s: float(rig.rest_world[rig.index(s + "Toes")][2]) for s in ("left", "right")}

    def point(self, bone, local):
        j = self.ix[bone]
        return self.pos[:, j] + quat_rotate_vec(self.rot[:, j], np.broadcast_to(np.asarray(local, float), (len(self.t), 3)))

    def heel(self, side):
        return self.point(side + "Foot", self.legs[side]["heel"])

    def ball(self, side):
        return self.pos[:, self.ix[side + "Toes"]]

    def soles(self, side):
        """Heel, the sole under the toe joint, and the toe tip."""
        z = self.toes_rest_z[side]
        return [self.heel(side), self.point(side + "Toes", (0, 0, -z)), self.point(side + "Toes", self.legs[side]["tip"])]

    def hips_yaw(self):
        x, y, z, w = self.quat[:, 0].T
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def runs(mask):
    """(start, end) index pairs of the True runs of a boolean array."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


@pytest.fixture(scope="module")
def walk(her_rig):
    """Start, a long straight walk, a sharp turn, a command mid-stride, a stop, a turn on the spot, idle."""
    script = [(1.0, {"type": "walk_to", "x": 2.3, "y": 1.7}), (3.4, {"type": "walk_to", "x": -2.2, "y": 1.8}),
              (5.13, {"type": "walk_to", "x": -2.0, "y": -0.5}), (8.5, {"type": "go", "spot": "centre"}),
              (12.7, {"type": "stop"})]
    return Take(her_rig, ROOMS["default"], script, 16.0)


@pytest.fixture(scope="module")
def cruise(her_rig):
    """A steady straight walk along the room's long diagonal."""
    return Take(her_rig, ROOMS["default"], [(0.2, {"type": "walk_to", "x": 2.4, "y": 1.9})], 5.0)


def test_planted_foot_stays_still(walk):
    for k, side in enumerate(("left", "right")):
        for which, point in ((0, walk.heel(side)), (1, walk.ball(side))):
            for a, b in runs(walk.contacts[:, k, which]):
                p = point[a:b]
                step = np.linalg.norm(np.diff(p, axis=0), axis=1).max(initial=0.0)
                span = np.linalg.norm(p - p[0], axis=1).max()
                assert step < 0.002 and span < 0.005, (side, which, walk.t[a], step, span)


def test_feet_never_through_the_floor(walk):
    for side in ("left", "right"):
        for p in walk.soles(side):
            assert p[:, 2].min() > -0.005, (side, p[:, 2].min())


def test_knees_bend_forward_and_never_lock(walk):
    for side in ("left", "right"):
        hip, knee, ankle = (walk.pos[:, walk.ix[side + b]] for b in ("UpperLeg", "LowerLeg", "Foot"))
        u, v = knee - hip, ankle - knee
        bend = np.degrees(np.arccos(np.clip(np.sum(u * v, 1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))
        assert bend.min() > 3.0, (side, bend.min())
        line = ankle - hip
        foot_fwd = quat_rotate_vec(walk.rot[:, walk.ix[side + "Foot"]], np.broadcast_to([0.0, 1.0, 0.0], hip.shape))
        off = u - line * (np.sum(u * line, 1) / np.sum(line * line, 1))[:, None]
        assert np.sum(off * foot_fwd, 1).min() > 0.0, side


def _inside(p, lo, hi):
    return np.all(p > lo, axis=-1) & np.all(p < hi, axis=-1)


@pytest.mark.parametrize("room_name", ["default", "stage"])
def test_arrives_at_spots_and_points_inside_the_room(her_rig, room_name):
    room = ROOMS[room_name]
    spots = list(room["spots"].items())
    script, t, checks = [], 0.5, []
    for name, spot in spots + spots[:1]:  # every spot in turn, then back to the first
        script.append((t, {"type": "go", "spot": name}))
        t += 9.0
        checks.append((t - 0.05, np.array(spot["pos"]), spot["facing_deg"]))
    for x, y in ((1.0, 1.5), (-1.0, -0.6)):
        script.append((t, {"type": "walk_to", "x": x, "y": y}))
        t += 8.0
        checks.append((t - 0.05, np.array([x, y]), None))
    take = Take(her_rig, room, script, t)
    for at, target, facing in checks:
        k = int(at * FPS) - 1
        assert np.linalg.norm(take.root[k, :2] - target) < 0.05, (room_name, target, take.root[k, :2])
        if facing is not None:
            err = abs((math.degrees(take.hips_yaw()[k]) - facing + 180.0) % 360.0 - 180.0)
            assert err < 5.0, (room_name, target, err)
    xy = take.root[:, :2]
    lo, hi = np.array(room["walkable"]["min"]), np.array(room["walkable"]["max"])
    assert np.all(xy >= lo - 1e-6) and np.all(xy <= hi + 1e-6)
    body = MARGIN - 0.07  # her hips keep at least the margin less a little for sway and corner cutting
    for o in room["obstacles"]:
        assert not np.any(_inside(xy, np.array(o["min"]) - body, np.array(o["max"]) + body)), (room_name, o["name"])


def test_the_way_out_of_a_keep_out_zone_is_never_through_it():
    """Standing by the bed her hips sway a centimetre into the zone kept clear round it: the path from there to the
    far side of the bed's corner goes round the zone, no deeper into it than she stood."""
    planner = Planner(STAGE_ROOM)
    start, goal = np.array([2.23, -0.04]), np.array(STAGE_ROOM["spots"]["bed"]["pos"])
    path = planner.plan(start, goal)
    assert np.allclose(path[0], start) and np.allclose(path[-1], goal)
    walked = np.concatenate([np.linspace(p, q, 50) for p, q in zip(path, path[1:])])
    for lo, hi in planner.boxes:
        deep = np.minimum(walked - lo, hi - walked).min(axis=1)
        assert deep.max() <= max(deep[0], 0.0) + 1e-6, (deep.max(), walked[int(np.argmax(deep))])


def test_no_pops(walk):
    q = walk.quat
    dots = np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0, 1)
    speed = np.degrees(2 * np.arccos(dots)) * FPS  # (N-1, J)
    for bound, part in ((MAX_LEG_SPEED_DEG, ("Leg", "Foot", "Toes")), (MAX_BODY_SPEED_DEG, ("hips", "spine", "chest", "neck", "head", "Shoulder", "Arm", "Hand"))):
        js = [j for n, j in walk.ix.items() if any(p in n for p in part)]
        worst = speed[:, js].max()
        assert worst < bound, (worst, walk.ctl.bones[js[int(np.argmax(speed[:, js].max(0)))]])
    acc = np.linalg.norm(np.diff(walk.root, 2, axis=0), axis=1) * FPS * FPS
    assert acc.max() < MAX_HIPS_ACCEL, acc.max()


def test_speed_cadence_and_step_length(cruise):
    t, xy = cruise.t, cruise.root[:, :2]
    steady = (t > 2.0) & (t < 3.6)
    speed = np.linalg.norm(xy[steady][-1] - xy[steady][0]) / (t[steady][-1] - t[steady][0])
    assert 0.9 <= speed <= 1.1, speed
    strikes = sorted((t[a], k) for k in range(2) for a, _ in runs(cruise.contacts[:, k, 0]) if steady[a])
    gaps = np.diff([s[0] for s in strikes])
    assert len(gaps) >= 2 and all(strikes[i][1] != strikes[i + 1][1] for i in range(len(strikes) - 1))
    cadence = 60.0 / gaps.mean()
    assert 115.0 <= cadence <= 125.0, cadence
    step = speed * gaps.mean()
    assert 0.45 <= step <= 0.6, step


def test_arms_swing_against_the_legs(cruise):
    steady = (cruise.t > 2.0) & (cruise.t < 3.6)
    fwd = cruise.root[steady][-1, :2] - cruise.root[steady][0, :2]
    fwd /= np.linalg.norm(fwd)

    def ahead(bone):
        return (cruise.pos[steady, cruise.ix[bone], :2] - cruise.root[steady, :2]) @ fwd

    for arm, leg in (("left", "right"), ("right", "left")):
        same = np.corrcoef(ahead(arm + "Hand"), ahead(leg + "Foot"))[0, 1]
        assert same > 0.7, (arm, same)  # each arm goes forward with the opposite leg


def test_pelvis_lowest_in_double_support(cruise):
    steady = np.flatnonzero((cruise.t > 2.0) & (cruise.t < 3.6))
    z = cruise.root[steady, 2]
    double = ~cruise.swing[steady].any(1)
    near = np.convolve(double, np.ones(5), "same") > 0  # within 2 frames of double support
    low = z <= np.quantile(z, 0.1)
    assert np.all(near[low]), cruise.t[steady][low & ~near]
    assert z[double].mean() < z[~double].mean() - 0.01
    assert 0.015 <= z.max() - z.min() <= 0.035, z.max() - z.min()


def test_deterministic_unit_and_finite(her_rig, walk):
    script = [(1.0, {"type": "walk_to", "x": 2.3, "y": 1.7}), (3.4, {"type": "walk_to", "x": -2.2, "y": 1.8}),
              (5.13, {"type": "walk_to", "x": -2.0, "y": -0.5}), (8.5, {"type": "go", "spot": "centre"}),
              (12.7, {"type": "stop"})]
    again = Take(her_rig, ROOMS["default"], script, 16.0)
    assert np.array_equal(again.quat, walk.quat) and np.array_equal(again.root, walk.root)
    assert np.all(np.isfinite(walk.quat)) and np.all(np.isfinite(walk.root))
    assert np.allclose(np.linalg.norm(walk.quat, axis=-1), 1.0, atol=1e-5)
    other = Take(her_rig, ROOMS["default"], script[:1], 3.0, seed=1)
    assert not np.array_equal(other.quat, walk.quat[: len(other.quat)])


def test_idle_never_repeats_and_never_freezes(her_rig):
    take = Take(her_rig, ROOMS["default"], [], 60.0)
    q = take.quat.reshape(len(take.t), -1)
    w = int(5 * FPS)
    for lag in range(int(FPS), len(q) - w, 7):  # every 5-second window against every later one
        assert np.abs(q[lag:lag + w] - q[:w]).max() > 1e-3
    head = take.quat[:, take.ix["head"]]
    moving = np.degrees(2 * np.arccos(np.abs(np.sum(head[int(FPS):] * head[int(FPS) - 1:-1], -1)).clip(0, 1))) * FPS
    sec = moving.reshape(-1, int(FPS)).max(1)
    assert sec.min() > 0.2, sec.min()  # the head moves at least a little every second
    hips_x = take.root[:, 0]
    assert hips_x.max() - hips_x.min() > 0.02  # weight shifts move the hips from leg to leg
    assert not take.swing.any()  # and she does not step while idle
    assert take.contacts[int(FPS):].all()  # both feet flat on the floor, heel and toe, the whole time


def test_step_time(her_rig):
    ctl = LocomotionController(her_rig, ROOMS["default"], 0)
    ctl.command({"type": "walk_to", "x": 2.0, "y": 1.5})
    for _ in range(30):
        ctl.step(1 / FPS)
    t0 = time.perf_counter()
    for _ in range(300):
        ctl.step(1 / FPS)
    ms = (time.perf_counter() - t0) / 300 * 1000
    assert ms < 2.0, ms


def test_bones_and_frame_layout(her_rig):
    ctl = LocomotionController(her_rig, ROOMS["default"], 0)
    f = ctl.step(1 / FPS)
    assert ctl.bones[0] == "hips" and "leftIndexProximal" in ctl.bones and "leftEye" not in ctl.bones
    assert f.rotations.shape == (len(ctl.bones), 4) and f.root_position.shape == (3,)
    assert abs(f.root_position[2] - 0.952) < 0.02
    room = json.loads((ROOT / "starforge" / "live" / "room.json").read_text(encoding="utf-8"))
    assert room["spots"]  # the default room the controller reads
