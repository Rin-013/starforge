"""The clip-driven locomotion measured on the synthetic rig. Its clips are recorded from the coded gait (a walk with
a start and a stop, a quarter turn and its mirror image, an idle), so no private asset is needed. Also the retarget
from a body model."""
import dataclasses
import json
import math
import time

import numpy as np
import pytest

from starforge_core.schema import quat_mul
from starforge_live.clipwalk import MIN_WALK, ClipController, Reel, Track, path_curve, spliced
from starforge_live.locomotion import MARGIN, LocomotionController
from starforge_live.retarget import JOINT, TO_ENGINE, Clip, despiked, foot_slide, joint_positions, matrices, mirrored, pin, planted_frames, retarget
from starforge_live.world import World

FPS = 60.0
OPEN = {"walkable": {"min": [-6.0, -6.0], "max": [6.0, 6.0]}, "obstacles": [], "spots": {"here": {"pos": [0.0, 0.0], "facing_deg": 90}}}
ROOM = {
    "walkable": {"min": [-2.6, -2.0], "max": [2.6, 2.1]},
    "obstacles": [
        {"name": "bed", "min": [1.25, -2.5], "max": [3.0, -0.25]},
        {"name": "desk", "min": [-3.0, -2.5], "max": [-1.55, -1.25]},
        {"name": "tank", "min": [-3.0, -0.3], "max": [-2.4, 0.5]},
    ],
    "spots": {
        "centre": {"pos": [0.0, 0.4], "facing_deg": 0},
        "desk": {"pos": [-2.25, -0.95], "facing_deg": 180},
        "window": {"pos": [-0.2, -1.8], "facing_deg": 180},
        "bed": {"pos": [0.85, -1.2], "facing_deg": -90},
    },
}
# Smoothness bounds from the measured maxima of the `take` below (walks, turns, a new goal and a stop in mid-walk):
# legs and feet peaked at 537 deg/s, the upper body at 151 deg/s, the hips at 15.3 m/s^2. A pop (a jump within one
# frame) shows up far above these.
MAX_LEG_SPEED_DEG = 800.0
MAX_BODY_SPEED_DEG = 250.0
MAX_HIPS_ACCEL = 25.0  # m/s^2


def recorded(rig, script, seconds, room=OPEN) -> Clip:
    """The coded gait in the open room as a clip: its body bones at 30 fps, feet planted where the ball is low and slow."""
    ctl = LocomotionController(rig, room, 0)
    body, todo, frames = ctl.gait.body, sorted(script, key=lambda s: s[0]), []
    for k in range(int(round(seconds * 30))):
        while todo and todo[0][0] <= k / 30:
            ctl.command(todo.pop(0)[1])
        frames.append(ctl.step(1 / 30))
    clip = Clip(body, 30.0, np.stack([f.root_position for f in frames]), np.stack([f.rotations[:len(body)] for f in frames]),
                np.zeros((len(frames), 2), dtype=bool))
    pos = joint_positions(clip, rig)
    for s, name in enumerate(("leftToes", "rightToes")):
        clip.planted[:, s] = planted_frames(pos[:, body.index(name)], float(rig.rest_world[rig.index(name), 2]), 30.0)
    return clip


@pytest.fixture(scope="module")
def clips(her_rig):
    turn = recorded(her_rig, [(0.5, {"type": "go", "spot": "here"})], 6.0)
    return {"walk": recorded(her_rig, [(1.0, {"type": "walk_to", "x": 0.0, "y": 3.6})], 9.0), "turn_left": turn,
            "turn_right": mirrored(turn), "idle_1": recorded(her_rig, [], 4.0)}


class Take:
    """A recorded run of the clip controller: frames, FK positions, and which feet stand in the reel being played.

    The script is a list of (when, command), given one after the other: `when` is "arrived" (she has stood idle with
    nothing left to do for a second) or a number of seconds she has been walking in the reel being played. `sent`
    holds the frame at which each command went out; the take ends when she has arrived after the last one."""

    def __init__(self, rig, clips, script, seed=0, controller=ClipController):
        ctl = controller(rig, ROOM, clips, seed)
        todo, idle = list(script) + [("arrived", None)], 0
        frames, standing, where, kinds, since, self.sent = [], [], [], [], [], []
        while todo and len(frames) < 200 * FPS:
            idle = idle + 1 if ctl.kind == "idle" and ctl.goal is None and not ctl.fresh else 0
            when, cmd = todo[0]
            if idle >= FPS if when == "arrived" else ctl.kind == "walk" and ctl.at / ctl.reel.fps >= when:
                todo.pop(0)
                self.sent.append(len(frames))
                if cmd is not None:
                    ctl.command(cmd)
            frames.append(ctl.step(1.0 / FPS))
            last = len(ctl.reel.planted) - 1
            standing.append(ctl.reel.planted[min(int(ctl.at), last)] & ctl.reel.planted[min(int(ctl.at) + 1, last)])
            where.append((*ctl.pos, ctl.yaw))
            kinds.append(ctl.kind)
            since.append(ctl.at / ctl.reel.fps)
        self.ctl = ctl
        self.root = np.stack([f.root_position for f in frames]).astype(np.float64)
        self.quat = np.stack([f.rotations for f in frames]).astype(np.float64)
        self.standing, self.where, self.kinds, self.since = np.array(standing), np.array(where), kinds, np.array(since)
        body = Clip(ctl.bones, FPS, self.root, self.quat, self.standing)
        self.pos = joint_positions(body, rig)
        self.ix = {n: i for i, n in enumerate(ctl.bones)}


SCRIPT = [("arrived", {"type": "go", "spot": "desk"}), ("arrived", {"type": "go", "spot": "window"}),
          ("arrived", {"type": "walk_to", "x": 0.6, "y": 1.6}), (1.5, {"type": "walk_to", "x": -1.2, "y": 1.4}),
          ("arrived", {"type": "go", "spot": "bed"}), ("arrived", {"type": "go", "spot": "centre"}),
          (1.0, {"type": "stop"})]


@pytest.fixture(scope="module")
def take(her_rig, clips):
    """Spot to spot with turns, a new goal in mid-walk, and a stop in mid-walk."""
    return Take(her_rig, clips, SCRIPT)


def test_recorded_clips_are_what_the_controller_needs(her_rig, clips):
    walk = Track.of(clips["walk"], her_rig)
    assert walk.dist[-1] == pytest.approx(3.6, abs=0.1) and len(walk.landings()) >= 3
    a, b = walk.cycle()
    assert 0.5 < walk.dist[b] - walk.dist[a] < 1.5 and walk.first < a < b < walk.last
    for name, sign in (("turn_left", 1.0), ("turn_right", -1.0)):
        turn = Track.of(clips[name], her_rig)
        assert sign * (turn.yaw[-1] - turn.yaw[0]) == pytest.approx(math.pi / 2, abs=0.1), name
    assert clips["idle_1"].planted.all()


def test_a_walk_that_settles_sideways_into_its_stop_keeps_its_heading(her_rig, clips):
    """A recorded body drifts sideways over its last slow steps; the trajectory frame must not swing round for it
    (it did, by 47 degrees on a recorded walk-to-stand, and a reel then turned her body back by as much)."""
    walk = clips["walk"]
    pace = np.gradient(Track.of(walk, her_rig).dist) * walk.fps
    slow = int(np.flatnonzero(pace > 0.5 * pace.max())[-1])  # from here she sheds her pace
    root = walk.root.copy()
    root[slow:, 0] += 0.12 * np.minimum(np.arange(len(root) - slow) / (0.6 * walk.fps), 1.0)  # 12 cm aside in 0.6 s
    track = Track.of(dataclasses.replace(walk, root=root), her_rig)
    assert np.abs(track.yaw - track.yaw[0]).max() < math.radians(8.0), math.degrees(np.abs(track.yaw - track.yaw[0]).max())


def test_a_standing_take_that_shuffles_about_still_faces_where_her_hips_face(her_rig, clips):
    """A long standing take moves further in all than a short walk goes, and a quick step aside in it is no heading
    (it was read as one: an idle built from a 38 s recorded wait stood her 82 degrees off her facing)."""
    idle, times = clips["idle_1"], 10
    root = np.tile(idle.root, (times, 1))
    t = np.arange(len(root)) / idle.fps
    root[:, 0] += 0.05 * np.sin(2.0 * math.pi * t / 3.0) + 0.3 * np.clip((t - 20.0) / 0.4, 0.0, 1.0)  # she sways, and steps aside once
    long = dataclasses.replace(idle, root=root, quats=np.tile(idle.quats, (times, 1, 1)), planted=np.tile(idle.planted, (times, 1)))
    track = Track.of(long, her_rig)
    assert track.dist[-1] > 2.0  # further in all than a short walk
    facing = np.tile(Track.of(idle, her_rig).yaw, times)
    assert np.abs(track.yaw - facing).max() < math.radians(5.0), math.degrees(np.abs(track.yaw - facing).max())


def gone_to(ctl, spot):
    """The kinds of reel she plays from being told to go to a spot until she has stood there idle for a second."""
    ctl.command({"type": "go", "spot": spot})
    kinds, idle = [], 0
    while idle < FPS and len(kinds) < 60 * FPS:
        ctl.step(1.0 / FPS)
        kinds.append(ctl.kind)
        idle = idle + 1 if ctl.kind == "idle" and ctl.goal is None and not ctl.fresh else 0
    return kinds


def test_she_comes_in_along_a_spots_facing_and_stands_as_she_arrives(her_rig, clips, controller=ClipController):
    """A spot ahead of her that faces to her right: she walks a curve that ends along that facing, and no turn on
    the spot follows the walk. A spot that faces back at her cannot be come into that way: she turns there."""
    spots = {"aside": {"pos": [1.5, 3.0], "facing_deg": -90}, "back": {"pos": [0.0, 3.0], "facing_deg": 180}}
    for spot, turns_after in (("aside", False), ("back", True)):
        ctl = controller(her_rig, OPEN | {"spots": OPEN["spots"] | spots}, clips)
        kinds = gone_to(ctl, spot)
        want = spots[spot]
        assert math.hypot(ctl.pos[0] - want["pos"][0], ctl.pos[1] - want["pos"][1]) < MIN_WALK + 0.01, (spot, ctl.pos)
        assert abs((math.degrees(ctl.yaw) - want["facing_deg"] + 180.0) % 360.0 - 180.0) < 9.0, (spot, math.degrees(ctl.yaw))
        last_walk = max(k for k, kind in enumerate(kinds) if kind == "walk")
        assert ("turn" in kinds[last_walk:]) == turns_after, spot


def test_arrives_at_spots_and_points_facing_them(take):
    assert len(take.sent) == len(SCRIPT) + 1  # every command went out and she arrived after the last
    for i in (0, 1, 3, 4):  # the goals she was left to reach
        cmd, k = SCRIPT[i][1], take.sent[i + 1] - 1
        want = ROOM["spots"][cmd["spot"]] if cmd["type"] == "go" else {"pos": [cmd["x"], cmd["y"]]}
        x, y, yaw = take.where[k]
        assert math.hypot(x - want["pos"][0], y - want["pos"][1]) < 0.03, (cmd, x, y)
        assert np.linalg.norm(take.root[k, :2] - want["pos"]) < 0.08, (cmd, take.root[k, :2])
        if "facing_deg" in want:
            assert abs((math.degrees(yaw) - want["facing_deg"] + 180.0) % 360.0 - 180.0) < 9.0, (cmd, math.degrees(yaw))


def test_her_next_step_follows_a_turn_at_once(take):
    """Turning to walk off, or turning in two clips: both feet stand for under half a second between the turn's last
    step and the step after it (it was 0.75 s: the turn clip's standing end, then the next clip's standing start)."""
    both = take.standing.all(axis=1)
    joins = [k for k in range(1, len(take.kinds))
             if take.kinds[k - 1] == "turn" and take.kinds[k] != "idle" and take.since[k] < take.since[k - 1]]
    assert joins
    for k in joins:
        a, b = k - 1, k
        while both[a]:
            a -= 1
        while both[b]:
            b += 1
        assert (b - a) / FPS < 0.5, (k / FPS, (b - a) / FPS)


def test_planted_foot_stays_still(take):
    settled = take.since > 0.7  # what the reel before left behind has died away
    for s, name in enumerate(("leftToes", "rightToes")):
        move = np.linalg.norm(np.diff(take.pos[:, take.ix[name]], axis=0), axis=1)
        both = take.standing[1:, s] & take.standing[:-1, s]
        assert move[both & settled[1:]].max() < 0.0005, (name, move[both & settled[1:]].max())
        assert move[both].max() < 0.03, (name, move[both].max())  # and never a jump, even across a change of reel


def test_feet_on_the_floor_and_knees_never_lock(take, her_rig):
    floor = float(her_rig.rest_world[her_rig.index("leftToes"), 2])
    for side in ("left", "right"):
        assert take.pos[:, take.ix[side + "Toes"], 2].min() > floor - 0.003, side
        hip, ankle = take.pos[:, take.ix[side + "UpperLeg"]], take.pos[:, take.ix[side + "Foot"]]
        assert (np.linalg.norm(ankle - hip, axis=1) / (take.ctl.upper + take.ctl.lower)).max() < 0.9995, side


def test_a_foot_in_the_air_is_not_reached_for_with_a_straight_leg(her_rig, clips):
    """A foot well off the floor whose ankle lies at 98.5 % of her leg's length is drawn in softly, so her knee does
    not snap straight as a foot swings out to land (it was solved to its target, up to the 99.9 % clamp)."""
    ctl = ClipController(her_rig, OPEN, clips)
    for _ in range(30):
        ctl.step(1.0 / FPS)
    reel, leg = ctl.reel, ctl.upper + ctl.lower
    reel.planted = reel.planted.copy()
    reel.planted[:, 0] = False
    pose, out = reel.pose, np.array([0.0, 0.55, -1.0]) / np.linalg.norm([0.0, 0.55, -1.0])

    def reaching(at):  # her left foot forward and up, its ankle 98.5 % of her leg from her hip joint
        state = pose(at)
        ankle = state[0] + matrices(state[1][0]) @ ctl.legs[0][3] + 0.985 * leg * out
        state[2][0] = ankle + matrices(state[3][0]) @ ctl.legs[0][6]
        return state

    reel.pose = reaching
    for _ in range(30):
        frame = ctl.step(1.0 / FPS)
    body = Clip(ctl.bones, FPS, frame.root_position[None].astype(float), frame.rotations[None].astype(float), np.zeros((1, 2), bool))
    pos = joint_positions(body, her_rig)[0]
    reach = np.linalg.norm(pos[ctl.bones.index("leftFoot")] - pos[ctl.bones.index("leftUpperLeg")]) / leg
    assert 0.95 < reach < 0.98, reach


def test_stays_in_the_room_and_off_the_furniture(take):
    xy = take.root[:, :2]
    lo, hi = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"])
    assert np.all(xy >= lo - 0.05) and np.all(xy <= hi + 0.05)
    body = MARGIN - 0.11  # her hips keep the margin less the curve's allowance (clipwalk.CUT) and a little sway
    for o in ROOM["obstacles"]:
        inside = np.all(xy > np.array(o["min"]) - body, axis=1) & np.all(xy < np.array(o["max"]) + body, axis=1)
        assert not inside.any(), o["name"]


def test_turning_back_at_the_wall_keeps_her_in_the_room(her_rig, clips):
    """Walking into a corner and told to go back: the curve out of her stride would loop outside the room (it
    did, by 0.32 m), so she stops and turns on the spot instead."""
    lo, hi = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"])
    back = Take(her_rig, clips, [("arrived", {"type": "walk_to", "x": 2.5, "y": 2.0}),
                                 (2.5, {"type": "walk_to", "x": -1.0, "y": 1.9})])
    xy = back.root[:, :2]
    assert np.all(xy >= lo - 0.1) and np.all(xy <= hi + 0.1), (xy.min(axis=0), xy.max(axis=0))
    assert np.linalg.norm(back.where[-1, :2] - [-1.0, 1.9]) < 0.03  # and she still gets there


def soak(rig, clips, seed, seconds) -> np.ndarray:
    """Her hips path under random floor points (some outside the room or on the furniture), spots and stops, half
    of them in mid-turn or mid-stride."""
    rng = np.random.default_rng(seed)
    ctl = ClipController(rig, ROOM, clips, 0)
    lo, hi = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"])
    spots, wait, roots = sorted(ROOM["spots"]), 1.0, []
    for _ in range(int(seconds * FPS)):
        wait -= 1.0 / FPS
        if wait <= 0.0:
            pick = rng.random()
            if pick < 0.5:
                x, y = rng.uniform(lo - 0.4, hi + 0.4)
                ctl.command({"type": "walk_to", "x": float(x), "y": float(y)})
            else:
                ctl.command({"type": "go", "spot": spots[rng.integers(len(spots))]} if pick < 0.85 else {"type": "stop"})
            wait = rng.uniform(0.2, 3.0) if rng.random() < 0.5 else rng.uniform(6.0, 14.0)
        frame = ctl.step(1.0 / FPS)
        assert np.isfinite(frame.rotations).all() and np.isfinite(frame.root_position).all()
        roots.append(frame.root_position.astype(np.float64))
    return np.array(roots)


def test_random_commands_never_break_her(her_rig, clips):
    """Five simulated minutes: she stays finite, in the room, off the furniture, and nothing pops."""
    roots = soak(her_rig, clips, 5, 300.0)
    xy = roots[:, :2]
    lo, hi = np.array(ROOM["walkable"]["min"]), np.array(ROOM["walkable"]["max"])
    assert np.all(xy >= lo - 0.1) and np.all(xy <= hi + 0.1), (xy.min(axis=0), xy.max(axis=0))
    body = MARGIN - 0.11
    for o in ROOM["obstacles"]:
        inside = np.all(xy > np.array(o["min"]) - body, axis=1) & np.all(xy < np.array(o["max"]) + body, axis=1)
        assert not inside.any(), o["name"]
    accel = np.linalg.norm(np.diff(roots, 2, axis=0), axis=1) * FPS * FPS
    assert accel.max() < MAX_HIPS_ACCEL, (accel.max(), int(np.argmax(accel)) / FPS)


def test_new_goal_and_stop_in_mid_walk(take):
    k = take.sent[3]  # the new goal came while she walked: she bends toward it without standing still in between
    assert set(take.kinds[k:k + take.kinds[k:].index("idle")]) == {"walk"}
    k = take.sent[6]  # the stop
    assert take.kinds[k] == "walk" and take.kinds[-1] == "idle"
    stopped = k + take.kinds[k:].index("idle")
    assert (stopped - k) / FPS < 4.5  # she is standing again within a few seconds
    assert np.linalg.norm(take.where[stopped, :2] - take.where[k, :2]) < 2.5
    assert np.linalg.norm(take.where[-1, :2] - ROOM["spots"]["centre"]["pos"]) > 0.3  # and did not go on to the goal


def test_no_pops(take):
    q = take.quat
    speed = np.degrees(2 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0, 1))) * FPS
    for bound, part in ((MAX_LEG_SPEED_DEG, ("Leg", "Foot", "Toes")),
                        (MAX_BODY_SPEED_DEG, ("hips", "spine", "chest", "neck", "head", "Shoulder", "Arm", "Hand"))):
        js = [j for n, j in take.ix.items() if any(p in n for p in part)]
        assert speed[:, js].max() < bound, (speed[:, js].max(), take.ctl.bones[js[int(np.argmax(speed[:, js].max(0)))]])
    acc = np.linalg.norm(np.diff(take.root, 2, axis=0), axis=1) * FPS * FPS
    assert acc.max() < MAX_HIPS_ACCEL, (acc.max(), np.argmax(acc) / FPS)


def test_deterministic_unit_and_finite(her_rig, clips, take):
    again = Take(her_rig, clips, SCRIPT[:2])
    n = take.sent[2]  # up to the third command the two runs were told the same
    assert n > 15 * FPS and np.array_equal(again.quat[:n], take.quat[:n]) and np.array_equal(again.root[:n], take.root[:n])
    assert np.all(np.isfinite(take.quat)) and np.all(np.isfinite(take.root))
    assert np.allclose(np.linalg.norm(take.quat, axis=-1), 1.0, atol=1e-5)


def test_step_time_and_frame_layout(her_rig, clips):
    ctl = ClipController(her_rig, ROOM, clips)
    f = ctl.step(1 / FPS)
    assert ctl.bones[0] == "hips" and "leftIndexProximal" in ctl.bones and len(set(ctl.bones)) == len(ctl.bones)
    assert f.rotations.shape == (len(ctl.bones), 4) and f.root_position.shape == (3,)
    ctl.command({"type": "go", "spot": "window"})
    for _ in range(600):
        if ctl.kind == "walk":
            break
        ctl.step(1 / FPS)
    t0 = time.perf_counter()
    for _ in range(100):
        ctl.step(1 / FPS)
    assert ctl.kind == "walk" and (time.perf_counter() - t0) / 100 * 1000 < 2.0


def test_short_walks_only_shorten_her_strides(her_rig, clips):
    for dist in (0.4, 0.9, 1.5, 2.2, 3.1, 4.4):
        ctl = ClipController(her_rig, OPEN, clips)
        ctl.command({"type": "walk_to", "x": 0.0, "y": dist})
        strides = set()
        for _ in range(int(14 * FPS)):
            ctl.step(1 / FPS)
            if ctl.kind == "walk":
                strides.add(ctl.reel.stride)
        assert strides and max(strides) <= 1.0 + 1e-9 and min(strides) > 0.15, (dist, strides)
        assert ctl.kind == "idle" and math.hypot(ctl.pos[0], ctl.pos[1] - dist) < 0.03, (dist, ctl.pos)


def test_path_curve_bends_into_the_path_or_says_it_cannot():
    curve, heading, arrived = path_curve([np.array([0.0, 0.0]), np.array([0.0, 3.0])], math.radians(20.0))
    assert arrived and np.allclose(curve[-1], [0.0, 3.0]) and abs(heading[-1]) < math.radians(10.0)
    steps = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    assert steps.max() < 0.07  # no jump onto the goal
    assert np.abs(np.diff(heading)).max() < 0.07  # and no kink: the bend is limited
    _, _, arrived = path_curve([np.array([0.0, 0.0]), np.array([0.5, 0.0])], 0.0)  # half a metre straight to her side
    assert not arrived


def test_reel_loops_the_walk_cycle_without_a_seam(her_rig, clips):
    track = Track.of(clips["walk"], her_rig)
    a, b = track.cycle()
    reel = Reel(track, [(track.first, a), (a, b), (a, b), (a, b), (b, track.last + 1)], 0.024)
    assert reel.dist[-1] == pytest.approx(track.dist[track.last] - track.dist[track.first] + 2 * (track.dist[b] - track.dist[a]), abs=1e-6)
    assert np.all(np.diff(reel.dist) > -1e-9)
    assert np.linalg.norm(np.diff(reel.root, axis=0), axis=1).max() < 0.06  # the hips never jump (30 fps frames)
    assert np.linalg.norm(np.diff(reel.centre, axis=0), axis=1).max() < 0.05


def test_a_swinging_foot_has_no_kink_at_every_clip_frame(her_rig, clips):
    """Sampled at 60 Hz from 30 fps frames, a foot in the air goes on a smooth curve: its acceleration does not jump
    at every clip frame (going straight from frame to frame, its jerk was 1080 to 1430 m/s^3 at the median, now about
    220)."""
    ctl = ClipController(her_rig, OPEN, clips)
    reel = ctl._walking([ctl.pos.copy(), ctl.pos + np.array([0.0, 2.5])], False)
    t = np.arange(0.0, len(reel.yaw) - 1.001, 0.5)
    balls = np.array([reel.pose(x)[2] for x in t])
    for s in (0, 1):
        ok = ~(reel.planted[t.astype(int), s] | reel.planted[t.astype(int) + 1, s])
        ok = ok[1:-1] & ok[:-2] & ok[2:]
        accel = np.diff(balls[:, s], 2, axis=0) * 3600.0
        jerk = np.linalg.norm(np.diff(accel, axis=0), axis=1)[ok[1:] & ok[:-1]] * 60.0
        assert len(jerk) > 30 and np.median(jerk) < 500.0, (s, np.median(jerk))
    stands = reel.planted[:-1, 0] & reel.planted[1:, 0]  # and a foot that stands stays put between frames
    k = int(np.flatnonzero(stands)[len(np.flatnonzero(stands)) // 2])
    assert np.abs(reel.pose(k + 0.5)[2][0] - reel.balls[k, 0]).max() < 1e-9


def test_takes_are_spliced_into_one_clip(her_rig, clips):
    """A walk recorded as three takes somewhere else in the capture room (its start, its middle, its stop) comes out
    as the one walk it was; and a walk cut short at two landings has no jump where its ends meet."""
    walk = clips["walk"]
    track = Track.of(walk, her_rig)
    a, b = track.cycle()

    def elsewhere(turn, shift):
        c, s = math.cos(turn), math.sin(turn)
        quats = walk.quats.astype(float).copy()
        quats[:, 0] = quat_mul(np.array([0.0, 0.0, math.sin(turn / 2), math.cos(turn / 2)]), quats[:, 0])
        root = np.concatenate([walk.root[:, :2] @ np.array([[c, s], [-s, c]]) + shift, walk.root[:, 2:]], axis=1)
        return dataclasses.replace(walk, root=root, quats=quats)

    whole = spliced([(walk, 0, a), (elsewhere(1.2, [5.0, -3.0]), a, b), (elsewhere(-2.0, [-1.0, 4.0]), b, len(walk.root))], her_rig)
    assert whole.bones == walk.bones and whole.fps == walk.fps and np.array_equal(whole.planted, walk.planted)
    assert np.allclose(whole.root, walk.root, atol=1e-4)
    assert np.abs(np.sum(whole.quats * walk.quats, axis=-1)).min() > 1.0 - 1e-6  # the same rotations
    landings = track.landings()
    short = spliced([(walk, 0, landings[0]), (walk, landings[-1], len(walk.root))], her_rig)
    assert len(short.root) == landings[0] + len(walk.root) - landings[-1]
    assert np.linalg.norm(np.diff(short.root, axis=0), axis=1).max() < 0.06  # the hips never jump (30 fps frames)
    turn = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(short.quats[1:] * short.quats[:-1], axis=-1)), 0.0, 1.0)))
    assert turn.max() * short.fps < MAX_LEG_SPEED_DEG
    assert Track.of(short, her_rig).dist[-1] == pytest.approx(track.dist[-1] - (track.dist[landings[-1]] - track.dist[landings[0]]), abs=0.05)


def test_retarget_keeps_the_pose_and_plants_the_feet(her_rig):
    bones = [b for b in JOINT if b in her_rig.names]
    rest = np.zeros((22, 3))
    for b in bones:
        rest[JOINT[b]] = her_rig.rest_world[her_rig.index(b)] @ TO_ENGINE  # engine -> source axes
    rest[9] = rest[6] + [0.0, 0.08, 0.0]  # the source has a third spine joint the rig lacks
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    n = 60
    rotmat = np.tile(np.eye(3), (n, 22, 1, 1))
    roll = np.radians(60.0) * np.sin(np.linspace(0.0, np.pi, n))  # roll the left arm about its own length and back
    rotmat[:, 16] = np.stack([[[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]] for a in roll])
    transl = np.zeros((n, 3))
    transl[:, 2] = np.linspace(0.0, 0.3, n)  # the body drifts forward over standing feet
    clip = retarget(rotmat, transl, rest, parents, 0.0, her_rig)
    assert clip.planted.all() and foot_slide(clip, her_rig) < 1e-4
    assert clip.root[-1, 1] - clip.root[0, 1] == pytest.approx(0.3, abs=0.01)  # source front (+Z) is engine front (+Y)
    pos = joint_positions(clip, her_rig)
    arm = pos[:, clip.bones.index("leftLowerArm")] - pos[:, clip.bones.index("leftUpperArm")]
    assert arm[0, 0] < -0.2 and abs(arm[0, 1]) < 0.01  # T-pose: her left arm points to -X
    mid = arm[n // 2] / np.linalg.norm(arm[n // 2])
    assert math.degrees(math.acos(min(abs(mid[0]), 1.0))) < 1.0  # rolled, the arm still points the same way
    assert abs(clip.quats[n // 2, clip.bones.index("leftUpperArm"), 0]) == pytest.approx(math.sin(roll[n // 2] / 2), abs=0.01)
    other = mirrored(clip)
    assert np.allclose(mirrored(other).quats, clip.quats) and np.allclose(other.root[:, 0], -clip.root[:, 0])
    left, right = clip.bones.index("leftUpperArm"), clip.bones.index("rightUpperArm")
    assert np.allclose(other.quats[:, right], clip.quats[:, left] * [1, -1, -1, 1], atol=1e-6)
    assert np.allclose(other.quats[:, left], [0, 0, 0, 1], atol=1e-6)


def test_mirror_keeps_single_hand_finger_tracks():
    q = np.array([[[0., 0., 0., 1.], [0., .6, 0., .8], [0., 0., .8, .6]]])
    clip = Clip(("leftHand", "rightHand", "rightIndexDistal"), 30., np.zeros((1, 3)), q, np.array([[True, False]]))
    opposite = mirrored(clip)
    assert opposite.bones == ("leftHand", "rightHand", "leftIndexDistal")
    assert np.array_equal(opposite.quats[0, 2], [0., 0., -.8, .6])
    assert mirrored(opposite).bones == clip.bones
    assert np.array_equal(mirrored(opposite).quats, q)


def test_a_single_frame_that_stands_apart_is_put_back_between_its_neighbours():
    """A capture glitch: one frame in which a joint jumps away and back. Motion that goes on is left as it is."""
    def about_x(degrees):
        half = np.radians(np.asarray(degrees, float)) / 2.0
        return np.stack([np.sin(half), 0.0 * half, 0.0 * half, np.cos(half)], axis=-1)

    n = 20
    quats = np.stack([about_x(np.zeros(n)), about_x(10.0 * np.arange(n))], axis=1).astype(np.float32)  # hips still, spine at 300 deg/s
    clip = Clip(("hips", "spine"), 30.0, np.zeros((n, 3), np.float32), quats, np.ones((n, 2), bool))
    assert np.array_equal(despiked(clip).quats, quats)
    off = quats.copy()
    off[8, 0], off[12, 1] = about_x(20.0), about_x(100.0)  # the still joint 20 degrees off, the turning one 20 degrees behind
    mended = despiked(dataclasses.replace(clip, quats=off)).quats
    assert mended.dtype == quats.dtype and np.abs(mended - quats).max() < 1e-6


def test_a_fast_bend_as_a_foot_lifts_or_lands_is_left_as_it_is(her_rig):
    """A push-off: the knee holds still while its foot stands and bends fast (600 degrees a second) from the frame the
    foot lifts. The last standing frame lies where the motion before it leads, so it is no glitch: put halfway, the
    knee would bend a frame early and drag the ball of the standing foot. Played backwards it is a landing."""
    bones = tuple(b for b in her_rig.names if b == "hips" or b.endswith(("UpperLeg", "LowerLeg", "Foot", "Toes")))
    n, k = 20, 9  # the foot stands up to frame k
    half = np.radians(np.where(np.arange(n) > k, 20.0 * (np.arange(n) - k), 0.0)) / 2.0
    quats = np.tile([0.0, 0.0, 0.0, 1.0], (n, len(bones), 1))
    quats[:, bones.index("leftLowerLeg")] = np.stack([np.sin(half), 0.0 * half, 0.0 * half, np.cos(half)], axis=-1)
    planted = np.zeros((n, 2), bool)
    planted[:k + 1, 0] = True
    root = np.tile(her_rig.rest_world[her_rig.index("hips")], (n, 1)).astype(np.float32)
    for clip in (Clip(bones, 30.0, root, quats.astype(np.float32), planted),
                 Clip(bones, 30.0, root, quats[::-1].astype(np.float32), planted[::-1].copy())):
        assert foot_slide(clip, her_rig) < 1e-6
        mended = despiked(clip)
        assert np.array_equal(mended.quats, clip.quats) and foot_slide(mended, her_rig) < 1e-6, foot_slide(mended, her_rig)


def test_retarget_keeps_her_heels(her_rig):
    """A barefoot source standing in its rest pose: her heeled foot stays as it was built, not laid as flat as the
    source's, so her ankles keep their height and her hips are not pulled down to reach them."""
    bones = [b for b in JOINT if b in her_rig.names]
    rest = np.zeros((22, 3))
    for b in bones:
        rest[JOINT[b]] = her_rig.rest_world[her_rig.index(b)] @ TO_ENGINE  # engine -> source axes
    rest[9] = rest[6] + [0.0, 0.08, 0.0]
    for ankle, ball in ((7, 10), (8, 11)):  # a flat foot: the ball far ahead of the ankle, 27 degrees below level
        rest[ball] = rest[ankle] + [0.0, -0.072, 0.14]
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    n = 30
    clip = retarget(np.tile(np.eye(3), (n, 22, 1, 1)), np.zeros((n, 3)), rest, parents, 0.0, her_rig)
    pos = joint_positions(clip, her_rig)
    for side in ("left", "right"):
        ankle, ball = (her_rig.rest_world[her_rig.index(f"{side}{x}")] for x in ("Foot", "Toes"))
        foot = pos[:, clip.bones.index(f"{side}Toes")] - pos[:, clip.bones.index(f"{side}Foot")]
        assert np.abs(pos[:, clip.bones.index(f"{side}Foot"), 2] - ankle[2]).max() < 0.003
        cos = foot @ (ball - ankle) / np.linalg.norm(foot, axis=1) / np.linalg.norm(ball - ankle)
        assert np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max() < 1.0
    assert her_rig.rest_world[her_rig.index("hips"), 2] - clip.root[:, 2].min() < 0.015  # legs straight but for REACH


def test_retarget_swings_her_forearm_out_of_her_outline(her_rig):
    """A source standing in its rest pose, her outline 2 cm under her left forearm: that arm swings out at the shoulder
    by the least whole degree that keeps the forearm's skin out of it; the other arm is left as it was."""
    elbow, wrist = (her_rig.rest_world[her_rig.index(b)].astype(float) for b in ("leftLowerArm", "leftHand"))
    skin = np.linspace(elbow, wrist, 20) - [0.0, 0.0, 0.02]
    rig = dataclasses.replace(her_rig, hip_skin=skin, arm_radius=0.03)
    rest = np.zeros((22, 3))
    for b in JOINT:
        if b in rig.names:
            rest[JOINT[b]] = rig.rest_world[rig.index(b)] @ TO_ENGINE
    rest[9] = rest[6] + [0.0, 0.08, 0.0]
    for ankle, ball in ((7, 10), (8, 11)):
        rest[ball] = rest[ankle] + [0.0, -0.072, 0.14]
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    n = 10
    clip = retarget(np.tile(np.eye(3), (n, 22, 1, 1)), np.zeros((n, 3)), rest, parents, 0.0, rig)
    pos = joint_positions(clip, rig)
    body = skin[None] + (clip.root - rig.rest_world[0])[:, None]
    for side in ("left", "right"):
        e, w = (pos[:, clip.bones.index(f"{side}{b}")] for b in ("LowerArm", "Hand"))
        if side == "right":
            assert np.allclose(w - e, rig.rest_world[rig.index("rightHand")] - rig.rest_world[rig.index("rightLowerArm")], atol=1e-4)
            continue
        arm = np.linspace(e, w, 8, axis=1)
        gap = np.linalg.norm(arm[:, :, None] - body[:, None], axis=3).min(axis=(1, 2))
        assert (gap >= 0.03 - 1e-4).all() and (gap < 0.04).all(), gap


def test_retarget_stands_her_back_as_the_source_stands(her_rig):
    """A source standing in its rest pose with its neck and head 3 cm further forward than hers: her hips-to-head line
    leans as the source's does, her head still faces as the source's does."""
    rest = np.zeros((22, 3))
    for b in JOINT:
        if b in her_rig.names:
            rest[JOINT[b]] = her_rig.rest_world[her_rig.index(b)] @ TO_ENGINE
    rest[9] = rest[6] + [0.0, 0.08, 0.0]
    for ankle, ball in ((7, 10), (8, 11)):
        rest[ball] = rest[ankle] + [0.0, -0.072, 0.14]
    rest[[12, 15]] += [0.0, 0.0, 0.03]  # source +z = her front
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    clip = retarget(np.tile(np.eye(3), (4, 22, 1, 1)), np.zeros((4, 3)), rest, parents, 0.0, her_rig)
    pos = joint_positions(clip, her_rig)
    line = pos[:, clip.bones.index("head")] - pos[:, clip.bones.index("hips")]
    want = (rest[15] - rest[0]) @ TO_ENGINE.T
    cos = line @ want / np.linalg.norm(line, axis=1) / np.linalg.norm(want)
    assert np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max() < 0.1
    local, sub, b, world = matrices(clip.quats[0].astype(float)), her_rig.subset(clip.bones), clip.bones.index("head"), np.eye(3)
    while b >= 0:
        world = local[b] @ world
        b = int(sub.parents[b])
    assert np.allclose(world, np.eye(3), atol=1e-6)


TIP = np.array([0.0, 0.045, -0.019])  # the toes joint to the tip of her shoe


def push_off(her_rig):
    """A barefoot source with a longer foot walks over one planted foot, its knee 4 degrees bent, and pushes off it,
    heel high. Returns her rig with its shoe tips, the source (rotations, root, rest joints, parents) and the pitch of
    the source's standing foot."""
    tip = TIP
    rig = dataclasses.replace(her_rig, toe_tip=np.array([tip, tip]))
    bones = [b for b in JOINT if b in rig.names]
    rest = np.zeros((22, 3))
    for b in bones:
        rest[JOINT[b]] = rig.rest_world[rig.index(b)] @ TO_ENGINE  # engine -> source axes
    rest[9] = rest[6] + [0.0, 0.08, 0.0]
    for ankle, ball in ((7, 10), (8, 11)):
        rest[ball] = rest[ankle] + [0.0, -0.072, 0.14]
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])

    def rx(a):  # about the source's +X (her left): a leg swings back, a heel rises
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    n, knee = 45, np.radians(4.0)
    lean = np.radians(np.linspace(-18.0, 24.0, n))  # the standing leg: its foot ahead of the hips, then behind
    pitch = np.radians(np.clip((np.degrees(lean) - 4.0) * 2.5, 0.0, 50.0))  # the heel rises once the hips are past
    rot = np.tile(np.eye(3), (n, 22, 1, 1))
    transl = np.zeros((n, 3))
    for t in range(n):
        rot[t, 1], rot[t, 4], rot[t, 7] = rx(lean[t]), rx(knee), rx(pitch[t] - lean[t] - knee)
        rot[t, 10] = rx(-pitch[t])  # its toes stay flat on the floor
        rot[t, 2], rot[t, 5] = rx(np.radians(-30.0)), rx(np.radians(90.0))  # the other leg is held up
        chain = rx(lean[t]) @ (rest[4] - rest[1]) + rx(lean[t] + knee) @ (rest[7] - rest[4]) + rx(pitch[t]) @ (rest[10] - rest[7])
        transl[t] = rest[10] - rest[1] - chain  # the root goes wherever keeps the standing ball on its floor point
    return rig, rot, transl, rest, parents, pitch


def test_a_ball_that_jumps_up_as_its_run_ends_is_not_carried_below_the_floor():
    """The pin's correction is measured at the run's last frame; a ball that stands 23 mm up there (a leg that could
    not quite reach) and 10 mm up the frame after was carried 10 mm below the floor by it, and her toes dived."""
    floor = 0.024
    ball = np.zeros((20, 3))
    ball[:, 2] = floor
    ball[9:, 2] = floor + np.array([0.023, 0.010, 0.023, 0.045, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19])
    planted = np.arange(20) < 10
    z = ball[:, 2] + pin(ball, planted, floor)[:, 2]
    assert z.min() > floor - 1e-9 and np.abs(z[:10] - floor).max() < 1e-9, z


def test_her_toes_keep_the_tip_of_her_shoe_out_of_the_floor(her_rig, clips):
    """A standing foot pitched toe-down 20 degrees (a foot kept as the last reel left it while the new one's toes lie
    flat) bends its toes up so the tip of the shoe stays on the floor; it went 14 mm into it (to 9 mm under the floor)."""
    rig = dataclasses.replace(her_rig, toe_tip=np.array([TIP, TIP]))
    ctl = ClipController(rig, OPEN, clips)
    for _ in range(30):
        ctl.step(1.0 / FPS)
    pose, down = ctl.reel.pose, np.array([math.sin(math.radians(-10.0)), 0.0, 0.0, math.cos(math.radians(-10.0))])

    def pitched(at):
        state = pose(at)
        state[3][0] = quat_mul(down, state[3][0])
        return state

    ctl.reel.pose = pitched
    for _ in range(30):
        frame = ctl.step(1.0 / FPS)
    body = Clip(ctl.bones, FPS, frame.root_position[None].astype(float), frame.rotations[None].astype(float), np.zeros((1, 2), bool))
    pos = joint_positions(body, rig)[0]
    world = np.eye(3)
    for bone in ("hips", "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes"):
        world = world @ matrices(frame.rotations[ctl.bones.index(bone)].astype(float))
    tip = pos[ctl.bones.index("leftToes")] + world @ TIP
    rest = rig.rest_world[rig.index("leftToes"), 2] + TIP[2]
    assert tip[2] > rest - 0.001, (tip[2], rest)


def test_retarget_rolls_onto_her_toe_instead_of_diving(her_rig):
    """Her shorter, heeled foot cannot raise her ankle as far as the source's with its ball on the floor: she rolls
    onto the tip of her shoe and then lifts off a little early, and her hips stay with the source's instead of diving
    after the foot."""
    rig, rot, transl, rest, parents, pitch = push_off(her_rig)
    tip = TIP
    clip = retarget(rot, transl, rest, parents, 0.0, rig)

    hips = rig.rest_world[rig.index("hips"), 2] + transl[:, 1]  # where the source's hips are, on her
    assert (hips - clip.root[:, 2]).max() < 0.03
    on = clip.planted[:, 0]
    assert on[np.argmax(pitch > np.radians(20.0))] and not on[-1]  # still down well into the push, off before its end
    live = rig.subset(clip.bones)
    m, world = matrices(clip.quats), []
    for i, p in enumerate(live.parents):
        world.append(m[:, i] if p < 0 else world[p] @ m[:, i])
    toes = clip.bones.index("leftToes")
    ball = joint_positions(clip, rig)[:, toes]
    floor = rig.rest_world[rig.index("leftToes")]
    assert np.abs(ball[on, :2] - ball[on, :2].mean(axis=0)).max() < 1e-3  # the ball stays on its floor point ...
    assert -1e-3 < (ball[on, 2] - floor[2]).min() and (ball[on, 2] - floor[2]).max() > 0.015  # ... and rises
    assert np.abs((ball + world[toes] @ tip)[on, 2] - (floor + tip)[2]).max() < 3e-3  # over a tip that stays down


def test_retarget_keeps_her_hips_up_while_the_source_stands_flat(her_rig):
    """While the source stands over its flat foot her leg is as straight as the source's: neither a reach limit short
    of the leg solver's nor the push that comes after lowers her hips there."""
    rig, rot, transl, rest, parents, pitch = push_off(her_rig)
    clip = retarget(rot, transl, rest, parents, 0.0, rig)
    under = rig.rest_world[rig.index("hips"), 2] + transl[:, 1] - clip.root[:, 2]  # her hips below the source's, on her
    flat = pitch == 0.0
    assert flat.sum() > 15 and under[flat].max() < 0.0005, under[flat].max()


def test_retarget_gives_her_toes_nothing_of_a_twisted_source_toe(her_rig):
    """A source's toe joints may be turned any way (a generated motion's were, 42 degrees about the foot's length). Her
    toes bend only about her foot's own side-to-side axis, as the floor asks, and never spin."""
    rig, rot, transl, rest, parents, pitch = push_off(her_rig)
    c, s = np.cos(np.radians(42.0)), np.sin(np.radians(42.0))
    rot[:, 10] = rot[:, 10] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])  # about the foot's length
    clip = retarget(rot, transl, rest, parents, 0.0, rig)
    toes = matrices(clip.quats[:, clip.bones.index("leftToes")])  # her toes against her foot
    assert np.abs(toes[:, 0, 0] - 1.0).max() < 1e-6
    turn = np.swapaxes(toes[:-1], 1, 2) @ toes[1:]
    step = np.degrees(np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    assert step.max() < 8.0  # between frames at 30 fps


def test_reset_puts_her_back_where_she_began(her_rig, clips):
    ctl = ClipController(her_rig, ROOM, clips)
    home = ctl.step(1 / FPS).root_position.copy()
    ctl.command({"type": "go", "spot": "desk"})
    for _ in range(int(4 * FPS)):
        f = ctl.step(1 / FPS)
    assert np.linalg.norm(f.root_position[:2] - home[:2]) > 0.5  # she is under way
    ctl.command({"type": "reset"})
    f = ctl.step(1 / FPS)
    assert np.linalg.norm(f.root_position[:2] - home[:2]) < 0.1 and ctl.kind == "idle"
    for _ in range(int(5 * FPS)):  # and the walk she was on is over
        f = ctl.step(1 / FPS)
    assert np.linalg.norm(f.root_position[:2] - home[:2]) < 0.1 and np.all(np.isfinite(f.rotations))


def test_she_goes_where_her_mind_chooses_and_the_world_tells_it(her_rig, clips):
    ctl, world, told = ClipController(her_rig, ROOM, clips), World(ROOM, "Mira", "A room"), []
    for place in ("desk", "bed"):
        chosen = {"command": "action", "data": {"id": place, "name": "go_to", "data": json.dumps({"place": place})}}
        for cmd in world.receive(chosen)[1]:
            ctl.command(cmd)
        for _ in range(int(25 * FPS)):
            send, commands = world.observe(ctl.step(1 / FPS).root_position, 1 / FPS)
            assert commands == []
            told += [m["data"]["message"] for m in send]
            if send:
                break
    assert told == ["Mira is at the desk now.", "Mira is at the bed now."]


def test_of_several_turn_clips_the_one_whose_own_turn_is_nearest_is_played(her_rig, clips):
    """A set may hold any number of clips that turn her each way (names beginning turn_left, turn_right)."""
    def room(deg):
        return OPEN | {"spots": {"here": {"pos": [0.0, 0.0], "facing_deg": deg}}}

    small = recorded(her_rig, [(0.5, {"type": "go", "spot": "here"})], 6.0, room(40))
    more = clips | {"turn_left_small": small, "turn_right_small": mirrored(small)}
    for deg, want in ((35, "turn_left_small"), (80, "turn_left"), (-50, "turn_right_small"), (-100, "turn_right"), (170, "turn_left")):
        ctl, played = ClipController(her_rig, room(deg), more), []
        standing = ctl._standing
        ctl._standing = lambda track, *a, **k: (played.append(track), standing(track, *a, **k))[1]
        ctl.command({"type": "go", "spot": "here"})
        for _ in range(int(12 * FPS)):
            ctl.step(1.0 / FPS)
        turns = [next(n for n, t in ctl.tracks.items() if t is track) for track in played if track.clip is not more["idle_1"]]
        assert turns == [want] * (2 if deg == 170 else 1), (deg, turns)  # the widest turn takes two of the quarter turns
        off = abs((math.degrees(ctl.yaw) - deg + 180.0) % 360.0 - 180.0)
        assert ctl.kind == "idle" and off < 3.0, (deg, math.degrees(ctl.yaw))  # she sways a degree or so as she idles


def test_a_turn_steps_off_first_with_the_foot_that_carries_no_weight(her_rig, clips):
    """Of the turn clips that turn her about as far, the one whose first step is her free foot is played: the foot her
    hips stand further from (a person stepping round steps off the foot her weight is not on)."""
    back = mirrored(clips["turn_left"])  # it turns her right; played backwards it turns her left with its last step first
    other = Clip(back.bones, back.fps, back.root[::-1].copy(), back.quats[::-1].copy(), back.planted[::-1].copy())
    more = clips | {"turn_left_other": other}
    firsts = {n: Track.of(more[n], her_rig).first_up() for n in ("turn_left", "turn_left_other")}
    assert sorted(firsts.values()) == [0, 1]
    for free in (0, 1):
        ctl, played = ClipController(her_rig, OPEN, more), []
        standing = ctl._standing
        ctl._standing = lambda track, *a, **k: (played.append(track), standing(track, *a, **k))[1]
        ctl.step(1.0 / FPS)
        hips, _, balls, _ = ctl.last
        hips[:2] = balls[1 - free, :2]  # her weight over the other foot
        ctl.command({"type": "go", "spot": "here"})
        ctl.step(1.0 / FPS)
        turn = next(n for n, t in ctl.tracks.items() if t is played[-1])
        assert ctl.kind == "turn" and firsts[turn] == free, (free, turn)


def test_a_standing_foot_keeps_one_direction_and_turns_only_in_the_air(her_rig, clips):
    """A recorded foot that pivots on the floor while it stands (its ball held, its heel swung round) is played
    standing in one direction: the one it has halfway through that stance. It turns as it swings between stances."""
    idle, ctl = clips["idle_1"], ClipController(her_rig, OPEN, clips)
    n, foot = len(idle.root), idle.bones.index("leftFoot")
    up = Clip(idle.bones, idle.fps, idle.root, idle.quats, idle.planted)
    m = matrices(up.quats.astype(float))
    parent = m[:, 0] @ m[:, idle.bones.index("leftUpperLeg")] @ m[:, idle.bones.index("leftLowerLeg")]
    swing = np.radians(np.linspace(0.0, 40.0, n))  # the foot turns 40 degrees on the floor over the take
    turn = np.stack([np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]) for a in swing])
    local = np.swapaxes(parent, 1, 2) @ turn @ parent @ m[:, foot]
    from starforge_live.footik import quats_from_matrices
    quats = up.quats.copy()
    quats[:, foot] = quats_from_matrices(local)
    reel = ctl._standing(Track.of(dataclasses.replace(up, quats=quats), her_rig))
    toes = matrices(reel.feet[:, 0]) @ ctl.legs[0][6]
    heading = np.degrees(np.unwrap(np.arctan2(-toes[:, 0], toes[:, 1])))
    assert reel.planted[:, 0].all() and np.ptp(heading) < 1.0, np.ptp(heading)


def _foot_turned(clip, foot_name, angles):
    """`clip` with one foot turned about the vertical by `angles` (T,) radians in the room, its leg kept."""
    from starforge_live.footik import quats_from_matrices
    m = matrices(clip.quats.astype(float))
    side = foot_name[:-len("Foot")]
    parent = m[:, 0] @ m[:, clip.bones.index(side + "UpperLeg")] @ m[:, clip.bones.index(side + "LowerLeg")]
    turn = np.stack([np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]) for a in angles])
    quats = clip.quats.copy()
    quats[:, clip.bones.index(foot_name)] = quats_from_matrices(np.swapaxes(parent, 1, 2) @ turn @ parent @ m[:, clip.bones.index(foot_name)])
    return dataclasses.replace(clip, quats=quats)


def test_a_foot_turns_in_the_air_no_faster_than_the_recorded_foot_ever_does(her_rig, clips):
    """A foot that pivoted on the floor while it stood is played standing in one direction, so that turning has to be
    made in the air. It is spread over the whole flight as the recorded foot turns there, never faster than the
    recorded feet turn in the air anywhere in the clip; a flight too short for its change lands short of it, and the
    rest is made on the next flight (no snap)."""
    idle, ctl = clips["idle_1"], ClipController(her_rig, OPEN, clips)
    n = len(idle.root)
    planted = np.ones((n, 2), dtype=bool)
    planted[30:33, 0] = False  # a short flight (3 frames) ...
    planted[50:70, 0] = False  # ... and a long one (20 frames)
    planted[80:90, 1] = False  # the other foot's one flight
    deg = np.zeros(n)
    deg[:30] = np.linspace(0.0, 45.0, 30)  # standing, the foot pivots 45 degrees on its ball
    deg[30:] = 45.0
    deg[50:70] = 45.0 + 3.0 * np.arange(1, 21)  # in the long flight it turns 3 degrees a frame by itself
    deg[70:] = 105.0
    other = np.zeros(n)
    other[80:90] = 4.0 * np.arange(1, 11)  # the other foot turns 4 degrees a frame in its flight: the fastest
    other[90:] = 40.0
    clip = _foot_turned(_foot_turned(dataclasses.replace(idle, planted=planted), "leftFoot", np.radians(deg)),
                        "rightFoot", np.radians(other))
    reel = ctl._standing(Track.of(clip, her_rig))
    across = matrices(reel.feet[:, 0])[:, :, 0]
    played = np.degrees(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))
    rate = np.abs(np.diff(played))
    assert rate.max() <= 4.0 + 0.05, rate.max()  # never faster than the recorded feet turn in the air
    assert len(reel.stances[0]) == 3
    for a, b in reel.stances[0]:
        assert np.ptp(played[a:b + 1]) < 1e-3, (a, b, np.ptp(played[a:b + 1]))  # one direction in each stance
    first, second, last = (played[(a + b) // 2] for a, b in reel.stances[0])
    m = matrices(clip.quats.astype(float))
    recorded_across = (m[:, 0] @ m[:, clip.bones.index("leftUpperLeg")] @ m[:, clip.bones.index("leftLowerLeg")]
                       @ m[:, clip.bones.index("leftFoot")])[:, :, 0]
    heading = np.degrees(np.unwrap(np.arctan2(recorded_across[:, 1], recorded_across[:, 0])))
    own = [heading[(a + b) // 2] for a, b in reel.stances[0]]
    assert 0.0 < second - first < own[1] - own[0] - 3.0, (first, second, own)  # landed short of its stance's own ...
    # ... and finished on the next flight (within the degree or two a standing take is turned back to end as it began)
    assert abs((last - first) - (own[2] - own[0])) < 2.0, (first, last, own)


def test_a_foot_with_no_flight_left_for_its_turn_still_ends_where_it_stands_at_the_least_speed(her_rig, clips):
    """Where the foot's flights together are too short for its change at the recorded speed (its last stance follows
    and no step after it), the change is still made, spread over those flights at the least speed that makes it: she
    does not stand on with a foot turned off her (it stood up to 43 degrees off her hips after a turn)."""
    idle, ctl = clips["idle_1"], ClipController(her_rig, OPEN, clips)
    n = len(idle.root)
    planted = np.ones((n, 2), dtype=bool)
    planted[30:34, 0] = False  # one flight of 4 frames (5 frame steps from its lift to its landing)
    planted[80:90, 1] = False
    deg = np.zeros(n)
    deg[:30] = np.linspace(0.0, 45.0, 30)  # standing, the foot pivots 45 degrees on its ball; none of it in the air
    deg[30:] = 45.0
    other = np.zeros(n)
    other[80:90] = 2.0 * np.arange(1, 11)  # the other foot's flight turns 2 degrees a frame: the clip's fastest
    other[90:] = 20.0
    clip = _foot_turned(_foot_turned(dataclasses.replace(idle, planted=planted), "leftFoot", np.radians(deg)),
                        "rightFoot", np.radians(other))
    reel = ctl._standing(Track.of(clip, her_rig))
    across = matrices(reel.feet[:, 0])[:, :, 0]
    played = np.degrees(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))
    (a0, b0), (a1, b1) = reel.stances[0]
    change = played[(a1 + b1) // 2] - played[(a0 + b0) // 2]
    assert abs(change - (deg[(a1 + b1) // 2] - deg[(a0 + b0) // 2])) < 2.0, change  # the whole change is made
    # spread over the flight: at most the 1.5 times its mean that an eased swing peaks at
    assert np.abs(np.diff(played)).max() <= 1.5 * abs(change) / (a1 - b0) + 0.05, np.abs(np.diff(played)).max()


def test_a_turn_wider_than_any_clip_is_two_real_turns_chained_and_each_is_logged(her_rig, clips, caplog):
    """No turn clip is played stretched past STRETCH of its own turn while two clips together make the turn: the first
    turns her its share and the second follows at its foot plant. Every turn played is logged (what was asked, what
    was played, its own turn); a turn no clip of the set fits is logged as a warning."""
    import logging

    from starforge_live.clipwalk import STRETCH

    def room(deg):
        return OPEN | {"spots": {"here": {"pos": [0.0, 0.0], "facing_deg": deg}}}

    small = recorded(her_rig, [(0.5, {"type": "go", "spot": "here"})], 6.0, room(40))
    more = clips | {"turn_left_small": small, "turn_right_small": mirrored(small)}
    caplog.set_level(logging.INFO, logger="starforge_live.clipwalk")
    ctl, played = ClipController(her_rig, room(130), more), []
    standing = ctl._standing
    ctl._standing = lambda track, *a, **k: (played.append((track, a)), standing(track, *a, **k))[1]
    ctl.command({"type": "go", "spot": "here"})
    for _ in range(int(12 * FPS)):
        ctl.step(1.0 / FPS)
    turns = [(next(n for n, t in ctl.tracks.items() if t is track), a[0]) for track, a in played if a]
    assert sorted(n for n, _ in turns) == ["turn_left", "turn_left_small"], turns
    for name, part in turns:
        own = abs(ctl.tracks[name].yaw[ctl.tracks[name].last] - ctl.tracks[name].yaw[ctl.tracks[name].first])
        assert 1.0 / STRETCH <= abs(part) / own <= STRETCH, (name, math.degrees(part), math.degrees(own))
    assert abs((math.degrees(ctl.yaw) - 130.0 + 180.0) % 360.0 - 180.0) < 3.0, math.degrees(ctl.yaw)
    said = [r for r in caplog.records if r.name == "starforge_live.clipwalk" and "turn" in r.getMessage()]
    assert len(said) >= 2 and all(r.levelno == logging.INFO for r in said), [r.getMessage() for r in said]
    caplog.clear()
    only = {k: v for k, v in clips.items()}  # one quarter turn each way: a 20 degree turn has no clip that fits
    ctl = ClipController(her_rig, room(20), only)
    ctl.command({"type": "go", "spot": "here"})
    for _ in range(int(2 * FPS)):
        ctl.step(1.0 / FPS)
    assert any(r.levelno == logging.WARNING and "turn_left" in r.getMessage() for r in caplog.records), caplog.text


def test_a_standing_foot_never_turns_or_slides_on_the_floor_even_at_a_change_of_reel(take):
    """A foot the new reel already stands on as it takes over (it landed at the change) keeps what the reel before
    left it, as a foot that stood through the change does, and sheds that in its next flight: it does not settle
    round on the floor (it turned up to a degree a frame for a third of a second at set-offs)."""
    m = matrices(take.quat)
    for s, side in enumerate(("left", "right")):
        across = (m[:, 0] @ m[:, take.ix[side + "UpperLeg"]] @ m[:, take.ix[side + "LowerLeg"]] @ m[:, take.ix[side + "Foot"]])[:, :, 0]
        heading = np.degrees(np.unwrap(np.arctan2(across[:, 1], across[:, 0])))  # level however far she rolls onto her toe
        both = take.standing[1:, s] & take.standing[:-1, s]
        turning = np.abs(np.diff(heading))[both]
        after = take.since[:-1] > 0.0  # (on a change of reel's first frame her leg may still be catching up its reach)
        move = np.linalg.norm(np.diff(take.pos[:, take.ix[side + "Toes"]], axis=0), axis=1)[both & after]
        assert turning.max() < 0.05 and move.max() < 0.0005, (side, turning.max(), move.max())
