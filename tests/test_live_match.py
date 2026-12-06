# SPDX-License-Identifier: Apache-2.0
"""The matched walker (starforge_live/match.py): the frames she walks with are chosen as she goes. Its takes here are
recorded from the coded gait, as the clip controller's are in test_live_clipwalk."""
import dataclasses
import math

import numpy as np
import pytest
import test_live_clipwalk as base
from test_live_clipwalk import FPS, ROOM, Take, clips, recorded  # noqa: F401  (clips is a fixture)

from starforge_core.schema import quat_mul
from starforge_live.clipwalk import MIN_WALK, Track
from starforge_live.match import HORIZON, Library, MatchController
from starforge_live.retarget import mirrored

SCRIPT = [("arrived", {"type": "go", "spot": "desk"}), ("arrived", {"type": "go", "spot": "window"}),
          ("arrived", {"type": "walk_to", "x": 0.6, "y": 1.6}), (0.4, {"type": "walk_to", "x": -1.2, "y": 1.4}),
          ("arrived", {"type": "go", "spot": "bed"}), ("arrived", {"type": "go", "spot": "centre"}),
          (0.4, {"type": "stop"})]


@pytest.fixture(scope="module")
def takes(her_rig, clips):
    """What she walks with: a straight walk from a stand to a stand, one that bends to its left on the way, and the
    mirror image of each; the clip controller's turns and idle."""
    bend = recorded(her_rig, [(1.0, {"type": "walk_to", "x": 0.0, "y": 2.4}), (3.0, {"type": "walk_to", "x": -2.4, "y": 3.0})], 12.0)
    walks = {"walk": clips["walk"], "bend": bend}
    return {k: clips[k] for k in ("turn_left", "turn_right", "idle_1")} | walks | {k + "_mirrored": mirrored(c) for k, c in walks.items()}


@pytest.fixture(scope="module")
def take(her_rig, takes):
    """Spot to spot with turns, a new goal in mid-walk, and a stop in mid-walk."""
    return Take(her_rig, takes, SCRIPT, controller=MatchController)


def test_she_arrives_at_spots_and_points_facing_them(take):
    assert len(take.sent) == len(SCRIPT) + 1  # every command went out and she arrived after the last
    for i in (0, 1, 3, 4):  # the goals she was left to reach
        cmd, k = SCRIPT[i][1], take.sent[i + 1] - 1
        want = ROOM["spots"][cmd["spot"]] if cmd["type"] == "go" else {"pos": [cmd["x"], cmd["y"]]}
        x, y, yaw = take.where[k]
        assert math.hypot(x - want["pos"][0], y - want["pos"][1]) < MIN_WALK + 0.01, (cmd, x, y)
        if "facing_deg" in want:
            assert abs((math.degrees(yaw) - want["facing_deg"] + 180.0) % 360.0 - 180.0) < 9.0, (cmd, math.degrees(yaw))


def test_a_walk_longer_than_any_take_goes_back_to_earlier_frames(her_rig, takes):
    ctl, reels = MatchController(her_rig, base.OPEN, takes), []
    ctl.command({"type": "walk_to", "x": 0.0, "y": 5.5})  # no take walks further than 3.6 m
    for _ in range(int(20 * FPS)):
        ctl.step(1.0 / FPS)
        if ctl.kind == "walk" and (not reels or reels[-1] != ctl.playing):
            reels.append(ctl.playing)
    assert ctl.kind == "idle" and ctl.goal is None and math.hypot(ctl.pos[0], ctl.pos[1] - 5.5) < 0.05, ctl.pos
    assert len(reels) >= 3 and not any(name.startswith(("idle", "turn_")) for name, _ in reels), reels


# Smoothness bounds from the measured maxima of the `take` above, as test_live_clipwalk has them for its own: legs and
# feet peaked at 895 deg/s (two frames after she was told to stop, 0.4 s into a walk: she goes from her first step
# onto the last steps of another take), the upper body at 147 deg/s, the hips at 20.4 m/s^2.
MAX_LEG_SPEED_DEG = 1200.0


def test_her_feet_and_her_room_hold_as_the_clip_controllers_do(take, her_rig):
    base.test_planted_foot_stays_still(take)
    base.test_feet_on_the_floor_and_knees_never_lock(take, her_rig)
    base.test_stays_in_the_room_and_off_the_furniture(take)


def test_no_pops(take):
    q = take.quat
    speed = np.degrees(2 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0, 1))) * FPS
    legs = [j for n, j in take.ix.items() if any(p in n for p in ("Leg", "Foot", "Toes"))]
    body = [j for n, j in take.ix.items() if any(p in n for p in ("hips", "spine", "chest", "neck", "head", "Shoulder", "Arm", "Hand"))]
    acc = np.linalg.norm(np.diff(take.root, 2, axis=0), axis=1) * FPS * FPS
    assert speed[:, legs].max() < MAX_LEG_SPEED_DEG, (speed[:, legs].max(), take.ctl.bones[legs[int(np.argmax(speed[:, legs].max(0)))]])
    assert speed[:, body].max() < base.MAX_BODY_SPEED_DEG, speed[:, body].max()
    assert acc.max() < base.MAX_HIPS_ACCEL, (acc.max(), np.argmax(acc) / FPS)


def test_same_commands_same_frames(her_rig, takes, take):
    again = Take(her_rig, takes, SCRIPT, controller=MatchController)
    assert np.array_equal(again.root, take.root) and np.array_equal(again.quat, take.quat)
    assert np.isfinite(take.root).all() and np.abs(np.linalg.norm(take.quat, axis=-1) - 1.0).max() < 1e-4


def test_a_frame_is_described_the_same_wherever_its_take_lies(her_rig, takes):
    walk = takes["bend"]
    turn, shift = 1.2, np.array([3.0, -2.0])
    c, s = math.cos(turn), math.sin(turn)
    quats = walk.quats.astype(float).copy()
    quats[:, 0] = quat_mul(np.array([0.0, 0.0, math.sin(turn / 2), math.cos(turn / 2)]), quats[:, 0])
    root = np.concatenate([walk.root[:, :2] @ np.array([[c, s], [-s, c]]) + shift, walk.root[:, 2:]], axis=1)
    here = Library({"bend": Track.of(walk, her_rig)}, {"bend"})
    there = Library({"bend": Track.of(dataclasses.replace(walk, root=root, quats=quats), her_rig)}, {"bend"})
    assert np.abs(there.rows - here.rows).max() < 1e-3 * np.abs(here.rows).max()


def test_the_library_knows_which_frames_she_may_go_on_from_and_the_pace_of_its_takes(her_rig, takes):
    walk = takes["walk"]
    cut = dataclasses.replace(walk, root=walk.root[:150], quats=walk.quats[:150], planted=walk.planted[:150])  # ends in mid-stride
    tracks = {"idle_1": Track.of(takes["idle_1"], her_rig), "walk": Track.of(walk, her_rig), "cut": Track.of(cut, her_rig)}
    lib = Library(tracks, {"walk", "cut"})
    idle, whole, part = (lib.can[lib.take == k] for k in range(3))
    assert not idle.any()  # an idle is no walking take
    assert lib.stops["walk"] and whole[:-3].all() and not whole[-3:].any()  # a take that ends standing: to its end
    assert not lib.stops["cut"] and part[:-HORIZON[-1]].all() and not part[-HORIZON[-1]:].any()  # not its last second
    assert np.isinf(lib.left[lib.take == 2]).all() and lib.left[lib.start["walk"]] == pytest.approx(3.6, abs=0.1)
    pace = np.gradient(tracks["walk"].dist) * walk.fps
    assert lib.cruise == pytest.approx(pace.max(), rel=0.15)
    assert 0.2 < lib.gain < 5.0 and 0.2 < lib.brake < 5.0
    row = lib.start["walk"] + 100  # in mid-walk: going on from the frame in play fits best
    assert lib.best(lib.rows[row].copy(), row, False, 10.0, 0.5) is None
    assert abs(int(lib.frame[lib.best(lib.rows[row].copy(), row, True, 10.0, 0.5)]) - 100) <= 1


def test_her_last_step_lands_where_the_way_ends(her_rig, takes):
    """A take that comes to a stand has its strides shortened so that it does so at the goal, and she stays with it."""
    ctl = MatchController(her_rig, ROOM, takes)
    ctl.command({"type": "walk_to", "x": 0.0, "y": 1.9})  # straight ahead of where she stands, 1.5 m
    strides = []
    for _ in range(int(12 * FPS)):
        ctl.step(1.0 / FPS)
        if ctl.kind == "walk" and ctl.library.stops[ctl.playing[0]]:
            strides.append(ctl.reel.stride)
    assert ctl.kind == "idle" and ctl.goal is None
    assert strides and min(strides) > 0.3
    assert math.hypot(ctl.pos[0] - 0.0, ctl.pos[1] - 1.9) < 0.05, ctl.pos


def test_she_comes_in_along_a_spots_facing_as_the_clip_controller_does(her_rig, takes):
    base.test_she_comes_in_along_a_spots_facing_and_stands_as_she_arrives(her_rig, takes, MatchController)
