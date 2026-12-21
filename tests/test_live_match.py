# SPDX-License-Identifier: Apache-2.0
"""The matched walker (starforge/live/match.py): the frames she walks with are chosen as she goes. Its takes here are
recorded from the coded gait, as the clip controller's are in test_live_clipwalk."""
import dataclasses
import math

import numpy as np
import pytest
import test_live_clipwalk as base
from test_live_clipwalk import FPS, OPEN, ROOM, Take, clips, recorded  # noqa: F401  (clips is a fixture)

from starforge.core.schema import quat_mul
from starforge.live.clipwalk import MIN_WALK, Track
from starforge.live.match import HORIZON, REACH, Library, MatchController, braking_reach
from starforge.live.retarget import matrices, mirrored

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
# feet peaked at 651 deg/s, the upper body at 149 deg/s, the hips at 20.0 m/s^2. (Legs peaked at 919 deg/s while a
# foot that the new reel lands a frame after a change shed what the old reel left it in that frame: two frames after
# she was told to stop, she went from her first step onto the last steps of another take, and her knee snapped.)
MAX_LEG_SPEED_DEG = 800.0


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


def test_the_library_refuses_takes_at_another_frame_rate(her_rig, takes):
    """Its frame counts (the path ahead, the comparisons, a take's last second) are written for 30 frames a second; a
    take at 60 would see half as far ahead, so it is refused rather than matched wrongly."""
    fast = dataclasses.replace(takes["walk"], fps=60.0)
    with pytest.raises(ValueError, match="60 frames per second"):
        Library({"walk": Track.of(fast, her_rig)}, {"walk"})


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


def feet_against_hips(take) -> np.ndarray:
    """Each foot's direction against her hips' in every frame of a take, degrees (T, 2), positive to her left."""
    front = matrices(take.quat[:, 0])[:, :2, 1]
    yaw = np.arctan2(-front[:, 0], front[:, 1])
    feet = [take.pos[:, take.ix[side + "Toes"], :2] - take.pos[:, take.ix[side + "Foot"], :2] for side in ("left", "right")]
    return np.degrees(np.stack([(np.arctan2(-d[:, 0], d[:, 1]) - yaw + np.pi) % (2 * np.pi) - np.pi for d in feet], axis=1))


def test_takes_that_begin_and_end_turned_leave_her_feet_under_her(her_rig, clips):
    """A recorded woman turns as she starts and as she stops: her takes begin and end with her hips facing well away
    from the way she goes. Here every take to walk with ends in a quarter turn on the spot; she still stands with
    her feet under her hips wherever she stops, facing as each spot asks."""
    room = OPEN | {"spots": {"there": {"pos": [0.0, 2.4], "facing_deg": 90}}}
    turned = recorded(her_rig, [(1.0, {"type": "go", "spot": "there"})], 10.0, room)
    track = Track.of(turned, her_rig)
    front = matrices(turned.quats[-1, 0])[:2, 1]
    assert math.degrees(math.atan2(-front[0], front[1]) - track.yaw[-1]) == pytest.approx(90.0, abs=5.0)  # as recorded
    takes = {k: clips[k] for k in ("turn_left", "turn_right", "idle_1")} | {"turned": turned, "turned_mirrored": mirrored(turned)}
    script = [("arrived", {"type": "go", "spot": s}) for s in ("desk", "window", "bed", "centre")]
    take = Take(her_rig, takes, script, controller=MatchController)
    assert len(take.sent) == len(script) + 1
    off = feet_against_hips(take)[np.array(take.kinds) == "idle"]
    assert np.abs(off).max() < 25.0, (off.min(axis=0), off.max(axis=0))
    for i, (_, cmd) in enumerate(script):
        want, k = ROOM["spots"][cmd["spot"]], take.sent[i + 1] - 1
        front = matrices(take.quat[k, 0])[:2, 1]
        faces = math.degrees(math.atan2(-front[0], front[1]))
        assert math.hypot(*(take.where[k][:2] - want["pos"])) < MIN_WALK + 0.01, cmd
        assert abs((faces - want["facing_deg"] + 180.0) % 360.0 - 180.0) < 12.0, (cmd, faces)


def test_a_start_that_turns_her_is_played_where_her_way_begins_that_far_off(her_rig, clips):
    """Here every take to walk with begins with a quarter turn on the spot, as a recorded woman's often does. Asked to
    a point at her side, she sets off at once on the take that turns that way; asked straight ahead, she first turns
    on the spot so that one of them leads there. Her hips never jump as she sets off."""
    room = OPEN | {"spots": {"there": {"pos": [-2.4, 0.0], "facing_deg": 90}}}
    turned = recorded(her_rig, [(1.0, {"type": "go", "spot": "there"})], 10.0, room)
    track = Track.of(turned, her_rig)
    assert math.degrees(track.off[0]) == pytest.approx(-90.0, abs=10.0) and abs(math.degrees(track.off[-1])) < 10.0  # as recorded
    takes = {k: clips[k] for k in ("turn_left", "turn_right", "idle_1")} | {"turned": turned, "turned_mirrored": mirrored(turned)}
    for x, y, first in ((-1.6, 0.4, "turned"), (1.6, 0.4, "turned_mirrored"), (0.0, 1.9, "turn_")):
        ctl, played, hips = MatchController(her_rig, ROOM, takes), [], []
        play = ctl._play
        ctl._play = lambda kind, reel: (played.append(ctl.playing[0]), play(kind, reel))[1]
        for _ in range(int(FPS)):
            ctl.step(1.0 / FPS)
        ctl.command({"type": "walk_to", "x": x, "y": y})
        for _ in range(int(14 * FPS)):
            front = matrices(ctl.step(1.0 / FPS).rotations[:1].astype(float))[0, :2, 1]
            hips.append(math.atan2(-front[0], front[1]))
        assert played[0].startswith(first), (x, y, played)
        assert ctl.kind == "idle" and math.hypot(ctl.pos[0] - x, ctl.pos[1] - y) < MIN_WALK + 0.01, (x, y, ctl.pos)
        assert np.degrees(np.abs(np.diff(np.unwrap(hips)))).max() * FPS < 400.0, (x, y)  # deg/s: no snap of her hips


def test_a_set_without_a_start_from_a_stand_still_walks(her_rig, takes):
    """Takes that are in their stride from the first frame to the last (a treadmill set) give her no start to choose."""
    walk = takes["walk"]
    track = Track.of(walk, her_rig)
    a, b = track.cycle()
    cut = slice(a - 20, b + 20)
    stride = dataclasses.replace(walk, root=walk.root[cut], quats=walk.quats[cut], planted=walk.planted[cut],
                                 lift=None if walk.lift is None else walk.lift[cut])
    ctl = MatchController(her_rig, ROOM, {k: takes[k] for k in ("turn_left", "turn_right", "idle_1")} | {"stride": stride})
    assert ctl._starts() == []
    ctl.command({"type": "walk_to", "x": 0.0, "y": 1.9})
    for _ in range(int(2 * FPS)):
        ctl.step(1.0 / FPS)
    assert ctl.kind == "walk" and ctl.pos[1] > 0.6, (ctl.kind, ctl.pos)


def test_braking_reach_tracks_stride_speed_and_keeps_room_for_a_plant():
    slow = braking_reach(0.48, 1.06)
    assert 0 < braking_reach(0., 1.06) < slow < 0.25
    assert slow == pytest.approx(braking_reach(0.24, 0.53))
    assert braking_reach(.9, 1.06) == pytest.approx(REACH)
    reach = [braking_reach(v, 1.) for v in np.linspace(0., 1.4, 141)]
    assert np.all(np.diff(reach) >= 0) and max(reach) <= REACH
