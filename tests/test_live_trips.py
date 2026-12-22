# SPDX-License-Identifier: Apache-2.0
"""The walker on whole trips (starforge/live/trips.py). Its trips here are recorded from the coded gait, as the clip
controller's are in test_live_clipwalk; and the list of asks its library is made from (tools/make_trips.py)."""
import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_live_clipwalk import FPS, MAX_BODY_SPEED_DEG, OPEN, recorded

from starforge.live.clipwalk import Track
from starforge.live.gait import wrap
from starforge.live.retarget import Clip, joint_positions, mirrored, runs
from starforge.live.trips import HASTE, Places, TripController


@pytest.fixture(scope="module")
def trips(her_rig):
    """Straight on, to her left and behind her, each twice as far too; the controller mirrors them."""
    return {f"{way}_{far}": recorded(her_rig, [(0.6, {"type": "walk_to", "x": -far * math.sin(math.radians(way)),
                                                      "y": far * math.cos(math.radians(way))})], 3.5 + 1.6 * far)
            for way in (0, 50, 100, 150) for far in (0.6, 1.2, 2.4)}


def played(rig, ctl, asks, seconds):
    """Steps her for so long; asks: {frame: (x, y)}. Gives her frames' joints, which feet stand, and what was playing."""
    frames, stands, reels = [], [], []
    for k in range(int(seconds * FPS)):
        if k in asks:
            ctl.command({"type": "walk_to", "x": asks[k][0], "y": asks[k][1]})
        frames.append(ctl.step(1.0 / FPS))
        stands.append(ctl.stood.copy())
        reels.append(ctl.reel)
    clip = Clip(ctl.bones, FPS, np.stack([f.root_position for f in frames]).astype(float),
                np.stack([f.rotations for f in frames]).astype(float), np.array(stands))
    return clip, joint_positions(clip, rig), reels


def test_she_gets_there_from_a_stand_and_stands_as_the_trip_left_her(her_rig, trips, monkeypatch):
    monkeypatch.setattr("starforge.live.trips.FIDGET", 0.0)
    ctl = TripController(her_rig, OPEN, trips)
    for to in ((0.7, 0.9), (-0.9, -0.4), (0.2, 0.3)):
        clip, _, _ = played(her_rig, ctl, {5: to}, 12.0)
        assert ctl.goal is None and ctl.kind == "idle"
        assert math.dist(clip.root[-1, :2], to) < 0.25, (to, clip.root[-1])


def test_asked_again_in_mid_step_she_turns_without_a_halt_a_jump_or_a_slide(her_rig, trips):
    ctl = TripController(her_rig, OPEN, trips)
    asks = {30: (0.0, 2.0), 105: (-1.5, 1.0), 130: (-1.0, 2.5), 240: (1.0, 1.0), 262: (0.0, -1.0)}
    clip, joints, reels = played(her_rig, ctl, asks, 14.0)
    for k in list(asks)[1:]:
        answered = next(i for i in range(k, len(reels)) if reels[i] is not reels[k - 1])
        assert answered - k < 0.7 * FPS, (k, answered)  # at the latest when the foot in the air is down
    assert ctl.goal is None and math.dist(clip.root[-1, :2], (0.0, -1.0)) < 0.25
    turned = np.degrees(2 * np.arccos(np.abs(np.sum(clip.quats[1:] * clip.quats[:-1], -1)).clip(0, 1))) * FPS
    legs = [i for i, b in enumerate(clip.bones) if any(n in b for n in ("Leg", "Foot", "Toes"))]
    assert np.delete(turned, legs, axis=1).max() < MAX_BODY_SPEED_DEG
    for s, bone in enumerate(("leftToes", "rightToes")):
        ball = joints[:, clip.bones.index(bone), :2]
        for a, b in runs(clip.planted[:, s]):
            assert np.linalg.norm(ball[a + 1:b] - ball[a + 1], axis=1).max(initial=0.0) < 0.03, (bone, a, b)


def test_left_alone_her_small_steps_keep_to_where_she_came_to_a_stand(her_rig, trips, monkeypatch):
    """Sent past her floor she stands at its edge, and stopped on the way she stands there: neither is where she was sent."""
    monkeypatch.setattr("starforge.live.trips.FIDGET", 0.7)
    small = trips | {f"small_{way}": recorded(her_rig, [(0.6, {"type": "walk_to", "x": 0.3 * math.sin(way), "y": 0.3 * math.cos(way)})], 3.0)
                     for way in (0.0, 1.5, 3.0)}
    ctl = TripController(her_rig, OPEN, small)
    far = float(ctl.planner.hi[1]) + 1.5
    played(her_rig, ctl, {5: (0.0, far)}, 10.0)
    assert ctl.goal is None
    begun = ctl.count
    alone, _, _ = played(her_rig, ctl, {}, 40.0)
    assert ctl.count > begun and alone.root[:, 1].max() < ctl.planner.hi[1] + 0.3
    played(her_rig, ctl, {5: (0.0, 0.0)}, 1.5)
    ctl.command({"type": "stop"})
    played(her_rig, ctl, {}, 4.0)
    stood, begun = ctl.pos.copy(), ctl.count
    alone, _, _ = played(her_rig, ctl, {}, 40.0)
    assert ctl.count > begun and np.linalg.norm(alone.root[:, :2] - stood, axis=1).max() < 0.4


def test_no_trip_is_walked_in_haste(her_rig, trips):
    ctl = TripController(her_rig, OPEN, {n: replace(c, fps=1.8 * c.fps) for n, c in trips.items()})
    clip, _, _ = played(her_rig, ctl, {5: (0.0, 2.4)}, 8.0)
    speed = np.linalg.norm(clip.root[15:, :2] - clip.root[:-15, :2], axis=1) * FPS / 15
    assert 0.8 < speed.max() < 1.08 * HASTE


def test_asked_again_as_she_comes_to_a_stand_she_does_not_wait_for_the_trip_to_end(her_rig, trips):
    ctl, tried = TripController(her_rig, OPEN, trips), 0
    for to in ((0.0, 1.2), (1.0, 0.2), (-0.8, 0.8), (0.4, -0.5)):
        played(her_rig, ctl, {5: to}, 0.5)
        while ctl.kind == "walk" and not (ctl._body().still and ctl.reel.planted[int(ctl.at):].all()):
            ctl.step(1.0 / FPS)
        if ctl.kind == "walk" and len(ctl.reel.planted) - ctl.at > 0.2 * ctl.reel.fps:
            reel, tried = ctl.reel, tried + 1
            played(her_rig, ctl, {0: (0.0, 2.0)}, 0.1)
            assert ctl.kind == "walk" and ctl.reel is not reel
        played(her_rig, ctl, {}, 9.0)
    assert tried


def test_no_place_tears_a_standing_foot_off_the_floor(her_rig, trips):
    tracks = [Track.of(c, her_rig) for c in trips.values()]
    places = Places(tracks)
    for j in range(0, len(places.at), 53):
        planted, a = tracks[places.trip[j] % len(tracks)].clip.planted, places.at[j]
        assert places.lifts[j] == bool((planted[a] & ~planted[a + 2]).any())


def test_the_same_ask_is_walked_another_way_and_the_last_trip_is_not_taken_again_at_once(her_rig, trips):
    ctl, ways, taken = TripController(her_rig, OPEN, trips), [], []
    for _ in range(4):
        there, _, _ = played(her_rig, ctl, {5: (0.0, 1.2)}, 8.0)
        taken.append(int(np.argmax(ctl.played)))
        ways.append(there.quats[:300, :20])
        played(her_rig, ctl, {5: (0.0, 0.0)}, 8.0)
    assert len(set(taken)) > 1
    for i, a in enumerate(ways):
        for b in ways[:i]:
            assert np.degrees(2 * np.arccos(np.abs(np.sum(a * b, -1)).clip(0, 1))).mean() > 1.0


def test_a_place_in_a_mirrored_trip_is_the_place_mirrored(her_rig, trips):
    """The mirrored rows are made from the plain ones: they say what the mirrored clips themselves would."""
    plain, other = Places([Track.of(c, her_rig) for c in trips.values()]), Places([Track.of(mirrored(c), her_rig) for c in trips.values()])
    n, rows = len(trips), {}
    for j in range(len(other.at)):
        if other.trip[j] < n:
            rows[int(other.trip[j]), int(other.at[j])] = j
    for j in np.flatnonzero(plain.trip >= n)[::37]:
        k = rows[int(plain.trip[j]) - n, int(plain.at[j])]
        assert plain.stands[j] == other.stands[k] and np.allclose(plain.to[j], other.to[k], atol=1e-3)
        assert np.allclose(plain.goes[j], other.goes[k], atol=1e-3)
        assert wrap(plain.turn[j] - other.turn[k]) == pytest.approx(0.0, abs=1e-3)
        assert np.allclose(plain.like[j], other.like[k], atol=2e-2), np.round(plain.like[j] - other.like[k], 2)


def test_the_asks_of_a_library_are_the_same_every_time_and_cover_what_she_is_sent_to_do():
    spec = importlib.util.spec_from_file_location("make_trips", Path(__file__).resolve().parents[1] / "tools" / "make_trips.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    asks = [tool.asked(i) for i in range(400)]
    assert asks[7][0] == tool.asked(7)[0] and asks[7][2] == tool.asked(7)[2]
    assert {a[0].split("_")[0] for a in asks} == set(tool.KINDS) and len({a[0] for a in asks}) == 400
    far = [math.hypot(*a[2][-1].at) for a in asks]
    assert min(far) == 0.0 and max(far) > 4.0 and all(a[2][-1].stop for a in asks)


def test_what_she_feels_changes_nothing_of_where_she_is_going(her_rig, trips):
    ctl = TripController(her_rig, OPEN, trips)
    ctl.command({"type": "walk_to", "x": 0.0, "y": 2.0})
    ctl.whim, asked = True, ctl.asked
    ctl.time += 0.5
    ctl.command({"type": "mood", "label": "sad", "strength": 0.5, "state": "idle"})
    assert ctl.whim and ctl.asked == asked and ctl.goal is not None
