# SPDX-License-Identifier: Apache-2.0
"""tools/build_turns.py: a turn on the spot is measured over the frames the walker plays, and refused where it acts:
every part that can act is held against the performer's own standing pose, within what the walk set itself shows."""
import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_live_clipwalk import clips  # noqa: F401  (a fixture)

from starforge_core.schema import quat_mul

spec = importlib.util.spec_from_file_location("build_turns", Path(__file__).resolve().parents[1] / "tools" / "build_turns.py")
build_turns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_turns)


def _bent(clip, bone, axis, deg, frames=slice(None)):
    """`clip` with `bone` turned a further `deg` degrees about its own `axis` (0 across, 2 up) over `frames`."""
    half = math.radians(deg) / 2.0
    q = np.zeros(4)
    q[axis], q[3] = math.sin(half), math.cos(half)
    quats = clip.quats.copy()
    i = clip.bones.index(bone)
    quats[frames, i] = quat_mul(q.astype(quats.dtype)[None], quats[frames, i])
    return replace(clip, quats=quats)


@pytest.fixture(scope="module")
def calm(her_rig, clips):
    """The limits of calm from the walk set (here the coded gait's walk) and the plain turn's own standing pose."""
    return build_turns.limits([clips["walk"]], her_rig), build_turns.standing(clips["turn_left"], her_rig)


def test_a_plain_turn_is_measured_as_played_and_kept(her_rig, clips, calm):
    limit, ref = calm
    turn = clips["turn_left"]  # the coded gait's quarter turn to her left, stepping round on both feet
    numbers = build_turns.measured(turn, her_rig, ref, limit["stride"])
    assert abs(numbers["turn"] - 90.0) < 6.0 and numbers["both_lift"], numbers
    assert build_turns.refused(numbers, limit) == [], (build_turns.refused(numbers, limit), numbers, limit)


def test_a_turn_is_refused_where_her_trunk_bows(her_rig, clips, calm):
    limit, ref = calm
    bowed = _bent(clips["turn_left"], "spine", 0, 40.0)  # her trunk bowed 40 degrees forward all through
    assert "trunk bowed" in build_turns.refused(build_turns.measured(bowed, her_rig, ref, limit["stride"]), limit)


def test_a_turn_in_which_she_looks_at_the_floor_is_refused(her_rig, clips, calm):
    """Her head bowed to the floor for a stretch of the turn (the performer looking down at something in her scene):
    refused for the head's pitch and for the gaze held down; measured against the take's own standing pose, so a
    performer who stands so all through her take is measured from there."""
    limit, ref = calm
    turn = clips["turn_left"]
    track = build_turns.Track.of(turn, her_rig)
    middle = slice((track.first + track.last) // 2 - 15, (track.first + track.last) // 2 + 15)
    looks = _bent(turn, "head", 0, -30.0, middle)  # chin to chest for a second
    why = build_turns.refused(build_turns.measured(looks, her_rig, ref, limit["stride"]), limit)
    assert "head down" in why and "gazes down" in why, why
    bowed = _bent(turn, "head", 0, -30.0)  # she stands so all through her take
    own = build_turns.standing(bowed, her_rig)
    assert "head down" not in build_turns.refused(build_turns.measured(bowed, her_rig, own, limit["stride"]), limit)
    tilted = _bent(turn, "head", 1, 25.0, middle)
    assert "head tilted" in build_turns.refused(build_turns.measured(tilted, her_rig, ref, limit["stride"]), limit)


def test_a_turn_whose_first_motion_is_away_from_it_is_refused_as_hesitating(her_rig, clips, calm):
    limit, ref = calm
    turn = clips["turn_left"]
    track = build_turns.Track.of(turn, her_rig)
    n = len(turn.root)
    away = np.zeros(n)  # her hips swing 25 degrees the other way before she turns, and back
    k = np.arange(track.first, min(track.first + 20, n))
    away[k] = -25.0 * np.sin(np.pi * (k - track.first) / 20.0)
    quats = turn.quats.copy()
    quats[:, 0] = quat_mul(np.stack([np.zeros(n), np.zeros(n), np.sin(np.radians(away) / 2), np.cos(np.radians(away) / 2)], axis=1)
                           .astype(quats.dtype), quats[:, 0])
    why = build_turns.refused(build_turns.measured(replace(turn, quats=quats), her_rig, ref, limit["stride"]), limit)
    assert "hesitates" in why, why


def test_a_turn_with_a_foot_kicked_up_behind_is_refused(her_rig, clips, calm):
    limit, ref = calm
    turn = clips["turn_left"]
    lifts = np.flatnonzero(~turn.planted[:, 0])
    kick = _bent(turn, "leftLowerLeg", 0, -70.0, slice(lifts[0] + 2, lifts[-1] - 1))  # the shin flicked up behind her
    assert "kicks" in build_turns.refused(build_turns.measured(kick, her_rig, ref, limit["stride"]), limit)


def test_the_limits_are_what_the_walk_set_shows(her_rig, clips):
    """Each limit is the most that at least two of the walk set's takes show of it: no take of the set is refused by
    more than one odd take's extreme."""
    walk = clips["walk"]
    track = build_turns.Track.of(walk, her_rig)
    lower = _bent(walk, "head", 0, -12.0, slice(track.first + 15, track.last - 15))  # head carried lower as she walks
    one, two = build_turns.limits([walk], her_rig), build_turns.limits([walk, walk], her_rig)
    assert one == two
    assert build_turns.limits([walk, walk, lower], her_rig)["head_down"] == pytest.approx(one["head_down"])
    assert build_turns.limits([walk, lower, lower], her_rig)["head_down"] > one["head_down"] + 10.0


def test_a_turn_with_both_feet_off_the_floor_is_refused_as_a_hop(her_rig, clips, calm):
    limit, ref = calm
    turn = clips["turn_left"]
    assert "hops" not in build_turns.refused(build_turns.measured(turn, her_rig, ref, limit["stride"]), limit)
    planted = turn.planted.copy()
    lifts = np.flatnonzero(~planted[:, 0])
    planted[lifts[len(lifts) // 2]] = False  # one frame halfway through her first swing with the other foot up too
    assert "hops" in build_turns.refused(build_turns.measured(replace(turn, planted=planted), her_rig, ref, limit["stride"]), limit)
