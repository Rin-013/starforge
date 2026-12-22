# SPDX-License-Identifier: Apache-2.0
"""The way and the steps of starforge.live.walker, with a stand-in for the network."""
from dataclasses import replace

import numpy as np
import pytest
from walk_stand_in import load

from starforge.live.walker import APART, BEFORE, J, SPAN, Goal, Walker, _turn, heading, route


@pytest.fixture(scope="module")
def walker():
    return Walker(*load(""))


def test_a_stand_has_both_feet_flat_and_the_other_leg_is_its_mirror(walker):
    left, right = (walker.places(walker.stand(on, (1.0, 2.0), 90.0, 1))[0] for on in ("left", "right"))
    for p in (left, right):
        assert np.allclose(p[[J["LeftToeBase"], J["RightToeBase"]], 1], 0.022, atol=1e-6)
        assert np.allclose(heading(p), 90.0)
    assert np.allclose(left[J["LeftFoot"], 2] - 2.0, 2.0 - right[J["RightFoot"], 2])  # facing +X, her left is -Z
    assert left[J["LeftFoot"], 2] < 2.0 < left[J["RightFoot"], 2]


def test_a_long_way_is_split_and_every_goal_kept():
    legs = route((0.0, 0.0), 0.0, [Goal((0.0, 5.0)), Goal((3.0, 5.0), 90.0, stop=True)])
    at = np.array([(0.0, 0.0), *(leg.at for leg in legs)])
    assert np.linalg.norm(np.diff(at, axis=0), axis=1).max() <= SPAN + 1e-9
    assert [leg.at for leg in legs if leg.goal] == [(0.0, 5.0), (3.0, 5.0)]
    assert next(leg for leg in legs if leg.goal).facing == pytest.approx(45.0)  # halfway between the way in and out


@pytest.mark.parametrize("turn, steps", [(10.0, 0), (45.0, 2), (-90.0, 3), (180.0, 5)])
def test_turning_on_the_spot_is_done_in_steps(turn, steps):
    legs = route((1.0, 1.0), 30.0, [Goal((1.0, 1.0), 30.0 + turn, stop=True)])
    assert sum(leg.hips is not None for leg in legs) == steps and legs[-1].facing == pytest.approx(30.0 + turn)


def test_what_lies_behind_is_turned_to_in_steps_before_walking(walker):
    legs = route((0.0, 0.0), 0.0, [Goal((0.0, -3.0), 180.0, stop=True)])
    assert [leg.hips is not None for leg in legs[:4]] == [True, True, True, False] and legs[2].at == (0.0, 0.0)
    assert not any(leg.hips is not None for leg in route((0.0, 0.0), 0.0, [Goal((3.0, 0.0), 90.0, stop=True)]))


def test_a_short_way_has_a_first_and_a_last_stretch():
    legs = route((0.0, 0.0), 0.0, [Goal((0.0, 1.0), stop=True)])  # in one stretch she would leap to it
    assert [leg.at[1] for leg in legs] == pytest.approx([0.5, 1.0])


def test_who_faces_back_at_the_end_of_a_walk_stops_there_and_turns_in_steps():
    legs = route((0.0, 0.0), 0.0, [Goal((0.0, 3.0), 180.0, stop=True)])
    k = next(i for i, leg in enumerate(legs) if leg.stops)
    assert legs[k].at == (0.0, 3.0) and abs(legs[k].facing) <= 50.0 and legs[k].goal is None
    assert [leg.hips is not None for leg in legs[k + 1:]] == [True, True, True, False]
    assert legs[-1].facing == pytest.approx(180.0) and legs[-1].goal


def test_a_little_way_back_is_walked_backward():
    legs = route((0.0, 0.0), 0.0, [Goal((0.0, -1.0), 0.0, stop=True)])
    assert all(leg.hips == 0.0 for leg in legs[:-1])
    assert np.abs(np.diff([0.0, *(leg.at[1] for leg in legs)])).max() < 0.35


def test_a_turn_on_the_spot_lifts_one_foot_at_a_time(walker):
    still = walker.stand("left")
    new, _ = walker.go(still, [Goal((0.0, 0.0), 90.0, stop=True)])
    up = walker.places(new)[:, [J["LeftFoot"], J["RightFoot"]], 1] - 0.07
    assert (up.max(0) > 0.05).all() and up.min(1).max() < 0.03


@pytest.mark.parametrize("turn", [90.0, -135.0, 180.0])
@pytest.mark.parametrize("back", [0.0, 0.6])
def test_the_legs_do_not_cross_in_a_turn_in_steps(walker, turn, back):
    new, _ = walker.go(walker.stand("left"), [Goal((0.0, -back), turn, stop=True)])
    p = walker.places(new)
    y, d = np.radians(heading(p)), p[:, J["LeftFoot"]] - p[:, J["RightFoot"]]
    assert (d[:, 0] * np.cos(y) - d[:, 2] * np.sin(y)).min() > 0.0  # the left foot stays to the left, as the hips face


def test_a_leg_that_goes_through_the_other_is_a_fault_and_a_print_is_moved_clear(walker):
    still = walker.stand("left", frames=20)
    rot = still.rot.copy()
    assert walker.faults(still, 5, False)["brush"] == 0.0
    rot[10, J["RightLeg"]] = _turn("z", 14.0) @ rot[10, J["RightLeg"]]
    rot[10, J["RightShin"]] = _turn("z", 14.0) @ rot[10, J["RightShin"]]
    assert walker.faults(replace(still, rot=rot), 5, False)["brush"] > 1.0
    on = walker.prints(still)
    near = replace(on[0], at=tuple(np.add(on[1].at, (0.0, 0.05))))
    assert np.allclose(np.subtract(walker._clear(near, on[1]).at, on[1].at), (0.0, APART))


@pytest.mark.parametrize("on", ["left", "right"])
def test_goals_are_reached_and_a_second_call_goes_on_from_the_last_frames(walker, on):
    still = walker.stand("left")
    new, reached = walker.go(still, [Goal((0.0, 1.0)), Goal((1.0, 2.0), 45.0, stop=True, stand=on)])
    assert np.hypot(*(new.root[reached[1], [0, 2]] - [1.0, 2.0])) < 0.02 and reached[0] < reached[1] < len(new)
    assert np.linalg.norm(new.root[0] - still.root[-1]) < 0.05
    end = walker.stand(on, (1.0, 2.0), 45.0, 1)
    assert np.abs(walker.places(new[-1:]) - walker.places(end)).max() < 0.02
    more, _ = walker.go(new[-4:], [Goal((1.0, 3.0), 0.0, stop=True)])  # four frames are enough to go on from
    assert np.linalg.norm(more.root[0] - new.root[-1]) < 0.05
    assert np.hypot(*(more.root[-1, [0, 2]] - [1.0, 3.0])) < 0.02


def test_a_last_goal_walked_through_is_reached(walker):
    new, reached = walker.go(walker.stand("left"), [Goal((0.0, 3.0))])
    assert reached == [len(new) - 1] and abs(new.root[-1, 2] - 3.0) < 1e-6


def test_no_way_is_looked_at_or_kept_from_its_beginning(walker, monkeypatch):
    seen, held = [], walker._held
    monkeypatch.setattr(walker, "_held", lambda f, since: seen.append((len(f), since)) or held(f, since))
    new, _ = walker.go(walker.stand("left"), [Goal((0.0, 12.0), stop=True)])
    assert len(new) > 250 and max(s for _, s in seen) <= BEFORE and max(n for n, _ in seen) < BEFORE + 64


def test_a_halt_in_a_walk_is_a_fault(walker):
    still = walker.stand("left", frames=20)
    walk = lambda speed: replace(still, root=still.root + np.outer(np.cumsum(speed), [0.0, 0.0, 1.0 / 30.0]))  # noqa: E731
    even, halting = np.ones(20), np.ones(20)
    halting[10:16] = 0.4
    assert walker.faults(walk(even), 5, False, True)["surge"] < 0.1 < 1.0 < walker.faults(walk(halting), 5, False, True)["surge"]


def test_a_standing_foot_neither_slides_nor_turns(walker):
    still = walker.stand("left", frames=30)
    creep = np.linspace(0.0, 0.04, 30)
    given = type(still)(still.root + np.c_[creep, 0 * creep, creep], still.rot, still.planted)
    toe = walker.places(walker._held(given, 1))[:, [J["LeftToeBase"], J["RightToeBase"]]]
    assert np.abs(toe - toe[0]).max() < 0.003  # of 0.04


def test_a_knee_past_straight_is_not_bent_backward(walker):
    still = walker.stand("left", frames=20)
    rot = still.rot.copy()
    straight = rot[:, J["LeftFoot"]]
    rot[:, J["LeftLeg"]], rot[:, J["LeftShin"]] = straight @ _turn("x", 2.0), straight @ _turn("x", -2.0)
    past = replace(still, rot=rot)
    past = replace(past, root=past.root + np.linspace(0.0, 1.0, 20)[:, None] * [0.0, -0.05, 0.0] + [0.0, 0.03, 0.0])
    p = walker.places(walker._held(past, 1))[1:]
    hip, knee, foot = (p[:, J["Left" + n], 2] for n in ("Leg", "Shin", "Foot"))
    assert (knee > 0.5 * (hip + foot) - 0.002).all()


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_knee_that_jumps_is_a_fault(walker, side):
    still = walker.stand("left", frames=20)
    rot = still.rot.copy()
    rot[10, J[side + "Shin"]] = rot[10, J[side + "Shin"]] @ _turn("x", 40.0)
    assert walker.faults(replace(still, rot=rot), 5, False)["snap"] > 3.0


def test_a_stutter_is_a_fault(walker):
    still = walker.stand("left", frames=40)
    glide = type(still)(still.root + np.outer(np.arange(40) / 30.0, [0.0, 0.0, 0.8]), still.rot, still.planted)
    assert walker.faults(still, 5, False)["both"] == 0.0 and walker.faults(glide, 5, False)["both"] > 5.0
