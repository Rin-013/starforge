# SPDX-License-Identifier: Apache-2.0
"""How she holds herself (starforge/live/holds.py), on a body that stands still with its arms a little out."""
import math

import numpy as np
import pytest

from starforge.live.footik import quats_from_matrices, rot_y
from starforge.live.gait import Gait
from starforge.live.holds import DOWN, HOLDS, SIDES, Carriage
from starforge.live.retarget import Clip, joint_positions, matrices
from starforge.live.standing import Way

DT = 1.0 / 60.0


class Body:
    """Her standing body with a Carriage on it; `hold()` gives it a hold and lets it settle there."""

    def __init__(self, rig, seed=1):
        gait = Gait(rig, 0, np.zeros(2), 0.0)
        self.rig, self.bones, self.fingers = rig, gait.body, gait.finger_q
        self.quats = np.tile([0.0, 0.0, 0.0, 1.0], (len(self.bones), 1))
        for side, sgn in SIDES:
            self.quats[self.bones.index(side + "UpperArm")] = quats_from_matrices(rot_y(sgn * math.radians(72.0))[None])[0]
            self.quats[self.bones.index(side + "LowerArm")] = [0.0, 0.0, sgn * math.sin(0.12), math.cos(0.12)]
        self.way = Way()
        self.held = Carriage(rig, self.bones, tuple(b for b in gait.bones if b not in gait.body), seed, self.way)
        self.shown = []

    def run(self, seconds, going=False, called=(False, False), choose=False):
        for _ in range(round(seconds / DT)):
            q, f = self.quats.copy(), self.fingers.copy()
            if not choose:
                self.held.until = self.held.settle = self.held.next = math.inf
            self.held.step(DT, q, f, going, called)
            if not choose:
                self.held.until = self.held.settle = self.held.next = math.inf
            self.shown.append(q)
        return self

    def hold(self, name, side=1):
        self.run(2 * DT)
        self.held.take(name, side)
        return self.run(3.0)

    def joints(self):
        n = len(self.shown)
        root = np.tile(self.rig.rest_world[0].astype(float), (n, 1))
        return joint_positions(Clip(self.bones, 60.0, root, np.array(self.shown), np.ones((n, 2), bool)), self.rig)

    def turns(self):
        """The fastest any bone turns (degrees a second)."""
        q = np.array(self.shown)
        return np.degrees(2.0 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0.0, 1.0))).max() / DT


def inside(body):
    """How deep the middle of either palm ever goes into her outline (m)."""
    held, deep = body.held, 0.0
    p, r = body.joints(), matrices(np.array(body.shown))
    for k, (side, _) in enumerate(SIDES):
        turned = r[:, held.spine[0]]
        for row in (*held.spine[1:3], *held.rows[k]):
            turned = turned @ r[:, row]
        for x, y, z in p[:, body.bones.index(side + "Hand")] + turned @ held.palm[k]:
            if held.low < z < held.high - 0.05:
                deep = max(deep, held._far(math.atan2(x, y - held.axis), z) - math.hypot(x, y - held.axis))
    return deep


@pytest.mark.parametrize("name", list(HOLDS))
def test_a_hold_is_reached_on_either_side_and_lies_on_her_not_in_her(her_rig, name):
    for side in (0, 1):
        body = Body(her_rig).hold(name, side)
        for k in (0, 1):
            hand, *_, own = body.held.stack[k][-1]
            assert np.linalg.norm(body.held._place(hand, k, own)[0] - body.held.was[k][1]) < 0.03, (side, k)
        assert inside(body) < 0.02
        assert body.turns() < 900.0


def test_from_any_hold_to_any_other_her_hands_go_round_her(her_rig):
    rng = np.random.default_rng(0)
    body = Body(her_rig)
    body.run(2 * DT)
    for name in rng.permutation(list(HOLDS) * 3):
        body.held.take(str(name), int(rng.integers(2)))
        body.run(rng.uniform(0.3, 2.0))  # often before the last one is reached
    assert inside(body) < 0.04 and body.turns() < 1200.0


@pytest.mark.parametrize("before, name", [("back", "arm"), ("down", "arm"), ("back", "folded")])
def test_a_hand_takes_her_other_arm_by_the_near_way_wherever_that_arm_was(her_rig, before, name):
    for side in (0, 1):
        body = Body(her_rig).hold(before, 1 - side)
        was = len(body.shown)
        body.held.take(name, side)
        wrist = body.run(4.0).joints()[was:, body.bones.index(SIDES[side][0] + "Hand")]
        far = SIDES[side][1] * wrist[:, 0] < -0.02  # past her middle, on the other side of her
        assert far.any() and not (far & (wrist[:, 1] - body.held.axis < -0.03))[30:].any(), side


def test_no_arm_ever_snaps_on_its_way(her_rig):
    """A bone that turns farther in one frame than in the ones round it: a switch, not a movement."""
    for seed in (1, 2, 3):
        body, rng = Body(her_rig, seed), np.random.default_rng(seed)
        body.run(2 * DT)
        for name in rng.permutation(list(HOLDS) * 5):
            body.held.take(str(name), int(rng.integers(2)))
            body.run(rng.uniform(0.3, 1.8))
        q = np.array(body.shown)
        turn = np.degrees(2.0 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0.0, 1.0)))
        assert np.minimum(turn[1:-1] - turn[:-2], turn[1:-1] - turn[2:]).max() < 3.0, seed


@pytest.mark.parametrize("name", ["arm", "folded", "clasp"])
def test_no_elbow_swings_out_as_a_hand_comes_from_behind_her_or_goes_there(her_rig, name):
    for side in (0, 1):
        for before, after in (("back", name), (name, "back")):
            body = Body(her_rig).hold(before, side)
            begun = len(body.shown) - 1
            p = body.hold(after, side).joints()[begun:]
            for arm, sgn in SIDES:
                out = sgn * p[:, body.bones.index(arm + "LowerArm"), 0]
                assert out.max() - max(out[0], out[-1]) < 0.07, (before, after, side, arm)


def test_a_hand_called_elsewhere_on_its_way_does_not_whip_round(her_rig):
    for hasty in (0.2, 0.4, 0.6, 0.8):  # to her head and, before it is there, behind her; and the other way about
        for names in (("hip", "hair", "back"), ("back", "hair", "chest"), ("chest", "back", "hair")):
            body = Body(her_rig).hold(names[0])
            body.held.take(names[1], 1)
            body.run(hasty)
            assert body.hold(names[2]).turns() < 900.0, (hasty, names)


def test_a_hand_behind_her_is_shifted_where_it_lies(her_rig):
    body = Body(her_rig).hold("back")
    begun = len(body.shown)
    body.held.take("back", 1, 1.0)  # as _plan has it now and then
    p = body.run(2.0).joints()[begun:]
    assert max(p[:, body.bones.index(side + "Hand"), 1].max() for side, _ in SIDES) < body.held.axis


def test_two_speaking_hands_are_no_mirror_and_one_leads(her_rig):
    body, both = Body(her_rig), 0
    body.held.feel("happy", 0.6, "speaking")
    for _ in range(1200):
        body.run(0.25, choose=True)
        a, b = (s[-1][0] for s in body.held.stack)
        if body.held.beats and len(body.held.hands) == 2:
            both += 1
            assert a.palm != b.palm
    assert both > 10


def test_a_surprise_has_her_hands_at_once(her_rig):
    body = Body(her_rig).hold("clasp")
    body.held.feel("surprised", 0.8, "idle")
    assert body.held.until - body.held.time <= 0.25


def test_a_forearm_across_her_front_lies_before_her_not_in_her(her_rig):
    for seed in range(1, 9):
        for side in (0, 1):
            held = Body(her_rig, seed).hold("arm", side).held
            elbow, wrist = held.was[side]
            for u in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
                x, y, z = elbow + u * (wrist - elbow) + held.rest["hips"]
                assert held._far(math.atan2(x, y - held.axis), z) - math.hypot(x, y - held.axis) < 0.01, (seed, side, u)  # her sleeve may touch


@pytest.mark.parametrize("name", list(HOLDS))
def test_walking_has_her_arms_back_at_once_and_without_a_jump(her_rig, name):
    body = Body(her_rig).hold(name)
    body.run(1.0, going=True)
    assert np.allclose(np.abs(np.sum(body.shown[-1] * body.quats, -1)), 1.0, atol=1e-9)
    assert body.turns() < 1200.0
    was = len(body.shown)
    body.run(1.5)
    assert not np.allclose(body.shown[-1], body.quats, atol=1e-3) and was < len(body.shown)


def test_an_act_calls_one_arm_and_only_a_hand_that_held_on_to_it_lets_go(her_rig):
    for name, stays in (("hip", True), ("clasp", False), ("back", False)):
        body = Body(her_rig).hold(name, 1)
        body.run(0.5, called=(True, False))
        assert (body.held.stack[1][-1][0] == HOLDS[name].main) is stays, name
        assert body.held.stack[0][-1][0] == DOWN


def test_left_to_herself_she_changes_at_uneven_moments_and_never_jumps(her_rig):
    seen = []
    for seed in (1, 2):
        body, names = Body(her_rig, seed), []
        for _ in range(180):
            body.run(1.0, choose=True)
            names.append(body.held.name)
        changes = np.flatnonzero([a != b for a, b in zip(names, names[1:])])
        assert 7 <= len(changes) <= 40 and len(set(names)) >= 5 and np.std(np.diff(changes)) > 2.0
        assert body.turns() < 1200.0 and inside(body) < 0.04
        seen.append(names)
    assert seen[0] != seen[1]


def test_a_feeling_is_seen_in_her_bearing_comes_softly_and_goes_again(her_rig):
    head = {}
    for label, strength in (("neutral", 0.0), ("sad", 0.4), ("sad", 1.0), ("excited", 1.0)):
        body = Body(her_rig)
        body.held.feel(label, strength, "idle")
        head[label, strength] = body.hold("down").joints()[-1, body.bones.index("head"), 1]
        assert body.turns() < 700.0
        if label == "sad":
            assert body.way.breath < 1.0 and body.way.shifts < 0.8 and body.held.pace < 1.0
            body.held.feel("neutral", 0.0, "idle")
            assert abs(body.run(5.0).joints()[-1, body.bones.index("head"), 1] - head["neutral", 0.0]) < 0.003
    assert head["sad", 1.0] > head["sad", 0.4] > head["neutral", 0.0] + 0.004 > head["excited", 1.0] + 0.004


def test_what_she_feels_weighs_which_hold_she_takes(her_rig):
    often = {}
    for label in ("sassy", "sad"):
        body = Body(her_rig)
        body.run(2 * DT)
        body.held.feel(label, 0.8, "idle")
        names = []
        for _ in range(200):
            body.held._choose()
            names.append(body.held.name)
            body.held.stack = [s[:1] for s in body.held.stack]
        often[label] = (names.count("hip") + names.count("hips")) / len(names)
    assert often["sassy"] > 0.35 and often["sad"] < 0.05


def test_speaking_moves_her_hands_now_and_then_and_listening_does_not(her_rig):
    beats = {}
    for state in ("speaking", "listening"):
        body = Body(her_rig)
        body.held.feel("neutral", 0.0, state)
        beats[state] = 0
        for _ in range(240):
            body.run(0.25, choose=True)
            beats[state] += body.held.beats > 0
        assert body.turns() < 1200.0
    assert 20 < beats["speaking"] < 200 and beats["listening"] == 0


def test_the_same_seed_holds_herself_the_same(her_rig):
    a, b, c = (np.array(Body(her_rig, seed).run(20.0, choose=True).shown) for seed in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
