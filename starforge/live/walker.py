# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Changed by the Starforge Engine contributors: Walker._ask and Walker._read are the request and answer steps of the
# MotionBricks runtime (motionbricks/model/kernels.py and engine.py, github.com/NVlabs/motionbricks), rewritten in
# numpy for many requests at once. Everything else here is Starforge's own.

"""Walks from goals: where to go, which way to face, walk through or stop. The motion between them is made by NVIDIA's
MotionBricks SOMA model; no recorded pose goes in.

    walker = Walker(*load(folder))
    frames = walker.stand("left")
    more, reached = walker.go(frames, [Goal((0.0, 1.0)), Goal((0.5, 2.0), 45.0, stop=True)])

go() continues from the last four frames of what it is given, whoever made them, so the frames may as well be a live
body's. It lays the way out in stretches the model can span (route), asks the model for each stretch in several ways
at once (through a stride on either foot, or with the pose left open, a little quicker or slower) and keeps the way
that is walked best (faults): one foot moves while the other stands.

Metres, Y up, she faces +Z at 0 degrees and turns to +X, her left; 30 frames a second. Needs numpy; load() needs torch.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from starforge.live.footik import quats_from_matrices
from starforge.live.retarget import between, matrices, runs

FPS = 30.0
NAMES = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye", "LeftShoulder",
         "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd", "RightShoulder", "RightArm",
         "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd", "LeftLeg", "LeftShin", "LeftFoot",
         "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase")
PARENTS = (-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28)
J = {n: i for i, n in enumerate(NAMES)}
MIRROR = [J[n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")] for n in NAMES]
SIDES = (("Left", 1.0), ("Right", -1.0))
BALL = 0.022  # m: how high the joint at the ball of a standing foot is over the floor
PACE = 1.0  # m/s through a goal that is walked through
SPAN = 1.25  # m: the longest stretch asked of the model at once (it was trained to about two seconds)
LIFT, TOES_DOWN = 0.10, 25.0  # m and degrees: a foot lifted in a step on the spot
WEIGHTS = "checkpoints/MotionBricks/soma"  # in the checkout, where its own guide puts them
APART = 0.17  # m: a foot in a step on the spot goes round the standing one no nearer than this, ankle to ankle
START = 0.9  # m: the first stretch of a longer way
REACH, CLEAR = 0.66, 0.09  # m: how far from the standing foot a step lands, and how near one lower leg passes the other
TOKENS = (6, 16)  # the lengths the model can give a stretch, in groups of four frames


def _turn(axis: str, deg) -> np.ndarray:
    """(..., 3, 3) rotation of `deg` degrees about "x", "y" or "z"."""
    a = np.radians(np.asarray(deg, float))
    c, s, i = np.cos(a), np.sin(a), "xyz".index(axis)
    j, k, out = (i + 1) % 3, (i + 2) % 3, np.zeros(a.shape + (3, 3))
    out[..., i, i], out[..., j, j], out[..., k, k], out[..., k, j], out[..., j, k] = 1.0, c, c, s, -s
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _part(m: np.ndarray, w) -> np.ndarray:
    """The rotations m taken only the share w (0 to 1, or a little over) of their way."""
    q = quats_from_matrices(m)
    a = np.arccos(np.clip(q[..., 3:], -1.0, 1.0)) * w
    n = np.maximum(np.linalg.norm(q[..., :3], axis=-1, keepdims=True), 1e-9)
    return matrices(np.concatenate([np.sin(a) * q[..., :3] / n, np.cos(a)], -1))


def _wrap(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def heading(p: np.ndarray) -> np.ndarray:
    """Degrees the hip joints of (..., J, 3) face about +Y, as the model measures it."""
    a = p[..., J["RightLeg"], :] - p[..., J["LeftLeg"], :]
    return np.degrees(np.arctan2(a[..., 2], -a[..., 0]))


def local(rot: np.ndarray) -> np.ndarray:
    return np.stack([rot[:, i] if p < 0 else np.swapaxes(rot[:, p], -1, -2) @ rot[:, i] for i, p in enumerate(PARENTS)], 1)


def _world(loc: np.ndarray) -> np.ndarray:
    out = loc.copy()
    for i, p in enumerate(PARENTS[1:], 1):
        out[:, i] = out[:, p] @ loc[:, i]
    return out


@dataclass(frozen=True)
class Stand:
    """A standing pose in degrees and metres, written for the weight on the left leg. Chosen by hand."""

    over: float = 0.045  # the hips stop this far short of straight over the standing ankle ...
    drop: float = 4.0  # ... and are lower on the free side
    feet: float = 0.165  # between the ankles (the hip joints are 0.20 apart)
    ahead: float = 0.05  # the free foot in front of the standing one
    out: tuple = (7.0, 16.0)  # toes turned out: standing, free
    knee: float = 0.012  # the hips under their full height: the standing knee is soft, the free one bends more
    curve: tuple = (-2.0, 2.0, 3.0, 1.0)  # side-bend back over the weight: Spine1, Spine2, Chest, Neck1
    collar: float = 4.0  # shoulders let down
    away: tuple = (7.0, 8.0)  # upper arm from hanging straight down, outward: left, right
    front: tuple = (-3.0, 2.0)  # upper arm forward
    inward: tuple = (22.0, 26.0)  # upper arm turned in: a hand rests beside the front of the thigh and not on it
    elbow: tuple = (17.0, 23.0)
    wrist: float = 6.0


@dataclass(frozen=True)
class _Print:
    """Where a foot stands: its ankle, (x, z), and the way it points, in degrees."""

    at: tuple[float, float]
    facing: float


@dataclass(frozen=True)
class Goal:
    at: tuple[float, float]  # x, z
    facing: float | None = None  # degrees; None: the way she walks there
    stop: bool = False  # come to a stand there, else walk through
    stand: str | None = None  # the leg she stands on after a stop, "left" or "right"; None: whichever comes easier


@dataclass(frozen=True)
class Frames:
    """Motion on the model's skeleton."""

    root: np.ndarray  # (T, 3) hips
    rot: np.ndarray  # (T, J, 3, 3) world rotations, each joint's own axes as the rig file has them
    planted: np.ndarray  # (T, 2) the model's word on whether the ball of the left, right foot is down, 0 to 1

    def __add__(self, other: Frames) -> Frames:
        return Frames(*(np.concatenate(ab) for ab in zip(vars(self).values(), vars(other).values())))

    def __len__(self) -> int:
        return len(self.root)

    def __getitem__(self, part) -> Frames:
        return Frames(*(v[part] for v in vars(self).values()))


@dataclass(frozen=True)
class _Ask:
    """One way of asking for a stretch."""

    at: tuple[float, float]
    facing: float
    tokens: int
    pose: Frames | None = None  # four frames to end in, hips over 0 and facing 0; None: the pose is the model's own
    speed: float = 0.0  # m/s there, along `facing`


@dataclass(frozen=True)
class _Leg:
    """A piece of the way. With `hips` it is a step on the spot: one foot is in the air and on its way to where it is in
    a stand at `at`, `facing`, and the hips face `hips`."""

    at: tuple[float, float]
    facing: float
    goal: Goal | None = None  # the goal it reaches
    hips: float | None = None
    left: int = 0  # steps on the spot still to come after this one
    stand: str | None = None  # the leg to stand on after them, if asked for
    wide: bool = False  # the foot comes down clear of the standing one, further out than in a stand there

    @property
    def stops(self) -> bool:
        return self.goal is not None and self.goal.stop


@dataclass(frozen=True)
class _Way:
    """One way she may have come so far."""

    cost: float
    frames: Frames
    reached: list = field(default_factory=list)  # the frame at which she was at each goal
    on: str | None = None  # turning on the spot: the leg she will stand on when done ...
    prints: list | None = None  # ... and where each foot is, or will be once it has come down
    walks: bool = False


class Walker:
    def __init__(self, net, rest: np.ndarray, axes: np.ndarray, stand: Stand = Stand()):
        """net(seven arrays, a row per request) -> motion (N, 64, 366), tokens (N,); rest (J, 3): the body in a T;
        axes (J, 3, 3): its joints' own axes there."""
        self.net, self.rest, self.axes = net, rest.astype(float), axes.astype(float)
        self.offsets = np.stack([self.rest[0] if p < 0 else self.axes[p].T @ (self.rest[i] - self.rest[p])
                                 for i, p in enumerate(PARENTS)])
        self.height = BALL - self.rest[[J["LeftToeBase"], J["RightToeBase"]], 1].min()  # hips over the floor in the T
        self.leg = float(np.linalg.norm(np.diff(self.rest[[J["LeftLeg"], J["LeftShin"], J["LeftFoot"]]], axis=0), axis=1).sum())
        self.stands = {side: self._standing(side, stand) for side in ("left", "right")}
        self.strides: list[Frames] = []

    def places(self, f: Frames) -> np.ndarray:
        """(T, J, 3) where the joints are."""
        p = np.empty(f.rot.shape[:-1])
        p[:, 0] = f.root
        for i in range(1, len(PARENTS)):
            p[:, i] = p[:, PARENTS[i]] + f.rot[:, PARENTS[i]] @ self.offsets[i]
        return p

    def stand(self, on: str = "left", at=(0.0, 0.0), facing: float = 0.0, frames: int = 15) -> Frames:
        """She stands there with her weight on that leg."""
        return self._put(self.stands[on], at, facing)[np.zeros(frames, int)]

    @staticmethod
    def _put(f: Frames, at, facing: float) -> Frames:
        r = _turn("y", facing)
        return Frames(f.root @ r.T + [at[0], 0.0, at[1]], r @ f.rot, f.planted)

    def _standing(self, on: str, s: Stand) -> Frames:
        d = [np.eye(3)] * len(NAMES)  # each joint's turn from the T in the body's axes: x left, y up, z front
        d[0] = _turn("z", s.drop)
        for n, a in zip(("Spine1", "Spine2", "Chest", "Neck1"), s.curve):
            d[J[n]] = _turn("z", -a)
        for i, (side, k) in enumerate(SIDES):
            d[J[side + "Shoulder"]] = _turn("z", -k * s.collar)
            # down from the T, then about its own length
            d[J[side + "Arm"]] = _turn("x", -s.front[i]) @ _turn("z", -k * (90.0 - s.away[i] - s.collar)) @ _turn("x", s.inward[i])
            d[J[side + "ForeArm"]] = _turn("y", -k * s.elbow[i])
            d[J[side + "Hand"]] = _turn("z", -k * s.wrist)
        rot = _world(np.stack(d)[None])[0]
        root = np.array([0.0, self.height - s.knee, 0.0])
        places = [(s.over, 0.0), (s.over - s.feet, s.ahead)]
        self._legs(rot, root, [_Print(at, k * out) for at, (_, k), out in zip(places, SIDES, s.out)])
        if on == "right":  # the other side's turns, seen in a mirror
            m = np.diag([-1.0, 1.0, 1.0])
            rot = m @ rot[MIRROR] @ m
        return Frames(root[None], (rot @ self.axes)[None], np.ones((1, 2)))

    def _legs(self, rot: np.ndarray, root: np.ndarray, prints: list, lift=(0.0, 0.0)) -> None:
        """Turns the legs in `rot` (J, 3, 3; each joint's turn from the T) so the feet stand on their prints, or hang
        over them with the toes down, the knees over the toes."""
        rest = self.rest
        for (side, _), print_, up in zip(SIDES, prints, lift):
            leg, shin, foot, toe = (J[side + n] for n in ("Leg", "Shin", "Foot", "ToeBase"))
            hip, flat = root + rot[0] @ rest[leg], _turn("y", print_.facing) @ _turn("x", TOES_DOWN * (up > 0.0))
            ankle = np.array([print_.at[0], BALL + rest[foot, 1] - rest[toe, 1] + up, print_.at[1]])
            bend = _turn("y", print_.facing)[:, 2]
            knee, ankle = self._bent(hip, ankle, bend)
            for j, a, b, child in ((leg, hip, knee, shin), (shin, knee, ankle, foot)):
                rot[j] = self._frame(_unit(b - a), bend) @ self._frame(_unit(rest[child] - rest[j]), np.array([0.0, 0.0, 1.0])).T
            rot[foot] = rot[toe] = flat

    def _bent(self, hip: np.ndarray, ankle: np.ndarray, front: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) the knee, bent toward `front`, and the ankle, as near to where it is wanted as the leg reaches."""
        upper, lower = (np.linalg.norm(self.offsets[J[n]]) for n in ("LeftShin", "LeftFoot"))
        far = np.linalg.norm(ankle - hip, axis=-1, keepdims=True)
        v, far = (ankle - hip) / far, np.minimum(far, 0.9995 * (upper + lower))
        front = _unit(front - v * np.sum(front * v, -1, keepdims=True))
        c = np.clip((upper**2 + far**2 - lower**2) / (2.0 * upper * far), -1.0, 1.0)
        return hip + upper * (c * v + np.sqrt(1.0 - c * c) * front), hip + far * v

    def prints(self, f: Frames) -> list:
        """Where the left and right foot of the last frame are."""
        p, out = self.places(f[-1:])[0], []
        for side, _ in SIDES:
            front = f.rot[-1, J[side + "Foot"]] @ self.axes[J[side + "Foot"]].T[:, 2]
            out.append(_Print(tuple(p[J[side + "Foot"], [0, 2]]), float(np.degrees(np.arctan2(front[0], front[2])))))
        return out

    def _stepping(self, foot: int, facing: float, prints: list, over: _Print) -> tuple:
        """(where the hips are, the pose) in the middle of a step on the spot: her weight on the other foot, which stands on
        its print, this one lifted on its way to `over`, already pointing as it will there."""
        pose = self.stands["right" if foot == 0 else "left"]
        by, base = _turn("y", facing), np.array(self.prints(pose)[1 - foot].at)
        at = np.array(prints[1 - foot].at) - (by @ [base[0], 0.0, base[1]])[[0, 2]]
        middle = self._clear(_Print(tuple(0.5 * (np.array(prints[foot].at) + over.at)), over.facing), prints[1 - foot])
        now = []
        for q in (middle if i == foot else prints[i] for i in range(2)):  # as seen from the hips
            x, _, z = by.T @ [q.at[0] - at[0], 0.0, q.at[1] - at[1]]
            now.append(_Print((x, z), q.facing - facing))
        rot = pose.rot[0] @ np.swapaxes(self.axes, -1, -2)
        self._legs(rot, pose.root[0], now, [LIFT * (i == foot) for i in range(2)])
        return tuple(at), replace(pose, rot=(rot @ self.axes)[None])[np.zeros(4, int)]

    @staticmethod
    def _clear(print_: _Print, other: _Print) -> _Print:
        """The print, moved out from the other foot's if it is too near to it."""
        off = np.subtract(print_.at, other.at)
        return replace(print_, at=tuple(other.at + off * max(APART / max(float(np.hypot(*off)), 1e-6), 1.0)))

    @staticmethod
    def _frame(y: np.ndarray, front: np.ndarray) -> np.ndarray:
        f = _unit(front - y * (front @ y))
        return np.stack([np.cross(y, f), y, f], -1)

    # ---- the model ----
    def _ask(self, was: Frames, ask: _Ask) -> tuple:
        """One request as the model takes it, from the last four frames of `was`, and what _read needs to place the
        answer."""
        ahead = _turn("y", ask.facing)[:, 2]
        pose = ask.pose or self.stands["left"][np.zeros(4, int)]
        end = self._put(pose, ask.at, ask.facing)
        end = replace(end, root=end.root + np.arange(4)[:, None] * ahead * ask.speed / FPS)
        eight = was[slice(-4, None)] + end
        p = self.places(eight)
        ground, a = eight.root[3] * [1.0, 0.0, 1.0], heading(p[3]) - 90.0  # the model wants the last frame at 0, facing +X
        back = _turn("y", a)
        p, rot = (p - ground) @ back, back.T @ eight.rot
        h = np.radians(heading(p))
        h[4:] = np.radians(ask.facing - a)
        hips, later = p[:, 0], [1, 2, 3, 3, 5, 6, 7, 7]
        speeds = np.c_[np.angle(np.exp(1j * (h[later] - h))) * FPS, (hips[later] - hips)[:, [0, 2]] * FPS, hips[:, 1]]
        body = np.c_[(p[:, 1:] - hips[:, None] * [1.0, 0.0, 1.0]).reshape(8, -1),
                     np.concatenate([rot[..., 0], rot[..., 1]], -1).reshape(8, -1)]
        still = ask.speed == 0.0
        has = np.arange(8) < (5 if still else 8)  # of a stand one frame is shown, of a stride four
        moving = has.copy()
        moving[[3, 4 if still else 7]] = False
        known = has & ((np.arange(8) < 4) | (ask.pose is not None))
        lengths = np.arange(TOKENS[0], TOKENS[1] + 1) == ask.tokens
        return (np.c_[hips, np.cos(h), np.sin(h)], has, speeds, moving, body, known, lengths), (eight, back, ground)

    def _read(self, x: np.ndarray, tokens: int, eight: Frames, back: np.ndarray, ground: np.ndarray, posed: bool) -> Frames:
        """An answer as frames, the first of them the last one that was shown and the last one the goal."""
        x = x[3:tokens * 4 - 3].astype(float)
        r6 = x[:, 92:272].reshape(len(x), len(NAMES), 6)
        a = _unit(r6[..., :3])
        c = _unit(np.cross(a, r6[..., 3:]))
        rot, root = back @ np.stack([a, np.cross(c, a), c], -1), x[:, :3] @ back.T + ground
        # what is left between the answer and its two ends is spread over it; a goal without a pose asks for its place
        w = np.linspace(0.0, 1.0, len(x))
        miss = (eight.root[4] - root[-1]) * ([1.0, 1.0, 1.0] if posed else [1.0, 0.0, 1.0])
        root = root + np.outer(1.0 - w, eight.root[3] - root[0]) + np.outer(w, miss)
        loc, ends, w = local(rot), local(eight.rot[3:5]), w[:, None, None]
        loc = loc @ _part(np.repeat(np.swapaxes(loc[:1], -1, -2) @ ends[:1], len(x), 0), 1.0 - w)
        if posed:
            loc = loc @ _part(np.repeat(np.swapaxes(loc[-1:], -1, -2) @ ends[1:], len(x), 0), w)
        return Frames(root, _world(loc), np.clip(x[:, [-3, -1]], 0.0, 1.0))

    def answers(self, asked: list[tuple[Frames, _Ask]]) -> list[Frames]:
        """The model's stretch for each (frames so far, ask), all in one go."""
        requests, placing = zip(*(self._ask(*a) for a in asked))
        motion, tokens = self.net(*(np.stack(v) for v in zip(*requests)))
        return [self._read(x, int(n), *where, ask.pose is not None) for x, n, where, (_, ask) in zip(motion, tokens, placing, asked)]

    # ---- the way there ----
    def cycle(self) -> list[Frames]:
        """Her own walk to pass through a goal in: eight moments of one cycle, evenly spaced from the left foot's landing,
        four frames each, taken from a straight walk the model makes with every pose left open."""
        if not self.strides:
            f = self.stand()
            for k in range(5):
                ask = _Ask((0.0, 1.6 * PACE * (k + 0.75)), 0.0, 14, speed=PACE)
                f = f + self.answers([(f, ask)])[0][1:-4]
            p = self.places(f)
            apart = p[:, J["LeftFoot"], 2] - p[:, J["RightFoot"], 2]
            first, last = [t for t in range(100, len(p) - 20) if apart[t] == apart[t - 8:t + 9].max()][:2]
            for t in np.linspace(first, last, 8, endpoint=False).round().astype(int):
                self.strides.append(self._put(replace(f, root=f.root - f.root[t] * [1.0, 0.0, 1.0])[t:t + 4], (0, 0), -heading(p[t])))
        return self.strides

    def go(self, frames: Frames, goals: list[Goal], keep: int = 5) -> tuple[Frames, list[int]]:
        """The frames that take her on from `frames` through the goals, and at which of them each goal is reached."""
        ways = [_Way(0.0, frames)]
        for leg in route(frames.root[-1, [0, 2]], float(heading(self.places(frames[-1:]))[0]), goals):
            asked = [(way, *ask) for way in ways for ask in self._asks(way, leg)]
            found = []
            for (way, ask, on, prints), new in zip(asked, self.answers([(way.frames, ask) for way, ask, _, _ in asked])):
                reached = way.reached + [len(way.frames) + len(new) - 2 - len(frames)] * (leg.goal is not None)
                # the next stretch takes over from a stride a little before it is through
                whole = self._held(way.frames + (new[1:] if ask.speed == 0.0 else new[1:-4]), len(way.frames))
                cost = way.cost + sum(self.faults(whole, len(way.frames), leg.stops, way.walks).values())
                found.append(_Way(cost, whole, reached, on, prints, ask.speed > 0.0))
            found.sort(key=lambda w: w.cost)
            ways = [w for on in (None, *self.stands) for w in [w for w in found if w.on == on][:keep]]
        best = min(ways, key=lambda w: w.cost)
        self.cost = best.cost
        return best.frames[len(frames):], best.reached

    def _asks(self, way: _Way, leg: _Leg) -> list[tuple]:
        """The ways of asking for a leg: each with the leg she will stand on at the goal and where her feet then are, if
        that is settled."""
        want = leg.goal.stand if leg.goal else leg.stand
        sides = [way.on or want] if way.on or want else ["left", "right"]
        out = []
        if leg.hips is not None:
            for on in sides:
                foot = (on == "left") ^ (leg.left % 2)  # the foot that lands last is the one she does not stand on
                prints, over = list(way.prints or self.prints(way.frames)), self.prints(self.stand(on, leg.at, leg.facing, 1))
                if leg.wide:
                    over[foot] = self._clear(over[foot], prints[1 - foot])
                at, pose = self._stepping(foot, leg.hips, prints, over[foot])
                prints[foot] = over[foot]
                out += [(_Ask(at, leg.hips, n, pose), on, prints) for n in (6, 7, 8, 9)]
            return out
        far = float(np.hypot(*(way.frames.root[-1, [0, 2]] - leg.at)))
        round_ = abs(float(_wrap(leg.facing - heading(self.places(way.frames[-1:]))[0])))
        n = (FPS * (0.6 * far + round_ / 400.0 + (0.75 if leg.stops or not way.walks else 0.45)) + 6.0) / 4.0
        if way.on:  # only the last foot has still to come down
            n = 7.0
        if leg.stops:
            poses = [(self.stands[on][np.zeros(4, int)], 0.0) for on in sides]
        else:
            poses = [(None, PACE)] + [(s, PACE) for s in self.cycle()]
        for k in sorted({min(max(round(n + d), TOKENS[0]), TOKENS[1]) for d in (-1, 0, 1, 2)}):
            out += [(_Ask(leg.at, leg.facing, k, *pose), None, None) for pose in poses]
        return out

    def _held(self, f: Frames, since: int) -> Frames:
        """The frames with every standing foot held to the place and the direction it stands in from `since` on: the
        model lets a flat foot creep round with the hips. What it had turned meanwhile is made up in the air."""
        a = since - 1  # a frame that is not to be changed
        f0, f = f, f[a:]
        p, rot, every = self.places(f), f.rot.copy(), np.arange(len(f))
        for side, _ in SIDES:
            leg, shin, foot, toe = (J[side + n] for n in ("Leg", "Shin", "Foot", "ToeBase"))
            ball, ankle = p[:, toe], p[:, foot]
            yaw = np.degrees(np.unwrap(np.arctan2(*(ball - ankle)[:, [0, 2]].T)))
            stands = runs(_flat(ball, ankle))
            if not stands:
                continue
            here = np.c_[ball[:, [0, 2]], yaw]
            off = np.full((len(f), 3), np.nan)
            for i, j in stands:  # as it stands at the start, or at the end of all, or in the middle of its stand
                off[i:j + 1] = here[0 if i == 0 else -1 if j == len(f) - 1 else (i + j) // 2] - here[i:j + 1]
            off[0] = 0.0
            known = np.flatnonzero(~np.isnan(off[:, 0]))
            off = np.stack([np.interp(every, known, off[known, k]) for k in range(3)], -1)
            by = _turn("y", off[:, 2])
            goal = ball + np.c_[off[:, 0], np.zeros(len(f)), off[:, 1]] + np.einsum("tij,tj->ti", by, ankle - ball)
            hip, knee = p[:, leg], p[:, shin]
            # a knee the model leaves a little past straight would be bent backward by a held foot: it bends to the toes
            down, bend, toes = _unit(ankle - hip), knee - hip, ball - ankle
            bend = bend - down * np.sum(bend * down, -1, keepdims=True)
            toes = _unit(toes - down * np.sum(toes * down, -1, keepdims=True))
            bend = bend + toes * (np.maximum(-np.sum(bend * toes, -1, keepdims=True), 0.0) + 0.01)
            new_knee, new_ankle = self._bent(hip, goal, bend)
            rot[:, leg] = between(_unit(knee - hip), _unit(new_knee - hip)) @ rot[:, leg]
            rot[:, shin] = between(_unit(ankle - knee), _unit(new_ankle - new_knee)) @ rot[:, shin]
            rot[:, [foot, toe]] = by[:, None] @ rot[:, [foot, toe]]
        return f0[:a] + replace(f, rot=rot)

    def faults(self, f: Frames, since: int, stop: bool, walks: bool = False) -> dict[str, float]:
        """What is wrong with the way she walks from frame `since` on; 1 is about one plain mistake."""
        a = max(since - 45, 0)
        p, since = self.places(f[a:]), since - a
        feet = []
        for side, _ in SIDES:
            ball, ankle = p[:, J[side + "ToeBase"]], p[:, J[side + "Foot"]]
            speed = np.linalg.norm(np.gradient(ball[:, [0, 2]], axis=0), axis=1) * FPS
            toe = ball - ankle
            yaw = np.unwrap(np.arctan2(toe[:, 0], toe[:, 2]))
            down = (ball[:, 1] < BALL + 0.03) & (speed < 0.35)
            feet.append((ball, ankle, speed, yaw, down))
        new = np.arange(len(p)) >= since - 2
        both = sum(max(b - a - 1, 0) for a, b in runs(~feet[0][4] & ~feet[1][4] & new)) / FPS
        pivot = slide = scuff = twist = snap = 0.0
        face = heading(p)
        steps = []
        for s, (ball, ankle, speed, yaw, down) in enumerate(feet):
            flat = _flat(ball, ankle)
            leg, shin = (f.rot[a:, J[SIDES[s][0] + n]] for n in ("Leg", "Shin"))
            knee = quats_from_matrices(np.swapaxes(leg, -1, -2) @ shin)
            turned = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(knee[1:] * knee[:-1], -1)), 0.0, 1.0)))
            snap += float(np.maximum(turned - 14.0, 0.0)[new[1:]].sum())
            twist += float(np.maximum(np.abs(_wrap(np.degrees(yaw) - face))[flat & new] - 60.0, 0.0).max(initial=0.0))
            pivot += float(np.abs(np.gradient(np.degrees(yaw)))[flat & new].sum())
            slide += float((speed / FPS)[down & new].sum())
            scuff += float((flat & new & (speed > 0.5)).sum()) / FPS
            steps += [(b + 1, s, float(np.linalg.norm(ball[b + 1, [0, 2]] - ball[max(a_ - 1, 0), [0, 2]])), b - a_ + 1)
                      for a_, b in runs(~down) if b + 1 < len(p) and b >= since - 2]
        steps.sort()
        out = {"both": 10.0 * both, "pivot": pivot / 40.0, "slide": slide / 0.05, "scuff": 5.0 * scuff,
               "snap": snap / 6.0, "twist": twist / 20.0,  # a knee jumps; hips turned far over a standing foot
               "short": 0.5 * sum(n < 8 or far < 0.06 for _, _, far, n in steps),
               "slow": sum(max(n - 18, 0) for _, _, _, n in steps) / 6.0,
               "again": 1.0 * sum(x[1] == y[1] for x, y in zip(steps, steps[1:])),
               "time": 0.8 * (len(p) - since) / FPS}
        look = np.degrees(np.arcsin(np.clip((f.rot[a:, J["Head"]] @ self.axes[J["Head"]].T)[new, 1, 2], -1.0, 1.0)))
        out["chin"] = float(np.maximum(np.abs(look) - 4.0, 0.0).mean()) / 4.0
        if stop and len(steps) > 1:  # the steps get shorter into a stop: a swing foot goes two steps' way
            out["lunge"] = 4.0 * max(steps[-1][2] / max(steps[-2][2], 0.1) - 0.75, 0.0)
        other = [feet[1 - s][0][b, [0, 2]] - feet[s][0][b, [0, 2]] for b, s, _, _ in steps]
        out["reach"] = 10.0 * sum(max(float(np.hypot(*o)) - REACH, 0.0) for o in other)  # a step that lands too far out
        out["brush"] = float(np.maximum(CLEAR - self._between_legs(p)[new], 0.0).max()) / 0.02  # one leg goes through the other
        pace = np.convolve(np.linalg.norm(np.gradient(p[:, 0, [0, 2]], axis=0), axis=1) * FPS, np.ones(15) / 15.0, "same")
        if not stop and walks:
            out["surge"] = 4.0 * float(np.maximum(np.abs(pace[since:-7] - PACE) - 0.2, 0.0).max(initial=0.0))
        out["wide"] = 6.0 * sum(max(far - 1.35 * PACE, 0.0) for _, _, far, _ in steps)
        return out

    @staticmethod
    def _between_legs(p: np.ndarray) -> np.ndarray:
        """(T,) metres between the nearest points of the two lower legs and feet."""
        s, legs = np.linspace(0.0, 1.0, 8)[:, None], []
        for side, _ in SIDES:
            shin, foot, toe = (p[:, J[side + n]][:, None] for n in ("Shin", "Foot", "ToeBase"))
            legs.append(np.concatenate([shin + (foot - shin) * s, foot + (toe - foot) * s], 1))
        return np.linalg.norm(legs[0][:, :, None] - legs[1][:, None], axis=-1).min((1, 2))


def _flat(ball: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    """(T,) whether a foot is flat on the floor."""
    return (ball[:, 1] < BALL + 0.012) & (ankle[:, 1] < 0.07 + 0.015)


def route(at, facing: float, goals: list[Goal]) -> list[_Leg]:
    """The way through the goals in legs no longer than the model spans. Turning about at a place is done step by step."""
    out, at = [], np.asarray(at, float)
    for i, goal in enumerate(goals):
        to = np.asarray(goal.at, float)
        far = float(np.hypot(*(to - at)))
        along = float(np.degrees(np.arctan2(*(to - at)))) if far > 0.3 else facing
        end = goal.facing
        if end is None:
            end = along
            on = np.asarray(goals[i + 1].at, float) - to if not goal.stop and i + 1 < len(goals) else np.zeros(2)
            if np.hypot(*on) > 0.3:  # halfway between the way in and the way out
                end = along + 0.5 * float(_wrap(np.degrees(np.arctan2(*on)) - along))
        round_ = float(_wrap(end - facing))
        if goal.stop and far < 0.9 and abs(round_) > 20.0:
            # (share of the way that foot goes, share of the turn the hips have made while it is in the air)
            steps = ((1.0, 0.35), (1.0, 0.8))
            if abs(round_) > 60.0:
                steps = ((0.55, 0.25), (1.0, 0.6), (1.0, 0.95))
            if abs(round_) > 140.0:
                steps = ((0.4, 0.2), (0.7, 0.45), (1.0, 0.75), (1.0, 0.97))
            out += [_Leg(tuple(at + (to - at) * share), facing + round_ * share, None, facing + round_ * hips, len(steps) - 1 - k,
                         goal.stand, k < len(steps) - 2) for k, (share, hips) in enumerate(steps)]
        else:
            stood = far > SPAN and (i == 0 or goals[i - 1].stop)
            first = START if stood else 0.0  # her first strides are shorter
            back = float(_wrap(along - facing))
            if stood and abs(back) > 100.0:  # what lies behind her: she steps round before she walks
                out += [_Leg(tuple(at), facing + back * share, None, facing + back * hips, left, None, True)
                        for share, hips, left in (((0.4, 0.2, 2), (0.75, 0.5, 1), (1.0, 0.8, 0)) if abs(back) > 140.0 else
                                                  ((0.55, 0.25, 1), (1.0, 0.6, 0)))]
            n = int(np.ceil((far - first) / SPAN - 1e-6))
            out += [_Leg(tuple(at + (to - at) * share), along) for share in np.linspace(first / far, 1.0, n + 1)[first == 0.0:-1]
                    ] if n else []
        out.append(_Leg(tuple(to), end, goal))
        at, facing = to, end
    return out


def load(folder: Path | str, device: str | None = None):
    """What Walker takes, from a MotionBricks checkout with the released weights in it, on the graphics card if there is
    one. In 32 bits: in 16 the card holds a third less, but in one stretch out of fifty the model picks another motion
    (measured: up to 7 cm away)."""
    import torch
    from safetensors.torch import load_file

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tools = Path(folder) / "tools" / "onnx"
    weights = next((Path(folder) / WEIGHTS).glob("soma-v6*"))
    sys.path.insert(0, str(tools))
    from models.soma import build_soma

    parts = {f.relative_to(weights).as_posix(): load_file(f) if f.suffix == ".safetensors" else np.load(f)
             for f in weights.rglob("*") if f.suffix == ".safetensors" or f.name in ("mean.npy", "std.npy")}
    # the networks take the tensors as they lie in the files instead of a second copy of them
    plain = torch.nn.Module.load_state_dict
    torch.nn.Module.load_state_dict = lambda self, state, strict=True: plain(self, state, strict, assign=True)
    try:
        with torch.device("meta"):
            model = build_soma(parts)
    finally:
        torch.nn.Module.load_state_dict = plain
    model.model._vqvae_pose_model.encoder = None  # only training needs it
    model.to(device)
    # the card's rounded 32-bit convolutions move joints by up to 8 cm from what the model gives without them
    torch.backends.cudnn.allow_tf32 = False

    def net(*arrays):
        given = (torch.tensor(a.astype(np.int32 if a.dtype == bool else np.float32), device=device) for a in arrays)
        with torch.inference_mode():
            motion, tokens = model(*given)
        return motion.cpu().numpy(), tokens.cpu().numpy()

    return net, np.load(next(weights.rglob("joints.npy"))), np.load(tools / "assets" / "soma_model_rig.npz")["standard_offsets"]


def main(folder: str, request: str, out: str) -> None:
    """Answers one request of the make_walk tool (starforge/motionbricks.py), in the model's own Python. Places in it are
    the stage's: metres right and forward, degrees to the left."""
    walker = Walker(*load(folder))
    asked = json.loads(Path(request).read_text(encoding="utf-8"))
    scale = walker.leg / asked["leg"]  # an avatar with shorter legs walks the same steps over less ground
    place = lambda at: (-at[0] * scale, at[1] * scale)  # noqa: E731
    start = asked["start"]
    still = walker.stand(start["stand"], place(start["at"]), start["facing_deg"])
    walk, reached = walker.go(still, [Goal(place(g["at"]), g["facing_deg"], g["stop"], g["stand"]) for g in asked["goals"]])
    whole = still + walk
    if asked["goals"][-1]["stop"]:
        whole = whole + walk[np.full(len(still), -1)]
    np.savez_compressed(out, root=whole.root, rot=whole.rot.astype(np.float32), offsets=walker.offsets, axes=walker.axes,
                        reached=[len(still) + t for t in reached])
