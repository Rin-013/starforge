# SPDX-License-Identifier: Apache-2.0

"""Standing life: her breath, her weight going from leg to leg, small turns of her head, an arm that settles; seeded,
put on a body that stands.

Life is what the clip controller puts on its recorded idles. Settle puts the same on any motion that comes to a stand and
is then held still (a generated walk that has stopped, the last pose of a clip): she rises out of the bent knees the
walk left her in and lives, and gives the body back as the motion moves on. It works one frame at a time, from that
frame and the ones before it. The feet are the motion's own: the hips move over them and the legs are re-solved. Of a leg
that carries nothing the heel may come up, over the ball of its foot, and now and then that foot is lifted and put down
anew; one so moved goes back to the motion's own place when the motion lifts it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from starforge.core.schema import quat_mul
from starforge.live.footik import quats_from_matrices, rot_x, rot_z
from starforge.live.footlayer import FootLayer
from starforge.live.gait import smoothstep, spring
from starforge.live.retarget import matrices
from starforge.live.rig import Rig

# Calm, but large enough to be seen from across her room. Pairs are the least and the most of what is drawn each time.
BREATHS = (12.0, 16.0)  # breaths a minute: her own, each breath up to UNEVEN longer or shorter
UNEVEN, SIGH = 0.12, (0.07, 1.5, 1.35)  # and now and then (chance) one this much deeper and longer
BREATH = (1.1, 2.5, 8.0)  # degrees over a breath: spine and chest lift, shoulders rise (her neck keeps her head)
SHIFT = (0.025, 0.05, 3.0, 7.0, 1.4, 2.4)  # her pelvis stands this far off centre on the leg she leans on (m), and moves
# every so many seconds, over so many
STAYS = 0.25  # how often it only moves a little on the leg it is on
SWAY = ((0.003, 0.13), (0.002, 0.31), (0.0025, 0.19))  # the pelvis's slow drift (m, Hz): across, across, forward
ROLL = math.radians(0.8) / 0.01  # pelvis roll per metre off centre: her free hip drops, so the leg she stands on is the
# straight one; her spine turns her chest
LEAN = 0.4  # of that roll back the other way, so her shoulders tilt against her hips as a person's do
TWIST = (4.0, 5.0)  # degrees at most: her pelvis turns as her weight goes over, her chest against it
EASE = (0.6, 7.0, 15.0)  # how often the leg that carries nothing eases: its heel comes up by these degrees
FIRST = (1.0, 1.6)  # s after she has come to stand: her weight first goes to one leg
STEP = (0.6, 0.3, 0.45, 0.65)  # how often, the first time and later, she then puts down the other foot anew, over so many s
PLACE = ((0.0, 0.04), (-0.06, 0.06), (2.0, 9.0))  # where: further out than she stood, ahead (m), turned out (degrees)
APART = 0.045  # m: her feet stand this much further apart than they hang, so that her calves keep clear
LIFT, ROLLS = 0.02, math.radians(14.0)  # m the ball of that foot comes up, and how far its heel is over it then
LOOK = ((2.0, 5.0), (6.0, 15.0), (-6.0, 3.0), 5.0)  # her head moves every so many seconds: turn to either side (degrees),
# nod, tilt at most; about as often it comes back to near its middle
HEAD = ((1.6, 6.1), (1.4, 8.3), (1.0, 10.7))  # and its slow drift (degrees, period s): turn, nod, tilt
ARM = ((3.0, 9.0), (0.9, 1.7), (-4.0, 10.0), (1.0, 4.0), (0.0, 26.0))  # each arm settles anew every so many seconds, over
# so many: forward, out from her side (never in), the bend of the elbow (degrees)

STILL = (0.06, 0.2)  # m/s: hips slower than the first stand, faster than the second travel
QUIET = (2.0, 8.0)  # degrees/s: a trunk and head that turn faster than this have a life of their own
UP, AWAY = 9.0, 13.0  # 1/s: how fast she comes to stand (0.4 s to nine tenths) and how fast she is given back
OVER = 4.0  # 1/s: how fast her hips come over the middle of her feet
STRAIGHT = 0.998  # of a leg's length: how straight the leg she stands on comes, a knee bent by about 7 degrees
SOFT = 0.004  # m: over this much one leg gives over to the other
SHED = 6.0  # 1/s: a foot she had put down anew goes back to the motion's own place this fast once the motion lifts it
CROUCH = (0.05, 0.09)  # m: hips this much lower than she would stand are meant to be, and stay there


def _about(axis: int, a: np.ndarray) -> np.ndarray:
    """xyzw quaternions (n, 4) turning by the angles `a` (n,) about axis 0, 1 or 2."""
    q = np.zeros((len(a), 4))
    q[:, axis], q[:, 3] = np.sin(a / 2), np.cos(a / 2)
    return q


def _soft(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Moves:
    """Numbers that stay a while and then go softly to new values: `plan` tells, move after move, how long after the last
    one began it begins, how long it takes and where it goes."""

    def __init__(self, plan: Iterator[tuple[float, float, np.ndarray]], width: int):
        self.plan, self.width = plan, width
        self.begin(0.0)

    def begin(self, t: float) -> None:
        """From nothing at `t`."""
        self.keys = [(t, 1.0, np.zeros(self.width))]

    def at(self, t: np.ndarray) -> np.ndarray:
        """The numbers (width, n) at the times `t` (n,), which never go back."""
        while self.keys[-1][0] < t[-1]:
            wait, over, to = next(self.plan)
            self.keys.append((self.keys[-1][0] + wait, over, to))
        while len(self.keys) > 1 and sum(self.keys[1][:2]) <= t[0]:  # a move over before these times
            self.keys.pop(0)
        out = np.repeat(self.keys[0][2][:, None], len(t), 1)
        for (_, _, a), (when, over, b) in zip(self.keys, self.keys[1:]):
            x = np.clip((t - when) / over, 0.0, 1.0)
            out += (b - a)[:, None] * (x * x * x * (x * (6.0 * x - 15.0) + 10.0))
        return out


@dataclass
class Way:
    """How she feels, for her standing life (holds.Carriage sets it): shares of her own pace of breath, its depth, how often
    her weight goes over and how far her head goes about; and the side her weight is wanted on (1 her right, 0 either)."""
    breath: float = 1.0
    deep: float = 1.0
    shifts: float = 1.0
    looks: float = 1.0
    side: float = 0.0


def _breaths(rng: np.random.Generator, way: Way) -> Iterator:
    """In over two fifths of a breath, out over half, and a rest."""
    own, wait = 60.0 / rng.uniform(*BREATHS), rng.uniform(0.0, 1.0)
    while True:
        long, deep = own * rng.uniform(1.0 - UNEVEN, 1.0 + UNEVEN) / way.breath, rng.uniform(0.85, 1.15) * way.deep
        if rng.random() < SIGH[0]:
            deep, long = deep * SIGH[1], long * SIGH[2]
        yield wait, 0.4 * long, np.array([deep])
        yield 0.4 * long, 0.5 * long, np.zeros(1)
        wait = 0.6 * long


def _weight(rng: np.random.Generator, way: Way) -> Iterator:
    """Off centre to her right (m); pelvis and chest turned (radians); how far the free heel comes up (radians); then of
    the left foot and of the right: how many steps it has made, and its PLACE (m, m, radians)."""
    side, wait = 1.0 if rng.random() < 0.5 else -1.0, rng.uniform(*FIRST)
    feet, often = np.zeros((2, 4)), STEP[0]
    while True:
        hips = rng.uniform(-TWIST[0], TWIST[0])
        ease = rng.uniform(*EASE[1:]) if rng.random() < EASE[0] else 0.0
        steps, over = rng.random() < often, rng.uniform(*SHIFT[4:])
        to = np.array([side * (SHIFT[1] if steps else rng.uniform(*SHIFT[:2])), *np.radians(
            [hips, -hips * rng.uniform(0.5, 1.0) + rng.uniform(-1.0, 1.0) * (TWIST[1] - TWIST[0]), ease])])
        yield wait, over, np.append(to, feet)
        wait, often = rng.uniform(*SHIFT[2:4]) / way.shifts, STEP[1]
        if steps:  # the leg she has left is free: its foot goes to another place and stands flat there
            k, to[3] = 0 if side > 0.0 else 1, 0.0
            feet[k] = feet[k, 0] + 1.0, *(rng.uniform(*a) for a in PLACE[:2]), math.radians(rng.uniform(*PLACE[2]))
            yield 0.85 * over + rng.uniform(0.0, 0.5), rng.uniform(*STEP[2:]), np.append(to, feet)
        side = side if rng.random() < STAYS else -side
        if way.side:  # as she holds herself now, on this leg mostly
            side = way.side if rng.random() > 0.5 * STAYS else -way.side


def _looks(rng: np.random.Generator, way: Way) -> Iterator:
    """Her head's turn, nod and tilt (radians). A wider turn takes longer, as it does a person."""
    was = np.zeros(3)
    while True:
        to = np.array([rng.uniform(*LOOK[1]) * rng.choice((-1.0, 1.0)), rng.uniform(*LOOK[2]), rng.uniform(-LOOK[3], LOOK[3])])
        to *= rng.choice((1.0, 0.25)) * way.looks
        yield rng.uniform(*LOOK[0]) / max(way.looks, 0.7), 0.6 + 0.03 * float(np.abs(to - was).max()), np.radians(to)
        was = to


def _arm(rng: np.random.Generator) -> Iterator:
    while True:
        yield rng.uniform(*ARM[0]), rng.uniform(*ARM[1]), np.radians([rng.uniform(*a) for a in ARM[2:]])


def raised(through):
    """How high (m) the ball of a foot is, `through` a step: up before it goes far."""
    return LIFT * np.sin(math.pi * through) ** (2.0 / 3.0)


class Life:
    def __init__(self, seed: int):
        self.way = way = Way()
        own = [np.random.default_rng([seed, k]) for k in range(1, 7)]  # each part its own draws
        self.sway = own[0].uniform(0.0, 2.0 * math.pi, len(SWAY))
        self.drift = own[0].uniform(0.0, 2.0 * math.pi, len(HEAD))
        self.breath, self.head, self.leaning = Moves(_breaths(own[1], way), 1), Moves(_looks(own[3], way), 3), own[2]
        self.weight = Moves(_weight(self.leaning, self.way), 12)
        self.arms = [Moves(_arm(rng), 3) for rng in own[4:]]

    def begin(self, t: float) -> None:
        """She comes to stand at `t`: on both legs, her head level, and soon on one."""
        for part in (self.breath, self.head, *self.arms):
            part.begin(t)
        self.weight = Moves(_weight(self.leaning, self.way), 12)
        self.weight.begin(t)

    def put(self, t: np.ndarray, yaw: np.ndarray, hips: np.ndarray, q: np.ndarray, ix: dict[str, int],
            share: float = 1.0, wide: float = 1.0) -> np.ndarray:
        """Put it on the frames at times `t` (n,), changed in place: her heading (n,), hips (n, 3) and local rotations
        (n, B, 4), `ix` a bone's row. `share` of it all, her weight shift `wide` times its own. The hips move, so the
        legs have to be re-solved to the feet. Gives how far each heel comes up (radians; left and right, n): the legs
        are the caller's."""
        across, hip, chest_turn, ease = self.weight.at(t)[:4]
        drift = [amp * np.sin(2.0 * math.pi * hz * t + ph) for (amp, hz), ph in zip(SWAY, self.sway)]
        free = np.stack([_soft((way * across - 0.4 * SHIFT[0]) / SHIFT[0]) for way in (1.0, -1.0)])
        across, ahead = share * (wide * across + drift[0] + drift[1]), share * drift[2]
        c, s = np.cos(yaw), np.sin(yaw)
        hips[:, 0] += c * across - s * ahead
        hips[:, 1] += s * across + c * ahead
        spine, chest, shoulder = (share * math.radians(a) * (self.breath.at(t)[0] - 0.5) for a in BREATH)
        roll, hip, chest_turn = -ROLL * across, share * hip, share * chest_turn
        q[:, 0] = quat_mul(q[:, 0], quat_mul(_about(2, hip), _about(1, roll)))
        turn, nod, tilt = (share * (to + math.radians(a) * np.sin(2.0 * math.pi * t / p + ph))
                           for to, (a, p), ph in zip(self.head.at(t), HEAD, self.drift))
        # her head stays level and where it looked over all of that
        turn, nod, tilt = turn - hip - chest_turn, nod - spine - chest, tilt + LEAN * roll
        look = quat_mul(quat_mul(_about(2, 0.5 * turn), _about(0, 0.5 * nod)), _about(1, 0.5 * tilt))
        half = _about(2, 0.5 * chest_turn)
        for name, add in (("spine", quat_mul(quat_mul(_about(1, -(1.0 + LEAN) * roll), half), _about(0, spine))),
                          ("chest", quat_mul(half, _about(0, chest))), ("neck", look), ("head", look)):
            q[:, ix[name]] = quat_mul(q[:, ix[name]], add)
        for side, sgn in (("left", -1.0), ("right", 1.0)):  # the shoulder rises, the arm hangs as it hung
            q[:, ix[side + "Shoulder"]] = quat_mul(q[:, ix[side + "Shoulder"]], _about(1, -sgn * shoulder))
            q[:, ix[side + "UpperArm"]] = quat_mul(_about(1, sgn * shoulder), q[:, ix[side + "UpperArm"]])
        return share * (free * ease + ROLLS * np.sin(math.pi * self.steps(t)[0]))

    def steps(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Of the left foot and the right: how far through a step it is (2, n; 0: it stands), and its PLACE (2, 3, n)."""
        feet = self.weight.at(t)[4:].reshape(2, 4, -1)
        return feet[:, 0] % 1.0, feet[:, 1:]

    def hands(self, t: np.ndarray, q: np.ndarray, ix: dict[str, int], share: float = 1.0) -> None:
        """Her arms, each settling anew now and then, on the same frames; after whatever else holds them (arms.Arms would
        take most of it back)."""
        for side, sgn, moves in zip(("left", "right"), (-1.0, 1.0), self.arms):
            ahead, out, bend = share * moves.at(t)
            up, lo = ix[side + "UpperArm"], ix[side + "LowerArm"]
            q[:, up] = quat_mul(quat_mul(_about(0, ahead), _about(1, -sgn * out)), q[:, up])
            q[:, lo] = quat_mul(_about(2, sgn * bend), q[:, lo])


def tallest(hips: np.ndarray, turned: np.ndarray, ankles: np.ndarray, legs: list[tuple], length: float) -> np.ndarray:
    """The hips height (n,) at which the leg that has further to go is as straight as she stands: hips (n, 3) and their
    rotation (n, 3, 3), ankles (n, 2, 3), `legs` and their length as FootLayer has them."""
    a, b = (hips[:, 2] - j[:, 2] + np.sqrt(np.maximum((STRAIGHT * length) ** 2 - j[:, 0] ** 2 - j[:, 1] ** 2, 0.0))
            for j in (hips + turned @ leg[3] - ankles[:, s] for s, leg in enumerate(legs)))
    near = np.maximum(SOFT - np.abs(a - b), 0.0) / SOFT
    return np.minimum(a, b) - near * near * SOFT * 0.25


class Settle:
    """step() takes each frame of a motion on `bones` (local rotations, the hips row world) and gives back hips and
    rotations: the motion's own while it moves, a living stand while it is held still on both feet. hands() then settles
    the arms of that frame, after whatever else moves them."""

    def __init__(self, rig: Rig, bones: tuple[str, ...], seed: int = 0):
        live = rig.subset(bones)
        self.ix, off = {n: i for i, n in enumerate(bones)}, live.offsets.astype(float)
        self.legs = [(*k, *off[list(k)]) for k in ([self.ix[side + b] for b in ("UpperLeg", "LowerLeg", "Foot", "Toes")]
                                                  for side in ("left", "right"))]
        self.toes = [leg[3] for leg in self.legs]
        self.legs = [(up, lo, foot, *offs) for up, lo, foot, _, *offs in self.legs]
        upper, lower = (float(np.linalg.norm(self.legs[0][k])) for k in (4, 5))
        self.length = upper + lower
        rest = live.rest_world
        self.over = float(rest[0, 1] - rest[self.legs[0][2], 1])  # how far before her ankles her hips stand
        self.wide = float(rest[self.toes[1], 0] - rest[self.toes[0], 0]) + APART  # and how far apart her feet
        self.trunk = [self.ix[n] for n in ("hips", "spine", "chest", "neck", "head")]
        self.footing = FootLayer(self.legs, upper, lower, float(rest[self.ix["leftToes"], 2]), [], None)
        self.life = Life(seed)
        self.time, self.was = 0.0, None  # was: the motion's last hips and rotations
        self.pace, self.turning = 0.0, 0.0  # m/s and degrees/s, smoothed
        self.stand, self.stand_v = 0.0, 0.0  # how much she stands (0 to 1)
        self.alive, self.alive_v = 0.0, 0.0  # and how much of Life is on her
        self.mid, self.mid_v = np.zeros(2), np.zeros(2)  # how far her hips are brought over the middle of her feet (m)
        self.moved = np.zeros((2, 3))  # how far each foot stands from the motion's own (m, m, radians)
        self.lift = np.zeros(2)  # and over it (m)
        self.flight = [None, None]  # of a foot in a step: that where it left, and where it lands

    def step(self, dt: float, root: np.ndarray, quats: np.ndarray, planted) -> tuple[np.ndarray, np.ndarray]:
        self.time += dt
        root, quats = np.asarray(root, float), np.asarray(quats, float)
        if self.was is not None and dt > 0.0:
            turned = np.abs(np.sum(quats[self.trunk] * self.was[1][self.trunk], axis=-1)).clip(0.0, 1.0)
            ease = 1.0 - math.exp(-dt / 0.1)
            self.pace += (float(np.linalg.norm(root - self.was[0])) / dt - self.pace) * ease
            self.turning += (math.degrees(2.0 * math.acos(turned.min())) / dt - self.turning) * ease
        self.was = root, quats

        m = matrices(quats)
        feet, ankles = [], []
        for up, lo, foot, off_up, off_lo, off_foot, _ in self.legs:
            r_up = m[0] @ m[up]
            r_lo = r_up @ m[lo]
            ankles.append(root + m[0] @ off_up + r_up @ off_lo + r_lo @ off_foot)
            feet.append(r_lo @ m[foot])
        yaw = math.atan2(-m[0, 0, 1], m[0, 1, 1])
        ahead, right = np.array([-math.sin(yaw), math.cos(yaw)]), np.array([math.cos(yaw), math.sin(yaw)])
        feet, ankles = np.array(feet), np.array(ankles)
        low = float(tallest(root[None], m[:1], ankles[None], self.legs, self.length)[0]) - root[2]
        still = (np.all(planted) and m[0, 2, 2] > 0.9) * (1.0 - smoothstep((self.pace - STILL[0]) / (STILL[1] - STILL[0])))
        stand = still * (1.0 - smoothstep((low - CROUCH[0]) / (CROUCH[1] - CROUCH[0])))
        alive = stand * (1.0 - smoothstep((self.turning - QUIET[0]) / (QUIET[1] - QUIET[0])))
        if self.stand == 0.0 and stand > 0.0:
            self.life.begin(self.time)
        self.stand, self.stand_v = spring(self.stand, self.stand_v, stand, UP if stand > self.stand else AWAY, dt)
        self.alive, self.alive_v = spring(self.alive, self.alive_v, alive, UP if alive > self.alive else AWAY, dt)
        balls = ankles + np.stack([r @ leg[6] for r, leg in zip(feet, self.legs)])
        planted = np.array(planted, bool)
        self._steps(planted, dt, yaw, balls)
        if stand == 0.0 and self.stand < 1e-3 and self.flight == [None, None]:
            self.stand = self.stand_v = self.alive = self.alive_v = 0.0
            self.mid, self.mid_v = np.zeros(2), np.zeros(2)
            if not self.moved.any():
                self.footing.reset()
                return root, quats
        for k, leg in enumerate(self.legs):
            feet[k] = rot_z(self.moved[k, 2]) @ feet[k]
            balls[k] += [*self.moved[k, :2], self.lift[k]]
            ankles[k] = balls[k] - feet[k] @ leg[6]
        middle = 0.5 * (ankles[0] + ankles[1])[:2] + self.over * ahead - root[:2]
        middle *= stand * min(1.0, SHIFT[1] / max(float(np.linalg.norm(middle)), 1e-9))
        self.mid, self.mid_v = spring(self.mid, self.mid_v, middle, OVER if stand > 0.0 else AWAY, dt)

        hips, q = root[None].copy(), quats[None].copy()
        apart = 0.5 * abs(float((ankles[1] - ankles[0])[:2] @ right))
        hips[0, :2] += self.mid
        level = self.stand * np.array([math.asin(min(max(m[0, 2, 0], -1.0), 1.0))])  # one hip dropped bends its knee:
        q[:, 0] = quat_mul(q[:, 0], _about(1, level))  # they come level, her back as it was, and drop as she leans
        q[:, self.ix["spine"]] = quat_mul(_about(1, -level), q[:, self.ix["spine"]])
        up = self.life.put(np.array([self.time]), np.array([yaw]), hips, q, self.ix, self.alive, min(1.0, apart / SHIFT[1]))
        for k, a in enumerate(up[:, 0]):  # an eased heel comes up over the ball of the foot, the toes stay flat
            eased = feet[k] @ rot_x(-a)
            ankles[k], feet[k] = balls[k] - eased @ self.legs[k][6], eased
            q[0, self.toes[k]] = quat_mul(_about(0, np.array([a])), q[:, self.toes[k]])[0]
        hips[0, 2] += self.stand * (float(tallest(hips, matrices(q[:, 0]), ankles[None], self.legs, self.length)[0]) - root[2])
        return self.footing.solve([hips[0], q[0], balls, quats_from_matrices(feet)], planted & (self.lift == 0.0), dt)

    def _steps(self, planted, dt: float, yaw: float, balls: np.ndarray) -> None:
        """Goes on with the steps she makes standing: `moved` and `lift`. `balls` is where the motion has her feet."""
        through, place = self.life.steps(np.array([self.time]))
        for k, sgn in ((0, -1.0), (1, 1.0)):
            u = float(through[k, 0])
            if not planted[k]:  # the motion lifts it: in the air it goes back to the motion's own place
                self.moved[k] *= math.exp(-SHED * dt)
                self.lift[k] *= math.exp(-2.0 * SHED * dt)
                self.moved[k], self.flight[k] = self.moved[k] * (np.abs(self.moved[k]).max() > 1e-4), None
                continue
            if self.flight[k] is None and 0.0 < u < 0.2 and self.alive > 0.9:  # to its place beside the other foot
                out, ahead, turn = place[k, :, 0]
                to = rot_z(yaw)[:2, :2] @ [sgn * (self.wide + out), ahead] + balls[1 - k, :2] + self.moved[1 - k, :2]
                self.flight[k] = self.moved[k].copy(), np.append(to - balls[k, :2], -sgn * turn)
            if self.flight[k] is not None:
                a, b = self.flight[k]
                self.moved[k], self.lift[k] = a + (u or 1.0) * (b - a), raised(u)
                if u == 0.0:
                    self.flight[k] = None
            elif self.lift[k] > 0.0:  # the motion took it over in the air
                self.lift[k] = self.lift[k] * math.exp(-2.0 * SHED * dt) if self.lift[k] > 1e-4 else 0.0

    def hands(self, quats: np.ndarray) -> np.ndarray:
        q = np.array(quats, float)[None]
        if self.alive > 0.0:
            self.life.hands(np.array([self.time]), q, self.ix, self.alive)
        return q[0]
