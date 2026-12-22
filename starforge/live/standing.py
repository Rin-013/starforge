# SPDX-License-Identifier: Apache-2.0

"""Standing life: her breath, a slow shift of her weight and a slow drift of her head, seeded, put on a body that stands.

Life is what the clip controller puts on its recorded idles. Settle puts the same on any motion that comes to a stand and
is then held still (a generated walk that has stopped, the last pose of a clip): she rises out of the bent knees the
walk left her in and lives, and gives the body back as the motion moves on. It works one frame at a time, from that
frame and the ones before it. The feet are always the motion's own: the hips move over them and the legs are re-solved.
"""

from __future__ import annotations

import math

import numpy as np

from starforge.core.schema import quat_mul
from starforge.live.footik import max_hips_height, quats_from_matrices, smin
from starforge.live.footlayer import FootLayer
from starforge.live.gait import smoothstep, spring
from starforge.live.retarget import matrices
from starforge.live.rig import Rig

# Calm, but large enough to be seen at the close camera.
BREATHS = (12.0, 16.0)  # breaths a minute, chosen between
BREATH = (0.6, 1.4, 4.0)  # degrees at the top of a breath: spine and chest lift, shoulders rise (her neck keeps her head)
SHIFT = (0.03, 0.05, 5.0, 12.0, 1.6)  # her pelvis stands this far off centre on the leg she leans on (m, between),
# moving to the other leg every so many seconds (between), over the last number of seconds
SWAY = ((0.003, 0.13), (0.002, 0.31), (0.0025, 0.19))  # the pelvis's slow drift (m, Hz): across, across, forward
ROLL = math.radians(0.6) / 0.01  # pelvis roll per metre off centre (her free hip drops; her spine turns her chest
FIRST = (1.0, 1.6)  # s after she has come to stand: her first shift to the other leg (between)
LEAN = 0.4  # of that roll back the other way, so her shoulders tilt against her hips as a person's do)
HEAD = ((2.0, 6.1), (1.5, 8.3), (1.2, 10.7))  # her neck's slow drift standing (degrees, period s): turn, nod, tilt

STILL = (0.04, 0.12)  # m/s: hips slower than the first stand, faster than the second travel
QUIET = (2.0, 8.0)  # degrees/s: a trunk and head that turn faster than this have a life of their own
UP, AWAY = 9.0, 13.0  # 1/s: how fast she comes to stand (0.4 s to nine tenths) and how fast she is given back
STRAIGHT = 0.998  # of a leg's length: how straight the leg she stands on comes, a knee bent by about 7 degrees
DROP = 0.4  # share of Life's hip drop in this stand: a dropped hip is most of what bends the free knee, and it showed
CROUCH = (0.05, 0.09)  # m: hips this much lower than she would stand are meant to be, and stay there


def _about(axis: int, a: np.ndarray) -> np.ndarray:
    """xyzw quaternions (n, 4) turning by the angles `a` (n,) about axis 0, 1 or 2."""
    q = np.zeros((len(a), 4))
    q[:, axis], q[:, 3] = np.sin(a / 2), np.cos(a / 2)
    return q


class Life:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng([seed, 1])  # her breath and weight shifts
        self.breath = (60.0 / self.rng.uniform(*BREATHS), self.rng.uniform(0.0, 2.0 * math.pi))
        self.sway = self.rng.uniform(0.0, 2.0 * math.pi, len(SWAY))
        self.head = np.random.default_rng([seed, 3]).uniform(0.0, 2.0 * math.pi, len(HEAD))  # (its own draws)
        self.roll = ROLL
        self.shifts = [(0.0, 0.0)]  # (when, how far off centre to her right, m)

    def lean(self, t: float, side: float) -> None:
        """She comes to stand at `t`: her weight goes to one leg (`side`: -1 left, 1 right) from the middle,
        and soon to the other."""
        self.shifts = [(t, 0.0)] + [(t + after, way * self.rng.uniform(SHIFT[0], SHIFT[1]))
                                    for after, way in ((0.0, side), (self.rng.uniform(*FIRST), -side))]

    def put(self, t: np.ndarray, yaw: np.ndarray, hips: np.ndarray, q: np.ndarray, ix: dict[str, int],
            share: float = 1.0, wide: float = 1.0) -> None:
        """Put it on the frames at times `t` (n,), changed in place: her heading (n,), hips (n, 3) and local rotations
        (n, B, 4), `ix` a bone's row. `share` of it all, her weight shift `wide` times its own. The hips move, so the
        legs have to be re-solved to the feet."""
        while self.shifts[-1][0] < t[-1]:  # her weight goes to the other leg every so often
            when, was = self.shifts[-1]
            side = -math.copysign(1.0, was) if was else (1.0 if self.rng.random() < 0.5 else -1.0)
            self.shifts.append((when + self.rng.uniform(SHIFT[2], SHIFT[3]), side * self.rng.uniform(SHIFT[0], SHIFT[1])))
        while len(self.shifts) > 1 and self.shifts[1][0] + SHIFT[4] <= t[0]:  # a shift over before these frames
            self.shifts.pop(0)
        across = self.shifts[0][1]
        for (_, a), (when, b) in zip(self.shifts, self.shifts[1:]):
            x = np.clip((t - when) / SHIFT[4], 0.0, 1.0)
            across = across + (b - a) * x * x * (3.0 - 2.0 * x)
        drift = [amp * np.sin(2.0 * math.pi * hz * t + ph) for (amp, hz), ph in zip(SWAY, self.sway)]
        across, ahead = share * (wide * across + drift[0] + drift[1]), share * drift[2]
        c, s = np.cos(yaw), np.sin(yaw)
        hips[:, 0] += c * across - s * ahead
        hips[:, 1] += s * across + c * ahead
        breath = share * np.sin(2.0 * math.pi * t / self.breath[0] + self.breath[1])
        spine, chest, shoulder = (math.radians(a) * breath for a in BREATH)
        roll = -self.roll * across
        q[:, 0] = quat_mul(q[:, 0], _about(1, roll))
        turn, nod, tilt = (share * math.radians(a) * np.sin(2.0 * math.pi * t / p + ph) for (a, p), ph in zip(HEAD, self.head))
        neck = quat_mul(quat_mul(_about(2, turn), _about(0, nod - spine - chest)), _about(1, tilt))
        for name, add in (("spine", quat_mul(_about(1, -(1.0 + LEAN) * roll), _about(0, spine))), ("chest", _about(0, chest)),
                          ("neck", neck)):
            q[:, ix[name]] = quat_mul(q[:, ix[name]], add)
        for side, sgn in (("left", -1.0), ("right", 1.0)):  # the shoulder rises, the arm hangs as it hung
            q[:, ix[side + "Shoulder"]] = quat_mul(q[:, ix[side + "Shoulder"]], _about(1, -sgn * shoulder))
            q[:, ix[side + "UpperArm"]] = quat_mul(_about(1, sgn * shoulder), q[:, ix[side + "UpperArm"]])


class Settle:
    """step() takes each frame of a motion on `bones` (local rotations, the hips row world) and gives back hips and
    rotations: the motion's own while it moves, a living stand while it is held still on both feet."""

    def __init__(self, rig: Rig, bones: tuple[str, ...], seed: int = 0):
        live = rig.subset(bones)
        self.ix, off = {n: i for i, n in enumerate(bones)}, live.offsets.astype(float)
        self.legs = [(*k, *off[list(k)]) for k in ([self.ix[side + b] for b in ("UpperLeg", "LowerLeg", "Foot", "Toes")]
                                                  for side in ("left", "right"))]
        self.legs = [(up, lo, foot, *offs) for up, lo, foot, _, *offs in self.legs]
        upper, lower = (float(np.linalg.norm(self.legs[0][k])) for k in (4, 5))
        self.length = upper + lower
        rest = live.rest_world
        self.over = float(rest[0, 1] - rest[self.legs[0][2], 1])  # how far before her ankles her hips stand
        self.trunk = [self.ix[n] for n in ("hips", "spine", "chest", "neck", "head")]
        self.footing = FootLayer(self.legs, upper, lower, float(rest[self.ix["leftToes"], 2]), [], None)
        self.life = Life(seed)
        self.life.roll *= DROP
        self.time, self.was = 0.0, None  # was: the motion's last hips and rotations
        self.pace, self.turning = 0.0, 0.0  # m/s and degrees/s, smoothed
        self.stand, self.stand_v = 0.0, 0.0  # how much she stands (0 to 1)
        self.alive, self.alive_v = 0.0, 0.0  # and how much of Life is on her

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
        low = self._straight(root, m[0], ankles) - root[2]
        still = (np.all(planted) and m[0, 2, 2] > 0.9) * (1.0 - smoothstep((self.pace - STILL[0]) / (STILL[1] - STILL[0])))
        stand = still * (1.0 - smoothstep((low - CROUCH[0]) / (CROUCH[1] - CROUCH[0])))
        alive = stand * (1.0 - smoothstep((self.turning - QUIET[0]) / (QUIET[1] - QUIET[0])))
        middle = 0.5 * (ankles[0] + ankles[1])[:2] + self.over * ahead - root[:2]
        if self.stand == 0.0 and stand > 0.0:  # onto the leg her hips are nearer to
            self.life.lean(self.time, -math.copysign(1.0, middle @ right))
        self.stand, self.stand_v = spring(self.stand, self.stand_v, stand, UP if stand > self.stand else AWAY, dt)
        self.alive, self.alive_v = spring(self.alive, self.alive_v, alive, UP if alive > self.alive else AWAY, dt)
        if stand == 0.0 and self.stand < 1e-3:
            self.stand = self.stand_v = self.alive = self.alive_v = 0.0
            self.footing.reset()
            return root, quats

        hips, q = root[None].copy(), quats[None].copy()
        apart = 0.5 * abs(float((ankles[1] - ankles[0])[:2] @ right))
        hips[0, :2] += self.alive * middle * min(1.0, SHIFT[1] / max(float(np.linalg.norm(middle)), 1e-9))
        level = self.alive * np.array([math.asin(min(max(m[0, 2, 0], -1.0), 1.0))])  # one hip dropped bends its knee:
        q[:, 0] = quat_mul(q[:, 0], _about(1, level))  # they come level, her back as it was, and drop as she leans
        q[:, self.ix["spine"]] = quat_mul(_about(1, -level), q[:, self.ix["spine"]])
        self.life.put(np.array([self.time]), np.array([yaw]), hips, q, self.ix, self.alive, min(1.0, apart / SHIFT[1]))
        hips[0, 2] += self.stand * (self._straight(hips[0], matrices(q[0, 0]), ankles) - root[2])
        balls = np.stack([a + r @ leg[6] for a, r, leg in zip(ankles, feet, self.legs)])
        return self.footing.solve([hips[0], q[0], balls, quats_from_matrices(np.stack(feet))], np.asarray(planted), dt)

    def _straight(self, hips: np.ndarray, turned: np.ndarray, ankles: list[np.ndarray]) -> float:
        """The hips height at which the leg that has further to go is as straight as she stands."""
        return smin(*(max_hips_height(hips[2], hips + turned @ leg[3], a, self.length, STRAIGHT)
                      for leg, a in zip(self.legs, ankles)), 0.004)
