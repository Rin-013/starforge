# SPDX-License-Identifier: Apache-2.0

"""Her legs re-solved to where her feet are, tick by tick: a walker hands over the hips, the body's rotations (the hips
row world), the ball of each foot and each foot's rotation in the room; the legs are bent by two-bone IK to reach the
feet, the hips sink softly where a held foot leaves a leg short, and the toes bend as the floor asks of the foot.

It keeps what carries over from one tick to the next: how far the hips are lowered and how fast, how long each foot
has been off the floor, how far each foot's toes are bent.
"""

from __future__ import annotations

import math

import numpy as np

from starforge.live.footik import MAX_REACH, max_hips_height, quats_from_matrices, two_bone_ik
from starforge.live.gait import smoothstep, spring
from starforge.live.retarget import between, matrices, toe_bend

AIRBORNE = 0.06  # m: a ball this far over its standing height (past 5 mm) is in the air, and its leg may fall short
RELAX = math.radians(360.0)  # 1/s: how fast bent toes may straighten (a recorded foot's own toes do so at up to this)
SINK = 20.0  # 1/s: how fast the hips give way to a leg that a held foot has left short (a critically damped spring)


class FootLayer:
    """The leg IK, the hips' sink and the toe bend. `legs` holds per side (upper leg, lower leg, foot row, and the rest
    offsets of upper leg, lower leg, foot and toes); `upper` and `lower` are the leg's bone lengths, `floor` the ball's
    standing height, `toes` the toes rows and `tip` the rig's toe tips (None: the toes are left as they come)."""

    def __init__(self, legs: list[tuple], upper: float, lower: float, floor: float, toes: list[int], tip: np.ndarray | None):
        self.legs, self.upper, self.lower, self.floor, self.toes, self.tip = legs, upper, lower, floor, toes, tip
        self.reset()

    def reset(self) -> None:
        self.sink, self.sink_v = 0.0, 0.0  # how far the hips are lowered for a leg out of reach (m), and how fast
        self.air = [0.0, 0.0]  # how long each foot has been off the floor (s)
        self.down, self.rests = [1.0, 1.0], 1.0  # ... and on it; and how much she stands on both (0 to 1)
        self.bend = [0.0, 0.0]  # how far each foot's toes are bent up (radians)

    def solve(self, state: list[np.ndarray], stood: np.ndarray, dt: float, *, walking: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """The hips position and body rotations with the legs solved, from `state` [hips, body rotations, balls of the
        feet (2, 3), foot rotations (2, 4)] and which feet stand (`stood`, left and right)."""
        self.air = [0.0 if stood[s] else self.air[s] + dt for s in (0, 1)]
        self.down = [self.down[s] + dt if stood[s] else 0.0 for s in (0, 1)]

        hips, quats = state[0].copy(), state[1].copy()
        m, feet = matrices(quats), matrices(state[3])
        hips_rot = m[0]
        ankles = [state[2][s] - feet[s] @ self.legs[s][6] for s in (0, 1)]
        # The reel's hips are baked low enough for its own feet. A foot kept where it stood through a change of reel
        # can still leave its leg short at toe-off: the hips then sink toward what the leg needs, softly (a critically
        # damped spring), and until they are there the leg solver lets that foot leave the floor a little early.
        if walking:
            # Leave bend in the loaded knee before toe-off. A few millimetres
            # of missing reach near extension otherwise produce a big angular
            # step. Ease into the reserve and let the pelvis rise more slowly
            # than it lowers, while retaining the capture's vertical motion. A leg
            # that swings may land straight and bends as her weight comes onto it, and
            # once she has come to a stand both may be straight: asked for at once, the
            # bend dropped her hips by centimetres in one frame.
            self.rests += min(max(float(min(self.down) > .25) - self.rests, -dt / .3), dt / .4)
            rests = smoothstep(self.rests)
            reserve = min(max_hips_height(hips[2], hips + hips_rot @ self.legs[s][3], ankles[s], self.upper + self.lower,
                                          MAX_REACH - (1. - rests) * (.009 + .012 * smoothstep(self.down[s] / .2))) for s in (0, 1))
            need = hips[2] - reserve
            ramp = .009
            if -ramp < need < ramp:
                need = (need + ramp) ** 2 / (4 * ramp)
            need = max(0., need)
            omega = 39. if need > self.sink else 12.
            self.sink, self.sink_v = spring(self.sink, self.sink_v, need, omega, dt)
            self.sink = max(self.sink, need - .012)
        else:
            need = max(0.0, *(hips[2] - max_hips_height(hips[2], hips + hips_rot @ self.legs[s][3], ankles[s],
                                                        self.upper + self.lower, MAX_REACH) for s in (0, 1)))
            self.sink_v += (SINK * SINK * (need - self.sink) - 2.0 * SINK * self.sink_v) * dt
            self.sink += self.sink_v * dt
            if self.sink <= 0.0:
                self.sink, self.sink_v = 0.0, 0.0
        hips[2] -= self.sink
        for s, (up, lo, foot, off_up, off_lo, off_foot, _) in enumerate(self.legs):
            hip = hips + hips_rot @ off_up
            r_up = hips_rot @ m[up]
            r_lo = r_up @ m[lo]
            target, v = ankles[s], ankles[s] - hip
            d, near, far = float(np.linalg.norm(v)), 0.96 * (self.upper + self.lower), 0.998 * (self.upper + self.lower)
            if d > near:  # a foot off the floor out of reach is drawn in softly, so the knee never snaps straight
                soft = near + (far - near) * (1.0 - math.exp(-(d - near) / (far - near)))
                off = smoothstep((state[2][s][2] - self.floor - 0.005) / AIRBORNE) * smoothstep(self.air[s] / 0.15)
                target = hip + v * (1.0 + (soft / d - 1.0) * off)
            knee, ankle = two_bone_ik(hip, self.upper, self.lower, target, r_up[:, 1])
            r_up = between(r_up @ (off_lo / self.upper), (knee - hip) / self.upper) @ r_up
            r_lo = between(r_lo @ (off_foot / self.lower), (ankle - knee) / self.lower) @ r_lo
            quats[[up, lo, foot]] = quats_from_matrices(np.stack([hips_rot.T @ r_up, r_up.T @ r_lo, r_lo.T @ feet[s]]))
            if self.tip is not None:  # the toes bend as the floor asks of the foot as it is now, as the retarget bent them,
                # and straighten no faster than RELAX as the foot leaves it
                need = float(toe_bend(feet[s][None], self.tip[s].astype(float), np.array([state[2][s][2] - self.floor]))[0][0])
                self.bend[s] = max(need, self.bend[s] - RELAX * dt)
                quats[self.toes[s]] = [math.sin(0.5 * self.bend[s]), 0.0, 0.0, math.cos(0.5 * self.bend[s])]
        return hips, quats
