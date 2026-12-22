# SPDX-License-Identifier: Apache-2.0

"""The coded walk and idle of the live rig. Feet first, the body follows.

One gait phase drives both feet: the left heel strikes at phase 0, the right at 0.5; each foot stands for 60 % of
the cycle (heel strike, foot flat, heel lift, toe-off) and swings for 40 %. A standing foot is fixed in the world:
its ankle is computed from the ground point it pivots on (heel, then ball), so it cannot slide. A swinging foot
travels from the ball where it lifted to the heel point where it will land, re-aimed each tick at where the body
will be, and frozen onto that point before it lands. The hips are placed from the phase (bob, sway, yaw, drop) and
then lowered just enough that both legs reach their feet; the legs are solved by two-bone IK. When she stands the
phase stops in double support with both feet flat, and an idle layer (breathing, weight shifts, looks) takes over.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from starforge.core.schema import quat_mul
from starforge.live.footik import aim, basis, max_hips_height, quats_from_matrices, rot_pow, rot_x, rot_y, rot_z, smin, two_bone_ik
from starforge.live.rig import Rig

TAU = 2.0 * math.pi
DEG = math.pi / 180.0
CRUISE = 1.0  # m/s, her comfortable walking speed
STANCE = 0.6  # fraction of the cycle a foot stands
REACH = 0.995  # the hips stay low enough that each foot is within this fraction of the leg's length
WIDTH_WALK, WIDTH_STAND = 0.045, 0.065  # ankle distance from her centre line, walking and standing (m)
TOE_OUT = 6.0 * DEG
# foot pitch over a foot's cycle u (0 = heel strike), toes up positive: (u, degrees, slope in degrees per unit u)
PITCH_KNOTS = ((0.0, 14.0, 0.0), (0.12, 0.0, 0.0), (0.32, 0.0, 0.0), (0.60, -32.0, -110.0), (0.70, -38.0, 0.0),
               (0.86, 2.0, 150.0), (1.0, 14.0, 0.0))
# finger curl per segment (degrees): proximal, intermediate, distal
CURL = {"Index": (16.0, 26.0, 14.0), "Middle": (22.0, 32.0, 16.0), "Ring": (27.0, 36.0, 18.0), "Little": (32.0, 38.0, 18.0)}
# the thumb, per segment: folded about the hand's long axis, and laid in against the index
THUMB = {"Metacarpal": (-14.0, 16.0), "Proximal": (-8.0, 10.0), "Distal": (-12.0, 8.0)}
# The resting curl lives: each finger curls in and out by FINGER_BREATH of it, slowly (each on its own period between
# FINGER_PERIODS seconds, seeded), and a hand curls by FINGER_SWING of it more per unit of how far forward its arm
# hangs (the arm's direction, forward share): a dangling hand closes a little as it swings forward and opens going back.
FINGER_BREATH, FINGER_PERIODS, FINGER_SWING = 0.06, (5.0, 9.0), 0.4
NOT_DRIVEN = ("leftEye", "rightEye", "jaw", "upperChest")  # the stage moves the eyes; upperChest stays at rest


def spring(x, v, target, omega: float, dt: float):
    """Exact step of a critically damped spring (works on floats and arrays); returns (x, v)."""
    y = x - target
    j = v + omega * y
    e = math.exp(-omega * dt)
    return target + (y + j * dt) * e, (v - omega * j * dt) * e


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def wrap(a: float) -> float:
    return (a + math.pi) % TAU - math.pi


def pitch_curve(u: float) -> float:
    """Foot pitch (radians, toes up positive) at foot cycle position u in [0, 1): a C1 cubic Hermite through PITCH_KNOTS."""
    for (u0, p0, m0), (u1, p1, m1) in zip(PITCH_KNOTS, PITCH_KNOTS[1:]):
        if u <= u1:
            h = u1 - u0
            t = (u - u0) / h
            t2, t3 = t * t, t * t * t
            return DEG * ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * h * m0 + (3 * t2 - 2 * t3) * p1 + (t3 - t2) * h * m1)
    return DEG * PITCH_KNOTS[-1][1]


@dataclass
class Course:
    """What the controller tells the gait each tick (engine floor coordinates)."""

    pos: np.ndarray  # (2,) her trajectory point
    vel: np.ndarray  # (2,)
    acc: np.ndarray  # (2,)
    yaw: float  # facing, 0 = +Y, positive turns to her left
    yaw_rate: float
    moving: bool  # the controller wants steps
    look_yaw: float  # world yaw her head turns toward
    predict: Callable[[float], tuple[np.ndarray, float]]  # trajectory point and yaw t seconds ahead


@dataclass
class Foot:
    sgn: float  # -1 left, +1 right (the side's x sign)
    heel: np.ndarray  # planted heel ground point (3,)
    ball: np.ndarray  # planted ball ground point (3,)
    yaw: float
    lift_ball: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lift_yaw: float = 0.0
    tgt_heel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tgt_yaw: float = 0.0


def _r2(yaw: float, x: float, y: float) -> np.ndarray:
    """A floor vector (x = her right, y = her front) turned to world for facing `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * x - s * y, s * x + c * y])


class Gait:
    """Feet, hips, spine, head, arms and fingers of the live rig from a Course, one tick at a time."""

    def __init__(self, rig: Rig, seed: int, pos: np.ndarray, yaw: float):
        self.bones = tuple(n for n in rig.names if n not in NOT_DRIVEN)
        sub = rig.subset(self.bones)
        self.parents, self.offsets = sub.parents, sub.offsets
        w = {n: rig.rest_world[rig.index(n)].astype(np.float64) for n in self.bones}
        self.hips_rest_z = float(w["hips"][2])
        self.rng = np.random.default_rng(seed)
        g = self.rng.normal(size=8)  # a small fixed asymmetry: left and right are not mirror copies
        self.legs = {}
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            hip, knee, ankle, toes = (w[side + b] for b in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
            toes_off = toes - ankle
            self.legs[side] = dict(
                sgn=sgn, hip_off=hip - w["hips"], upper=float(np.linalg.norm(knee - hip)), lower=float(np.linalg.norm(ankle - knee)),
                thigh=basis(knee - hip, np.array([0.0, 1.0, 0.0])), shin=basis(ankle - knee, np.array([0.0, 1.0, 0.0])), toes_off=toes_off,
                ball=toes_off, heel=np.array([0.0, -0.6 * toes_off[1], -ankle[2]]),  # pivots: the toe joint, the heel
                tip=np.array([0.0, 0.7 * toes_off[1], -toes[2]]),
                width=1.0 + 0.06 * g[0] * sgn, toe_out=TOE_OUT * (1.0 + 0.25 * g[1] * sgn),
                arm=1.0 + 0.08 * g[2] * sgn, arm_lag=0.04 + 0.01 * g[3] * sgn, elbow=1.0 + 0.1 * g[4] * sgn,
            )
        self.leg_len = self.legs["left"]["upper"] + self.legs["left"]["lower"]
        self.feet = {}
        for side, leg in self.legs.items():
            yaw_f = yaw - leg["sgn"] * leg["toe_out"]
            ankle = np.append(pos + _r2(yaw, leg["sgn"] * WIDTH_STAND * leg["width"], 0.0), -leg["heel"][2])
            heel = ankle + rot_z(yaw_f) @ leg["heel"]
            self.feet[side] = Foot(leg["sgn"], heel, heel + rot_z(yaw_f) @ (leg["ball"] - leg["heel"]), yaw_f)
        fingers = self._finger_matrices()  # her resting curl
        self.body = tuple(n for n in self.bones if n not in fingers)
        self.finger_q = quats_from_matrices(np.stack([fingers[n] for n in self.bones if n in fingers])) if fingers else np.zeros((0, 4))
        names = [n for n in self.bones if n in fingers]
        self.finger_rv = np.array([2.0 * math.atan2(np.linalg.norm(q[:3]), q[3]) * q[:3] / max(np.linalg.norm(q[:3]), 1e-12)
                                   for q in self.finger_q]).reshape(-1, 3)  # the curl as rotation vectors
        self.finger_side = np.array([n.startswith("right") for n in names], dtype=int)  # 0 left, 1 right
        digit = [next(k for k, f in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")) if f in n) + 5 * s
                 for n, s in zip(names, self.finger_side)]
        own = np.random.default_rng([seed, 2])  # (its own draws: the gait's are left as they were)
        periods = own.uniform(*FINGER_PERIODS, 10)  # one per finger of both hands
        phases = own.uniform(0.0, TAU, 10)
        self.finger_wave = (periods[digit], phases[digit])
        # gait state: frozen in mid double support, both feet flat
        self.phase, self.rate, self.rate_v = 0.05, 0.0, 0.0
        self.frozen, self.freeze_at = True, None
        self.step_w, self.step_wv = 0.0, 0.0  # stepping weight (0 standing, 1 stepping)
        self.amp, self.amp_v = 0.0, 0.0  # walk amplitude, speed / CRUISE
        self.look, self.look_v = 0.0, 0.0  # head yaw relative to her facing
        # idle state: seeded events at incommensurate times
        self.t = 0.0
        self.weight, self.weight_v, self.weight_tgt, self.next_shift = 0.0, 0.0, 0.0, 1.5 + 2.0 * self.rng.random()
        self.glance, self.glance_v, self.glance_tgt, self.next_glance = 0.0, 0.0, 0.0, 6.0 + 6.0 * self.rng.random()
        self.noise_ph = self.rng.random(8) * TAU
        self.breath_period = 4.1 + 0.6 * self.rng.random()
        self.contacts = {"left": (True, True), "right": (True, True)}  # (heel planted, ball planted)
        self.swinging = {"left": False, "right": False}

    def _finger_matrices(self) -> dict[str, np.ndarray]:
        out = {}
        for n in self.bones:
            for side, sgn in (("left", -1.0), ("right", 1.0)):
                if not n.startswith(side):
                    continue
                rest = n[len(side):]
                if rest.startswith("Thumb"):
                    fold, lay = THUMB[rest[5:]]
                    out[n] = rot_z(-sgn * DEG * lay) @ rot_x(DEG * fold)
                for finger, curl in CURL.items():
                    for k, part in enumerate(("Proximal", "Intermediate", "Distal")):
                        if rest == finger + part:
                            out[n] = rot_y(sgn * DEG * curl[k])
        return out

    def fingers(self, t: float, forward: tuple[float, float]) -> np.ndarray:
        """The finger rotations (xyzw, in `bones` order) at time `t` (s), each arm hanging `forward` (left, right:
        the forward share of its direction) ahead of her."""
        period, phase = self.finger_wave
        k = 1.0 + FINGER_BREATH * np.sin(TAU * t / period + phase) + FINGER_SWING * np.asarray(forward)[self.finger_side]
        r = self.finger_rv * k[:, None]
        angle = np.linalg.norm(r, axis=1, keepdims=True)
        return np.concatenate([r * np.where(angle > 1e-12, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5), np.cos(0.5 * angle)], axis=1)

    # --- feet -------------------------------------------------------------------------------------------------

    def _foot_u(self, side: str, phase: float) -> float:
        return phase if side == "left" else (phase - 0.5) % 1.0

    def _width(self) -> float:
        a = min(self.amp, 1.0)
        return WIDTH_STAND + (WIDTH_WALK - WIDTH_STAND) * a

    def _stand_error(self, side: str, c: Course) -> bool:
        """Whether a planted foot is too far from where she would stand at her trajectory point and facing."""
        leg, f = self.legs[side], self.feet[side]
        ankle = f.heel[:2] - _r2(f.yaw, 0.0, leg["heel"][1])
        want = c.pos + _r2(c.yaw, leg["sgn"] * self._width() * leg["width"], 0.0)
        return bool(np.linalg.norm(ankle - want) > 0.04 or abs(wrap(f.yaw - (c.yaw - leg["sgn"] * leg["toe_out"]))) > 10.0 * DEG)

    def _target(self, side: str, c: Course, u: float) -> tuple[np.ndarray, float]:
        """Heel landing point and foot yaw: under where she will be a quarter cycle after the landing."""
        leg = self.legs[side]
        t = (1.0 - u) / self.nominal + 0.25 / self.nominal
        p, yaw = c.predict(t)
        yaw_f = yaw - leg["sgn"] * leg["toe_out"]
        ankle = p + _r2(yaw, leg["sgn"] * self._width() * leg["width"], 0.0)
        other = self.feet["right" if side == "left" else "left"]
        o = other.heel[:2] - _r2(other.yaw, 0.0, leg["heel"][1])
        right = _r2(yaw, 1.0, 0.0)
        lateral = float((ankle - o) @ right) * leg["sgn"]
        if lateral < 0.07:  # never cross over or onto the other foot
            ankle = ankle + right * leg["sgn"] * (0.07 - lateral)
        heel = np.append(ankle, 0.0) + rot_z(yaw_f) @ leg["heel"]
        heel[2] = 0.0
        return heel, yaw_f

    def _reach_pitch(self, side: str, hip: np.ndarray) -> float:
        """The least heel lift (foot pitch about the toe joint) that brings the ankle within reach of `hip`."""
        leg, f = self.legs[side], self.feet[side]
        c, s = math.cos(f.yaw), math.sin(f.yaw)
        d = f.ball - hip
        d = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])  # in the foot's yaw frame
        b = leg["ball"]
        reach = REACH * self.leg_len * 0.998
        k = 0.5 * (d @ d + b @ b - 2.0 * d[0] * b[0] - reach * reach)
        a_, b_ = d[1] * b[1] + d[2] * b[2], d[2] * b[1] - d[1] * b[2]
        best = math.atan2(b_, a_)  # the pitch that brings the ankle closest; feasible within acos(..) of it
        ratio = k / math.hypot(a_, b_)
        if ratio <= -1.0:
            return math.pi  # within reach at any pitch
        return -smin(-best - (math.acos(ratio) if ratio < 1.0 else 0.0), 58.0 * DEG, 12.0 * DEG)  # soft limit

    def _foot(self, side: str, u: float, c: Course, scale: float, hip: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Ankle position, foot world rotation, toe bend and swing progress (-1 when standing) of one foot; a standing
        foot past foot-flat lifts its heel further if the leg needs it to reach (`hip`: the hip joint, world)."""
        leg, f = self.legs[side], self.feet[side]
        rho = pitch_curve(u) * scale
        if u < STANCE:
            if u > 0.12:  # phased in after foot-flat
                rho = smin(rho, self._reach_pitch(side, hip) + 1.0 - smoothstep((u - 0.12) / 0.08), 3.0 * DEG)
            r = rot_z(f.yaw) @ rot_x(rho)
            self.contacts[side] = (rho >= 0.0, rho <= 0.0)
            if rho >= 0.0:
                return f.heel - r @ leg["heel"], r, 0.0, -1.0
            return f.ball - r @ leg["ball"], r, -rho, -1.0
        self.contacts[side] = (False, False)
        s = (u - STANCE) / (1.0 - STANCE)
        heel, yaw_t = self._target(side, c, u)
        k = 1.0 - smoothstep((s - 0.5) / 0.35)  # stop re-aiming before the landing
        f.tgt_heel = f.tgt_heel + k * (heel - f.tgt_heel)
        f.tgt_yaw = f.tgt_yaw + k * wrap(yaw_t - f.tgt_yaw)
        sig = smoothstep(s)
        if s < 0.45:  # the heel lift the leg needed at toe-off, let go
            rho = smin(rho, self._reach_pitch(side, hip) + 0.8 * smoothstep(s / 0.45), 3.0 * DEG)
        yaw_f = f.lift_yaw + sig * wrap(f.tgt_yaw - f.lift_yaw)
        r = rot_z(yaw_f) @ rot_x(rho)
        ref = f.lift_ball + sig * (f.tgt_heel - f.lift_ball)
        a = min(self.amp, 1.0)
        ref[2] += (0.045 + 0.03 * a) * math.sin(math.pi * s) ** 2
        ref[:2] += _r2(yaw_f, leg["sgn"] * 0.012 * math.sin(math.pi * s), 0.0)  # pass wide of the standing foot
        ankle = ref - r @ (leg["ball"] + sig * (leg["heel"] - leg["ball"]))
        bend = -rho * (1.0 - smoothstep(s / 0.5))
        low = min(float((r @ leg["heel"])[2]), float((r @ leg["ball"])[2]), float((r @ (leg["toes_off"] + rot_x(bend) @ leg["tip"]))[2]))
        if ankle[2] + low < 0.0:  # never through the floor
            ankle[2] = -low
        return ankle, r, bend, s

    def _land(self, side: str) -> None:
        leg, f = self.legs[side], self.feet[side]
        f.heel, f.yaw = f.tgt_heel.copy(), f.tgt_yaw
        f.ball = f.heel + rot_z(f.yaw) @ (leg["ball"] - leg["heel"])

    def _lift(self, side: str, c: Course) -> None:
        f = self.feet[side]
        f.lift_ball, f.lift_yaw = f.ball.copy(), f.yaw
        f.tgt_heel, f.tgt_yaw = self._target(side, c, STANCE)

    # --- the tick ---------------------------------------------------------------------------------------------

    def _advance(self, dt: float, c: Course) -> None:
        speed = float(np.linalg.norm(c.vel))
        pace = max(speed, 0.5 * abs(c.yaw_rate))  # turning on the spot steps quicker too
        self.nominal = 0.5 * (1.55 + 0.45 * min(pace / CRUISE, 1.25))  # cycles/s; 2 steps/s (120/min) at cruise
        if self.frozen and c.moving:
            self.frozen = False
        if self.frozen:
            return
        if c.moving:
            self.freeze_at = None
        self.rate, self.rate_v = spring(self.rate, self.rate_v, self.nominal, 9.0, dt)
        rate = self.rate
        if self.freeze_at is not None:  # glide into mid double support and stop there
            d = (self.freeze_at - self.phase) % 1.0
            rate = min(rate, 7.0 * d)
            if d < 1e-4:
                self.phase, self.frozen, self.freeze_at, self.rate, self.rate_v = self.freeze_at, True, None, 0.0, 0.0
                return
        old, new = self.phase, self.phase + rate * dt
        for side in ("left", "right"):
            u0 = self._foot_u(side, old)
            u1 = u0 + rate * dt
            if u0 < STANCE <= u1:
                self._lift(side, c)
            if u1 >= 1.0:
                self._land(side)
                if not c.moving and not any(self._stand_error(s, c) for s in self.feet):
                    self.freeze_at = (0.0 if side == "left" else 0.5) + 0.05
        self.phase = new % 1.0

    def _idle(self, dt: float) -> None:
        self.t += dt
        if self.t >= self.next_shift:  # move her weight to the other leg, by a varying amount
            side = -math.copysign(1.0, self.weight_tgt) if self.weight_tgt else (1.0 if self.rng.random() < 0.5 else -1.0)
            self.weight_tgt = side * (0.45 + 0.55 * self.rng.random())
            self.next_shift = self.t + 3.0 + 4.5 * self.rng.random()
        self.weight, self.weight_v = spring(self.weight, self.weight_v, self.weight_tgt, 1.7, dt)
        if self.t >= self.next_glance:  # an occasional bigger look around, then back
            if self.glance_tgt == 0.0:
                self.glance_tgt = (1.0 if self.rng.random() < 0.5 else -1.0) * (0.35 + 0.35 * self.rng.random())
                self.next_glance = self.t + 1.2 + 1.5 * self.rng.random()
            else:
                self.glance_tgt = 0.0
                self.next_glance = self.t + 7.0 + 8.0 * self.rng.random()
        self.glance, self.glance_v = spring(self.glance, self.glance_v, self.glance_tgt, 4.0, dt)

    def _drift(self, i: int, amp: float) -> float:
        """Slow seeded drift from three incommensurate sines."""
        p = self.noise_ph
        return amp * (0.55 * math.sin(TAU * self.t / 7.3 + p[i]) + 0.3 * math.sin(TAU * self.t / 11.9 + p[i + 1])
                      + 0.15 * math.sin(TAU * self.t / 3.7 + p[i + 2]))

    def step(self, dt: float, c: Course) -> tuple[np.ndarray, np.ndarray]:
        """Advance one tick; returns the hips' world position (3,) and the local rotations (J, 4) in `bones` order."""
        self._advance(dt, c)
        self._idle(dt)
        speed = float(np.linalg.norm(c.vel))
        self.step_w, self.step_wv = spring(self.step_w, self.step_wv, 0.0 if self.frozen else 1.0, 6.0, dt)
        self.amp, self.amp_v = spring(self.amp, self.amp_v, min(speed / CRUISE, 1.2), 7.0, dt)
        sw, a = self.step_w, min(self.amp, 1.0)
        rest = 1.0 - sw  # the idle layer's weight
        ph = TAU * self.phase
        scale = sw * (0.3 + 0.7 * a)

        # pelvis: placed from the phase, then (after the feet) lowered until both legs reach
        fwd = _r2(c.yaw, 0.0, 1.0)
        acc_fwd = float(c.acc @ fwd)
        sway = -sw * (0.024 + 0.010 * (1.0 - a)) * math.sin(ph - TAU * 0.05) + rest * 0.028 * self.weight
        bob = sw * a * 0.012 * math.cos(2.0 * ph - TAU * 0.6)
        p_yaw = -sw * a * 7.0 * DEG * math.cos(ph) + rest * self._drift(0, 2.0 * DEG)
        p_roll = sw * (2.0 + 2.5 * a) * DEG * math.sin(ph - TAU * 0.05) - rest * 3.0 * DEG * self.weight
        lean = -(3.0 * DEG * a + 1.5 * DEG * min(max(acc_fwd, -1.5), 1.5))
        turn = -min(max(speed * c.yaw_rate * 0.06, -0.1), 0.1)
        tilt = rot_x(lean) @ rot_y(p_roll + turn)
        hips_rot = rot_z(c.yaw + p_yaw) @ tilt
        hips = np.append(c.pos + _r2(c.yaw, sway, 0.0), self.hips_rest_z - 0.010 - 0.008 * a + bob - rest * 0.006 * self.weight ** 2)
        feet = {}
        for side in ("left", "right"):
            hip = hips + hips_rot @ self.legs[side]["hip_off"]
            feet[side] = self._foot(side, self._foot_u(side, self.phase), c, scale, hip)
            self.swinging[side] = feet[side][3] >= 0.0
        z = hips[2]
        for side, (ankle, _, _, s) in feet.items():
            leg = self.legs[side]
            h = max_hips_height(hips[2], hips + hips_rot @ leg["hip_off"], ankle, self.leg_len, REACH)
            if s >= 0.0:  # a swinging foot lets go of the hips over half its swing and binds again as it comes down
                h += max(hips[2] + 0.03 - h, 0.0) * smoothstep(s / 0.5) * (1.0 - smoothstep((s - 0.4) / 0.35))
            z = smin(z, h, 0.02)
        hips[2] = z

        mats = {"hips": tilt}  # her facing is put on as an exact yaw quaternion below (any angle)
        # legs
        for side, (ankle, foot_rot, bend, s) in feet.items():
            leg = self.legs[side]
            hip = hips + hips_rot @ leg["hip_off"]
            if s >= 0.0:  # a swinging foot out of reach is drawn in softly, so the knee never snaps straight
                v = ankle - hip
                d, near, far = float(np.linalg.norm(v)), 0.96 * self.leg_len, 0.998 * self.leg_len
                if d > near:
                    soft = near + (far - near) * (1.0 - math.exp(-(d - near) / (far - near)))
                    ankle = hip + v * (1.0 + (soft / d - 1.0) * smoothstep(s / 0.15) * (1.0 - smoothstep((s - 0.55) / 0.3)))
            pole = hips_rot[:, 1] + foot_rot[:, 1] * np.array([1.0, 1.0, 0.0])
            knee, ankle_c = two_bone_ik(hip, leg["upper"], leg["lower"], ankle, pole)
            thigh = aim(leg["thigh"], knee - hip, pole)
            shin = aim(leg["shin"], ankle_c - knee, pole)
            mats[side + "UpperLeg"] = hips_rot.T @ thigh
            mats[side + "LowerLeg"] = thigh.T @ shin
            mats[side + "Foot"] = shin.T @ foot_rot
            mats[side + "Toes"] = rot_x(bend)

        # spine counter-rotates the pelvis and keeps the chest upright; breathing in chest and shoulders
        breath = math.sin(TAU * self.t / self.breath_period + self.noise_ph[7])
        mats["spine"] = rot_z(-0.6 * p_yaw) @ rot_y(-0.55 * p_roll) @ rot_x(-0.35 * lean + 0.5 * DEG * breath)
        mats["chest"] = rot_z(-0.7 * p_yaw) @ rot_y(-0.35 * p_roll) @ rot_x(-0.2 * lean + 1.0 * DEG * breath)
        chest = hips_rot @ mats["spine"] @ mats["chest"]
        # head: level, looking where she goes (ahead of the body into a turn), drifting and glancing when idle
        self.look, self.look_v = spring(self.look, self.look_v, min(max(wrap(c.look_yaw - c.yaw), -1.1), 1.1), 6.0, dt)
        h_yaw = c.yaw + self.look + rest * (self._drift(1, 5.0 * DEG) + self.glance)
        h_pitch = -6.0 * DEG * sw * a + rest * self._drift(2, 3.0 * DEG) - 0.4 * DEG * breath
        h_roll = rest * self._drift(3, 2.0 * DEG) + 0.3 * p_roll
        rel = chest.T @ rot_z(h_yaw) @ rot_x(h_pitch) @ rot_y(h_roll)
        mats["neck"] = rot_pow(rel, 0.4)
        mats["head"] = mats["neck"].T @ rel

        # arms down at her sides, swinging opposite the legs with a small lag, the elbow bending more going forward
        forward = {}
        for side, leg in self.legs.items():
            sgn = leg["sgn"]
            sph = ph - TAU * leg["arm_lag"]
            swing = sgn * sw * a * 12.0 * DEG * leg["arm"] * math.cos(sph) - 6.0 * DEG + rest * self._drift(4, 1.5 * DEG)
            fwdness = 0.5 * (1.0 + sgn * math.cos(sph - TAU * 0.05))
            elbow = (10.0 + sw * a * (2.0 + 10.0 * fwdness)) * DEG * leg["elbow"] + 0.5 * DEG * breath
            shrug = 2.0 * DEG - 0.8 * DEG * breath
            mats[side + "Shoulder"] = rot_y(sgn * shrug)
            mats[side + "UpperArm"] = rot_x(swing) @ rot_y(sgn * (72.0 * DEG - shrug))
            forward[side] = math.sin(swing)
            mats[side + "LowerArm"] = rot_z(sgn * elbow)
            mats[side + "Hand"] = rot_z(sgn * 6.0 * DEG) @ rot_y(sgn * 4.0 * DEG)
        q = quats_from_matrices(np.stack([mats[n] for n in self.body]))
        half = 0.5 * (c.yaw + p_yaw)
        q[0] = quat_mul(np.array([0.0, 0.0, math.sin(half), math.cos(half)]), q[0])
        return hips, np.concatenate([q, self.fingers(self.t, (forward["left"], forward["right"]))])
