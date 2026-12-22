# SPDX-License-Identifier: Apache-2.0

"""Looser arms for a body that walks or stands.

A generated or captured walk can carry its arms like a coat hanger: held out from the body, the elbows bent at one
angle, the hands fixed, the swing small and behind her. Arms works on such a motion one frame at a time, from that
frame and the ones before it, so it serves a clip (loosen) and a live stream alike:

- the slow part of how an arm is held (out from the body, the bend of the elbow) is taken most of the way to how an
  arm hangs; what the arm does on top of that stays;
- walking, the swing is completed toward what the legs call for: each arm against its own leg, as wide as the step;
- upper arm, forearm, hand and fingers follow as damped springs, each hung from the one before it and slower than it,
  and the body's own speeding up and slowing down pulls at them: they lag, swing through, and settle after a stop;
- the hand droops from its wrist toward the plumb line, its thumb to the front and its palm to the thigh;
- an arm that comes too near her hips or thighs is swung out at the shoulder, its forearm hanging in from the elbow: the
  hand rests at her skirt, which gives a little, but never so far that the hand or its fingers press it into her leg.

An arm that is doing something is left as it came: one whose hand is not hanging under its shoulder, or whose elbow
is bent as no hanging arm's is; and so are both arms of a body that is not upright on its feet at a walking pace.
Only the arm bones (and fingers) are ever written.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from starforge.live.footik import quats_from_matrices, rot_pow, rot_x, rot_y, rot_z
from starforge.live.gait import Gait, smoothstep, spring
from starforge.live.retarget import OUT, Clip, between, clear_angle, matrices
from starforge.live.rig import Rig

DEG = math.pi / 180.0
SIDES = (("left", -1.0), ("right", 1.0))
# how an arm hangs: upper arm and forearm out from the body, and the bend of the elbow (radians)
HANG_OUT, HANG_FORE_OUT, HANG_BEND = 8.0 * DEG, 1.0 * DEG, 14.0 * DEG
MOST = 25.0 * DEG  # the most a carriage is corrected by
TAKEN = 0.75  # how much of the way the carriage and the swing are taken; the rest stays the motion's own
CARRY = 0.8  # s: what an arm does slower than this is how it is held
SWING, AHEAD = 0.7, 4.0 * DEG  # the arm's swing per swing of the legs, and how far before the plumb line it is centred
BEND, BEND_SWING = 18.0 * DEG, 0.5  # walking: the elbow's bend with the arm at the plumb line, and more per arm swing
LEAD = 0.07  # s: how far ahead of the legs the arm is asked, for it comes that much late off its spring
PULL = 0.3  # share of the pull a loose pendulum would feel when the body speeds up or slows down
# damped springs, frequency (1/s) and damping: upper arm, forearm, hand, fingers
UPPER, FORE, HAND, FINGER = (13.0, 0.45), (12.0, 0.45), (9.0, 0.45), (9.0, 0.6)
WRIST = 25.0 * DEG  # the most a hand trails its forearm
DROOP = 0.35  # a loose hand hangs this much of the way from its forearm's line to the plumb line
PALM = 15.0 * DEG  # how far a hanging hand's thumb points in from straight ahead; its forearm takes half of the turn there
WRIST_SIDE = 12.0 * DEG  # and is bent sideways at most this much on the way there
MARGIN = 0.008  # m: how much further than touching an arm keeps from the body, so it need not be pushed suddenly
ELBOW = 0.5  # share of that swing its forearm is turned by; the rest it hangs back in from the elbow
REST = 8.0 * DEG  # how far before the plumb line a hand comes to hang
SET_OFF, STOP = 6.0, 18.0  # 1/s: how fast the swing comes to a walk that begins, and leaves one that ends
THIN = 0.01  # m: how much thinner a finger is than the forearm whose girth keeps the arm off the body
GIVE = 0.03  # m: how far what she wears about the hips gives to an arm that rests on it

EARLY = 0.05  # s: how far ahead it looks for the body


def ring(x, v, target, omega: float, zeta: float, dt: float):
    """Exact step of an underdamped spring; returns (x, v)."""
    k, w = zeta * omega, omega * math.sqrt(1.0 - zeta * zeta)
    y, e, c, s = x - target, math.exp(-k * dt), math.cos(w * dt), math.sin(w * dt)
    j = (v + k * y) / w
    return target + e * (y * c + j * s), e * (v * c - (k * j + w * y) * s)


def _turn(axis: np.ndarray, a: float) -> np.ndarray:
    """The rotation by the angle `a` about the unit vector `axis`."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(a) * k + (1.0 - math.cos(a)) * (k @ k)


def _angles(d: np.ndarray, sgn: float) -> np.ndarray:
    """(forward, out) of a direction in her facing's frame; both 0 = straight down."""
    return np.array([math.atan2(d[1], -d[2]), math.asin(min(max(sgn * d[0], -1.0), 1.0))])


def _direction(a: np.ndarray, sgn: float) -> np.ndarray:
    return np.array([sgn * math.sin(a[1]), math.cos(a[1]) * math.sin(a[0]), -math.cos(a[1]) * math.cos(a[0])])


@dataclass
class _Loose:
    """What is kept of an arm while it is loosened (angles in radians)."""

    held: np.ndarray  # how it is carried: upper arm out, forearm out, elbow bend
    x: np.ndarray | None = None  # upper arm forward, out, forearm forward, out, hand forward, fingers forward
    v: np.ndarray | None = None  # the speeds of their springs
    added: np.ndarray | None = None  # what upper arm and forearm have beside the motion's own; None: begin from `off`
    off: np.ndarray = field(default_factory=lambda: np.zeros(4))  # upper arm and forearm less what came
    own: np.ndarray | None = None  # points of the forearm and hand from the hips, before it was swung out
    turns: list | None = None  # the turns of upper arm and forearm that make up `off`


class Arms:
    """step() takes each frame of a motion on `bones` (local rotations, the hips row world) and gives it back with
    looser arms; reset() before a frame that does not follow the last one."""

    def __init__(self, rig: Rig, bones: tuple[str, ...]):
        self.rig = live = rig.subset(bones)
        self.bones, self.parents, self.off = bones, live.parents, live.offsets.astype(float)
        at = {n: i for i, n in enumerate(bones)}
        self.chest = int(live.parents[at["leftShoulder"] if "leftShoulder" in at else at["leftUpperArm"]])
        self.legs = [(at[s + "UpperLeg"], at[s + "LowerLeg"]) for s, _ in SIDES]
        self.arms = [tuple(at[s + b] for b in ("UpperArm", "LowerArm", "Hand")) for s, _ in SIDES]
        self.need = sorted({k for row in (*self.legs, *self.arms) for k in self._chain(row[-1])})
        self.unit = {k: self.off[k] / np.linalg.norm(self.off[k]) for row in (*self.legs, *self.arms) for k in row[1:]}
        self.stands = float(live.rest_world[0, 2])
        # as far as the knuckles: the hand is stiff to there; a quarter of the forearm where the rig has no fingers
        self.palm = [rig.offsets[rig.index(f"{s}MiddleProximal")].astype(float) if f"{s}MiddleProximal" in rig.names
                     else 0.25 * self.off[h] for (s, _), (_, _, h) in zip(SIDES, self.arms)]
        self.tips = [self._tip(rig, s) if f"{s}MiddleDistal" in rig.names else p for (s, _), p in zip(SIDES, self.palm)]
        self.skin = None if live.hip_skin is None else live.hip_skin - live.rest_world[0]
        if self.skin is not None:
            wide = np.linalg.norm(self.skin[:, :2], axis=1, keepdims=True)
            self.skin = self.skin * np.append(np.maximum(1.0 - GIVE / np.maximum(wide, GIVE), 0.0), np.ones_like(wide), 1)[:, [0, 0, 1]]
        self.reset()

    def _chain(self, k: int) -> list[int]:
        out = []
        while k >= 0:
            out.append(k)
            k = int(self.parents[k])
        return out

    @staticmethod
    def _tip(rig: Rig, side: str) -> np.ndarray:
        """Where the longest finger ends in her resting curl, from the wrist in the hand's frame (palm down)."""
        gait = Gait(rig, 0, np.zeros(2), 0.0)
        curl = dict(zip((n for n in gait.bones if n not in gait.body), matrices(gait.finger_q)))
        tip, turned = np.zeros(3), np.eye(3)
        for name in ("Proximal", "Intermediate", "Distal"):
            off = rig.offsets[rig.index(f"{side}Middle{name}")].astype(float)
            tip, turned = tip + turned @ off, turned @ curl[f"{side}Middle{name}"]
        return tip + turned @ off + [0.0, 0.0, THIN]  # (the last joint is about as long as the one before it)

    def reset(self) -> None:
        self.root = None  # where the hips were; None: no frame yet
        self.vel, self.pull = np.zeros(2), np.zeros(2)
        self.air, self.walk, self.walk_v, self.step_was = 0.0, 0.0, 0.0, 0.0
        self.loose = [None, None]  # per arm: a _Loose; None: the arm is the motion's own
        self.share, self.share_v = np.zeros(2), np.zeros(2)  # how much of an arm is loosened
        self.push, self.push_v = np.zeros(2), np.zeros(2)  # how far it is swung out to clear the body
        self.forward = np.zeros(2)  # how far forward the fingers trail, as Gait.fingers takes it

    def step(self, dt: float, root: np.ndarray, quats: np.ndarray, planted) -> np.ndarray:
        first, root = self.root is None, np.asarray(root, float)
        m, world, pos = matrices(quats), {}, {}
        for k in self.need:
            p = int(self.parents[k])
            world[k] = m[k] if p < 0 else world[p] @ m[k]
            pos[k] = root if p < 0 else pos[p] + world[p] @ self.off[k]
        hips, chest = world[0], world[self.chest]
        faces = rot_z(math.atan2(-chest[0, 1], chest[1, 1])).T  # world to her facing
        ahead = rot_z(math.atan2(-hips[0, 1], hips[1, 1])).T

        # her pace and what pulls at a hanging arm: the slow part of her speed and how it changes
        if not first:
            now = (root[:2] - self.root[:2]) / dt
            was, self.vel = self.vel, self.vel + (now - self.vel) * (1.0 - math.exp(-dt / 0.12))
            self.pull += (np.clip((was - self.vel) / dt, -4.0, 4.0) - self.pull) * (1.0 - math.exp(-dt / 0.06))
        self.root = root
        pace = float(np.linalg.norm(self.vel))
        aim = smoothstep((pace - 0.25) / 0.45)
        self.walk, self.walk_v = spring(self.walk, self.walk_v, aim, SET_OFF if aim > self.walk else STOP, dt)
        thigh = [_angles(ahead @ world[up] @ self.unit[lo], sgn)[0] for (up, lo), (_, sgn) in zip(self.legs, SIDES)]
        apart = 0.5 * (thigh[0] - thigh[1])  # half the angle the left leg is before the right
        step = apart + LEAD * (0.0 if first else (apart - self.step_was) / dt)
        self.step_was = apart
        self.air = 0.0 if np.any(planted) else self.air + dt
        upright = (hips[2, 2] > 0.9 and chest[2, 2] > 0.85 and root[2] > 0.85 * self.stands and pace < 2.0 and self.air < 0.2)
        drawn = PULL * np.arctan((faces[:2, :2] @ self.pull) / 9.81)

        out = np.array(quats, float)
        for a, ((_, sgn), (up, lo, hand)) in enumerate(zip(SIDES, self.arms)):
            came = np.concatenate([_angles(faces @ world[up] @ self.unit[lo], sgn), _angles(faces @ world[lo] @ self.unit[hand], sgn)])
            reach = faces @ (pos[hand] - pos[up])
            lifted = math.acos(min(max(float(-reach[2] / np.linalg.norm(reach)), -1.0), 1.0))
            elbow = math.acos(min(max(float(world[up] @ self.unit[lo] @ (world[lo] @ self.unit[hand])), -1.0), 1.0))
            hangs = upright * min(smoothstep((most - angle / DEG) / 15.0) for angle, most in
                                  ((lifted, 47.0), (elbow, 75.0), (-came[3], 45.0)))
            if first:
                self.share[a] = hangs
            self.share[a], self.share_v[a] = spring(self.share[a], self.share_v[a], hangs, 6.0 if hangs > self.share[a] else 14.0, dt)
            if hangs == 0.0 and self.share[a] < 1e-3:
                self.share[a] = self.share_v[a] = self.push[a] = self.push_v[a] = 0.0
                self.loose[a] = None
                continue

            fresh = self.loose[a] is None
            if fresh:
                self.loose[a] = _Loose(np.append(came[1::2], came[2] - came[0]))
            o = self.loose[a]
            if hangs > 0.0:
                self._swing(o, came, AHEAD + sgn * SWING * step, np.array([drawn[1], sgn * drawn[0]]), dt)
                o.turns = [between(_direction(came[k:k + 2], sgn), _direction(o.x[k:k + 2], sgn)) for k in (0, 2)]
            else:  # the angles of an arm on its way up mean nothing: what was last done to it fades out as the turn it was
                o.added = None
            self.forward[a] = math.sin(o.x[5])

            w = min(self.share[a], 1.0)
            r_up, turn = (faces.T @ rot_pow(r, w) @ faces for r in o.turns)
            r_up, r_lo = r_up @ world[up], turn @ world[lo]
            trail = w * WRIST * math.tanh((o.x[4] - o.x[2]) / WRIST)
            r_hand = rot_x(trail) @ faces @ turn @ world[hand]
            along = r_hand @ self.palm[a] / np.linalg.norm(self.palm[a])
            aside = _angles(along, sgn)[1]
            ahead_of = np.array([0.0, 1.0, 0.0]) - along * along[1]
            thumb = math.atan2(sgn * r_hand[:, 1] @ np.cross(ahead_of, along), r_hand[:, 1] @ ahead_of)
            rolled = w * TAKEN * sgn * min(max(thumb - PALM, -MOST), MOST)
            r_hand = _turn(along, rolled) @ r_hand
            r_lo = _turn(r_lo @ self.unit[hand], 0.5 * rolled) @ r_lo
            r_hand = faces.T @ rot_y(w * sgn * WRIST_SIDE * math.tanh(aside / WRIST_SIDE)) @ r_hand
            if self.skin is not None:
                front = hips[:, 1]
                arm = np.concatenate([np.linspace(r_up @ self.off[lo], r_up @ self.off[lo] + r_lo @ self.off[hand], 8),
                                      r_up @ self.off[lo] + r_lo @ self.off[hand] + np.stack([self.tips[a], self.palm[a]]) @ r_hand.T])
                own = (arm - pos[0] + pos[up]) @ hips  # as the hips see it: where it is and where it is going
                going = own if o.own is None else own + EARLY / dt * (own - o.own)
                o.own = own
                # an arm still before her when she stops comes down beside her skirt, not onto it: it makes way before
                at = (pos[up] - pos[0]) @ hips
                back = (1.0 - self.walk) * max(math.atan2(own[-1, 1] - at[1], at[2] - own[-1, 2]) - REST, 0.0)
                going = (going - at) @ rot_x(-back).T + at
                both = np.concatenate([own, going]) @ hips.T + pos[0] - pos[up]
                if fresh:  # it was clear as it came
                    self.push[a] = min(max(-o.off[1], 0.0), OUT * DEG)
                elbow = np.repeat(both[[0, len(own)]], len(own), axis=0)
                near = w * self._clear(both, elbow, pos[up], root, hips, world, pos, a, front, sgn)
                self.push[a] = near if fresh else self.push[a]
                self.push[a], self.push_v[a] = spring(self.push[a], self.push_v[a], near, 28.0, dt)
                away = _turn(front, -sgn * ELBOW * self.push[a])
                r_up, r_lo, r_hand = _turn(front, -sgn * self.push[a]) @ r_up, away @ r_lo, away @ r_hand
            out[[up, lo, hand]] = quats_from_matrices(np.stack([world[int(self.parents[up])].T @ r_up, r_up.T @ r_lo, r_lo.T @ r_hand]))
        return out

    def _swing(self, o: _Loose, came: np.ndarray, coming: float, drawn: np.ndarray, dt: float) -> None:
        """A tick of a hanging arm's springs, from the angles it `came` with, where the walk calls for it `coming`
        and what pulls at it is `drawn` (forward, out)."""
        o.held += (np.append(came[1::2], came[2] - came[0]) - o.held) * (1.0 - math.exp(-dt / CARRY))
        out, fore_out, bend = np.clip(TAKEN * (np.array([HANG_OUT, HANG_FORE_OUT, HANG_BEND]) - o.held), -MOST, [0.0, MOST, 0.0])
        g, first = TAKEN * self.walk, o.x is None
        if first:
            o.x, o.v = np.zeros(6), np.zeros(6)
        x, v, own = o.x, o.v, (1.0 - g) * came
        # upper arm and forearm: the springs carry what is not the motion's own, so what the arm itself does is not late
        if o.added is None:
            o.added, v[:4] = o.off + came - own, 0.0
        y = o.added
        upper = drawn + [g * coming, g * came[1] + out]
        y[:2], v[:2] = (upper, 0.0) if first else ring(y[:2], v[:2], upper, *UPPER, dt)
        x[:2] = own[:2] + y[:2]
        fore = np.array([x[0] - own[0] + (1.0 - g) * bend + g * (BEND + BEND_SWING * x[0]), g * came[3] + fore_out + drawn[1]])
        y[2:], v[2:4] = (fore, 0.0) if first else ring(y[2:], v[2:4], fore, *FORE, dt)
        y[2] = max(y[2], x[0] + 3.0 * DEG - own[2])  # an elbow does not bend backward
        x[2:4] = own[2:] + y[2:]
        o.off = x[:4] - came
        hung = (1.0 - DROOP) * x[2]
        x[4], v[4] = (hung, 0.0) if first else ring(x[4], v[4], hung, *HAND, dt)
        x[5], v[5] = (x[4], 0.0) if first else ring(x[5], v[5], x[4], *FINGER, dt)

    def _clear(self, arm, elbow, shoulder, root, hips, world, pos, a: int, front, sgn: float) -> float:
        """Radians the arm (points from its shoulder, each hung from its `elbow`) has to swing out to keep clear of her
        hips and of her thigh."""
        wide = self.rig.arm_radius + MARGIN
        skin = root - shoulder + self.skin @ hips.T
        up, lo = self.legs[a]
        thigh = pos[up] - shoulder + np.linspace(0.0, 1.0, 12)[:, None] * (world[up] @ self.off[lo])
        # her fingers may sink into the skirt, not into the leg under it
        upper = np.arange(len(arm)) % (len(arm) // 2) != len(arm) // 2 - 2
        return max(clear_angle(arm[k], body, front, -sgn, radius, self.push[a], elbow[k], ELBOW)
                   for k, body, radius in ((upper, skin, wide), (slice(None), thigh, wide + self.rig.thigh_radius)))


def loosen(clip: Clip, rig: Rig) -> Clip:
    """The clip with looser arms. Where the rig has fingers and the clip none, they are added in her resting curl,
    closing a little as the arm swings forward. A clip in which no arm hangs from a walking or standing body is given
    back as it is."""
    arms, dt = Arms(rig, clip.bones), 1.0 / clip.fps
    quats, forward = clip.quats.copy(), np.zeros((len(clip.quats), 2))
    loose = False
    for t in range(len(quats)):
        new = arms.step(dt, clip.root[t], clip.quats[t], clip.planted[t])
        for a, rows in enumerate(arms.arms):
            if arms.loose[a] is not None:
                quats[t, list(rows)], loose = new[list(rows)], True
        forward[t] = arms.forward
    if not loose:
        return clip
    gait = Gait(rig, 0, np.zeros(2), 0.0)
    fingers = tuple(n for n in gait.bones if n not in gait.body)
    if fingers and not any(n in clip.bones for n in fingers):
        curl = np.stack([gait.fingers(t * dt, forward[t]) for t in range(len(quats))])
        both = clip.bones + fingers
        order = [both.index(n) for n in rig.names if n in both]
        quats = np.concatenate([quats, curl.astype(quats.dtype)], axis=1)[:, order]
        return replace(clip, bones=tuple(both[k] for k in order), quats=quats)
    return replace(clip, quats=quats)
