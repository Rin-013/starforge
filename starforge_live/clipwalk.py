# SPDX-License-Identifier: Apache-2.0

"""Her locomotion from recorded motion: clips of a real walk, turns and idles, laid along the paths she plans.

A clip (retarget.Clip) is cut into a reel: the stretch of frames one action needs, with the walk's middle cycle
repeated as often as the path is long. Every frame has a trajectory frame (where the body is and where it heads,
smoothed); the reel says where each trajectory frame goes in the room, so a straight recorded walk follows a curved
path, and its strides are scaled so the last step lands on the goal. A planted foot stays on the floor point it
landed on (it keeps the room placement of the middle of its stance), and the legs are re-solved by two-bone IK.
Where one reel follows another, what the old one was doing (pose and speed) dies away over the new one.

Commands are the coded controller's: walk_to, go (a named spot, ending on its facing), stop.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starforge_core.schema import quat_inv, quat_mul
from starforge_live.contract import LiveFrame, MotionSource
from starforge_live.footik import MAX_REACH, max_hips_height, quats_from_matrices, rot_z, two_bone_ik
from starforge_live.gait import Gait, smoothstep, wrap
from starforge_live.locomotion import LocomotionController, Planner, load_room
from starforge_live.retarget import Clip, between, joint_positions, matrices, pin, runs, toe_bend
from starforge_live.rig import Rig, load_rig

log = logging.getLogger(__name__)
OMEGA = 10.0  # 1/s: what the last reel left behind dies away as a critically damped spring (gone in half a second)
SHED = 0.25  # s: a foot in the air at a change of reel needs this long to shed what the last reel left it
AIRBORNE = 0.06  # m: a ball this far over its standing height (past 5 mm) is in the air, and its leg may fall short
RELAX = math.radians(360.0)  # 1/s: how fast bent toes may straighten (a recorded foot's own toes do so at up to this)
SEAM = 8  # clip frames over which a jump inside a reel (the walk cycle's loop) is smoothed
SINK = 20.0  # 1/s: how fast the hips give way to a leg that a held foot has left short (a critically damped spring)
TURN_FIRST = math.radians(25.0)  # further off her heading than this, she turns on the spot before walking
FACING_SLACK = math.radians(8.0)  # a facing closer than this is left alone
SETTLED = math.radians(15.0)  # ... and where she has come to stand, one this close: her hips settle some degrees off her way
STRETCH = 1.25  # a turn clip is played turning her at most this much further, or less far, than its own turn
FOOT = math.log(STRETCH)  # one whose first step is the foot her weight is on counts as one turning that much off the turn asked
MIN_WALK = 0.25  # a goal nearer than this is not walked to (m)
APPROACH = (0.5, 0.8, 1.1)  # how far before a spot she may come onto the line of its facing (m), the nearest first
DETOUR = 1.0  # ... and how much longer than the plain way such a way may be (m)
LOOKAHEAD, MAX_BEND, PATH_STEP = 0.4, 1.0 / 0.5, 0.03  # the path she walks: pursuit distance, 1 / turn radius, sampling (m)
CUT = 0.07  # a curve may leave the walkable floor, or cut into the planner's margin round the furniture, by this (m)
LEAD_IN, LEAD_OUT = 0.3, 0.45  # seconds of standing kept before the first step of a clip and after its last
FOLLOW = 0.1  # ... and after a turn's last step when her next step follows at once
JOLT_COST = 1.0  # cutting a walk to a path: a jump between frames of different walking speed costs this much per m/s
# Standing life, put on a recorded idle by the controller's clock (seeded): her breath, and a slow shift of her weight.
# The legs are re-solved to the planted feet as ever. Calm, but large enough to be seen at the close camera.
BREATHS = (12.0, 16.0)  # breaths a minute, chosen between
BREATH = (0.6, 1.4, 4.0)  # degrees at the top of a breath: spine and chest lift, shoulders rise (her neck keeps her head)
SHIFT = (0.03, 0.05, 5.0, 12.0, 1.6)  # her pelvis stands this far off centre on the leg she leans on (m, between),
# moving to the other leg every so many seconds (between), over the last number of seconds
SWAY = ((0.003, 0.13), (0.002, 0.31), (0.0025, 0.19))  # the pelvis's slow drift (m, Hz): across, across, forward
ROLL = math.radians(0.6) / 0.01  # pelvis roll per metre off centre (her free hip drops; her spine turns her chest
LEAN = 0.4  # of that roll back the other way, so her shoulders tilt against her hips as a person's do)
HEAD = ((2.0, 6.1), (1.5, 8.3), (1.2, 10.7))  # her neck's slow drift standing (degrees, period s): turn, nod, tilt


def _yaw_quat(a: np.ndarray | float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.stack([np.zeros_like(a), np.zeros_like(a), np.sin(a / 2), np.cos(a / 2)], axis=-1)


def _about(axis: int, a: np.ndarray) -> np.ndarray:
    """xyzw quaternions (n, 4) turning by the angles `a` (n,) about axis 0, 1 or 2."""
    q = np.zeros((len(a), 4))
    q[:, axis], q[:, 3] = np.sin(a / 2), np.cos(a / 2)
    return q


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Hann-weighted moving average over 2 * width + 1 frames along axis 0 (ends held)."""
    k = np.hanning(2 * width + 3)[1:-1]
    pad = np.concatenate([np.repeat(x[:1], width, 0), x, np.repeat(x[-1:], width, 0)])
    return np.stack([np.convolve(pad[:, i], k / k.sum(), mode="valid") for i in range(x.shape[1])], axis=1)


def _part(q: np.ndarray, share: float) -> np.ndarray:
    """The rotation q (xyzw) made `share` of the way from none."""
    q = q if q[3] >= 0.0 else -q
    half = math.acos(min(float(q[3]), 1.0))
    if half < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.concatenate([q[:3] / math.sin(half) * math.sin(share * half), [math.cos(share * half)]])


def _same_side(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """q with each quaternion's sign chosen to agree with ref's, so the two can be compared and blended plainly."""
    return q * np.where(np.sum(q * ref, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)


@dataclass
class Track:
    """A clip prepared for reels: its feet, and the trajectory frame of every clip frame."""

    clip: Clip
    ball: np.ndarray  # (T, 2, 3) ball of the left and right foot, clip space
    centre: np.ndarray  # (T, 2) the trajectory frame's floor position
    yaw: np.ndarray  # (T,) and heading (0 = +Y, positive to her left)
    dist: np.ndarray  # (T,) distance travelled along the trajectory
    first: int  # the frames worth playing: from just before the first step ...
    last: int  # ... to just after the last
    off: np.ndarray  # (T,) her hips' facing against that heading: a recorded woman turns as she starts and stops

    @staticmethod
    def of(clip: Clip, rig: Rig) -> Track:
        pos = joint_positions(clip, rig)
        ball = pos[:, [clip.bones.index("leftToes"), clip.bones.index("rightToes")]]
        half = int(round(0.55 * clip.fps))
        centre = _smooth(clip.root[:, :2].astype(float), half)
        step = np.diff(centre, axis=0, prepend=centre[:1])
        dist = np.cumsum(np.linalg.norm(step, axis=1))
        front = matrices(clip.quats[:, 0])[:, :, 1]
        hips = np.unwrap(np.arctan2(-front[:, 0], front[:, 1]))
        if np.linalg.norm(centre - centre[0], axis=1).max() > 1.0:  # she travels (the take leads further than a
            # metre from where it begins; a long standing take covers more than that in all, shuffling about): the
            # frame heads where she goes at her pace. Standing frames take the nearest such heading, and so do the
            # frames in which she gains or sheds her pace: a recorded body settles sideways over its last slow
            # steps, which is no change of heading.
            pace = np.linalg.norm(step, axis=1) * clip.fps
            moving = np.flatnonzero(pace > max(0.25, 0.7 * np.percentile(pace, 90)))
            heading = np.unwrap(np.arctan2(-step[moving, 0], step[moving, 1]))
            yaw = _smooth(np.interp(np.arange(len(dist)), moving, heading)[:, None], half)[:, 0]
            yaw += 2.0 * math.pi * round(float(hips[0] - yaw[0]) / (2.0 * math.pi))
        else:  # she stays: the frame faces where her hips face
            yaw = _smooth(hips[:, None], half)[:, 0]
        stepping = np.flatnonzero(~clip.planted.all(axis=1))
        first, last = (stepping[0], stepping[-1]) if len(stepping) else (0, len(dist) - 1)
        return Track(clip, ball, centre, yaw, dist, max(int(first - LEAD_IN * clip.fps), 0),
                     min(int(last + LEAD_OUT * clip.fps), len(dist) - 1), hips - yaw)

    def first_up(self) -> int:
        """The foot (0 left, 1 right) that lifts first in the frames worth playing."""
        up = ~self.clip.planted[self.first:self.last + 1]
        return int(np.argmin([np.argmax(up[:, s]) if up[:, s].any() else len(up) for s in (0, 1)]))

    def landings(self) -> list[int]:
        """The frames at which the left foot lands: the walk may be cut from any one of them to any other."""
        return [a for a, _ in runs(self.clip.planted[:, 0]) if self.first < a < self.last]

    def cycle(self) -> tuple[int, int]:
        """Frames [a, b) of one full walk cycle from the steady middle: two landings of the left foot."""
        landings = self.landings()
        mid = 0.5 * (self.dist[self.first] + self.dist[self.last])
        k = int(np.argmin([abs(0.5 * (self.dist[a] + self.dist[b]) - mid) for a, b in zip(landings, landings[1:])]))
        return landings[k], landings[k + 1]


def spliced(parts: list[tuple[Clip, int, int]], rig: Rig) -> Clip:
    """One clip from stretches [a, b) of several takes of one performer (the start of one, the walk of another, the
    stop of a third). Each stretch is moved rigidly so that its trajectory continues the frame the stretch before
    led to, and what still differs there is faded over SEAM frames. Cut the takes at the same moment of the stride
    (Track.landings())."""
    out, led = {k: [] for k in ("root", "quats", "planted", "lift")}, None
    for clip, a, b in parts:
        track = Track.of(clip, rig)
        end = min(b + 1, len(track.yaw))  # with the frame this stretch leads to, where the take has it
        turn = 0.0 if led is None else led[3] - track.yaw[a]
        r2 = rot_z(turn)[:2, :2]
        shift = np.zeros(2) if led is None else led[2] - r2 @ track.centre[a]
        root = np.concatenate([clip.root[a:end, :2] @ r2.T + shift, clip.root[a:end, 2:]], axis=1).astype(float)
        quats = clip.quats[a:end].astype(float).copy()
        quats[:, 0] = quat_mul(_yaw_quat(turn), quats[:, 0])
        if led is not None:
            quats *= np.where(np.sum(quats[0] * led[1], axis=-1) < 0.0, -1.0, 1.0)[None, :, None]
            w = np.array([1.0 - smoothstep(k / SEAM) for k in range(min(SEAM, len(root)))])[:, None]
            root[:len(w)] += w * (led[0] - root[0])
            q = quats[:len(w)]
            quats[:len(w)] = q + w[:, None] * (_same_side(quat_mul(quat_mul(led[1], quat_inv(quats[0]))[None], q), q) - q)
        led = (root[-1], quats[-1], r2 @ track.centre[end - 1] + shift, track.yaw[end - 1] + turn) if end > b else None
        out["root"].append(root[:b - a])
        out["quats"].append(quats[:b - a])
        out["planted"].append(clip.planted[a:b])
        out["lift"].append(np.zeros((b - a, 2)) if clip.lift is None else clip.lift[a:b])
    first = parts[0][0]
    quats = np.concatenate(out["quats"])
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    return Clip(first.bones, first.fps, np.concatenate(out["root"]).astype(first.root.dtype), quats.astype(first.quats.dtype),
                np.concatenate(out["planted"]), np.concatenate(out["lift"]))


class Reel:
    """Frames of a track in playing order (a list of [a, b) blocks), placed in the room.

    Inside the reel everything lives in one unrolled clip space: each block is moved rigidly so that its first
    trajectory frame continues the block before, and what still differs at such a jump is faded over SEAM frames.
    `to_pos` and `to_yaw` give every unrolled trajectory frame its place in the room; `stride` scales distances
    along the heading.
    """

    def __init__(self, track: Track, blocks: list[tuple[int, int]], rig_floor: float):
        clip = track.clip
        parts = {k: [] for k in ("quats", "root", "ball", "centre", "yaw", "dist", "planted", "lift", "off")}
        turn, shift, travelled = 0.0, np.zeros(2), -track.dist[blocks[0][0]]
        jumps, prev = [], None
        self.starts = []  # reel index where each block starts
        for a, b in blocks:
            if prev is not None and prev != a:  # line this block's first frame up with the frame the last one led to
                was_yaw, was_at = turn + track.yaw[prev], rot_z(turn)[:2, :2] @ track.centre[prev] + shift
                turn = was_yaw - track.yaw[a]
                shift = was_at - rot_z(turn)[:2, :2] @ track.centre[a]
                travelled += track.dist[prev] - track.dist[a]
                jumps.append((sum(len(p) for p in parts["yaw"]), prev, a, was_yaw - track.yaw[prev]))
            self.starts.append(sum(len(p) for p in parts["yaw"]))
            r2, r3 = rot_z(turn)[:2, :2], rot_z(turn)
            quats = clip.quats[a:b].astype(float).copy()
            quats[:, 0] = quat_mul(_yaw_quat(turn), quats[:, 0])
            parts["quats"].append(quats)
            parts["root"].append(np.concatenate([clip.root[a:b, :2] @ r2.T + shift, clip.root[a:b, 2:]], axis=1))
            parts["ball"].append(track.ball[a:b] @ r3.T + [*shift, 0.0])
            parts["centre"].append(track.centre[a:b] @ r2.T + shift)
            parts["yaw"].append(track.yaw[a:b] + turn)
            parts["dist"].append(track.dist[a:b] + travelled)
            parts["planted"].append(clip.planted[a:b])
            parts["lift"].append(np.zeros((b - a, 2)) if clip.lift is None else clip.lift[a:b])
            parts["off"].append(track.off[a:b])
            prev = b
        self.fps = clip.fps
        self.quats, self.root, ball, self.centre, self.yaw, self.dist, self.planted, lift, self.off = (
            np.concatenate(parts[k]) for k in parts)
        n = len(self.yaw)
        for at, cont, new, turn_before in jumps:  # what the last block led to, minus what this one starts with
            w = np.array([1.0 - smoothstep(k / SEAM) for k in range(min(SEAM, n - at))])[:, None]
            led = clip.quats[cont].astype(float)
            led[0] = quat_mul(_yaw_quat(turn_before), led[0])
            q = self.quats[at:at + len(w)]
            target = _same_side(quat_mul(quat_mul(led, quat_inv(self.quats[at]))[None], q), q)
            self.quats[at:at + len(w)] = q + w[:, None] * (target - q)
            lead_xy = rot_z(turn_before)[:2, :2] @ (clip.root[cont, :2] - track.centre[cont]) + self.centre[at]
            self.root[at:at + len(w)] += w * (np.array([*lead_xy, clip.root[cont, 2]]) - self.root[at])
            lead_ball = (track.ball[cont] - [*track.centre[cont], 0.0]) @ rot_z(turn_before).T + [*self.centre[at], 0.0]
            ball[at:at + len(w)] += w[:, None] * (lead_ball - ball[at])
        self.quats /= np.linalg.norm(self.quats, axis=-1, keepdims=True)
        self.ball = np.stack([ball[:, s] + pin(ball[:, s], self.planted[:, s], rig_floor, lift[:, s]) for s in (0, 1)], axis=1)
        self.stances = [runs(self.planted[:, s]) for s in (0, 1)]
        self.tau = np.stack([self._stance_times(len(self.yaw), self.stances[s]) for s in (0, 1)], axis=1)
        self.to_pos, self.to_yaw, self.stride = self.centre.copy(), self.yaw.copy(), 1.0
        self.splices: list[int] = []  # reel indices where a walk may be cut short or redirected
        self.end = n - 1.0  # the reel index at which what follows takes over

    def flight(self, side: int, held: bool) -> tuple[float, float] | None:
        """The first stretch of the reel in which a foot is in the air, as (lift, landing) reel times; for a foot
        `held` on the floor at the reel's start, the stretch after that stance. None if it does not land again."""
        stances = self.stances[side]
        standing = bool(stances) and stances[0][0] == 0
        if standing and not held:
            return None
        after = stances[1:] if standing else stances
        return (float(stances[0][1]) if standing else 0.0, float(after[0][0])) if after else None

    def bake(self, legs: list[tuple], leg_length: float) -> None:
        """Place every frame in the room, once to_pos, to_yaw and stride are set: hips, body rotations, the ball and
        the rotation of each foot. The hips are lowered where a leg would have to stretch past MAX_REACH, spread over
        the neighbouring frames so nothing kinks."""
        n = len(self.yaw)
        idx = np.arange(n, dtype=float)

        def to_room(p: np.ndarray, when: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px, py, yaw, cx, cy, clip_yaw = (np.interp(when, idx, v) for v in (
                self.to_pos[:, 0], self.to_pos[:, 1], self.to_yaw, self.centre[:, 0], self.centre[:, 1], self.yaw))
            c, s = np.cos(clip_yaw), np.sin(clip_yaw)
            dx, dy = p[:, 0] - cx, p[:, 1] - cy
            across, along = c * dx + s * dy, (c * dy - s * dx) * self.stride
            c, s = np.cos(yaw), np.sin(yaw)
            return np.stack([px + c * across - s * along, py + s * across + c * along, p[:, 2]], axis=1), yaw - clip_yaw

        self.hips, turn = to_room(self.root, idx)
        self.body = self.quats.copy()
        self.body[:, 0] = quat_mul(_yaw_quat(turn), self.body[:, 0])
        m = matrices(self.body)
        self.balls, feet, drop = np.empty((n, 2, 3)), np.empty((n, 2, 3, 3)), np.zeros(n)
        for s, (up, lo, foot, *_) in enumerate(legs):
            self.balls[:, s], foot_turn = to_room(self.ball[:, s], self.tau[:, s])
            twist = np.zeros((n, 3, 3))
            twist[:, 0, 0] = twist[:, 1, 1] = np.cos(foot_turn - turn)
            twist[:, 1, 0] = np.sin(foot_turn - turn)
            twist[:, 0, 1], twist[:, 2, 2] = -twist[:, 1, 0], 1.0
            feet[:, s] = twist @ m[:, 0] @ m[:, up] @ m[:, lo] @ m[:, foot]
        # a recorded foot may pivot on the floor while it stands (its ball held, its heel swung round): it stands in
        # one direction and turns in the air (_planned), never faster than the recorded feet turn there
        across = feet[:, :, :, 0]  # the foot's own across axis: level however far the foot rolls onto its toe
        heading = np.unwrap(np.arctan2(across[..., 1], across[..., 0]), axis=0)
        air = ~(self.planted[1:] & self.planted[:-1])  # frame steps in which a foot leaves, swings or lands
        spin = float(np.abs(np.diff(heading, axis=0))[air].max()) if air.any() else 0.0
        for s, (_, _, _, off_up, _, _, off_toes) in enumerate(legs):
            feet[:, s] = matrices(_about(2, self._planned(heading[:, s], self.stances[s], spin) - heading[:, s])) @ feet[:, s]
            leg = self.hips + m[:, 0] @ off_up - (self.balls[:, s] - feet[:, s] @ off_toes)  # ankle to hip joint
            room = np.sqrt(np.maximum((MAX_REACH * leg_length) ** 2 - leg[:, 0] ** 2 - leg[:, 1] ** 2, 0.0))
            drop = np.maximum(drop, leg[:, 2] - room)
        if drop.max() > 0.0:
            drop = np.lib.stride_tricks.sliding_window_view(np.pad(drop, 4, mode="edge"), 9).max(axis=1)
            self.hips[:, 2] -= _smooth(drop[:, None], 4)[:, 0]
        self.feet = quats_from_matrices(feet)
        for q in (self.body, self.feet):  # neighbours on one side, so frames blend plainly
            flip = np.sum(q[1:] * q[:-1], axis=-1) < 0.0
            q[1:] *= np.where(np.cumsum(flip, axis=0) % 2 == 1, -1.0, 1.0)[..., None]

    def pose(self, at: float) -> list[np.ndarray]:
        """Reel time `at` in the room: [hips position, body rotations (the hips row is world), the ball of each foot,
        each foot's world rotation]. The body, and a foot that is in the air, go through their frames on a smooth curve
        (Catmull-Rom), so their speed has no kink at every clip frame; a foot that stands goes straight from frame to
        frame, so it stays put."""
        n = len(self.yaw)
        i = min(int(at), n - 2)
        a = at - i
        four = [max(i - 1, 0), i, i + 1, min(i + 2, n - 1)]
        w = 0.5 * np.array([-a + 2 * a * a - a ** 3, 2 - 5 * a * a + 3 * a ** 3, a + 4 * a * a - 3 * a ** 3, -a * a + a ** 3])
        out = [np.tensordot(w, v[four], 1) for v in (self.hips, self.body)]
        stands = self.planted[i] & self.planted[i + 1]
        out += [np.where(stands[:, None], v[i] + a * (v[i + 1] - v[i]), np.tensordot(w, v[four], 1)) for v in (self.balls, self.feet)]
        out[1] /= np.linalg.norm(out[1], axis=-1, keepdims=True)
        out[3] /= np.linalg.norm(out[3], axis=-1, keepdims=True)
        return out

    @staticmethod
    def _stance_times(n: int, stances: list[tuple[int, int]]) -> np.ndarray:
        """For every frame, the reel time whose room placement its foot uses: the middle of the stance it stands in,
        easing from one stance's to the next while it swings."""
        mids = [(a, b, 0.5 * (a + b)) for a, b in stances]
        if not mids:
            return np.arange(n, dtype=float)
        tau = np.empty(n)
        tau[:mids[0][0]] = np.linspace(0.0, mids[0][2], mids[0][0], endpoint=False)
        for (a, b, m), nxt in zip(mids, mids[1:] + [None]):
            tau[a:b + 1] = m
            if nxt is None:
                tau[b + 1:] = m
            else:
                gap = nxt[0] - b
                tau[b + 1:nxt[0]] = [m + (nxt[2] - m) * smoothstep(k / gap) for k in range(1, gap)]
        return tau

    @staticmethod
    def _planned(heading: np.ndarray, stances: list[tuple[int, int]], spin: float) -> np.ndarray:
        """A foot's heading (radians, by frame) as played: in each stance the one direction the recorded foot has
        halfway through it; between two, turning from the one to the next as the recorded foot turns in that flight
        (its share of its own turning there, frame by frame: the performer's timing), and never faster than `spin` a
        frame, or than the least speed that makes its whole change where its flights together are too short for it at
        `spin` (it must not stand on turned off her). A change its flight is too short for is landed short of and
        finished on the foot's next flight (or, where none follows, begun on an earlier one). Any swing of the recorded
        foot out and back within a flight rides on top, as recorded. Before the first stance and after the last, as
        recorded."""
        if not stances:
            return heading
        out = heading.copy()
        want = np.array([heading[(a + b) // 2] for a, b in stances])
        shares = []
        for (_, b), (a, _) in zip(stances, stances[1:]):
            arc = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(heading[b:a + 1])))])
            shares.append(arc / arc[-1] if arc[-1] > 1e-9 else np.linspace(0.0, 1.0, a - b + 1))
        steps = np.array([1.0 / np.diff(share).max() for share in shares])  # how far each flight turns at 1 a frame
        turns = np.diff(want)

        def plan(speed: float) -> tuple[np.ndarray, float]:  # each flight's turn at that speed, and what is left over
            room, made, carry = speed * steps, np.zeros(len(steps)), 0.0
            for k, turn in enumerate(turns):
                made[k] = np.clip(turn + carry, -room[k], room[k])
                carry += turn - made[k]
            for k in reversed(range(len(steps))):
                more = np.clip(carry, -room[k] - made[k], room[k] - made[k])
                made[k], carry = made[k] + more, carry - more
            return made, carry

        made, carry = plan(spin)
        if abs(carry) > 1e-6:  # the least speed that makes the whole change (at the fastest, each flight its own)
            slow, fast = spin, float(np.max(np.abs(turns) / steps))
            for _ in range(40):
                slow, fast = ((slow + fast) / 2, fast) if abs(plan((slow + fast) / 2)[1]) > 1e-6 else (slow, (slow + fast) / 2)
            made = plan(fast)[0]
        held = want[0] + np.concatenate([[0.0], np.cumsum(made)])
        out[:stances[0][0]] += held[0] - heading[stances[0][0]]
        for k, (a, b) in enumerate(stances):
            out[a:b + 1] = held[k]
            if k < len(steps):  # the recorded foot's own swing out and back in the air (its turn less its net) is kept
                c = stances[k + 1][0]
                out[b:c + 1] = held[k] + made[k] * shares[k] + heading[b:c + 1] - heading[b] - (heading[c] - heading[b]) * shares[k]
        out[stances[-1][1] + 1:] += held[-1] - heading[stances[-1][1]]
        return out

    def place(self, at: float):
        """The room placement of reel time `at`: (position 2, yaw, clip-space centre 2, clip-space yaw)."""
        i = min(int(at), len(self.yaw) - 2)
        a = at - i
        return (self.to_pos[i] + a * (self.to_pos[i + 1] - self.to_pos[i]), self.to_yaw[i] + a * (self.to_yaw[i + 1] - self.to_yaw[i]),
                self.centre[i] + a * (self.centre[i + 1] - self.centre[i]), self.yaw[i] + a * (self.yaw[i + 1] - self.yaw[i]))


def path_curve(points: list[np.ndarray], yaw: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """A walkable curve along the waypoints that leaves along `yaw`: positions (K, 2), headings (K,), and whether it
    arrives (a last waypoint too near and too far off her heading cannot be curved into)."""
    pts = np.array(points, dtype=float)
    seg = np.diff(pts, axis=0)
    ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    pos, out, yaws, done = pts[0].copy(), [pts[0].copy()], [yaw], 0.0
    for _ in range(int(3.0 * cum[-1] / PATH_STEP) + 100):
        if float(np.linalg.norm(pts[-1] - pos)) < PATH_STEP or len(pts) < 2:
            break
        t = np.clip(np.sum((pos - pts[:-1]) * seg, axis=1) / (ln * ln), 0.0, 1.0)
        s = cum[:-1] + t * ln  # how far along the waypoints she is: the nearest point, never back
        gap = np.linalg.norm(pts[:-1] + t[:, None] * seg - pos, axis=1) + np.where(s < done - 1e-9, 1e9, 0.0)
        done = float(s[int(np.argmin(gap))])
        ahead = min(done + LOOKAHEAD, cum[-1])
        k = min(int(np.searchsorted(cum, ahead, side="right")) - 1, len(ln) - 1)
        to = pts[k] + seg[k] * ((ahead - cum[k]) / ln[k]) - pos
        yaw += min(max(wrap(math.atan2(-to[0], to[1]) - yaw), -MAX_BEND * PATH_STEP), MAX_BEND * PATH_STEP)
        pos = pos + PATH_STEP * np.array([-math.sin(yaw), math.cos(yaw)])
        out.append(pos.copy())
        yaws.append(yaw)
    arrived = float(np.linalg.norm(pts[-1] - pos)) < 2.0 * PATH_STEP
    out.append(pts[-1].copy())
    yaws.append(yaws[-1])
    return np.array(out), np.array(yaws), arrived


class ClipController:
    """MotionSource: she idles, turns and walks by playing clips; `clips` holds "walk" (stand, walk, stand),
    any number of "turn_left...", "turn_right..." (a turn on the spot each; the one whose own turn is nearest the turn
    she has to make is played) and of "idle..." clips."""

    def __init__(self, rig: Rig, room: dict, clips: dict[str, Clip], seed: int = 0):
        self.planner = Planner(room)
        self.spots = room["spots"]
        mid = 0.5 * (self.planner.lo + self.planner.hi)
        self.pos = mid if self.planner.free_point(mid) else self.planner.center(*self.planner._cell(mid))
        self.yaw = 0.0
        gait = Gait(rig, seed, self.pos, self.yaw)  # for its fingers
        body = next(iter(clips.values())).bones
        self.bones = body + tuple(b for b in gait.bones if b not in gait.body)
        self.gait = gait
        self.arm_rows = [body.index(n) for n in ("leftShoulder", "leftUpperArm", "rightShoulder", "rightUpperArm")]
        self.tracks = {name: Track.of(c, rig) for name, c in clips.items()}
        self.idles = sorted(n for n in clips if n.startswith("idle"))
        self.rng = np.random.default_rng(seed)
        self.idle = None  # the idle take played last
        life = np.random.default_rng([seed, 1])  # her breath and weight shifts
        self.breath = (60.0 / life.uniform(*BREATHS), life.uniform(0.0, 2.0 * math.pi))
        self.sway = life.uniform(0.0, 2.0 * math.pi, len(SWAY))
        self.head = np.random.default_rng([seed, 3]).uniform(0.0, 2.0 * math.pi, len(HEAD))  # (its own draws)
        self.shifts, self.life = [(0.0, 0.0)], life  # (when, how far off centre to her right, m)
        self.body_ix = {n: body.index(n) for n in body}
        live = rig.subset(body)
        self.legs = []
        for side in ("left", "right"):
            up, lo, foot, toes = (body.index(side + b) for b in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
            self.legs.append((up, lo, foot, live.offsets[up].astype(float), live.offsets[lo].astype(float),
                              live.offsets[foot].astype(float), live.offsets[toes].astype(float)))
        self.upper, self.lower = float(np.linalg.norm(self.legs[0][4])), float(np.linalg.norm(self.legs[0][5]))
        self.floor = float(live.rest_world[body.index("leftToes"), 2])
        self.toes, self.tip = [body.index(side + "Toes") for side in ("left", "right")], rig.toe_tip
        self.home = self.pos.copy()
        self.time = 0.0
        self._begin()

    def _begin(self) -> None:
        """She stands where she starts with nothing asked of her: how she begins, and where a reset puts her back."""
        self.pos, self.yaw = self.home.copy(), 0.0
        self.goal: tuple[np.ndarray, float | None] | None = None  # where she was last told to go, and the facing there
        self.halt = False
        self.fresh = False  # a command arrived that the reel in play does not know about
        self.reel, self.at, self.kind, self.cut = None, 0.0, "idle", False
        # the last two frames before the legs were solved: [hips, body rotations, balls of the feet, foot rotations]
        self.last, self.prev, self.stood = None, None, np.array([True, True])
        self.fade, self.fade_t = None, 0.0  # what the last reel left behind, and the seconds since
        self.sink, self.sink_v = 0.0, 0.0  # how far the hips are lowered for a leg out of reach (m), and how fast
        self.air = [0.0, 0.0]  # how long each foot has been off the floor (s)
        self.bend = [0.0, 0.0]  # how far each foot's toes are bent up (radians)
        self._play("idle", self._alive(self._standing(self.tracks[self._next_idle()])))

    # --- reels ------------------------------------------------------------------------------------------------

    def _next_idle(self) -> str:
        """An idle take at random, never the one played last where the set holds another."""
        names = [n for n in self.idles if n != self.idle] or self.idles
        self.idle = names[int(self.rng.integers(len(names)))]
        return self.idle

    def _alive(self, reel: Reel) -> Reel:
        """An idle reel with her breath, weight shift and a slow drift of her head put on it, by the controller's clock,
        so that one idle reel goes on where the last left off. The hips move, the feet stay: _frame re-solves the legs to them."""
        t = self.time + np.arange(len(reel.yaw)) / reel.fps
        while self.shifts[-1][0] < t[-1]:  # her weight goes to the other leg every so often
            when, was = self.shifts[-1]
            side = -math.copysign(1.0, was) if was else (1.0 if self.life.random() < 0.5 else -1.0)
            self.shifts.append((when + self.life.uniform(SHIFT[2], SHIFT[3]), side * self.life.uniform(SHIFT[0], SHIFT[1])))
        while len(self.shifts) > 1 and self.shifts[1][0] + SHIFT[4] <= t[0]:  # a shift over before this reel
            self.shifts.pop(0)
        across = self.shifts[0][1]
        for (_, a), (when, b) in zip(self.shifts, self.shifts[1:]):
            x = np.clip((t - when) / SHIFT[4], 0.0, 1.0)
            across = across + (b - a) * x * x * (3.0 - 2.0 * x)
        drift = [amp * np.sin(2.0 * math.pi * hz * t + ph) for (amp, hz), ph in zip(SWAY, self.sway)]
        across, ahead = across + drift[0] + drift[1], drift[2]
        c, s = np.cos(reel.to_yaw), np.sin(reel.to_yaw)
        reel.hips[:, 0] += c * across - s * ahead
        reel.hips[:, 1] += s * across + c * ahead
        breath = np.sin(2.0 * math.pi * t / self.breath[0] + self.breath[1])
        spine, chest, shoulder = (math.radians(a) * breath for a in BREATH)
        roll = -ROLL * across
        q, ix = reel.body, self.body_ix
        q[:, 0] = quat_mul(q[:, 0], _about(1, roll))
        turn, nod, tilt = (math.radians(a) * np.sin(2.0 * math.pi * t / p + ph) for (a, p), ph in zip(HEAD, self.head))
        neck = quat_mul(quat_mul(_about(2, turn), _about(0, nod - spine - chest)), _about(1, tilt))
        for name, add in (("spine", quat_mul(_about(1, -(1.0 + LEAN) * roll), _about(0, spine))), ("chest", _about(0, chest)),
                          ("neck", neck)):
            q[:, ix[name]] = quat_mul(q[:, ix[name]], add)
        for side, sgn in (("left", -1.0), ("right", 1.0)):  # the shoulder rises, the arm hangs as it hung
            q[:, ix[side + "Shoulder"]] = quat_mul(q[:, ix[side + "Shoulder"]], _about(1, -sgn * shoulder))
            q[:, ix[side + "UpperArm"]] = quat_mul(_about(1, sgn * shoulder), q[:, ix[side + "UpperArm"]])
        return reel

    def _standing(self, track: Track, turn: float | None = None, on: bool = False) -> Reel:
        """A clip played where she stands, ending where it began; a turn clip's own turn is stretched to `turn`, and
        with `on` (a step follows the turn at once) it is over soon after its last step, without the standing end."""
        reel = Reel(track, [(0, len(track.yaw)) if turn is None else (track.first, track.last + 1)], self.floor)
        air = np.flatnonzero(~reel.planted.all(axis=1))
        if on and len(air):
            reel.end = min(reel.end, air[-1] + round(FOLLOW * reel.fps))
        end = int(reel.end)
        ramp = np.minimum(np.arange(len(reel.yaw)) / end, 1.0)
        swing, drift = reel.yaw - reel.yaw[0], reel.centre - reel.centre[0]
        reel.to_yaw = self.yaw + (swing - ramp * swing[end] if turn is None else swing * (turn / swing[end]))
        reel.to_pos = self.pos + (drift - ramp[:, None] * drift[end]) @ rot_z(self.yaw - reel.yaw[0])[:2, :2].T
        reel.bake(self.legs, self.upper + self.lower)
        return reel

    def _curve(self, points: list[np.ndarray], clear: bool, yaw: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The curve she walks along the waypoints from her heading (or from `yaw`): its points, its headings and
        the distance along it. None if no such curve arrives there, or (with `clear`) if that curve swings out of
        the room or too near the furniture."""
        curve, heading, arrived = path_curve(points, self.yaw if yaw is None else yaw)
        if not arrived:
            return None
        if clear and (np.any(curve < self.planner.lo - CUT) or np.any(curve > self.planner.hi + CUT) or any(
                np.any(deep > max(CUT, deep[0] + 1e-9))  # from inside the margin she may leave it, never go deeper
                for deep in (np.minimum(curve - lo, hi - curve).min(axis=1) for lo, hi in self.planner.boxes))):
            return None
        return curve, heading, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])

    def _starts(self) -> list[float]:
        """The turn each start of her walk makes by itself: how far the way it goes lies off her hips as she stands."""
        track = self.tracks["walk"]
        return [-float(track.off[track.first])]

    def _leave(self, to: np.ndarray, running: bool) -> tuple[float, float]:
        """How she sets off toward a point `to` away: what she has to turn that no start of her walk turns her by
        itself, and the heading her way leaves along (in her stride: the one she has). Further than TURN_FIRST she
        makes that turn on the spot before she walks, and her way then leaves straight for the point."""
        if running:
            return 0.0, self.yaw
        turn = wrap(math.atan2(-to[0], to[1]) - self.yaw)
        own = min(self._starts() or [0.0], key=lambda a: abs(wrap(turn - a)))  # a set may hold no start at all
        rest = wrap(turn - own)
        return rest, self.yaw + (own if abs(rest) <= TURN_FIRST else turn)

    def _way(self, target: np.ndarray, facing: float | None, running: bool) -> list[np.ndarray]:
        """Waypoints to the target. Where she is to face some way there, they come in along that facing if a curve
        from her heading can be walked so: she then stands as she arrives, and no turn on the spot follows the walk."""
        plain = self.planner.plan(self.pos.copy(), target)
        if facing is None or len(plain) < 2 or float(np.linalg.norm(plain[-1] - self.pos)) <= MIN_WALK:
            return plain
        end, back = plain[-1], np.array([math.sin(facing), -math.cos(facing)])
        straight = sum(float(np.linalg.norm(b - a)) for a, b in zip(plain, plain[1:]))
        for before in APPROACH:
            near = end + before * back
            if (float(np.linalg.norm(near - self.pos)) <= MIN_WALK or not self.planner.free_point(near)
                    or not self.planner.segment_free(near, end)):
                continue
            points = self.planner.plan(self.pos.copy(), near) + [end]
            come = points[-2] - points[-3]
            corner = abs(wrap(math.atan2(-come[0], come[1]) - facing))  # the corner onto the line of the facing
            if before * MAX_BEND < math.tan(min(corner, 3.1) / 2.0):  # too sharp to round in what is left of the way
                continue
            way = self._curve(points, True, self._leave(points[1] - self.pos, running)[1])
            if way is not None and abs(wrap(way[1][-1] - facing)) <= FACING_SLACK and way[2][-1] - straight <= DETOUR:
                return points
        return plain

    def _walking(self, points: list[np.ndarray], running: bool, clear: bool = False, yaw: float | None = None) -> Reel | None:
        """The walk clip along the waypoints, leaving along `yaw` (her heading if none): its start (unless she walks
        already), cycles, its stop. None if she cannot walk a curve there (_curve)."""
        way = self._curve(points, clear, yaw)
        if way is None:
            return None
        curve, heading, arc = way
        track = self.tracks["walk"]
        a, b = track.cycle()
        # the cuts of the clip that could cover the path: its start to one landing, some cycles, another landing to
        # its stop; the one whose strides need the least shortening is played
        land, d = track.landings(), track.dist
        cuts = [([] if running else [(track.first, a)]) + [(a, b)] * n + [(b, track.last + 1)] for n in range(1, 60)]
        cuts += [([] if running else [(track.first, p)]) + [(q, track.last + 1)]
                 for p in ([a] if running else land) for q in land if q >= p]
        speed = np.gradient(d) * track.clip.fps

        def cost(cut: list[tuple[int, int]]) -> float:
            stride = max(arc[-1], 1e-6) / sum(d[min(y, track.last)] - d[x] for x, y in cut)
            if stride > 1.0:  # her strides are only ever shortened: longer ones overreach her legs
                return math.inf
            jolt = sum(abs(speed[x] - speed[y]) for (_, y), (x, _) in zip(cut, cut[1:]))  # speeds joined at the jumps
            return -math.log(stride) + JOLT_COST * stride * jolt

        reel = Reel(track, min(cuts, key=cost), self.floor)
        reel.stride = arc[-1] / reel.dist[-1]
        s = reel.dist * reel.stride
        reel.to_pos = np.stack([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])], axis=1)
        reel.to_yaw = np.interp(s, arc, heading)
        reel.splices = reel.starts[1:]
        reel.bake(self.legs, self.upper + self.lower)
        return reel

    def _play(self, kind: str, reel: Reel) -> None:
        self.reel, self.at, self.kind, self.cut = reel, 0.0, kind, self.last is not None

    def _next(self, running: bool = False) -> None:
        """Choose what follows: toward the goal if there is one, else stand."""
        if self.goal is not None and not self.halt:
            target, facing = self.goal
            points = self._way(target, facing, running)
            walk = len(points) > 1 and float(np.linalg.norm(points[-1] - self.pos)) > MIN_WALK
            if walk:
                turn, leave = self._leave(points[1] - self.pos, running)
                if running or abs(turn) <= TURN_FIRST:
                    # the curve has to keep off the furniture while there is another way: stopping, or turning first
                    reel = self._walking(points, running, running or abs(turn) > FACING_SLACK, leave)
                    if reel is not None:
                        return self._play("walk", reel)
            else:
                turn = 0.0 if facing is None else wrap(facing - self.yaw)
                turn = 0.0 if abs(turn) <= SETTLED else turn
            if running:  # no good curve from this stride: stop, then turn to the goal
                return self._stop()
            if abs(turn) > FACING_SLACK:
                name, part = self._turn_clip(turn)
                return self._play("turn", self._standing(self.tracks[name], part, walk or part != turn))
            self.goal = None
        if running:
            return self._stop()
        self.halt = False
        self._play("idle", self._alive(self._standing(self.tracks[self._next_idle()])))

    def _turn_clip(self, turn: float) -> tuple[str, float]:
        """The turn clip to play toward a turn on the spot, and how far it turns her. Of the clips that turn her that
        way, one played within STRETCH of its own turn, the nearest, preferring one whose first step is the foot her
        weight is off; where no one clip fits, the first of two whose turns together fit (it turns her its share, and
        the other follows at its last foot plant), or else the widest as far as it may go, the rest after it. Each
        turn is logged; one that no clip fits (it is played stretched further) as a warning."""
        own = {n: abs(t.yaw[t.last] - t.yaw[t.first]) for n, t in self.tracks.items()
               if n.startswith("turn_left" if turn > 0 else "turn_right")}
        free = self._free()

        def cost(n: str, part: float) -> float:
            return abs(math.log(abs(part) / own[n])) + FOOT * (self.tracks[n].first_up() != free)

        fit = [(cost(n, turn), n, turn) for n in own if abs(math.log(abs(turn) / own[n])) <= FOOT]
        fit = fit or [(cost(a, turn * own[a] / (own[a] + own[b])) + cost(b, turn * own[b] / (own[a] + own[b])), a,
                       turn * own[a] / (own[a] + own[b])) for a in own for b in own if abs(math.log(abs(turn) / (own[a] + own[b]))) <= FOOT]
        widest = max(own, key=own.get)
        if not fit and abs(turn) > own[widest]:
            fit = [(0.0, widest, math.copysign(own[widest] * STRETCH, turn))]
        if fit:
            _, name, part = min(fit)
            log.info("turn %+.0f deg: %s (its own %.0f) turns her %+.0f%s", math.degrees(turn), name,
                     math.degrees(own[name]), math.degrees(part), "" if part == turn else ", the rest after it")
            return name, part
        name = min(own, key=lambda n: cost(n, turn))
        log.warning("turn %+.0f deg: no turn clip fits; %s (its own %.0f) is stretched to it", math.degrees(turn), name,
                    math.degrees(own[name]))
        return name, turn

    def _free(self) -> int:
        """The foot she can step off with: the one her hips stand further from (her weight is on the other)."""
        hips, _, balls, _ = self.last if self.last is not None else self.reel.pose(min(self.at, len(self.reel.yaw) - 1.001))
        return int(np.argmax(np.linalg.norm(balls[:, :2] - hips[:2], axis=1)))

    def _stop(self) -> None:
        """Out of a walk cycle into the clip's stop, straight ahead as far as the room allows."""
        track = self.tracks["walk"]
        ahead = (track.dist[track.last] - track.dist[track.cycle()[1]]) * np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        room = next((f for f in (1.0, 0.75, 0.5, 0.25) if self.planner.free_point(self.pos + f * ahead)
                     and self.planner.segment_free(self.pos, self.pos + f * ahead, CUT)), 0.0)
        self.halt = False
        self._play("walk", self._walking([self.pos.copy(), self.pos + room * ahead], True))

    # --- MotionSource -----------------------------------------------------------------------------------------

    def command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "walk_to":
            self.goal, self.halt = (np.array([float(cmd["x"]), float(cmd["y"])]), None), False
        elif kind == "go" and cmd.get("spot") in self.spots:
            spot = self.spots[cmd["spot"]]
            self.goal, self.halt = (np.array(spot["pos"], float), math.radians(spot["facing_deg"])), False
        elif kind == "stop":
            self.goal, self.halt = None, True
        elif kind == "reset":  # a body that got out of its room starts again
            return self._begin()
        else:
            return
        self.fresh = True

    def step(self, dt: float) -> LiveFrame:
        reel = self.reel
        before, self.at = self.at, self.at + dt * reel.fps
        if self.fresh and self.kind == "idle":
            self.fresh = False
            if not self.halt:
                self._next()
        elif self.fresh and self.kind == "walk" and any(before < s <= self.at for s in reel.splices):
            self.fresh = False
            self._next(running=True)
        elif self.at >= reel.end:
            self.fresh = False
            if self.kind == "walk":  # she stands as her last step left her: where her hips face, not the way she came
                self.yaw += float(reel.off[min(int(reel.end), len(reel.off) - 1)])
            self._next()
        self.time += dt
        return self._frame(self.reel, min(self.at, len(self.reel.yaw) - 1.001), dt)

    def _frame(self, reel: Reel, at: float, dt: float) -> LiveFrame:
        state = reel.pose(at)
        self.pos, self.yaw = reel.place(at)[:2]
        if self.last is not None:
            state[1], state[3] = _same_side(state[1], self.last[1]), _same_side(state[3], self.last[3])
        if self.cut:  # first frame of a new reel: how the old one would have gone on, minus how this one starts
            self.cut = False
            ahead = reel.pose(min(at + dt * reel.fps, len(reel.yaw) - 1.001))
            ahead[1], ahead[3] = _same_side(ahead[1], state[1]), _same_side(ahead[3], state[3])
            last, prev = self.last, self.prev if self.prev is not None else self.last
            x0 = [last[k] + (last[k] - prev[k]) - state[k] for k in range(4)]
            v0 = [((last[k] - prev[k]) - (ahead[k] - state[k])) / dt for k in range(4)]
            hold = [bool(self.stood[s] and reel.planted[0, s]) for s in (0, 1)]
            flight = [reel.flight(s, hold[s]) for s in (0, 1)]
            # a foot in the air that lands sooner than SHED, or that the new reel already stands on (it lands at the
            # change) and lifts again, has no time to shed what was left behind: it lands with it, stands so, and sheds
            # it in its next flight; only its height goes, over SHED, so it stands on the floor (one the reel never
            # lifts again settles where it stands, so she does not stand on with it turned off her)
            soon = [not hold[s] and (bool(reel.planted[0, s]) and len(reel.stances[s]) > 1
                                     or flight[s] is not None and flight[s][1] < SHED * reel.fps) for s in (0, 1)]
            height = [0.0, 0.0]
            for s in (0, 1):
                for k in (2, 3):
                    if hold[s]:  # a foot that stands through the change stays exactly as it was until it lifts
                        x0[k][s], v0[k][s] = last[k][s] - state[k][s], 0.0
                    elif reel.planted[0, s] or soon[s]:  # a foot the new reel lands settles without swinging past
                        v0[k][s] = 0.0
                if soon[s]:
                    height[s], x0[2][s][2] = float(x0[2][s][2]), 0.0
                    stances = reel.stances[s]
                    hold[s], flight[s] = True, (float(stances[0][1]), float(stances[1][0])) if len(stances) > 1 else None
                if hold[s]:  # a held foot keeps its rotation as a turn of the new reel's own (which may roll it onto its
                    # toe): a sum of the two would turn it on the floor as it rolls
                    keep = x0[3][s] + state[3][s]
                    x0[3][s] = quat_mul(keep / np.linalg.norm(keep), state[3][s] * [-1.0, -1.0, -1.0, 1.0])
            self.fade, self.fade_t = [x0, v0, hold, [0.0, 0.0], flight, height], 0.0
        if self.fade is not None:
            x0, v0, hold, clock, flight, height = self.fade

            def left(k: int, t: float, s=slice(None)) -> np.ndarray:
                return (x0[k][s] + (v0[k][s] + OMEGA * x0[k][s]) * t) * math.exp(-OMEGA * t)

            state[0] = state[0] + left(0, self.fade_t)
            state[1] = state[1] + left(1, self.fade_t)
            for s in (0, 1):
                # a foot in the air has shed what was left behind by the time it lands, so it does not slide after
                gone = 0.0 if flight[s] is None else smoothstep((at - flight[s][0]) / (flight[s][1] - flight[s][0]))
                state[2][s] += (1.0 - gone) * left(2, clock[s], s)
                state[2][s][2] += height[s] * (1.0 - smoothstep(self.fade_t / SHED))
                if hold[s]:
                    share = (1.0 - gone) * (1.0 + OMEGA * clock[s]) * math.exp(-OMEGA * clock[s])
                    state[3][s] = quat_mul(_part(x0[3][s], share), state[3][s])
                else:
                    state[3][s] += (1.0 - gone) * left(3, clock[s], s)
                if not hold[s] or (flight[s] is not None and at > flight[s][0]):
                    clock[s] += dt
            state[1] /= np.linalg.norm(state[1], axis=-1, keepdims=True)
            state[3] /= np.linalg.norm(state[3], axis=-1, keepdims=True)
            self.fade_t += dt
            if self.fade_t > 1.5 and min(clock) > 1.5:
                self.fade = None
        self.prev, self.last = self.last, state
        self.stood = reel.planted[min(int(at), len(reel.planted) - 1)]
        self.air = [0.0 if self.stood[s] else self.air[s] + dt for s in (0, 1)]

        hips, quats = state[0].copy(), state[1].copy()
        m, feet = matrices(quats), matrices(state[3])
        hips_rot = m[0]
        ankles = [state[2][s] - feet[s] @ self.legs[s][6] for s in (0, 1)]
        # The reel's hips are baked low enough for its own feet. A foot kept where it stood through a change of reel
        # can still leave its leg short at toe-off: the hips then sink toward what the leg needs, softly (a critically
        # damped spring), and until they are there the leg solver lets that foot leave the floor a little early.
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
        arms = matrices(quats[self.arm_rows])  # her fingers curl a little more as each arm hangs further forward
        fingers = self.gait.fingers(self.time, [float(sgn * (arms[k] @ arms[k + 1])[1, 0]) for k, sgn in ((0, -1.0), (2, 1.0))])
        return LiveFrame(self.time, hips.astype(np.float32), np.concatenate([quats, fingers]).astype(np.float32))


def walker() -> MotionSource:
    """What drives her on the stage (server.SOURCE_FACTORY), from the local settings' data folder: the matched walker
    if it holds takes to walk with (matched/turn_left*.npz, turn_right*.npz, idle*.npz, at least one of each, and a
    take under another name), else the clip controller if it holds its clips (clips/walk.npz, turn_left*.npz,
    turn_right*.npz and at least one idle*.npz), else the coded gait. Where the data folder holds acts/acts.json, that
    walker carries the acts on its body layers (layers.Layered)."""
    from starforge_live.layers import Layered, load_acts
    from starforge_live.match import MatchController
    from starforge_live.server import load_config

    cfg = load_config()
    rig, room = load_rig(cfg["avatar"]), load_room()
    takes, clips = ({p.stem: Clip.load(p) for p in sorted((Path(cfg["data"]) / folder).glob("*.npz"))} for folder in ("matched", "clips"))
    source = None
    for controller, held, walks in ((MatchController, takes, [n for n in takes if not n.startswith(("idle", "turn_"))]),
                                    (ClipController, clips, [n for n in clips if n == "walk"])):
        if all(any(n.startswith(kind) for n in held) for kind in ("turn_left", "turn_right", "idle")) and walks:
            source = controller(rig, room, held)
            break
        if held:
            log.warning("%s: %s holds no full set to walk with; trying the next", cfg["data"], controller.__name__)
    source = source or LocomotionController(rig, room)
    acts = Path(cfg["data"]) / "acts"
    return Layered(source, rig, room, load_acts(acts)) if (acts / "acts.json").exists() else source
