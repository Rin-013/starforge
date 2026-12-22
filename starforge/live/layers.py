# SPDX-License-Identifier: Apache-2.0

"""Body layers: acts that ride on the walk, on her torso, each arm and her head, and where her head looks.

Layered wraps any MotionSource (the base). The base still moves her whole body; above the legs four channels may each
hold one act: a recorded clip (retarget.Clip; only its local rotations for the channel's bones are used, its root is
ignored unless balance is enabled). An act takes only the channels it claims, so a wave rides on a walk and the other arm keeps its swing; a new
act on a busy channel cuts the old one there. The base also accepts optional local balance cues while standing, before foot IK.

Every change of what a bone follows (base to act, act to act, act back to base) is inertialized: the offset from the
pose she was in, and its rate, die away as a critically damped spring, so nothing jumps. The head can also be turned
toward a point or a named spot of the room (the spot's "look" point: the thing she stands at there); while it is, the
look sets where her head points and only a head act's tilt still shows.

Commands: {"type": "act", "name": NAME, "id": ID}, {"type": "stop_act", "name": NAME}, {"type": "look", "spot": NAME},
{"type": "look", "at": [x, y, z]}, {"type": "look"} (look where the body looks). Any other command goes to the base;
"reset" goes to both. What happened to each act is told by take_events(), and state() is the picture of her body.

The act table (load_acts): a folder holding acts.json = {NAME: {"clip": "FILE.npz", "channels": [...],
"description": "one plain sentence", "hand": 0 to 1 (optional: how far the hand of an arm it claims stays curled, 0
open, 1 her own relaxed curl, the default), "support": 0..1 for additive upper body motion (optional, default 0),
"balance": boolean to opt in to local standing shifts in metres (default false),
"enter", "leave": seconds (optional, 0 by default)}} and the clips beside
it. A clip captured on another body starts and ends in that body's own rest, not hers: over its first `enter` seconds
(its way to the hold) it is turned by what parted the pose she showed as it started from its first frame, that turn
dying away, and over its last `leave` seconds (its way down) by what parts its last frame from what the base has her
do, that turn growing, each eased in and out; so its way up and down keep the take's own route and pace, and it starts
and ends exactly in hers. Sent again while it plays, it goes on from where it is (from the start of its hold, once it
is past that) rather than starting from its first frame.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starforge.live.contract import LiveFrame, MotionSource
from starforge.live.footik import quats_from_matrices, rot_pow, rot_x, rot_z
from starforge.live.gait import smoothstep, spring, wrap
from starforge.live.retarget import Clip, matrices
from starforge.live.rig import HUMANOID_ORDER, Rig

_FINGERS = HUMANOID_ORDER[HUMANOID_ORDER.index("rightHand") + 1:]
CHANNELS: dict[str, tuple[str, ...]] = {
    "torso": ("spine", "chest", "upperChest"),
    "arm_left": ("leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand") + tuple(n for n in _FINGERS if n.startswith("left")),
    "arm_right": ("rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand") + tuple(n for n in _FINGERS if n.startswith("right")),
    "head": ("neck", "head"),
}
OMEGA = 16.0  # 1/s: what a change of source leaves behind dies away as a critically damped spring (5 % left at 0.3 s)
RETURN_OMEGA = 8.0  # after an explicit arm stop, allow 0.59 s to settle to 5 percent
SETTLED = 1e-5  # rad: an offset smaller than this (and slower than OMEGA times it) is gone
# An act never moves her fingers by its clip (capture of a stranger's hands, or none): her own living curl stays, and
# while an act holds an arm, that hand opens toward straight as far as the act's `hand` says, eased in and out on OMEGA.
HANDS = ("arm_left", "arm_right")
LOOK_OMEGA = 4.5  # 1/s: the head leads in toward a look and settles (and eases back when it is cleared): a 90 degree
# look peaks near 150 degrees a second and is 90 % there in 0.9 s, a person's unhurried turn; and her head never turns
# faster than LOOK_RATE against her chest (a look from one shoulder over to the other is not a whip)
LOOK_RATE = math.radians(140.0)  # rad/s
MAX_YAW, MAX_PITCH = math.radians(50.0), math.radians(35.0)  # how far the head turns against where the chest heads
# (with SWAY at most 58 degrees of yaw against the chest: a person's easy turn; what is further round she does not crane to)
NECK_SHARE = 0.4  # of the head's turn, the neck takes this much and the head the rest
# A look is shared out by its size as people share it: her eyes keep up to about EYES of it (yaw, pitch), so a small
# look is mostly her eyes; past that her head takes the rest; and of a wide look her trunk (spine and chest) takes a
# share TRUNK = (share, from, to, of at most; degrees), coming in between from and to: 35 % of a look round past
# 70 degrees, 25 % of one down (or up) past 45. Her eyes go first (the page aims them at once), her head follows on
# LOOK_OMEGA and her trunk on the slower TRUNK_OMEGA. (A VRM's look-at range map may turn its eye bones by a small part
# of what they are asked to turn, so what her eyes keep is held to the low end of a person's comfortable range.)
EYES = np.radians([10.0, 8.0])
TRUNK = ((0.35, 20.0, 70.0, 90.0), (0.25, 15.0, 45.0, 60.0))
TRUNK_OMEGA = 3.0  # 1/s
BEHIND = math.radians(160.0)  # a new target this far round or more is behind her: she turns her head on the side it is on
SWAY = math.radians(8.0)  # the clamp is against where her chest heads; the sway of her stride inside this is the neck's
# Looking at nothing while she walks, her eyes go AHEAD metres along the way her hips travel (smoothed on PACE_OMEGA,
# so her stride's sway does not swing it), DROP below her eye height, once she goes faster than WALKING; the point
# moves on in jumps of SACCADE, as eyes do. Standing, the page aims them.
AHEAD, DROP, WALKING, SACCADE, PACE_OMEGA = 3.0, 0.5, 0.3, 0.3, 6.0  # m, m, m/s, m, 1/s


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions (float64)."""
    ax, ay, az, aw = (a[..., i] for i in range(4))
    bx, by, bz, bw = (b[..., i] for i in range(4))
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _inv(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def _log(q: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) of unit quaternions, the short way round."""
    q = q * np.where(q[..., 3:] < 0.0, -1.0, 1.0)
    s = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., 3:])
    return q[..., :3] * np.where(s > 1e-12, angle / np.maximum(s, 1e-12), 2.0)


def _exp(r: np.ndarray) -> np.ndarray:
    """Unit quaternions of rotation vectors (..., 3)."""
    angle = np.linalg.norm(r, axis=-1, keepdims=True)
    k = np.where(angle > 1e-12, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([r * k, np.cos(0.5 * angle)], axis=-1)


def split(look: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of a look (yaw, pitch against where her chest heads, radians): what her eyes keep and what her trunk takes."""
    trunk = [share * smoothstep((math.degrees(abs(a)) - lo) / (hi - lo)) * min(max(a, -math.radians(cap)), math.radians(cap))
             for a, (share, lo, hi, cap) in zip(look, TRUNK)]
    return EYES * np.tanh(look / EYES), np.array(trunk)


@dataclass
class Act:
    """An entry of the act table: the clip, the channels it claims, and what it is in one plain sentence."""

    clip: Clip
    channels: tuple[str, ...]
    description: str
    hand: float = 1.0  # the hand of each arm it claims: 0 open (fingers straight), 1 her own relaxed curl
    enter: float = 0.0  # seconds at the clip's start over which it comes from the pose she shows (its way to the hold)
    leave: float = 0.0  # seconds at its end over which it comes into the base (its way down)
    support: float = 0.0  # share of the take's relative chest and head motion, additive over her gait
    balance: bool = False  # opt in to local standing weight offsets from clip.root (metres)


def load_acts(folder: str | Path) -> dict[str, Act]:
    """The act table of a folder: its acts.json and the clips beside it. Each act claims one or more channels, each
    once, and may say its "hand", a number from 0 to 1, and its "enter" and "leave", seconds (a ValueError says which
    act does not)."""
    folder = Path(folder)
    table = json.loads((folder / "acts.json").read_text(encoding="utf-8"))
    for name, e in table.items():
        if not e["channels"] or len(set(e["channels"])) != len(e["channels"]) or not set(e["channels"]) <= set(CHANNELS):
            raise ValueError(f"act {name!r}: channels {e['channels']!r} are not one or more of {list(CHANNELS)}, each once")
        if not isinstance(e.get("hand", 1.0), (int, float)) or not 0.0 <= e.get("hand", 1.0) <= 1.0:
            raise ValueError(f"act {name!r}: hand {e['hand']!r} is not a number from 0 to 1")
        if not isinstance(e.get("support", 0), (int, float)) or not 0 <= e.get("support", 0) <= 1:
            raise ValueError(f"act {name!r}: support must be between 0 and 1")
        if not isinstance(e.get('balance', False), bool):
            raise ValueError(f'act {name!r}: balance must be boolean')
        for key in ("enter", "leave"):
            if not isinstance(e.get(key, 0.0), (int, float)) or not 0.0 <= e.get(key, 0.0) < math.inf:
                raise ValueError(f"act {name!r}: {key} {e[key]!r} is not a number of seconds")
    return {name: Act(Clip.load(folder / e["clip"]), tuple(e["channels"]), e["description"], float(e.get("hand", 1.0)),
                      float(e.get("enter", 0.0)), float(e.get("leave", 0.0)), float(e.get("support", 0.0)), e.get('balance', False))
            for name, e in table.items()}


def _arc(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    """The rotations the share u of the shortest way from a to b (per row)."""
    return _mul(a, _exp(u * _log(_mul(_inv(a), b))))


class _Playing:
    """One act in play: its clip sampled between frames from t = `begin` to its last frame, faded in from `start`
    (the pose she showed as it started) and out into the base."""

    def __init__(self, name: str, act_id, act: Act, col: dict[int, int], begin: float = 0.0):
        self.name, self.id, self.col = name, act_id, col  # col: bone index -> the clip's column for it
        self.quats = act.clip.quats.astype(float)
        self.fps = act.clip.fps
        self.length = max(len(self.quats) - 1, 1) / self.fps
        self.enter, self.leave, self.begin = act.enter, act.leave, begin
        self.start = None  # every bone's rotation as she showed it when it started
        self.t, self.fresh, self.told = begin, True, False  # told: done or cut has been reported
        self.stopped = False
        self.cut = False  # another act has taken one of its channels
        self.waits = False  # one of its hands is still behind her back

    def sample(self, t: float, cols: list[int]) -> np.ndarray:
        f = min(max(t, 0.0) * self.fps, len(self.quats) - 1.0)
        i = min(int(f), max(len(self.quats) - 2, 0))
        a, b = self.quats[i, cols], self.quats[min(i + 1, len(self.quats) - 1), cols]
        return _arc(a, b, f - i)

    def pose(self, t: float, cols: list[int], start: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Its bones (clip columns `cols`; `start` and `base` their rotations as she showed them and as the base has
        them now) at t: the clip's own, turned on the way in by what is left of what parted her pose from its first
        frame, and on the way out by what parts its last frame from what the base has her do, faded in; so the take
        keeps its own pace up and down."""
        clip = self.sample(t, cols)
        if t - self.begin < self.enter:
            off = _log(_mul(start, _inv(self.sample(self.begin, cols))))
            return _mul(_exp((1.0 - smoothstep((t - self.begin) / self.enter)) * off), clip)
        if self.leave > 0.0 and t > self.length - self.leave:
            off = _log(_mul(base, _inv(self.sample(self.length, cols))))
            return _mul(_exp(smoothstep((t - self.length + self.leave) / self.leave) * off), clip)
        return clip


class Layered:
    """MotionSource: `base` with acts from `acts` on its channels above the legs, and a head that looks about `room`."""

    def __init__(self, base: MotionSource, rig: Rig, room: dict, acts: dict[str, Act]):
        self.base, self.acts, self.spots = base, acts, room.get("spots", {})
        self.bones = base.bones
        self.ix = {n: i for i, n in enumerate(self.bones)}
        self.layered = [(self.ix[n], ch) for ch, names in CHANNELS.items() for n in names if n in self.ix]
        self.rows = np.array([j for j, _ in self.layered], dtype=int)
        self.finger_rows = [[self.ix[n] for n in CHANNELS[ch] if n in _FINGERS and n in self.ix] for ch in HANDS]
        sub = rig.subset(tuple(self.bones))
        chain = [sub.index("head")]
        while sub.parents[chain[-1]] >= 0:
            chain.append(int(sub.parents[chain[-1]]))
        chain.reverse()  # hips ... neck, head
        self.chain = [self.ix[sub.names[k]] for k in chain]
        self.chain_off = [sub.offsets[k].astype(float) for k in chain]
        eyes = [rig.index(n) for n in ("leftEye", "rightEye") if n in rig.names]  # a look is aimed from between them
        self.eyes = rig.rest_world[eyes].mean(axis=0) - rig.rest_world[rig.index("head")] if eyes else np.zeros(3)
        self.eye_up = float(self.eyes[2] + rig.rest_world[rig.index("head"), 2] - rig.rest_world[rig.index("hips"), 2])
        self.support_rows = [(n, self.ix[n], ch) for ch in ("torso", "head") for n in CHANNELS[ch] if n in self.ix]
        self.events: list[dict] = []
        self._clear()

    def _clear(self) -> None:
        self.playing: dict[str, _Playing | None] = {ch: None for ch in CHANNELS}
        self.follow: list[_Playing | None] = [None] * len(self.rows)  # what each layered bone followed last step
        self.x, self.v = np.zeros((len(self.rows), 3)), np.zeros((len(self.rows), 3))  # offset (rotation vector), rate
        self.returning = np.zeros(len(self.rows), dtype=bool)
        self.support = np.zeros((len(self.support_rows), 3))
        self.support_v = np.zeros_like(self.support)
        self.open, self.open_v = np.zeros(2), np.zeros(2)  # how far each hand is opened from her curl (HANDS), and how fast
        self.last = self.prev = self.base_prev = None  # the last two outputs (before the look), the base's last frame
        self.target = None  # ("spot", name) or ("at", point) or None
        self.gaze = None  # the point her eyes go to, in the room (for whoever aims them); None: she stands at nothing
        self.w, self.w_v = 0.0, 0.0  # how much of the look is shown
        self.ang, self.ang_v = np.zeros(2), np.zeros(2)  # where the head aims (yaw, pitch) against where the chest heads
        self.trunk, self.trunk_v, self.trunk_to = np.zeros(2), np.zeros(2), np.zeros(2)  # her trunk's share of it
        self.chest = None  # where the chest heads (yaw and pitch in the room) at the last look step
        self.want = None  # the yaw the look last wanted for the target it holds: her head keeps that side
        self.root, self.pace, self.pace_v, self.ahead = None, np.zeros(2), np.zeros(2), None  # where her eyes go walking

    # --- commands and reports --------------------------------------------------------------------------------

    def _tell(self, p: _Playing, status: str) -> None:
        """Tell what became of `p` once it holds no channel: cut if another act took one of its channels."""
        if not p.told and all(held is not p for held in self.playing.values()):
            p.told = True
            self.events.append({"id": p.id, "name": p.name, "status": "cut" if p.cut else status})

    def _release(self, p: _Playing, status: str) -> None:
        for ch, held in self.playing.items():
            if held is p:
                self.playing[ch] = None
        self._tell(p, status)

    def _running(self) -> list[_Playing]:
        return list({id(p): p for p in self.playing.values() if p is not None}.values())

    def command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "act":
            name, act = cmd.get("name"), self.acts.get(cmd.get("name"))
            if act is None or not isinstance(cmd.get("id"), (str, int, float, type(None))):
                self.events.append({"id": cmd.get("id"), "name": name, "status": "refused"})
                return
            col = {self.ix[n]: act.clip.bones.index(n) for ch in act.channels for n in CHANNELS[ch]
                   if n in self.ix and n in act.clip.bones and n not in _FINGERS}  # her fingers keep hers: see HAND
            again = [old for ch in act.channels if (old := self.playing[ch]) is not None and old.name == name]
            p = _Playing(name, cmd.get("id"), act, col, min(again[0].t, act.enter) if again else 0.0)
            for ch in act.channels:  # a busy channel: the old act is cut there and plays on in its others
                old, self.playing[ch] = self.playing[ch], p
                if old is not None:
                    old.cut = True
                    self._tell(old, "cut")
            self.events.append({"id": p.id, "name": name, "status": "started"})
        elif kind == "stop_act":
            for p in self._running():
                if p.name == cmd.get("name"):
                    p.stopped = True
                    self._release(p, "cut")
        elif kind == "look":
            if "spot" in cmd:
                if cmd["spot"] in self.spots:
                    self.target, self.want = ("spot", cmd["spot"]), None
            elif "at" in cmd:
                try:
                    point = np.array(cmd["at"], dtype=float)
                except (TypeError, ValueError):
                    return
                if point.shape == (3,) and np.isfinite(point).all():  # anything else changes nothing
                    self.target, self.want = ("at", point), None
            else:
                self.target, self.want = None, None
        else:
            if kind == "reset":  # the acts and the look let go; what they leave dies away as after any act
                for p in self._running():
                    self._release(p, "cut")
                self.target, self.base_prev, self.chest, self.want, self.root = None, None, None, None, None
            self.base.command(cmd)

    def take_events(self) -> list[dict]:
        """What happened to the acts since the last call: {"id", "name", "status"}, status started, done (its clip
        played to its end), cut (another act took one of its channels, or a stop or a reset ended it; told when it
        has left her body, so it agrees with state()) or refused (no act of that name, or an id that is not a plain
        value)."""
        out, self.events = self.events, []
        return out

    def table(self) -> list[dict]:
        """The acts it can play, for a mind's list of actions: each one's name, description and channels."""
        return [{"name": n, "description": a.description, "channels": list(a.channels)} for n, a in self.acts.items()]

    def state(self) -> dict:
        """Per channel the act in play (name, id, how far through it is, 0..1), and where she looks."""
        out = {ch: {"act": None if p is None else p.name, "id": None if p is None else p.id,
                    "progress": 0.0 if p is None else min(p.t / p.length, 1.0)} for ch, p in self.playing.items()}
        out["look"] = None if self.target is None else self.target[1] if self.target[0] == "spot" else [float(v) for v in self.target[1]]
        return out

    # --- the tick --------------------------------------------------------------------------------------------

    def step(self, dt: float) -> LiveFrame:
        # A gesture can carry a small local weight transfer on a planted base.
        # The base owns contact, interruptions and the final leg solve.
        if hasattr(self.base, "balance_target"):
            cue = np.zeros(3)
            for p in self._running():
                act = self.acts[p.name]
                if act.balance:
                    f = min(p.t * p.fps, len(act.clip.root) - 1)
                    j = int(f)
                    a, b = act.clip.root[[j, min(j+1, len(act.clip.root)-1)]]
                    cue += a + (f-j)*(b-a)
            self.base.balance_target = np.clip(cue, [-.04, -.025, -.02], [.04, .025, .006])
        if hasattr(self.base, "called"):  # an arm that is called to an act lets go of what it held
            self.base.called = tuple(self.playing[ch] is not None for ch in HANDS)
        frame = self.base.step(dt)
        base = frame.rotations.astype(float)
        hidden = self.base.holds.hidden if hasattr(self.base, "called") else (False, False)
        for p in self._running():
            p.waits = p.fresh and any(away and self.playing[ch] is p for away, ch in zip(hidden, HANDS))
            if p.waits:  # a hand behind her back comes out before the act begins, not through her
                continue
            if p.fresh:
                p.fresh = False
            else:
                p.t += dt
            if p.t >= p.length:
                self._release(p, "done")

        # what each layered bone follows now, its pose and its rate
        follow = [p if (p := self.playing[ch]) is not None and not p.waits and j in p.col else None for j, ch in self.layered]
        target = base[self.rows]
        per_s = 1.0 / dt if dt > 0.0 else 0.0  # a step of no time carries no rate
        rate = np.zeros((len(self.rows), 3)) if self.base_prev is None else _log(_mul(target, _inv(self.base_prev[self.rows]))) * per_s
        for p in self._running():
            if p.start is None and not p.waits:
                p.start = (base if self.last is None else self.last).copy()
            ks = [k for k, f in enumerate(follow) if f is p]
            if ks:
                cols, at = [p.col[int(self.rows[k])] for k in ks], self.rows[ks]
                now = p.pose(p.t, cols, p.start[at], base[at])
                target[ks], rate[ks] = now, _log(_mul(p.pose(p.t + dt, cols, p.start[at], base[at]), _inv(now))) * per_s

        # a bone that follows something new starts from the pose it would have gone on to, at the rate it had
        # An explicitly cancelled gesture already released its channels and sent
        # the cut event. Preserve outgoing velocity and give the returning arm
        # more time than a new action's entry, even over a moving base.
        if self.returning.any():
            for mask, omega in ((self.returning, RETURN_OMEGA), (~self.returning, OMEGA)):
                self.x[mask], self.v[mask] = spring(self.x[mask], self.v[mask], 0.0, omega, dt)
        else:
            self.x, self.v = spring(self.x, self.v, 0.0, OMEGA, dt)
        changed = [k for k in range(len(follow)) if follow[k] is not self.follow[k]]
        if changed and self.last is not None:
            last = self.last[self.rows[changed]]
            had = np.zeros((len(changed), 3)) if self.prev is None else _log(_mul(last, _inv(self.prev[self.rows[changed]]))) * per_s
            self.x[changed] = _log(_mul(_mul(_exp(had * dt), last), _inv(target[changed])))
            self.v[changed] = had - rate[changed]
            for k in changed:
                prev = self.follow[k]
                self.returning[k] = (follow[k] is None and prev is not None and prev.stopped
                                     and self.layered[k][1] in HANDS)
        self.follow = follow
        still = (np.linalg.norm(self.x, axis=1) < SETTLED) & (np.linalg.norm(self.v, axis=1) < OMEGA * SETTLED)
        self.returning[still] = False
        self.x[still], self.v[still] = 0.0, 0.0
        target[~still] = _mul(_exp(self.x[~still]), target[~still])

        out = base.copy()
        out[self.rows] = target
        for k, ch in enumerate(HANDS):  # a hand opens as far as the act holding its arm says
            p = self.playing[ch]
            self.open[k], self.open_v[k] = spring(self.open[k], self.open_v[k], 0.0 if p is None else 1.0 - self.acts[p.name].hand, OMEGA, dt)
            if abs(self.open[k]) < SETTLED and abs(self.open_v[k]) < OMEGA * SETTLED:
                self.open[k], self.open_v[k] = 0.0, 0.0
            elif self.finger_rows[k]:
                out[self.finger_rows[k]] = _exp((1.0 - self.open[k]) * _log(out[self.finger_rows[k]]))
        self.prev, self.last, self.base_prev = self.last, out.copy(), base
        root = frame.root_position.astype(float)
        self._support(out, dt)
        self._look(out, root, dt)
        if self.root is not None and dt > 0.0:
            self.pace, self.pace_v = spring(self.pace, self.pace_v, (root[:2] - self.root[:2]) / dt, PACE_OMEGA, dt)
        self.root = root
        if self.target is None:  # at nothing: walking, her eyes go ahead along her way
            speed = float(np.linalg.norm(self.pace))
            if speed < WALKING:
                self.ahead = None
            else:
                point = np.append(root[:2] + self.pace * (AHEAD / speed), root[2] + self.eye_up - DROP)
                if self.ahead is None or np.linalg.norm(point - self.ahead) > SACCADE:
                    self.ahead = point
            self.gaze = self.ahead
        rotations = frame.rotations.copy()
        rotations[self.rows] = out[self.rows]  # the root, the hips and the legs stay exactly the base's
        return LiveFrame(frame.time, frame.root_position, rotations)

    def _support(self, out: np.ndarray, dt: float) -> None:
        """Carry a little of a captured gesture's body movement over the current stride.

        Relative rotations only. Explicit head/torso actions have priority. Filtering the
        sum also eases out an interrupted action without ever taking a leg or root channel.
        """
        goal = np.zeros_like(self.support)
        for p in self._running():
            act = self.acts[p.name]
            if not act.support:
                continue
            fade = smoothstep(min(1.0, p.t / .25, (p.length - p.t) / .35))
            for k, (name, row, channel) in enumerate(self.support_rows):
                if self.playing[channel] is not None or name not in act.clip.bones:
                    continue
                j = act.clip.bones.index(name)
                delta = _log(_mul(_inv(p.quats[0, j]), p.sample(p.t, [j])[0]))
                goal[k] += act.support * fade * delta
        if not np.any(goal) and not np.any(self.support) and not np.any(self.support_v):
            return
        size = np.linalg.norm(goal, axis=1, keepdims=True)
        goal *= np.minimum(1.0, math.radians(6) / np.maximum(size, 1e-9))
        self.support, self.support_v = spring(self.support, self.support_v, goal, 22., dt)
        if not np.any(goal) and np.linalg.norm(self.support) + np.linalg.norm(self.support_v) < SETTLED:
            self.support.fill(0)
            self.support_v.fill(0)
        indices = [row for _, row, _ in self.support_rows]
        out[indices] = _mul(out[indices], _exp(self.support))

    def _look(self, rot: np.ndarray, root: np.ndarray, dt: float) -> None:
        """Turn trunk, neck and head (in `rot`) toward the target, shared out by split(), clamped, eased in and out:
        while it holds, the look sets where the head she shows points, and only a head act's tilt still shows. The clamp is against where her chest
        heads, which follows her chest but leaves it SWAY each way, so her stride does not swing her head. The look keeps
        its place in the room while her chest turns under it, and her head keeps one side of a target it cannot reach."""
        if self.target is None:
            self.gaze = None
        if self.target is None and self.w == 0.0:
            self.chest = None
            return
        m = matrices(rot[self.chain])
        world, pos = [m[0]], root
        for k in range(1, len(self.chain)):
            pos = pos + world[-1] @ self.chain_off[k]
            world.append(world[-1] @ m[k])
        chest = world[-3]  # the frame the look is measured against
        front = (m[-2] @ m[-1])[:, 1]  # the front of the head she shows, against the chest
        yaw, pitch = math.atan2(-front[0], front[1]), math.asin(min(max(front[2], -1.0), 1.0))
        now = np.array([math.atan2(-chest[0, 1], chest[1, 1]), math.asin(min(max(chest[2, 1], -1.0), 1.0))])
        level = rot_z(now[0])  # the room turned as her chest heads: a look's pitch is against the level, so a chest bent
        # forward (a start, a stop) does not bow her head with it while her eyes look up from under her brow
        heads = now if self.chest is None else now - [float(np.clip(wrap(now[0] - self.chest[0]), -SWAY, SWAY)), 0.0]
        limit = np.array([MAX_YAW, MAX_PITCH])
        if self.chest is not None:  # where the chest heads turned since the last step: the look turns back by as much
            self.ang = np.clip(self.ang - [wrap(heads[0] - self.chest[0]), 0.0], self.trunk - limit, self.trunk + limit)
        self.chest = heads
        off = wrap(heads[0] - now[0])  # where the chest heads, against the chest
        if self.target is not None:
            point = self.target[1]
            eyes = pos + world[-1] @ self.eyes
            if self.target[0] == "spot":  # what is looked at there, or the place itself at her eye height
                point = np.array(self.spots[point].get("look") or [*self.spots[point]["pos"], eyes[2]], float)
            self.gaze = point
            d = level.T @ (point - eyes)
            raw = wrap(math.atan2(-d[0], d[1]) - off)
            if self.want is not None:  # a target held: her head keeps its side until the target is round behind it
                raw = self.want + wrap(raw - self.want)
            elif abs(raw) > BEHIND:  # a new target near straight behind her: she stays on the side her head is turned to
                shown = wrap(yaw - off) + self.w * wrap(self.ang[0] + off - yaw)
                raw = shown + wrap(raw - shown)
            look = np.array([raw, math.atan2(d[2], math.hypot(d[0], d[1]))])
            self.want = float(np.clip(raw, -MAX_YAW, MAX_YAW))
            kept, self.trunk_to = split(look)
            want = np.clip(look - kept, self.trunk_to - limit, self.trunk_to + limit)  # her eyes keep the rest
            if self.w < 1e-3:
                self.ang, self.ang_v = want, np.zeros(2)
            else:
                ang, v = spring(self.ang, self.ang_v, want, LOOK_OMEGA, dt)
                self.ang = self.ang + np.clip(ang - self.ang, -LOOK_RATE * dt, LOOK_RATE * dt)
                self.ang_v = np.clip(v, -LOOK_RATE, LOOK_RATE)
        self.trunk, self.trunk_v = spring(self.trunk, self.trunk_v, self.trunk_to, TRUNK_OMEGA, dt)
        self.w, self.w_v = spring(self.w, self.w_v, 0.0 if self.target is None else 1.0, LOOK_OMEGA, dt)
        if self.target is None and self.w < 1e-4:
            self.w, self.w_v = 0.0, 0.0
            return
        # her trunk's share, spread evenly over the bones from her spine to the chest: each bone turns by the same
        # part of it, about the chest's own axes, so the chest ends turned by all of it
        bent = rot_pow(rot_z(self.trunk[0]) @ rot_x(self.trunk[1]), self.w)
        part, after, trunk = rot_pow(bent, 1.0 / (len(self.chain) - 3)), np.eye(3), {}
        for k in range(len(self.chain) - 3, 0, -1):
            trunk[self.chain[k]] = m[k] @ after @ part @ after.T
            after = m[k] @ after
        rot[list(trunk)] = quats_from_matrices(np.stack(list(trunk.values())))
        # the head's turn in the room, from where the base holds it, about the room's upright and then its own level
        # side axis: so a look far round over a chest bent forward (and her trunk's twist about that bent chest) does
        # not tilt her head to one side; taken into the frame of the chest as it now is
        aim = level @ rot_z(self.ang[0] + off) @ rot_x(self.ang[1]) @ np.array([0.0, 1.0, 0.0])
        shows = chest @ front
        yaw, pitch = math.atan2(-shows[0], shows[1]), math.asin(min(max(shows[2], -1.0), 1.0))
        to_yaw = yaw + self.w * wrap(math.atan2(-aim[0], aim[1]) - yaw)
        to_pitch = pitch + self.w * (math.asin(min(max(aim[2], -1.0), 1.0)) - pitch)
        turn = bent.T @ chest.T @ rot_z(to_yaw) @ rot_x(to_pitch) @ rot_x(-pitch) @ rot_z(-yaw) @ chest  # in the chest's frame
        n2 = rot_pow(turn, NECK_SHARE) @ m[-2]
        rot[self.chain[-2:]] = quats_from_matrices(np.stack([n2, n2.T @ turn @ m[-2] @ m[-1]]))
