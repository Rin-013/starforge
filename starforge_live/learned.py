# SPDX-License-Identifier: Apache-2.0

"""Her locomotion from a small learned model: each frame (30 a second) it is given her pose and how she moved into it,
and where her way goes, and it gives her next pose, how she moves into it and which feet stand. Plain numpy.

The model (`<data>/learned/walk.npz`) is two networks stepped one after the other:
- the lower one (hips, spine, chest, legs, root motion, foot contacts) reads her lower state (85 numbers: the lower
  bones as 6D rotations, the hips row with her facing taken off; hips height; the root motion and turn into this frame;
  the ball of each foot in her frame and its speed; the contacts), the 15 goal numbers and a style vector;
- the upper one (neck, head, shoulders, arms, hands) reads the lower one's next state, its own last 6D rotations and
  the base style when steered, otherwise the model's own style.
Both are MLPs (`x @ w + b`, ELU between layers) on inputs scaled by a mean and spread, their outputs scaled back; the
rotations come out as changes to the last ones, and each is made a rotation again (Gram-Schmidt).

The goal numbers say where the way she is to walk goes, in her frame (x her right, y her front, her hips' floor point
the origin), from how far along it she is: the points `goal_arcs` metres of way ahead (x, y each), the way's heading
at each against her facing (sine, cosine), the metres of way left (at most `goal_cap`), and how she is to face where
it ends (sine, cosine). Past the end a point stays there and takes the end's facing. With nothing to do the way is
the spot she stands on. The way is the planner's (locomotion.Planner, clipwalk.path_curve).

With `steer.npz` beside the model a steering policy sets the model's inputs each frame. It observes her state (the 85
numbers), the way's 15 goal numbers, where the way ends in her frame (x, y) and its own last action (zero where she
starts), and gives an action, each number bounded to [-1, 1]: the first 15 change the goal numbers by that many
halves of their range (the goal numbers are then held within the range: `ctl_lo`, `ctl_hi`), the rest set the style
(`style_base` plus each number's positive part times its row of `style_axes`). The policy is an MLP (`pi_w0`,
`pi_b0`, ...; tanh between layers) on the observation scaled by `obs_mean` and `obs_std` (held within 10 spreads).
These are the observation and controls of the private practice world it is trained in (docs/live.md).

The file holds, besides the weights (`lower_w0`, `lower_b0`, ..., `upper_w0`, ...) and scalings (`lin_mean`,
`lin_std`, `lout_mean`, `lout_std`, `uin_*`, `uout_*`): `bones` (21 names), `parents`, `offsets` (the rig it was
trained on), `lower`, `upper` (rows of `bones`), `balls` (the toes rows), `fps`, `goal_arcs`, `goal_cap`, `styles`
(names), `stand_state` and `stand_u6` (a standing frame she starts from), and may hold `style`: the style vector she
plays (one number per name of `styles`); without it the first style is played.

Where she goes in the room is the model's root motion; the floor outside the planner's free area stops her hips. A
foot the model says stands keeps the floor point it landed on; one that lifts sheds the difference over clipwalk.SHED.
The legs are then solved to the feet (footlayer.FootLayer), and the fingers are the coded gait's.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from starforge_live.clipwalk import CUT, PATH_STEP, SHED, _same_side, path_curve
from starforge_live.contract import LiveFrame
from starforge_live.footik import quats_from_matrices, rot_z
from starforge_live.footlayer import FootLayer
from starforge_live.gait import Gait, smoothstep, wrap
from starforge_live.locomotion import Planner
from starforge_live.match import REACH, STILL
from starforge_live.retarget import matrices
from starforge_live.rig import Rig


def six(m: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) as 6D: the first column, then the second."""
    return np.concatenate([m[..., :, 0], m[..., :, 1]], -1)


def unsix(x: np.ndarray) -> np.ndarray:
    """6D (..., 6) as rotation matrices (..., 3, 3) (Gram-Schmidt)."""
    a = x[..., 0:3] / np.linalg.norm(x[..., 0:3], axis=-1, keepdims=True)
    b = x[..., 3:6] - np.sum(a * x[..., 3:6], axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


def carry(p: np.ndarray, vel: np.ndarray, turn: float, fps: float) -> np.ndarray:
    """Points p (n, 3) in her frame into her frame a frame later, she having moved `vel` (m/s, her frame) and turned
    `turn` (rad/s)."""
    c, s = math.cos(turn / fps), math.sin(turn / fps)
    x, y = p[:, 0] - vel[0] / fps, p[:, 1] - vel[1] / fps
    return np.stack([c * x + s * y, c * y - s * x, p[:, 2]], -1)


class Net:
    """One of the file's MLPs with its scalings."""

    def __init__(self, d, name: str, scale_in: str, scale_out: str):
        self.layers = []
        while f"{name}_w{len(self.layers)}" in d:
            k = len(self.layers)
            self.layers.append((d[f"{name}_w{k}"].astype(np.float64), d[f"{name}_b{k}"].astype(np.float64)))
        self.mean_in, self.std_in = d[scale_in + "_mean"].astype(np.float64), d[scale_in + "_std"].astype(np.float64)
        self.mean_out, self.std_out = d[scale_out + "_mean"].astype(np.float64), d[scale_out + "_std"].astype(np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = (x - self.mean_in) / self.std_in
        for k, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if k < len(self.layers) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
        return x * self.std_out + self.mean_out


class Policy:
    """The steering policy of a steer.npz (see the module's notes): an observation in, an action out."""

    def __init__(self, d):
        self.layers = []
        while f"pi_w{len(self.layers)}" in d:
            k = len(self.layers)
            self.layers.append((d[f"pi_w{k}"].astype(np.float64), d[f"pi_b{k}"].astype(np.float64)))
        self.mean, self.std = d["obs_mean"].astype(np.float64), d["obs_std"].astype(np.float64)
        self.lo, self.hi = d["ctl_lo"].astype(np.float64), d["ctl_hi"].astype(np.float64)
        self.base, self.axes = d["style_base"].astype(np.float64), d["style_axes"].astype(np.float64)
        self.size = len(self.layers[-1][1])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) / self.std, -10.0, 10.0)
        for k, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if k < len(self.layers) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


class LearnedWalker:
    """MotionSource: she walks, turns, stops and stands as the model in `path` steps her (see the module's notes).
    Commands are the clip controller's: walk_to, go (a named spot, ending on its facing), stop, reset."""

    def __init__(self, rig: Rig, room: dict, path: str | Path, seed: int = 0):
        d = np.load(path)
        names = tuple(str(b) for b in d["bones"])
        self.planner = Planner(room)
        self.spots = room["spots"]
        mid = 0.5 * (self.planner.lo + self.planner.hi)
        self.home = mid if self.planner.free_point(mid) else self.planner.center(*self.planner._cell(mid))
        self.gait = Gait(rig, seed, self.home, 0.0)  # for its fingers
        body = self.gait.body
        if sorted(body) != sorted(names):
            raise ValueError(f"{path}: the model's bones {names} are not the rig's {body}")
        self.bones = body + tuple(b for b in self.gait.bones if b not in body)
        self.order = [names.index(b) for b in body]  # the model's row of each body bone
        self.lower_net, self.upper_net = Net(d, "lower", "lin", "lout"), Net(d, "upper", "uin", "uout")
        self.lower, self.upper, self.balls = (d[k].astype(int) for k in ("lower", "upper", "balls"))
        self.parents, self.offsets = d["parents"].astype(int), d["offsets"].astype(np.float64)
        self.fps, self.arcs, self.cap = float(d["fps"]), d["goal_arcs"].astype(np.float64), float(d["goal_cap"])
        self.style = (d["style"].astype(np.float64) if "style" in d.files else np.eye(len(d["styles"]))[0])
        self.stand = d["stand_state"].astype(np.float64), d["stand_u6"].astype(np.float64)
        steer = Path(path).with_name("steer.npz")
        self.policy = Policy(np.load(steer)) if steer.exists() else None
        goals = 4 * len(self.arcs) + 3
        if self.policy is not None and (len(self.policy.mean) != len(self.stand[0]) + goals + 2 + self.policy.size
                                        or self.policy.size != goals + len(self.policy.axes)
                                        or self.policy.base.shape != self.style.shape):
            raise ValueError(f"{steer}: the steering policy does not fit the model {path}")
        live = rig.subset(body)
        legs = []
        for side in ("left", "right"):
            up, lo, foot, toes = (body.index(side + b) for b in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
            legs.append((up, lo, foot, live.offsets[up].astype(float), live.offsets[lo].astype(float),
                         live.offsets[foot].astype(float), live.offsets[toes].astype(float)))
        self.live_parents, self.live_offsets = live.parents, live.offsets.astype(float)
        self.toes = [body.index(side + "Toes") for side in ("left", "right")]
        floor = float(live.rest_world[self.toes[0], 2])
        self.floor = floor
        self.footing = FootLayer(legs, float(np.linalg.norm(legs[0][4])), float(np.linalg.norm(legs[0][5])), floor,
                                 self.toes, rig.toe_tip)
        self.arm_rows = [body.index(n) for n in ("leftShoulder", "leftUpperArm", "rightShoulder", "rightUpperArm")]
        self.time = 0.0
        self._begin()

    def _begin(self) -> None:
        """She stands where she starts with nothing asked of her: how she begins, and where a reset puts her back."""
        self.stopping = False
        self.state, self.u6 = self.stand[0].copy(), self.stand[1].copy()
        self.pos, self.yaw = self.home.copy(), 0.0
        self.way, self.along = self._stay(self.pos, self.yaw), 0.0
        self.now = self._pose()
        self.was, self.clock = self.now, 0.0
        self.lock = [None, None]  # the floor point a standing foot keeps
        self.shed = [(np.zeros(3), SHED), (np.zeros(3), SHED)]  # what a lifted foot still has to shed, and since when
        self.footing.reset()
        self.act = None if self.policy is None else np.zeros(self.policy.size)  # the policy's last action

    # --- the way and the goal numbers ---------------------------------------------------------------------------

    @staticmethod
    def _stay(at: np.ndarray, facing: float) -> tuple:
        """A way that is the spot she stands on, facing `facing`."""
        return np.array([at], float), np.array([facing]), np.zeros(1), facing

    def _route(self, target: np.ndarray, facing: float | None) -> tuple:
        """The way to `target` (curve points, headings, distance along, the facing where it ends): the planner's
        waypoints as a curve she can walk from her heading; where that curve does not arrive or swings out of the room
        or into the furniture's margin (by more than clipwalk.CUT, as the clip controller's curves may), one that
        leaves toward the first waypoint (she turns to it first); else straight along the waypoints."""
        points = self.planner.plan(self.pos.copy(), target)
        if len(points) < 2:
            return self._stay(self.pos, self.yaw if facing is None else facing)
        lo, hi = self.planner.lo, self.planner.hi
        for leave in (self.yaw, self.yaw + wrap(math.atan2(-(points[1] - points[0])[0], (points[1] - points[0])[1]) - self.yaw)):
            curve, heading, arrived = path_curve(points, leave)
            if arrived and not (np.any(curve < lo - CUT) or np.any(curve > hi + CUT) or any(
                    np.any(deep > max(CUT, deep[0] + 1e-9))  # from inside the margin she may leave it, never go deeper
                    for deep in (np.minimum(curve - a, b - curve).min(axis=1) for a, b in self.planner.boxes))):
                break
        else:
            curve, heading = [points[0]], [self.yaw]
            for a, b in zip(points, points[1:]):
                n = max(int(math.ceil(float(np.linalg.norm(b - a)) / PATH_STEP)), 1)
                curve += [a + (b - a) * k / n for k in range(1, n + 1)]
                heading += [math.atan2(-(b - a)[0], (b - a)[1])] * n
            curve, heading = np.array(curve), np.array(heading)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
        return curve, heading, arc, float(heading[-1] if facing is None else facing)

    def goal(self) -> np.ndarray:
        """The 15 goal numbers of the frame she is in (see the module's notes)."""
        curve, heading, arc, end = self.way
        ahead = np.flatnonzero(arc >= self.along - 1e-9)  # how far along the way she is: the nearest point, never back
        self.along = float(arc[ahead[int(np.argmin(np.linalg.norm(curve[ahead] - self.pos, axis=1)))]])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        points, faces = [], []
        for d in self.arcs:
            at = self.along + d
            v = np.array([np.interp(at, arc, curve[:, 0]), np.interp(at, arc, curve[:, 1])]) - self.pos
            points += [c * v[0] + s * v[1], c * v[1] - s * v[0]]
            h = end if at >= arc[-1] else float(np.interp(at, arc, heading))
            faces += [math.sin(h - self.yaw), math.cos(h - self.yaw)]
        left = min(float(arc[-1]) - self.along, self.cap)
        return np.array(points + faces + [left, math.sin(end - self.yaw), math.cos(end - self.yaw)])

    def observe(self, goal: np.ndarray) -> np.ndarray:
        """The steering policy's observation (see the module's notes), `goal` the frame's goal numbers."""
        v = self.way[0][-1] - self.pos
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.concatenate([self.state, goal, [c * v[0] + s * v[1], c * v[1] - s * v[0]], self.act])

    def steering(self, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The policy's action on this frame (kept as its last), and the goal numbers and style it gives the model."""
        p, n = self.policy, len(goal)
        self.act = p(self.observe(goal))
        return (np.clip(goal + self.act[:n] * (p.hi - p.lo) / 2.0, p.lo, p.hi),
                p.base + np.maximum(self.act[n:], 0.0) @ p.axes)

    # --- the model ----------------------------------------------------------------------------------------------

    def _fk(self, mats: np.ndarray, height: float) -> np.ndarray:
        """Positions (21, 3) in her frame of the model's local rotations (21, 3, 3), the hips at (0, 0, height)."""
        world, pos = [None] * len(mats), np.zeros((len(mats), 3))
        for i, p in enumerate(self.parents):
            world[i] = mats[i] if p < 0 else world[p] @ mats[i]
            pos[i] = [0.0, 0.0, height] if p < 0 else pos[p] + world[p] @ self.offsets[i]
        return pos

    def _advance(self) -> None:
        """One model frame: her next state, and where she is and faces in the room."""
        s, fps = self.state, self.fps
        goal, style = self.goal(), self.style
        if self.policy is not None:
            goal, style = self.steering(goal)
        y = self.lower_net(np.concatenate([s, goal, style]))
        lower = unsix((s[:66] + y[:66]).reshape(-1, 6))
        height, vel, turn, logit = float(y[66]), y[67:70], float(y[70]), y[71:73]
        mats = np.zeros((len(self.parents), 3, 3))
        mats[self.lower] = lower
        ball = self._fk(mats, height)[self.balls]
        speed = (ball - carry(s[71:77].reshape(2, 3), vel, turn, fps)) * fps
        self.state = np.concatenate([six(lower).reshape(-1), [height], vel, [turn], ball.reshape(-1), speed.reshape(-1),
                                     1.0 / (1.0 + np.exp(-logit))])
        # Steering was trained only on lower-body state. Its stride mix can drive the
        # recurrent upper pose far outside the captured range during a long stand.
        upper_style = self.policy.base if self.policy is not None else style
        u = self.upper_net(np.concatenate([self.state, self.u6, upper_style]))
        # Repeatedly adding a predicted change can accumulate a neck roll over
        # many trips. Ease the feedback state itself towards the captured stand,
        # lightly in stride and faster as she settles. Gestures are layered later.
        slow = max(0.0, 1.0 - math.hypot(vel[0], vel[1]) / 0.45)
        relax = 0.015 + 0.08 * slow * slow  # per 30 Hz training frame
        predicted = self.u6 + u
        self.u6 = six(unsix((predicted + relax * (self.stand[1] - predicted)).reshape(-1, 6))).reshape(-1)
        c, sn = math.cos(self.yaw), math.sin(self.yaw)
        step = np.array([c * vel[0] - sn * vel[1], sn * vel[0] + c * vel[1]]) / fps
        for to in (self.pos + step, self.pos + [step[0], 0.0], self.pos + [0.0, step[1]], self.pos):
            if self.planner.free_point(to) or not self.planner.free_point(self.pos):
                break
        self.pos, self.yaw = to, self.yaw + turn / fps
        self.was, self.now = self.now, self._pose()

    def _pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The model's frame in the room: hips position, body rotations (the hips row world), which feet stand."""
        mats = np.zeros((len(self.parents), 3, 3))
        mats[self.lower] = unsix(self.state[:66].reshape(-1, 6))
        mats[self.upper] = unsix(self.u6.reshape(-1, 6))
        mats[0] = rot_z(self.yaw) @ mats[0]
        quats = quats_from_matrices(mats[self.order])
        return np.array([*self.pos, self.state[66]]), quats, self.state[83:85] > 0.5

    # --- MotionSource -------------------------------------------------------------------------------------------

    def command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "walk_to":
            self.way = self._route(np.array([float(cmd["x"]), float(cmd["y"])]), None)
        elif kind == "go" and cmd.get("spot") in self.spots:
            spot = self.spots[cmd["spot"]]
            self.way = self._route(np.array(spot["pos"], float), math.radians(spot["facing_deg"]))
        elif kind == "stop":  # out of her stride to a stand, straight ahead as far as the room allows
            if self.stopping:
                return  # a second stop must never move the braking target
            speed = float(np.linalg.norm(self.state[67:69]))
            if speed < STILL:
                self.way, self.along = self._stay(self.pos.copy(), self.yaw), 0.0
                self.stopping = True
                return
            ahead = min(REACH, speed * 0.5) * np.array([-math.sin(self.yaw), math.cos(self.yaw)])
            room = next((f for f in (1.0, 0.75, 0.5, 0.25) if self.planner.free_point(self.pos + f * ahead)
                         and self.planner.segment_free(self.pos, self.pos + f * ahead, CUT)), 0.0)
            self.way = self._route(self.pos + room * ahead, self.yaw) if room else self._stay(self.pos, self.yaw)
        elif kind == "reset":  # a body that got out of its room starts again
            return self._begin()
        else:
            return
        self.stopping = kind == "stop"
        self.along = 0.0

    def step(self, dt: float) -> LiveFrame:
        self.clock += dt * self.fps
        while self.clock >= 1.0:
            self.clock -= 1.0
            self._advance()
        a = self.clock
        hips = self.was[0] + a * (self.now[0] - self.was[0])
        quats = self.was[1] + a * (_same_side(self.now[1], self.was[1]) - self.was[1])
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
        # Poses interpolate from was to now. At an integer tick the displayed
        # frame is still was, so acquiring its successor's contacts locks too soon.
        stands = self.was[2] if a < 0.5 else self.now[2]
        # where the feet are in the room, as the model has them
        m = matrices(quats)
        world, pos = [None] * len(quats), np.zeros((len(quats), 3))
        for i, p in enumerate(self.live_parents):
            world[i] = m[i] if p < 0 else world[p] @ m[i]
            pos[i] = hips if p < 0 else pos[p] + world[p] @ self.live_offsets[i]
        balls, feet = np.empty((2, 3)), np.empty((2, 4))
        for s, (_, _, foot, *_) in enumerate(self.footing.legs):
            raw = pos[self.toes[s]]
            if stands[s]:
                if self.lock[s] is None:
                    self.lock[s] = np.array([raw[0], raw[1], self.floor])
                balls[s] = self.lock[s]
            else:
                if self.lock[s] is not None:
                    self.shed[s], self.lock[s] = (self.lock[s] - raw, 0.0), None
                off, since = self.shed[s]
                balls[s] = raw + off * (1.0 - smoothstep(since / SHED))
                self.shed[s] = (off, since + dt)
            feet[s] = quats_from_matrices(world[foot])
        hips, quats = self.footing.solve([hips, quats, balls, feet], stands, dt)
        self.time += dt
        arms = matrices(quats[self.arm_rows])  # her fingers curl a little more as each arm hangs further forward
        fingers = self.gait.fingers(self.time, [float(sgn * (arms[k] @ arms[k + 1])[1, 0]) for k, sgn in ((0, -1.0), (2, 1.0))])
        return LiveFrame(self.time, hips.astype(np.float32), np.concatenate([quats, fingers]).astype(np.float32))
