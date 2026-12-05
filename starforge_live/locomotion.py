# SPDX-License-Identifier: Apache-2.0

"""Her locomotion: a MotionSource that plans a path around the room's obstacles, follows it with eased speed and a
limited turn rate, and hands the trajectory to the coded gait each tick.

Commands (MotionSource.command): {"type": "walk_to", "x": .., "y": ..}, {"type": "go", "spot": name} (ends facing
the spot's facing_deg), {"type": "stop"}. A new command re-plans from wherever she is; speed and facing carry over.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import numpy as np

from starforge_live.contract import LiveFrame
from starforge_live.gait import CRUISE, Course, Gait, spring, wrap
from starforge_live.rig import Rig

ROOM_PATH = Path(__file__).with_name("room.json")
MARGIN = 0.22  # the hips path keeps this far from every obstacle (m)
CELL = 0.1  # planning grid (m)
LOOKAHEAD = 0.45  # she steers toward the path point this far ahead (m); her head looks 1.4 m ahead
ARRIVE = 0.35  # within this path length of the goal she turns to the spot's facing (m)
DECEL = 0.9  # m/s^2, the braking the speed profile plans for
SPEED_OMEGA, YAW_OMEGA = 4.0, 5.0  # critically damped springs on velocity and facing (rad/s)
MAX_TURN = 2.2  # rad/s walking; standing she turns at 0.3 rad/s until her feet step, 1.4 rad/s stepping in place


def load_room(path: str | Path = ROOM_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _yaw_of(d: np.ndarray) -> float:
    """Facing yaw of a floor direction (0 = +Y, positive turns to her left)."""
    return math.atan2(-float(d[0]), float(d[1]))


class Planner:
    """Shortest paths for her hips inside the walkable rectangle, around obstacles grown by MARGIN."""

    def __init__(self, room: dict):
        self.lo, self.hi = np.array(room["walkable"]["min"], float), np.array(room["walkable"]["max"], float)
        self.boxes = [(np.array(o["min"], float) - MARGIN, np.array(o["max"], float) + MARGIN) for o in room["obstacles"]]
        self.n = np.maximum(np.ceil((self.hi - self.lo) / CELL).astype(int), 1)
        self.step = (self.hi - self.lo) / self.n
        self.free = np.array([[self.free_point(self.center(i, j)) for j in range(self.n[1])] for i in range(self.n[0])])

    def center(self, i: int, j: int) -> np.ndarray:
        return self.lo + (np.array([i, j]) + 0.5) * self.step

    def free_point(self, p: np.ndarray) -> bool:
        return bool(np.all(p >= self.lo) and np.all(p <= self.hi)
                    and not any(np.all(p > lo) and np.all(p < hi) for lo, hi in self.boxes))

    def segment_free(self, a: np.ndarray, b: np.ndarray, cut: float = 0.0) -> bool:
        """No grown obstacle crosses the segment by more than `cut`. Out of one she stands in (her hips sway as she
        stands) the segment may lead, never deeper into it."""
        d = b - a
        for lo, hi in self.boxes:
            deep = max(cut, float(np.minimum(a - lo, hi - a).min()) + 1e-9)
            lo, hi = lo + deep, hi - deep
            t0, t1 = 0.0, 1.0
            for k in range(2):
                if abs(d[k]) < 1e-12:
                    if not lo[k] < a[k] < hi[k]:
                        t0, t1 = 1.0, 0.0
                    continue
                ta, tb = sorted(((lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]))
                t0, t1 = max(t0, ta), min(t1, tb)
            if t1 - t0 > 1e-9:
                return False
        return True

    def _cell(self, p: np.ndarray) -> tuple[int, int]:
        """The free cell nearest to p."""
        idx = np.argwhere(self.free)
        cs = self.lo + (idx + 0.5) * self.step
        return tuple(idx[int(np.argmin(np.sum((cs - p) ** 2, axis=1)))])

    def plan(self, a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        """Waypoints from a to b (b moved to the nearest free cell if it is not free)."""
        if not self.free_point(b):
            b = self.center(*self._cell(b))
        if self.segment_free(a, b):
            return [a, b]
        start, goal = self._cell(a), self._cell(b)
        cost, came, todo = {start: 0.0}, {start: None}, [(0.0, start)]
        while todo:
            _, c = heapq.heappop(todo)
            if c == goal:
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (c[0] + di, c[1] + dj)
                    if (di == dj == 0 or not (0 <= nb[0] < self.n[0] and 0 <= nb[1] < self.n[1]) or not self.free[nb]
                            or not (self.free[c[0] + di, c[1]] and self.free[c[0], c[1] + dj])):
                        continue
                    g = cost[c] + math.hypot(di * self.step[0], dj * self.step[1])
                    if g < cost.get(nb, math.inf):
                        cost[nb], came[nb] = g, c
                        heapq.heappush(todo, (g + float(np.linalg.norm(self.center(*nb) - self.center(*goal))), nb))
        if goal not in came:
            return [a]
        cells, c = [], goal
        while c is not None:
            cells.append(self.center(*c))
            c = came[c]
        pts = [a] + cells[::-1] + [b]
        out, i = [a], 0
        while i < len(pts) - 1:  # string-pull: jump to the farthest point in sight
            j = len(pts) - 1
            while j > i + 1 and not self.segment_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out


class LocomotionController:
    """MotionSource: she idles, walks to points and named spots around the room, and stops on command."""

    def __init__(self, rig: Rig, room: dict, seed: int = 0):
        self.planner = Planner(room)
        self.spots = room["spots"]
        mid = 0.5 * (self.planner.lo + self.planner.hi)
        self.pos = mid if self.planner.free_point(mid) else self.planner.center(*self.planner._cell(mid))
        self.vel, self.acc = np.zeros(2), np.zeros(2)
        self.yaw, self.yaw_v, self.yaw_tgt = 0.0, 0.0, 0.0
        self.path: list[np.ndarray] | None = None
        self.goal: np.ndarray | None = None
        self.facing: float | None = None
        self.gait = Gait(rig, seed, self.pos, self.yaw)
        self.bones = self.gait.bones
        self.time = 0.0

    def command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "walk_to":
            self._go(np.array([float(cmd["x"]), float(cmd["y"])]), None)
        elif kind == "go" and cmd.get("spot") in self.spots:
            spot = self.spots[cmd["spot"]]
            self._go(np.array(spot["pos"], float), math.radians(spot["facing_deg"]))
        elif kind == "stop":
            self.path, self.goal, self.facing, self.yaw_tgt = None, None, None, self.yaw

    def _go(self, goal: np.ndarray, facing: float | None) -> None:
        self.path = self.planner.plan(self.pos.copy(), goal)
        self.goal, self.facing = self.path[-1], facing

    def _follow(self) -> tuple[np.ndarray, float, float]:
        """Desired velocity, the path length still to go, and the world yaw her head looks toward."""
        if self.path is None:
            if self.facing is not None:
                self.yaw_tgt = self.facing
            hold = np.zeros(2) if self.goal is None else 1.5 * (self.goal - self.pos)
            return hold, 0.0, self.yaw_tgt
        pts = self.path
        best, s_best, s_acc = math.inf, 0.0, 0.0
        lengths = [float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])]
        for a, b, ln in zip(pts, pts[1:], lengths):  # where she is along the path
            t = 0.0 if ln < 1e-9 else min(max(float((self.pos - a) @ (b - a)) / (ln * ln), 0.0), 1.0)
            d = float(np.linalg.norm(a + t * (b - a) - self.pos))
            if d < best:
                best, s_best = d, s_acc + t * ln
            s_acc += ln
        remaining = max(s_acc - s_best, float(np.linalg.norm(self.goal - self.pos)))

        def at(s: float) -> np.ndarray:
            for a, b, ln in zip(pts, pts[1:], lengths):
                if s <= ln:
                    return a + (b - a) * (s / max(ln, 1e-9))
                s -= ln
            return pts[-1]

        to = at(s_best + LOOKAHEAD) - self.pos
        dist = float(np.linalg.norm(to))
        # brake for the distance left after the velocity spring's lag (2 / omega seconds), so she never overshoots
        braking = max(remaining - 2.0 * float(np.linalg.norm(self.vel)) / SPEED_OMEGA, 0.0)
        speed = min(CRUISE, math.sqrt(2.0 * DECEL * braking), 1.5 * remaining)
        if remaining > ARRIVE:
            self.yaw_tgt = _yaw_of(to)
            speed *= min(max((math.cos(wrap(self.yaw_tgt - self.yaw)) - 0.3) / 0.7, 0.0), 1.0)  # turn first, then go
            look = _yaw_of(at(s_best + 1.4) - self.pos)
        else:
            if self.facing is not None:
                self.yaw_tgt = self.facing
            look = self.yaw_tgt
        if float(np.linalg.norm(self.goal - self.pos)) < 0.02 and float(np.linalg.norm(self.vel)) < 0.05:
            self.path = None
        return (to / dist * speed if dist > 1e-6 else np.zeros(2)), remaining, look

    def _predictor(self, v_des: np.ndarray, remaining: float):
        """Where she will be, and facing, t seconds ahead: the velocity spring run forward in closed form."""
        pos, vel, acc, yaw, yaw_tgt = self.pos.copy(), self.vel.copy(), self.acc.copy(), self.yaw, self.yaw_tgt
        w = SPEED_OMEGA
        c1 = vel - v_des
        c2 = acc + w * c1

        def predict(t: float) -> tuple[np.ndarray, float]:
            e = math.exp(-w * t)
            d = v_des * t + c1 * (1.0 - e) / w + c2 * (1.0 - e * (1.0 + w * t)) / (w * w)
            n = float(np.linalg.norm(d))
            if self.path is not None and n > remaining:  # not past the goal
                d *= remaining / n
            return pos + d, yaw + min(max(wrap(yaw_tgt - yaw), -MAX_TURN * t), MAX_TURN * t)

        return predict

    def step(self, dt: float) -> LiveFrame:
        v_des, remaining, look = self._follow()
        self.vel, self.acc = spring(self.vel, self.acc, v_des, SPEED_OMEGA, dt)
        self.pos = self.pos + self.vel * dt
        yaw, yaw_v = spring(self.yaw, self.yaw_v, self.yaw + wrap(self.yaw_tgt - self.yaw), YAW_OMEGA, dt)
        turn_cap = 0.3 + 1.1 * self.gait.step_w + (MAX_TURN - 1.4) * min(float(np.linalg.norm(self.vel)) / CRUISE, 1.0)
        if abs(yaw_v) > turn_cap:
            yaw_v = math.copysign(turn_cap, yaw_v)
            yaw = self.yaw + yaw_v * dt
        self.yaw, self.yaw_v = wrap(yaw), yaw_v
        moving = bool(np.linalg.norm(v_des) > 0.03 or np.linalg.norm(self.vel) > 0.03
                      or abs(wrap(self.yaw_tgt - self.yaw)) > 12.0 * math.pi / 180.0)
        course = Course(self.pos, self.vel, self.acc, self.yaw, self.yaw_v, moving, look, self._predictor(v_des, remaining))
        hips, quats = self.gait.step(dt, course)
        self.time += dt
        return LiveFrame(self.time, hips.astype(np.float32), quats.astype(np.float32))
