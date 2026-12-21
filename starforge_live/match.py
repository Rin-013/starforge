# SPDX-License-Identifier: Apache-2.0

"""Her locomotion by motion matching: the frames she walks with are chosen as she goes, from any number of takes.

Every frame of every take is described by where its body goes over the next second (in the frame's own axes), where
its feet are, and how they and the hips move. While she walks, a few times a second the frame in play is compared
with all of them: where another continues her pose better along the way she wants to go, she goes on from that one.
So her start, her steady steps, her turns and her stop come from whichever takes hold them, and a set of takes needs
no cutting by hand. How fast she wants to go is read from the takes too: the pace they walk at, and how quickly they
gain it from a stand and shed it into one.

What is played is still a reel (clipwalk.Reel): laid along the planned curve, its planted feet pinned, the legs
re-solved, and what the frames before were doing dies away over it. Standing, the turn on the spot and the commands
are the clip controller's.
"""

from __future__ import annotations

import math

import numpy as np

from starforge_live.clipwalk import CUT, MIN_WALK, ClipController, Reel, Track
from starforge_live.contract import LiveFrame
from starforge_live.gait import smoothstep
from starforge_live.retarget import Clip
from starforge_live.rig import Rig

RATE = 30.0  # frames per second of the takes every count of clip frames here is written for; other takes are refused
HORIZON = (10, 20, 30)  # clip frames ahead at which a frame's own path is described (to one second)
EVERY = 6  # clip frames between two comparisons
SPAN = 90  # clip frames of a take laid out at once
APART = ((6, 0.5), (6, 1.0), (6, 0.15), (6, 1.0), (3, 0.4), (2, 0.35))  # the columns of a row, and the difference in
# them that counts as one: the path's positions (m) and its facings (two numbers per horizon each), the feet (m), the
# feet's speed and the hips' speed (m/s), and her hips' facing against the way she goes (its sine and cosine). The
# reel is laid along the way whatever its take's own path, so her pose going on unbroken counts for more than the
# path fitting closely.
KEEP = 0.5  # another frame must fit this much better than going on does (squared differences, summed)
SHORTEN = 2.0  # a frame whose strides would be shortened to the share f fits worse by this times -log(f)
WANDER = 1.0  # ... and one that does not lead to a stand at the way's end by this, once another could
GAIN, BRAKE = 1.0, 1.0  # how fast she gains and sheds speed (m/s^2) where no take of the set shows it
STILL = 0.1  # slower than this she stands (m/s)
REACH = 0.8  # a stop out of her stride is asked for this far ahead (m)
FACE = 0.7  # a take that would leave her hips facing otherwise than asked where the way ends: the difference (sine and
# cosine) that counts as one. A turn on the spot can still follow, so this weighs less than her pose going on unbroken


def braking_reach(speed: float, cruise: float) -> float:
    """Room for the foot already leaving the ground, up to a full stopping stride (metres)."""
    # A short shuffle can plant almost in place. Once established in a stride give the
    # matcher the full distance so it needn't fold the knee to shorten a moving step.
    shuffle = 0.12
    return shuffle + (REACH - shuffle) * smoothstep((speed / cruise - 0.40) / 0.30)


class Library:
    """Every frame of a set of tracks as a row of numbers to compare, which rows she may go on from, and the pace of
    the set: `cruise` (m/s), `gain` and `brake` (m/s^2)."""

    def __init__(self, tracks: dict[str, Track], walks: set[str]):
        self.names, self.start, self.stops = list(tracks), {}, {}
        raw, take, frame, speed, can, left, slows, gains, brakes, ends = [], [], [], [], [], [], [], [], [], []
        for k, (name, t) in enumerate(tracks.items()):
            n, fps = len(t.yaw), t.clip.fps
            if abs(fps - RATE) > 0.01:
                raise ValueError(f"take {name} runs at {fps:g} frames per second; the matcher is written for {RATE:g}")
            c, s = np.cos(t.yaw), np.sin(t.yaw)

            def own(v: np.ndarray) -> np.ndarray:  # room vectors (n, 2) in each frame's own axes: across, along
                return np.stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0]], axis=1)

            ahead = [np.minimum(np.arange(n) + h, n - 1) for h in HORIZON]
            path = [own(t.centre[a] - t.centre) for a in ahead]
            faces = [np.stack([np.sin(t.yaw[a] - t.yaw), np.cos(t.yaw[a] - t.yaw)], axis=1) for a in ahead]
            ball_v = np.gradient(t.ball, axis=0) * fps
            hips_v = np.gradient(t.clip.root.astype(float), axis=0) * fps
            feet = [np.concatenate([own(t.ball[:, side, :2] - t.centre), t.ball[:, side, 2:]], axis=1) for side in (0, 1)]
            feet_v = [np.concatenate([own(ball_v[:, side, :2]), ball_v[:, side, 2:]], axis=1) for side in (0, 1)]
            turned = np.stack([np.sin(t.off), np.cos(t.off)], axis=1)
            raw.append(np.concatenate(path + faces + feet + feet_v + [own(hips_v[:, :2]), hips_v[:, 2:], turned], axis=1))
            pace = np.gradient(t.dist) * fps
            top = float(pace.max())
            self.start[name] = sum(len(r) for r in raw[:-1])
            self.stops[name] = bool(pace[-HORIZON[0]:].max() < STILL)  # the take ends with her standing
            # a take that ends in mid-stride says nothing true about what follows its last second
            last = n - 3 if self.stops[name] else n - HORIZON[-1]
            can.append((np.arange(n) < last) & (name in walks))
            left.append(t.dist[-1] - t.dist if self.stops[name] else np.full(n, np.inf))
            take.append(np.full(n, k))
            ends.append(np.tile(turned[-1], (n, 1)))
            frame.append(np.arange(n))
            speed.append(pace)
            slows.append(np.zeros(n, dtype=bool))
            if name in walks and top > 4.0 * STILL:
                if pace[0] < STILL:  # it leaves a stand: from her first movement to nine tenths of its pace
                    a, b = int(np.argmax(pace >= STILL)), int(np.argmax(pace >= 0.9 * top))
                    gains += [(pace[b] - pace[a]) * fps / (b - a)] if b > a else []
                if self.stops[name]:  # it ends in one: from the last of its pace to her last movement
                    a, b = n - 1 - int(np.argmax(pace[::-1] >= 0.9 * top)), n - 1 - int(np.argmax(pace[::-1] >= STILL))
                    brakes += [pace[a] ** 2 / (2.0 * (t.dist[b] - t.dist[a]))] if t.dist[b] > t.dist[a] else []
                    slows[-1][a:] = True
        raw = np.concatenate(raw)
        self.take, self.frame, self.speed, self.can, self.left, self.slows, self.ends = (
            np.concatenate(v) for v in (take, frame, speed, can, left, slows, ends))
        self.longest = float(np.max(self.left[self.can & np.isfinite(self.left)], initial=0.0))  # the longest way to a stand
        moving = self.can & (self.speed > STILL)
        self.cruise = float(np.percentile(self.speed[moving], 75)) if moving.any() else 1.0
        self.gain, self.brake = float(np.median(gains or [GAIN])), float(np.median(brakes or [BRAKE]))
        self.scale = np.concatenate([np.full(width, 1.0 / apart) for width, apart in APART])
        self.rows = raw * self.scale

    def lands(self, left: float) -> np.ndarray:
        """The rows whose take comes to its stand at least `left` metres on: with her strides shortened, it does so
        where the way ends."""
        return np.isfinite(self.left) & (self.left >= left - 0.05)

    def strides(self, left: float) -> np.ndarray:
        """For every row, how far its strides are shortened so that its take's last step lands `left` metres on."""
        return np.where(self.lands(left), np.clip(left / np.maximum(self.left, 1e-6), 0.0, 1.0), 1.0)

    def best(self, query: np.ndarray, row: int, must: bool, left: float, reach: float, end: float | None = None) -> int | None:
        """The row to go on from, or None to keep playing `row`: another row is taken only if it fits `query` better
        by KEEP than going on does, unless she `must` have one (it may then be `row` itself). A row's own path counts
        as she would walk it, `left` metres before the way's end. She never goes on from a row that is coming to a
        stand short of the way's end, and within `reach` of it (the room she needs to shed her speed) only from rows
        that come to their stand there. With `end`, how her hips are to face against the way where it ends, a row
        whose take comes to its stand there facing otherwise fits worse."""
        apart, stride, lands = self.rows - query, self.strides(left), self.lands(left)
        apart[:, :6] = self.rows[:, :6] * stride[:, None] - query[:6]
        cost = np.sum(apart ** 2, axis=1) - SHORTEN * np.log(np.maximum(stride, 1e-3))
        cost += WANDER * (~lands & (left < self.longest))
        if end is not None:
            cost += lands * np.sum((self.ends - [math.sin(end), math.cos(end)]) ** 2, axis=1) / FACE ** 2
        cost[~(self.can & (lands if left <= reach else lands | ~self.slows))] = np.inf
        j = int(np.argmin(cost))
        if not np.isfinite(cost[j]):
            return None
        near = self.take[j] == self.take[row] and abs(int(self.frame[j]) - int(self.frame[row])) <= EVERY
        if not must and np.isfinite(cost[row]) and (near or cost[j] > cost[row] - KEEP):
            return None
        return j


class MatchController(ClipController):
    """MotionSource: the clip controller with its walk matched frame by frame. `clips` holds "turn_left...",
    "turn_right..." and "idle..." as the clip controller's does and, under any other names, the takes she walks with."""

    def __init__(self, rig: Rig, room: dict, clips: dict[str, Clip], seed: int = 0):
        super().__init__(rig, room, clips, seed)
        self.library = Library(self.tracks, {n for n in clips if not n.startswith(("idle", "turn_"))})

    def _begin(self) -> None:
        self.playing = ("", 0)  # the take in play and the clip frame its reel starts at
        self.way, self.gone = None, 0.0  # the curve she walks (_curve), and how far along it her reel began
        super()._begin()

    def _standing(self, track: Track, turn: float | None = None, on: bool = False) -> Reel:
        self.playing = (next(n for n, t in self.tracks.items() if t is track), 0 if turn is None else track.first)
        return super()._standing(track, turn, on)

    def _row(self, at: float) -> int:
        name, first = self.playing
        return self.library.start[name] + min(first + int(at), len(self.tracks[name].yaw) - 1)

    def _wanted(self, s: float, speed: float) -> np.ndarray:
        """Where the way wants her over the next second, from `s` along it at `speed`, as a frame's own path is
        described: she gains speed up to the set's pace and sheds it in time to stand at the way's end."""
        curve, heading, arc = self.way
        lib, fps = self.library, self.reel.fps
        here = np.array([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])])
        yaw = float(np.interp(s, arc, heading))
        c, sn = math.cos(yaw), math.sin(yaw)
        path, faces = [], []
        for k in range(1, HORIZON[-1] + 1):
            speed = min(speed + lib.gain / fps, lib.cruise, math.sqrt(2.0 * lib.brake * max(arc[-1] - s, 0.0)))
            s = min(s + speed / fps, arc[-1])
            if k in HORIZON:
                d = np.array([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])]) - here
                turn = float(np.interp(s, arc, heading)) - yaw
                path += [c * d[0] + sn * d[1], c * d[1] - sn * d[0]]
                faces += [math.sin(turn), math.cos(turn)]
        return np.array(path + faces)

    def _matched(self, s: float, row: int, must: bool, stride: float = 1.0, off: float | None = None) -> Reel | None:
        """The reel that goes on from the best matching frame, laid along the way from `s`; None to keep playing.
        `stride` is that of the reel in play, `off` how her hips face against the way as she sets off from a stand."""
        curve, heading, arc = self.way
        lib, left = self.library, float(arc[-1] - s)
        query = lib.rows[row].copy()
        speed = float(lib.speed[row]) * stride
        query[:12] = self._wanted(s, speed) * lib.scale[:12]
        if off is not None:
            query[-2:] = np.array([math.sin(off), math.cos(off)]) * lib.scale[-2:]
        facing = None if self.goal is None else self.goal[1]
        end = None if facing is None else float(facing - heading[-1])
        j = lib.best(query, row, must, left, speed * speed / (2.0 * lib.brake), end)
        return None if j is None else self._laid(s, j)

    def _laid(self, s: float, row: int) -> Reel:
        """The reel that plays on from `row`, laid along the way from `s`."""
        curve, heading, arc = self.way
        lib = self.library
        name, first = lib.names[lib.take[row]], int(lib.frame[row])
        track = self.tracks[name]
        # Her last turn already transferred weight. Keep the take's anticipatory
        # motion but skip any longer two-foot hold before the next actual step.
        if self.kind == "turn" and s == 0.0:
            steps = np.flatnonzero(~track.clip.planted[first:].all(axis=1))
            if len(steps):
                first += max(0, int(steps[0]) - 5)
                row = lib.start[name] + first
        reel = Reel(track, [(first, min(first + SPAN, len(track.yaw)))], self.floor)
        reel.stride = float(lib.strides(float(arc[-1] - s))[row])
        along = np.minimum(s + (reel.dist - reel.dist[0]) * reel.stride, arc[-1])
        reel.to_pos = np.stack([np.interp(along, arc, curve[:, 0]), np.interp(along, arc, curve[:, 1])], axis=1)
        reel.to_yaw = np.interp(along, arc, heading)
        reel.splices = list(range(EVERY, len(reel.yaw), EVERY))  # where a new command is taken up
        reel.bake(self.legs, self.upper + self.lower)
        self.playing, self.gone = (name, first), s
        return reel

    def _starts(self) -> list[float]:
        lib = self.library
        return [-float(t.off[0]) for n, t in self.tracks.items() if lib.can[lib.start[n]] and lib.speed[lib.start[n]] < STILL]

    def _walking(self, points: list[np.ndarray], running: bool, clear: bool = False, yaw: float | None = None) -> Reel | None:
        """Along the waypoints on matched frames: from the frame in play, unless another fits the new way better.
        None if she cannot walk a curve there."""
        way = self._curve(points, clear, yaw)
        if way is None:
            return None
        row, stride, self.way = self._row(self.at), self.reel.stride if running else 1.0, way
        return self._matched(0.0, row, False, stride, None if running else self.yaw - way[1][0]) or self._laid(0.0, row)

    def _stop(self) -> None:
        """Out of her stride to a stand, straight ahead as far as the room allows."""
        speed = float(self.library.speed[self._row(self.at)]) * self.reel.stride
        ahead = braking_reach(speed, self.library.cruise) * np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        room = next((f for f in (1.0, 0.75, 0.5, 0.25) if self.planner.free_point(self.pos + f * ahead)
                     and self.planner.segment_free(self.pos, self.pos + f * ahead, CUT)), 0.0)
        self.halt = False
        self._play("walk", self._walking([self.pos.copy(), self.pos + room * ahead], True))

    def _look(self, at: float) -> None:
        """While she walks: stand where the way ends, or go on from a frame that fits better than the one in play."""
        reel = self.reel
        i = min(int(at), len(reel.yaw) - 1)
        row = self._row(at)
        s = self.gone + (reel.dist[i] - reel.dist[0]) * reel.stride
        name, first = self.playing
        left = float(self.way[2][-1] - s)
        # this take comes to its stand where the way ends: she stays with it, so that its last step lands there
        stays = self.library.stops[name] and self.library.left[row] * reel.stride >= left - 0.05
        if reel.planted[i].all() and self.library.speed[row] < STILL and left < (0.02 if stays else MIN_WALK):
            reel.end = min(reel.end, self.at)  # she stands where the way ends: what follows takes over
            return
        out = len(reel.yaw) - i <= EVERY + 2 and first + len(reel.yaw) < len(self.tracks[name].yaw)  # the reel runs out
        if stays:
            new = self._laid(s, row) if out else None
        else:
            new = self._matched(s, row, out, reel.stride)
        if new is not None:
            self._play("walk", new)

    def step(self, dt: float) -> LiveFrame:
        if self.kind == "walk" and not self.fresh:
            at = self.at + dt * self.reel.fps
            if int(at) // EVERY > int(self.at) // EVERY:
                self._look(at)
        return super().step(dt)
