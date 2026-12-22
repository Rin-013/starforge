# SPDX-License-Identifier: Apache-2.0

"""Her locomotion from a library of whole trips, each from a stand to a stand (tools/make_trips.py makes one for an
avatar): she never plays a walk cut together from pieces, she goes over from one whole trip to another.

Every other frame of every trip, and of its mirror image, is a place to come in: it knows how the body stands and moves
there, where the rest of the trip leads from there, how it leaves her facing and how many steps that takes. Asked to go
somewhere, she takes a place whose body is like hers and whose rest leads there. What is still missing to the goal is
spread over the steps left (clipwalk.Reel places every frame, holds the standing feet and re-solves the legs). Asked anew
in mid-step she goes over at once where another trip continues her step well, else at the foot's landing. A goal that no
trip reaches is walked toward by the one that comes nearest, and looked for again at every landing.

Trips that fit about equally well are drawn by lot, the lately used ones least, and each is walked at a slightly
different pace, by how she feels; so the way, the steps and the first foot differ from one time to the next. Coming to a stand she stays in
the pose that trip ended in, alive (standing.Life), and after a while may take a small step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from starforge.core.schema import quat_mul
from starforge.live.clipwalk import CUT, MIN_WALK, SETTLED, SHED, ClipController, Reel, Track, _smooth, _yaw_quat
from starforge.live.contract import LiveFrame
from starforge.live.footik import rot_z
from starforge.live.gait import spring, wrap
from starforge.live.retarget import Clip, matrices, mirrored, runs
from starforge.live.rig import Rig

STILL = 0.05  # m/s: hips slower than this stand
EVERY = 2  # clip frames from one place to come in to the next
LIKE = ((6, 0.07), (6, 0.7), (2, 0.25), (1, 1.5), (6, 0.5), (1, 0.12))  # the columns that say how a body stands and moves, and the
# difference in them that counts as one: the feet from the hips (m), their speed and the hips' (m/s), how fast the hips
# turn (radians/s), the way each upper arm points, how soon the foot in the air lands (s)
FAR, TURN = 0.10, math.radians(14.0)  # what one step may be moved, and turned, to bring her to the goal
SHORT, ASKEW = 0.1, math.radians(20.0)  # missing the goal by this much more counts as one
AROUND = math.radians(60.0)  # where no facing is asked, one this far off the way she came counts as much
SECOND, LEAN = 0.7, 6  # ... and one more second on the way as this. A trip is begun at least this many frames before
LIFT = 2.0  # ... its first foot lifts, as she leans; and one more second of that counts as this
WAITS, PAUSE = 4.0, 0.2  # ... and one more second of standing on both feet between two of its steps, beyond so many: she
# has turned and then waits with bent knees before she goes
CHANCE, AGAIN, RECENT = 0.5, 6.0, 40.0  # how much luck weighs; and having been played just now; fading over so many trips
SMOOTH, WAITED = 3.0, 20.0  # in mid-step she goes over where the bodies differ by less than this, and by so much more for
# every second she was not answered; at a landing, or coming to a stand, always
WHIM = 0.25  # how often she goes over to another trip at a landing though nothing new was asked, where one follows smoothly
PACE = 0.07  # a trip is walked up to this share quicker or slower than it was made ...
HASTE = 1.2  # m/s: ... but never faster than this, also where it is stretched to reach the goal: she is in no hurry
WIDE = 0.2  # m: past the walkable floor her hips never come further than this, where no trip keeps to it
REST = (2.0, 3.5)  # s: she thinks of taking a small step after standing this long (between) ...
FIDGET = 0.2  # ... and does so this often
HANGS = 0.65  # s: longer than this a foot is not kept in the air by being led elsewhere
LEADS, ROUND, NEAR, QUICK = 0.7, math.radians(65.0), 0.4, 8.0  # her head turns this share of the way to where she goes, at
# most so far (radians), while it is further off than this (m); and how fast (1/s)
GLANCE = ((1.5, 6.0), (0.5, 1.2), (math.radians(10.0), math.radians(28.0)))  # walking she glances aside after so many
# seconds, for so many, so far (between)
AHEAD = 24  # of the best places, how many are tried for keeping to the floor
BEHIND = 0.05  # m: by the time a trip lifts a foot she stands on, her hips may be this much further from it than they were in
# the trip itself, else they dip to reach it; and this much more counts as one


@dataclass
class _Body:
    """What of a body in motion is compared: LIKE's columns, which feet stand and whether one is about to lift, where the hips are and face."""
    like: np.ndarray
    stands: int
    lifts: bool
    hips: np.ndarray
    facing: float

    @property
    def still(self) -> bool:
        """She is as good as standing: both feet down and her hips slow."""
        return self.stands == 3 and np.linalg.norm(self.like[12:14]) < 0.5


def _lifts(planted: np.ndarray, at: np.ndarray | int) -> np.ndarray:
    """Whether a foot that stands at a frame is off the floor two frames on."""
    return (planted[at] & ~planted[np.minimum(np.asarray(at) + 2, len(planted) - 1)]).any(-1)


class Places:
    """Every place to come in, of all trips and (rows after them, in the same order) of their mirror images."""

    COLUMNS = ("trip", "at", "begins", "stands", "lifts", "steps", "lift", "waits", "time", "to", "turn", "goes", "like")

    def __init__(self, tracks: list[Track]):
        rows, self.ends = {k: [] for k in self.COLUMNS}, []
        for k, t in enumerate(tracks):
            c, fps, n = t.clip, t.clip.fps, len(t.yaw)
            facing, hips = t.yaw + t.off, c.root.astype(float)
            v = np.gradient(_smooth(hips[:, :2], 2), axis=0) * fps
            moving = np.flatnonzero((np.linalg.norm(v, axis=1) > STILL) | ~c.planted.all(axis=1))
            lands = np.array(sorted(b + 1 for s in (0, 1) for _, b in runs(~c.planted[:, s]) if b + 1 < n))
            first, end = max(int(moving[0]) - 2, 0), min(int(max(moving[-1], lands[-1])) + 3, n - 1)
            up = int(np.argmin(c.planted.all(axis=1)))  # her first foot leaves the floor
            waits, steps = np.zeros(n), runs(~c.planted.all(axis=1))  # how long she still stands so, from each frame on
            for (_, a), (b, _) in zip(steps, steps[1:]):
                waits[:b] += max((b - a - 1) / fps - PAUSE, 0.0)
            at = np.arange(first, int(lands[-1]) - 2, EVERY)
            cos, sin = np.cos(facing), np.sin(facing)

            def own(x: np.ndarray) -> np.ndarray:  # (n, 2 or 3) room vectors in each frame's own axes: right, ahead, up
                return np.concatenate([np.stack([cos * x[:, 0] + sin * x[:, 1], cos * x[:, 1] - sin * x[:, 0]], 1), x[:, 2:]], 1)
            feet = [own(t.ball[:, s] - hips * [1.0, 1.0, 0.0]) for s in (0, 1)]
            speeds = [own(np.gradient(t.ball[:, s], axis=0) * fps) for s in (0, 1)]
            arms = [matrices(c.quats[:, c.bones.index(b)])[:, :, 0] for b in ("leftUpperArm", "rightUpperArm")]
            soon = lands[np.minimum(np.searchsorted(lands, np.arange(n) + 1), len(lands) - 1)] - np.arange(n)
            soon = np.where(c.planted.all(axis=1), 0.0, soon / fps)
            like = np.concatenate(feet + speeds + [own(v), np.gradient(facing)[:, None] * fps] + arms + [soon[:, None]], 1)
            left = hips[end, :2] - hips[:, :2]
            off = [np.minimum.accumulate(np.where(c.planted[::-1, s], n, np.arange(n)[::-1]))[::-1].clip(max=end) for s in (0, 1)]
            goes = np.concatenate([own(hips[k, :2] - hips[:, :2]) for k in off], 1)  # how far her hips go before each foot lifts
            for name, value in (("trip", np.full(len(at), k)), ("at", at), ("begins", at < max(up - LEAN, first + 1)),
                                ("lift", np.maximum(up - at, 0) / fps),
                                ("stands", c.planted[at] @ [1, 2]), ("lifts", _lifts(c.planted, at)), ("waits", waits[at]),
                                ("steps", (lands > at[:, None]).sum(1)),
                                ("time", (end - at) / fps), ("to", own(left)[at]), ("turn", facing[end] - facing[at]), ("goes", goes[at]),
                                ("like", like[at])):
                rows[name].append(value)
            self.ends.append(end)
        for name, parts in rows.items():
            setattr(self, name, np.concatenate([np.concatenate(parts)] * 2))
        half, scale = len(self.at) // 2, np.concatenate([np.full(width, 1.0 / one) for width, one in LIKE])
        self.trip[half:] += len(tracks)
        self.stands[half:] = np.array([0, 2, 1, 3])[self.stands[half:]]
        self.to[half:, 0] *= -1.0
        self.turn[half:] *= -1.0
        self.goes[half:] = self.goes[half:][:, [2, 3, 0, 1]] * [-1.0, 1.0, -1.0, 1.0]
        self.like[half:] = self.like[half:][:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14, 18, 19, 20, 15, 16, 17, 21]]
        # across turns round; the arms' own x axes point the other way in a mirror, so there it is the rest that does
        self.like[half:] *= [-1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, -1, 1]
        self.scale, self.to = scale, self.to.astype(np.float32)
        # sorted by which feet stand, the begins last, so that what is searched lies together
        kind = np.where(self.begins, 4, self.stands)
        order = np.argsort(kind, kind="stable")
        for name in self.COLUMNS:
            setattr(self, name, getattr(self, name)[order])
        self.like = (self.like * scale).astype(np.float32)
        self.where = [slice(*np.searchsorted(kind[order], (k, k + 1))) for k in range(5)]


class TripController(ClipController):
    """MotionSource: she goes about on whole trips, `clips`."""

    def __init__(self, rig: Rig, room: dict, clips: dict[str, Clip], seed: int = 0):
        self.trips, self.now = [Track.of(c, rig) for c in clips.values()], None  # now: (track, frame) she last came to
        self.places = Places(self.trips)
        body = next(iter(clips.values())).bones
        self.neck = [body.index(b) for b in ("neck", "head")]
        self.played, self.count = np.full(len(clips), -1e9), 0  # when each trip was last played, counted in trips
        super().__init__(rig, room, {"idle": next(iter(clips.values()))}, seed)

    # --- standing ---------------------------------------------------------------------------------------------

    def _next_idle(self) -> str:
        """The pose she came to stand in, held."""
        if self.now is None:
            self.now = self._track(int(self.rng.integers(2 * len(self.trips)))), 0
        t, k = self.now
        n = round(self.rng.uniform(*REST) * t.clip.fps)
        clip = Clip(t.clip.bones, t.clip.fps, *(np.repeat(v[k:k + 1], n, 0) for v in (t.clip.root, t.clip.quats)), np.ones((n, 2), bool))
        self.tracks["idle"] = Track(clip, *(np.repeat(v[k:k + 1], n, 0) for v in (t.ball, t.centre, t.yaw + t.off)), np.zeros(n), 0, n - 1,
                                    np.zeros(n))
        return "idle"

    # --- going ------------------------------------------------------------------------------------------------

    def _track(self, k: int) -> Track:
        t = self.trips[k % len(self.trips)]
        if k < len(self.trips):
            return t
        return Track(mirrored(t.clip), t.ball[:, ::-1] * [-1.0, 1.0, 1.0], t.centre * [-1.0, 1.0], -t.yaw, t.dist, t.first, t.last, -t.off)

    def _begin(self) -> None:
        self.via, self.asked, self.dt = False, 0.0, 1.0 / 60.0  # via: the trip in play does not reach the goal
        self.whim, self.whims, self.taken = False, 0.0, None  # taken: what _laid takes, of the trip she goes over to next
        self.look, self.look_v, self.glance = 0.0, 0.0, (0.0, 0.0, 0.0)  # glance: when, for how long, how far aside
        super()._begin()
        self.spot = self.home.copy(), self._body().facing  # where she last came to a stand, and her facing there: her small
        # steps keep to it

    def command(self, cmd: dict) -> None:
        super().command(cmd)
        if cmd.get("type") == "mood":  # what she feels changes nothing of where she is going
            return
        self.whim = False
        if self.fresh:
            self.asked, self.via = self.time, False

    def step(self, dt: float) -> LiveFrame:
        self.dt = dt
        if self.taken is not None:  # chosen the step before: finding a trip and laying it out are too much work for one step
            placed, self.taken = self.taken, None
            self._play("walk", self._laid(*placed))
        elif self.kind == "walk" and not self.fresh and self.goal is not None and self.at >= self.whims:
            self.whims = next((a for a in sorted(a for part in self.reel.stances for a, _ in part) if a > self.at), math.inf)
            self.fresh = self.whim = self.rng.random() < WHIM
        frame = super().step(dt)
        self.look, self.look_v = spring(self.look, self.look_v, self._looks(), QUICK, dt)
        half = _yaw_quat(0.5 * self.look)
        for row in self.neck:
            frame.rotations[row] = quat_mul(half, frame.rotations[row].astype(float))
        return frame

    def _looks(self) -> float:
        """How far round from where she faces her head turns: to where she is about to go, before her feet take her there;
        and on the way now and then aside."""
        if self.kind != "walk":
            self.glance = self.time + self.rng.uniform(*GLANCE[0]), 0.0, 0.0
            return 0.0
        if self.time > self.glance[0] + self.glance[1]:
            self.glance = (self.time + self.rng.uniform(*GLANCE[0]), self.rng.uniform(*GLANCE[1]),
                           self.rng.uniform(*GLANCE[2]) * self.rng.choice((-1.0, 1.0)))
        aside = self.glance[2] if self.time > self.glance[0] else 0.0
        if self.goal is None:
            return aside
        m, to = matrices(self.last[1][0]), self.goal[0] - self.last[0][:2]
        if float(np.linalg.norm(to)) < NEAR:
            return aside
        round_ = wrap(math.atan2(-to[0], to[1]) - math.atan2(-m[0, 1], m[1, 1]))
        if abs(round_) > 2.6:  # behind her: over the shoulder she looks over already
            round_ = math.copysign(round_, self.look)
        return LEADS * min(max(round_, -ROUND), ROUND) + aside

    def _next(self, running: bool = False) -> None:
        """Choose what follows: toward the goal if there is one, else stand. In mid-step, only if it follows smoothly."""
        body, limit, target, facing, whim = self._body(), None, None, None, self.whim
        self.whim = False
        if running:
            i = min(int(self.at), len(self.reel.planted) - 1)
            landed = bool((self.reel.planted[i] & ~self.reel.planted[max(i - EVERY, 0)]).any())
            free = landed or body.still
            limit = SMOOTH if whim else None if free else SMOOTH + WAITED * (self.time - self.asked)
            # a foot that lands sooner than SHED cannot be led elsewhere: it comes down first; and one that is just leaving
            # the floor goes up first
            if not landed and body.lifts or not free and (self.via or 0.0 < body.like[-1] * LIKE[-1][1] < SHED):
                self.fresh = True
                return
        if self.halt and not running:
            self.halt, self.spot = False, (body.hips[:2], body.facing)
        elif self.goal is not None and not self.halt:
            points = self.planner.plan(self.pos.copy(), self.goal[0])
            target, facing = points[min(1, len(points) - 1)], self.goal[1] if len(points) < 3 else None
            far, askew = float(np.linalg.norm(target - body.hips[:2])), 0.0 if facing is None else abs(wrap(facing - body.facing))
            if not running and len(points) < 3 and far <= MIN_WALK and askew <= SETTLED:
                self.spot, self.goal, target = (target, body.facing), None, None
        if target is None and self.kind == "idle" and self.rng.random() < FIDGET:
            target, facing = self.spot[0] + self.rng.normal(0.0, 0.03, 2), self.spot[1] + self.rng.normal(0.0, 0.1)
        if target is not None or running:
            left = (len(self.reel.planted) - self.at) / self.reel.fps if whim else math.inf  # a whim is no reason to be later
            found = self._found(body, target, facing, not running, limit, left)
            if found is not None:
                fits, placed = found
                if running and (self.via or whim) and not fits:  # no better than the trip she is on
                    self.fresh = not whim
                    return
                self.via = self.fresh = self.goal is not None and not (fits and len(points) < 3)
                self.taken = placed
                return
            if running:
                self.fresh = not whim  # none follows: she looks again at once, or walks on as she did
                return
        if self.kind != "idle":
            self.life.begin(self.time)
        self._play("idle", self._alive(self._standing(self.tracks[self._next_idle()])))

    def _body(self) -> _Body:
        """Her own body as the places are described: from the last two frames."""
        hips, q, balls, _ = self.last if self.last is not None else self.reel.pose(0.0)
        was = self.prev if self.prev is not None else (hips, q, balls)
        m, before = matrices(q[[0, *self.arm_rows[1::2]]]), matrices(was[1][0])
        facing = math.atan2(-m[0, 0, 1], m[0, 1, 1])
        turned = wrap(facing - math.atan2(-before[0, 1], before[1, 1]))
        own = rot_z(facing)  # rows times it: the room's axes to her own
        down, soon = self.reel.planted[min(int(self.at), len(self.reel.planted) - 1):], 0.0  # a foot that lands now stands
        if not down[0].all():
            up = ~down[:, int(np.argmin(down[0]))]
            soon = float(np.argmin(up) if not up.all() else len(up)) / self.reel.fps
        like = np.concatenate([((balls - hips * [1.0, 1.0, 0.0]) @ own).ravel(), ((balls - was[2]) @ own).ravel() / self.dt,
                               ((hips - was[0]) @ own)[:2] / self.dt, [turned / self.dt], m[1:, :, 0].ravel(), [soon]])
        return _Body(like * self.places.scale, int(down[0] @ [1, 2]), bool(_lifts(down, 0)), hips, facing)

    def _found(self, body: _Body, target: np.ndarray | None, facing: float | None, standing: bool, limit: float | None,
               left: float):
        """The trip to go over to: (whether it gets there, what _laid takes); None if none follows more smoothly than
        `limit` and takes no longer than `left` (s). With no `target`, one that soon comes to a stand."""
        p, rows, cost = self.places, [], []
        for part in ([4] if standing else [body.stands, 4] if body.still else [body.stands]):
            apart = p.like[p.where[part]] - body.like.astype(np.float32)
            rows.append(np.arange(p.where[part].start, p.where[part].stop))
            cost.append(np.einsum("ij,ij->i", apart, apart))
        rows, cost = np.concatenate(rows), np.concatenate(cost)
        if limit is not None:
            lands = p.like[rows, -1] * LIKE[-1][1]  # the foot in the air must have time to be led there, and not hang
            good = (cost < limit) & ((body.stands == 3) | (lands >= SHED) & (lands < HANGS - max(self.footing.air)))
            good &= p.time[rows] <= left
            rows, cost = rows[good], cost[good]
        rows, cost = rows[~p.lifts[rows]], cost[~p.lifts[rows]]  # a foot that stands at rest is not torn off the floor
        if not len(rows):
            return None
        for s in (0, 1):
            if body.stands >> s & 1:
                goes, feet, at = p.goes[rows, 2 * s:2 * s + 2], slice(3 * s, 3 * s + 2), LIKE[0][1]
                far = np.linalg.norm(goes - body.like[feet] * at, axis=1) - np.linalg.norm(goes - p.like[rows, feet] * at, axis=1)
                cost = cost + (np.maximum(far - BEHIND, 0.0) / BEHIND) ** 2 * (p.stands[rows] >> s & 1)
        missed = np.zeros(len(rows), bool)
        if target is None:
            cost = cost + 3.0 * p.time[rows]
        else:
            to = ((target - body.hips[:2]) @ rot_z(body.facing)[:2, :2]).astype(np.float32)
            off, can = np.linalg.norm(p.to[rows] - to, axis=1), FAR * p.steps[rows]
            cost = cost + SECOND * p.time[rows] + LIFT * p.lift[rows] + WAITS * p.waits[rows]
            cost += np.minimum(off / can, 1.0) ** 2 + (np.maximum(off - can, 0.0) / SHORT) ** 2
            missed = off > can
            if facing is None:
                cost += (np.abs(wrap(p.turn[rows] - math.atan2(-to[0], to[1]))) / AROUND) ** 2
            else:
                off, can = np.abs(wrap(p.turn[rows] - wrap(facing - body.facing))), TURN * p.steps[rows]
                cost += np.minimum(off / can, 1.0) ** 2 + (np.maximum(off - can, 0.0) / ASKEW) ** 2
                missed |= off > can
        cost = cost + AGAIN * np.exp((self.played - self.count) / RECENT)[p.trip[rows] % len(self.trips)]
        cost += CHANCE * self.rng.gumbel(size=len(rows))
        best = (WIDE, None)
        near = np.argpartition(cost, AHEAD)[:AHEAD] if len(cost) > AHEAD else np.arange(len(cost))
        for j in near[np.argsort(cost[near])]:
            placed = self._placed(int(rows[j]), body, target, facing)
            out = self._outside(placed[2])
            if out < best[0] or best[1] is None:
                best = out, (not missed[j], placed)
            if out <= CUT:
                break
        return best[1]

    def _placed(self, j: int, body: _Body, target: np.ndarray | None, facing: float | None) -> tuple:
        """Place j where she is: its track, its frames, and where its trajectory goes. What its end misses the goal and
        the facing by is made up as her feet travel, as far as the steps left can."""
        p = self.places
        trip, a, steps = int(p.trip[j]), int(p.at[j]), int(p.steps[j])
        track, b = self._track(trip), p.ends[trip % len(self.trips)] + 1
        turn = body.facing - float(track.yaw[a] + track.off[a])
        by = rot_z(turn)[:2, :2]
        root = track.clip.root[a:b, :2].astype(float)
        pos = body.hips[:2] + (track.centre[a:b] - root[0]) @ by.T
        ball, up = track.ball[a:b, :, :2], ~track.clip.planted[a:b]
        share = np.cumsum(np.sum(np.linalg.norm(np.diff(ball, axis=0, prepend=ball[:1]), axis=2) * up, axis=1))
        share = _smooth((share / max(share[-1], 1e-9))[:, None], 3)
        heads = track.yaw[a:b] + turn
        if target is not None:
            miss = target - (body.hips[:2] + by @ (root[-1] - root[0]))
            pos = pos + share * miss * min(FAR * steps / max(float(np.linalg.norm(miss)), 1e-9), 1.0)
            if facing is not None:
                miss = wrap(facing - heads[-1] - float(track.off[b - 1]))
                heads = heads + share[:, 0] * min(max(miss, -TURN * steps), TURN * steps)
        return track, (a, b), pos, heads, trip

    def _outside(self, pos: np.ndarray) -> float:
        """How far a way leaves the floor she may walk, beyond where it begins (m)."""
        lo, hi = self.planner.lo, self.planner.hi
        deep = [np.max(np.maximum(lo - pos, pos - hi), axis=1)] + [np.minimum(pos - l, h - pos).min(axis=1) for l, h in self.planner.boxes]
        return max(float(np.max(d)) if np.max(d) > max(d[0], 0.0) + 1e-9 else 0.0 for d in deep)

    def _laid(self, track: Track, cut: tuple[int, int], pos: np.ndarray, heads: np.ndarray, trip: int) -> Reel:
        self.count += 1
        self.played[trip % len(self.trips)] = self.count
        self.now, self.whims = (track, cut[1] - 1), EVERY + 1  # whims: the next landing at which she may
        reel = Reel(track, [cut], self.floor)
        reel.holds = True
        fast = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).max(initial=0.0)) * reel.fps
        reel.fps *= min((1.0 + PACE * self.rng.uniform(-1.0, 1.0)) * self.holds.pace, HASTE / max(fast, 1e-9))
        reel.to_pos, reel.to_yaw = pos, heads
        reel.splices = list(range(EVERY, len(reel.yaw), EVERY))  # where a new command is taken up
        reel.bake(self.legs, self.upper + self.lower)
        return reel
