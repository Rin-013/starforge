# SPDX-License-Identifier: Apache-2.0

"""A MotionSource that plays finished clips one after another: what a take looks like on her body. Held still on both
feet, between two clips or after the last, she stands and lives (standing.Settle), and her arms hang loose (arms.Arms).
finished() writes that into a clip, for players that show a clip's frames as they are."""

from __future__ import annotations

import numpy as np

from starforge.live.arms import Arms
from starforge.live.clipwalk import _same_side, _yaw_quat
from starforge.live.contract import LiveFrame
from starforge.live.gait import Gait, rot_z
from starforge.live.layers import _mul
from starforge.live.retarget import Clip, matrices
from starforge.live.rig import Rig
from starforge.live.standing import Settle

BLEND = 0.3  # s: a clip takes over from the pose the one before it ended in over this long


def _heading(q: np.ndarray) -> float:
    x, y = matrices(q)[:2, 1]
    return float(np.arctan2(-x, y))


class Playback:
    """Each clip starts where the last one left her hips and faced her; after the last she stands on in its final
    pose. A clip without fingers gets her own resting curl; a finished one is only given life after its end."""

    def __init__(self, clips: list[Clip], rig: Rig, seed: int = 0):
        gait = Gait(rig, seed, np.zeros(2), 0.0)
        body = clips[0].bones
        if any(c.bones != body for c in clips):
            raise ValueError("the clips do not drive the same bones")
        self.fingers = tuple(b for b in gait.bones if b not in gait.body and b not in body)
        self.bones = body + self.fingers
        self.gait, self.clips, self.time = gait, list(clips), 0.0
        self.settle, self.loose = Settle(rig, body, seed), Arms(rig, body)
        self.arms = [body.index(n) for n in ("leftShoulder", "leftUpperArm", "rightShoulder", "rightUpperArm")]
        self.i, self.at, self.left = 0, -1.0, None
        self.shown = None  # the last frame given
        self.turn, self.move = 0.0, np.zeros(3)  # what carries the clip in play to where she is

    def _pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.clips[self.i]
        at = min(max(self.at, 0.0) * c.fps, len(c.root) - 1.0)
        k = min(int(at), len(c.root) - 2)
        u = at - k
        q = c.quats[k] * (1.0 - u) + _same_side(c.quats[k + 1], c.quats[k]) * u
        q[0] = _mul(_yaw_quat(self.turn), q[0])
        root = rot_z(self.turn) @ (c.root[k] * (1.0 - u) + c.root[k + 1] * u) + self.move
        if self.left and self.at < BLEND:
            s = 0.5 - 0.5 * np.cos(np.pi * self.at / BLEND)
            root[2] = self.left[0][2] * (1.0 - s) + root[2] * s  # over the floor the clip already starts where she is
            q = self.left[1] * (1.0 - s) + _same_side(q, self.left[1]) * s
        return root, q / np.linalg.norm(q, axis=-1, keepdims=True), c.planted[k + round(u)]

    def step(self, dt: float) -> LiveFrame:
        if dt <= 0.0 and self.shown is not None:  # no time has passed
            return self.shown
        self.at = 0.0 if self.at < 0.0 else self.at + dt  # the first step shows the first frame
        c = self.clips[self.i]
        end = (len(c.root) - 1) / c.fps
        if self.at > end + 1e-9 and self.i + 1 < len(self.clips):
            over, self.at = self.at - end, end
            self.left = root, q = self._pose()[:2]
            self.i, self.at = self.i + 1, over
            c = self.clips[self.i]
            self.turn = _heading(q[0]) - _heading(c.quats[0, 0])
            self.move = np.append((root - rot_z(self.turn) @ c.root[0])[:2], 0.0)
        root, q, planted = self._pose()
        root, q = self.settle.step(dt, root, q, planted & (not c.finished or self.at > end + 1e-9))
        if not c.finished:
            q = self.loose.step(dt, root, q, planted)
        self.time += dt
        if self.fingers:
            a = matrices(q[self.arms])
            q = np.concatenate([q, self.gait.fingers(self.time, [float(s * (a[k] @ a[k + 1])[1, 0]) for k, s in ((0, -1.0), (2, 1.0))])])
        self.shown = LiveFrame(self.time, root.astype(np.float32), q.astype(np.float32))
        return self.shown

    def command(self, cmd: dict) -> None:
        """Nothing is asked of a take: it plays."""


def finished(clip: Clip, rig: Rig, hold: float = 0.0) -> Clip:
    """The clip as Playback shows it, and `hold` seconds of standing on in its last pose."""
    play, n = Playback([clip], rig), len(clip.root) + round(hold * clip.fps)
    frames, at = [play.step(1.0 / clip.fps) for _ in range(n)], np.minimum(np.arange(n), len(clip.root) - 1)
    bones = tuple(b for b in rig.names if b in play.bones)
    return Clip(bones, clip.fps, np.stack([f.root_position for f in frames]),
                np.stack([f.rotations for f in frames])[:, [play.bones.index(b) for b in bones]], clip.planted[at],
                None if clip.lift is None else clip.lift[at], finished=True)
