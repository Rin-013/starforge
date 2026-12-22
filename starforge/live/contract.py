# SPDX-License-Identifier: Apache-2.0

"""The live contract: what the motion side hands the stage once per tick, and how a room is described.

Engine convention (the same as starforge.core.schema): metres, seconds, right-handed, +Z up, +Y front,
+X the character's right; quaternions xyzw.

The live rig is the avatar's own VRM humanoid skeleton. Bones go by their VRM humanoid names ("hips",
"leftUpperLeg", ...). The rest pose is the VRM T-pose with every bone's axes aligned to the world axes, so
identity on every bone is the T-pose. (starforge.core's 21-joint canonical skeleton rests with its arms down:
convert before streaming.)

Stage convention (three.js with a VRM 1.0 style normalized humanoid): +Y up, +Z front, +X the character's left.

Wire format, version 1, over one WebSocket:
  server -> stage, text:    hello(...), once, first
  server -> stage, text:    gaze(point), when what she looks at changes (a source with a gaze): where her eyes go
  server -> stage, text:    {"type": "mouth", "at": s since 1970, "every": s, "shapes": [[aa, ih, ou, ee, oh], ...]}, while
                            she speaks (voice.py); no shapes: what was sent is forgotten and her mouth closes; "fresh": true:
                            what was sent before is forgotten, another voice speaks from here on
  server -> stage, text:    {"type": "mood", "label": one of mood.EASE, "strength": 0..1, "state": one of mood.STATES}, as a
                            page joins and as it changes (mood.py). Her body hears the same through command()
  server -> stage, binary:  pack(frame), once per tick: little-endian float32
                            [time, px, py, pz, (qx, qy, qz, qw) * len(bones)], stage convention
  stage -> server, text:    a command as JSON, handed to MotionSource.command unchanged,
                            e.g. {"type": "walk_to", "x": 1.0, "y": -0.5} (engine floor coordinates)

Room (room.json, engine convention, origin on the floor at the room's centre, floor at z = 0). The camera
looks in from the +Y side, so a character facing +Y faces the audience:
  size        [x, y, z] extent in metres
  walkable    {"min": [x, y], "max": [x, y]}: where the hips may be
  obstacles   [{"name", "min": [x, y], "max": [x, y]}]: floor rectangles she walks around
  spots       {name: {"pos": [x, y], "facing_deg": a}}: named places; 0 faces +Y, positive turns to her left
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

import numpy as np

WIRE_VERSION = 1


@dataclass
class LiveFrame:
    """One pose of the live rig, engine convention."""

    time: float
    root_position: np.ndarray  # (3,) world position of the hips
    rotations: np.ndarray  # (J, 4) xyzw, local and rest-relative, in the source's bone order; hips = world


class MotionSource(Protocol):
    """Anything that can drive the avatar: the stage server calls step once per tick."""

    bones: tuple[str, ...]  # VRM humanoid names, "hips" first

    def step(self, dt: float) -> LiveFrame: ...

    def command(self, cmd: dict) -> None: ...


def convert_vec(v: np.ndarray) -> np.ndarray:
    """Engine <-> stage for positions and directions (the mapping is its own inverse)."""
    v = np.asarray(v, dtype=np.float32)
    return np.stack([-v[..., 0], v[..., 2], v[..., 1]], axis=-1)


def convert_quat(q: np.ndarray) -> np.ndarray:
    """Engine <-> stage for xyzw quaternions (the mapping is its own inverse)."""
    q = np.asarray(q, dtype=np.float32)
    return np.stack([-q[..., 0], q[..., 2], q[..., 1], q[..., 3]], axis=-1)


def hello(bones: tuple[str, ...], fps: float) -> str:
    """The first message of a stream: which bones the frames carry, in order."""
    return json.dumps({"type": "hello", "version": WIRE_VERSION, "fps": float(fps), "bones": list(bones)})


def gaze(point) -> str:
    """What she looks at now: a point of the room (engine convention in, stage convention out), or None: nothing."""
    return json.dumps({"type": "gaze", "point": None if point is None else [float(v) for v in convert_vec(point)]})


def pack(frame: LiveFrame) -> bytes:
    """A frame as wire bytes (stage convention)."""
    head = np.array([frame.time], dtype="<f4")
    body = np.concatenate([convert_vec(frame.root_position), convert_quat(frame.rotations).reshape(-1)])
    return head.tobytes() + body.astype("<f4").tobytes()


def unpack(data: bytes, n_bones: int) -> LiveFrame:
    """Wire bytes back to a frame (engine convention)."""
    a = np.frombuffer(data, dtype="<f4")
    assert a.size == 4 + 4 * n_bones, f"expected {4 + 4 * n_bones} floats, got {a.size}"
    return LiveFrame(float(a[0]), convert_vec(a[1:4]), convert_quat(a[4:].reshape(n_bones, 4)))
