# SPDX-License-Identifier: Apache-2.0

"""Her state for a mind (world.py's starforge/state): plain values only, told on joining and then when something in it
changed, at most ten times a second.

  pos      [x, y] of her hips in the room, to the centimetre (null before she was seen)
  facing   her hips' heading in degrees, 0 facing +Y, positive to her left (left out when the frame does not give it)
  moving   she has not stood a second yet
  at       the place she is at, or null
  goal     the place she is walking to, or null; goal_id the id of the go_to that chose it
  lost     she is out of the room and being put back
  channels per channel of her body layers the act in play, its id and how far through it is, 0..1 (a body with layers)
  look     where her head looks: a place's name, a point, or null (a body with layers)
"""

from __future__ import annotations

import math

import numpy as np

EVERY = 0.1  # s: told at most this often
MOVED = 0.01  # m her hips move before the change is told
TURNED = 1.0  # degrees her hips turn before the change is told


def heading(q: np.ndarray) -> float | None:
    """Degrees her front (+Y) is turned about +Z by the xyzw rotation q, positive to her left; None if not finite."""
    x, y, z, w = (float(v) for v in q)
    a = math.degrees(math.atan2(-2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z)))
    return a if math.isfinite(a) else None


def _layers(body: dict) -> dict:
    """A body's state() as plain values: progress to 0.01, a look point to the centimetre."""
    look = body.get("look")
    return {"channels": {ch: {"act": v["act"], "id": v["id"], "progress": round(float(v["progress"]), 2)}
                         for ch, v in body.items() if ch != "look"},
            "look": [round(float(v), 2) for v in look] if isinstance(look, list) else look}


def _plain(now: dict) -> dict:
    data = {"pos": None if now["pos"] is None else [round(float(v), 2) for v in now["pos"]]}
    if now["facing"] is not None:
        data["facing"] = round(now["facing"])
    data |= {k: now[k] for k in ("moving", "at", "goal", "goal_id", "lost")}
    return data | ({} if now["body"] is None else _layers(now["body"]))


def _changed(now: dict, last: dict) -> bool:
    for key, by, far in (("pos", lambda a, b: float(np.linalg.norm(a - b)), MOVED),
                         ("facing", lambda a, b: abs((a - b + 180.0) % 360.0 - 180.0), TURNED)):
        a, b = now[key], last[key]
        if (a is None) != (b is None) or (a is not None and by(a, b) >= far - 1e-9):
            return True
    same = ("moving", "at", "goal", "goal_id", "lost")
    return any(now[k] != last[k] for k in same) or (now["body"] is None) != (last["body"] is None) or \
        (now["body"] is not None and _layers(now["body"]) != _layers(last["body"]))


class StateTeller:
    """Decides when her state is told. Given her state as it is (unrounded: pos an array or None, facing degrees or
    None, moving, at, goal, goal_id, lost, body the source's state() or None), returns it as plain values or None."""

    def __init__(self):
        self.last, self.since = None, 0.0  # the state last told (unrounded), and how long ago (s)

    def opening(self, now: dict) -> dict:
        self.last, self.since = now, 0.0
        return _plain(now)

    def observe(self, now: dict, dt: float) -> dict | None:
        self.since += dt
        if self.since < EVERY - 1e-9 or not _changed(now, self.last):
            return None
        return self.opening(now)
