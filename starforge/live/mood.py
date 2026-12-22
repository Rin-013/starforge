# SPDX-License-Identifier: Apache-2.0

"""What she feels, as whoever speaks for her says it (docs/live.md, "Her feelings"), and how strongly at each moment.

The latest feeling wins and holds until the next one, whoever sent it: the sender itself says neutral when one should
fade. A label is told as it changes and its strength starts from nothing: each feeling comes at a pace of its own, and
whoever shows it (her face, her body) lets the one before go meanwhile. When who sent it is gone and nobody says it again,
she goes back to neutral. Nothing here reads words: the labels are all that is known.
"""

from __future__ import annotations

import math
import random

# How long a feeling takes to come (s, to about two thirds), and to lessen: a start is there at once, sadness sinks in.
EASE = {"neutral": (0.8, 0.8), "happy": (0.45, 1.8), "excited": (0.25, 1.4), "sassy": (0.4, 1.5), "sad": (1.3, 3.0),
        "angry": (0.5, 2.2), "surprised": (0.1, 0.7), "thinking": (0.6, 0.8), "tired": (1.6, 2.5)}
STATES = ("idle", "listening", "thinking", "speaking")
MIDDLE = (0.45, 0.65)  # a feeling told without a strength: somewhere here, drawn anew each time
SHARE = (0.88, 1.12)  # one told with a strength is shown this much weaker or stronger, never twice the same
AWAY = 12.0  # s after its sender went that a feeling, or what she does, is let go of, unless somebody says it again by then


class Mood:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.label, self.goal, self.level, self.state = "neutral", 0.0, 0.0, "idle"
        self.last, self.until = None, {}  # until: when a feeling or context whose sender is gone is let go of

    def hear(self, message: dict, now: float) -> None:
        """Takes a {"type": "feeling"} or {"type": "context"} message; ValueError for what is neither. now: seconds of
        the clock that at() is asked by too."""
        kind, label, state = message.get("type"), message.get("label"), message.get("state")
        if kind == "context" and state in STATES:
            self.state = state
        elif kind == "feeling" and label in tuple(EASE):
            given = message.get("intensity")
            strength = self.rng.uniform(*MIDDLE) if given is None else float(given) * self.rng.uniform(*SHARE)
            if not math.isfinite(strength):
                raise ValueError("intensity")
            self._feel(label, strength)
        else:
            raise ValueError("feeling or context")
        self.until.pop(kind, None)

    def _feel(self, label: str, strength: float) -> None:
        if label != self.label:
            self.label, self.level = label, 0.0
        self.goal = 0.0 if label == "neutral" else min(max(strength, 0.0), 1.0)

    def left(self, kind: str, now: float) -> None:
        """Who sent her last feeling, or context, is gone."""
        self.until[kind] = now + AWAY

    def at(self, now: float) -> tuple[str, float, str]:
        """(the feeling she shows, how strongly 0..1, what she is doing: one of STATES)."""
        for kind in [kind for kind, until in self.until.items() if now > until]:
            del self.until[kind]
            if kind == "feeling":
                self._feel("neutral", 0.0)
            else:
                self.state = "idle"
        dt = 0.0 if self.last is None else max(0.0, now - self.last)
        self.last = now
        self.level += (self.goal - self.level) * (1 - math.exp(-dt / EASE[self.label][self.goal < self.level]))
        return self.label, self.level, self.state
