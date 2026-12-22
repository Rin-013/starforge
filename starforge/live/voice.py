# SPDX-License-Identifier: Apache-2.0

"""Her voice, as whoever plays it hands it over piece by piece, turned into the shapes of her mouth.

No words and no language are known here, only the sound. Every STEP the spectrum of WINDOW says how loud the part of
the voice is that an open mouth lets out, how open the vowel is (where the energy under 1.1 kHz lies, about its first
formant) and how far forward (the balance of the parts above and below 1.5 kHz, about its second). The first gives the
opening, the other two share it among the five mouth shapes every VRM has. A hiss (s, sh, noise) keeps the teeth near
each other. A quick fall of the level (m, b, p, and the stops) shuts the lips.

The jaw follows slower than the lips. The rows are dated LEAD before the sound they belong to: a mouth is there before its
sound is, and the easing's own delay is made good. The sound itself is let go of as soon as its rows are made.
"""

from __future__ import annotations

import base64
import json
import math

import numpy as np

SHAPES = ("aa", "ih", "ou", "ee", "oh")  # the order in a row of weights
STEP, WINDOW = 0.01, 0.032  # s
LEAD = 0.03  # s
JOIN = 0.07  # s: a piece dated this near the end of the one before goes on from it; later than that, there was a pause
SETTLE = 1.0  # s: so slowly the count of samples follows the dates, whose error no mouth should show
LATE = 0.4  # s: pieces that come after their moment have their rows moved on by as much as they come late, up to this
MISSED = 0.04  # s: so much of a line's first rows may be over as they come: she begins in the middle of them, on time
CATCH = 0.5  # s: so soon the rows are back on time once the pieces are
LINE = 0.3  # s of nothing from a sender: what it says next is a new line
LONGEST, FURTHEST = 10.0, 60.0  # s: a piece longer than this, or dated further from now, is a mistake
LOUD, QUIETEST = -24.0, -36.0  # dB of full scale: her loud vowels until heard, and the least that is taken for loud
RANGE = 26.0  # dB under her loud vowels: the mouth is shut
SILENT = -52.0  # dB of full scale: nothing under this opens it, whoever speaks
# Hz: the parts of the voice whose power is asked for. The two last ones are asked for their middle too.
BANDS = ((200, 4500), (450, 4500), (200, 1500), (1500, 3500), (200, 4000), (4000, 9000), (200, 1100), (1100, 3500))
PLAIN = (0.15, 0.2)  # how open and how far forward, where only loudness is told


def _rise(x, low: float, high: float):
    return np.clip((x - low) / (high - low), 0.0, 1.0)


def _soft(x, width: float):
    return 1.0 / (1.0 + np.exp(-np.clip(x / width, -40, 40)))


class Voice:
    def __init__(self) -> None:
        self.loud = LOUD  # her loud vowels lately, dB of full scale
        self.sent: list[tuple[float, str]] = []  # (when it ends, the message) of what is still to be heard
        self.who, self.fresh, self.lines = None, False, {}  # who speaks for her now; sender -> [when its line began, when what it sent is over]
        self.hush()

    def hush(self, who=None) -> str | None:
        """She is cut off, or who spoke is gone: what was not heard yet is forgotten. None: it was not the one speaking."""
        self.lines.pop(who, None)
        if who is not self.who:
            return None
        self.sent.clear()
        self.rest, self.rate, self.end = np.zeros(0, np.float32), 0, -math.inf
        self._still()
        return json.dumps({"type": "mouth", "shapes": []})

    def _still(self) -> None:
        self.peak, self.jaw, self.lips, self.mix, self.late = -math.inf, 0.0, 0.0, np.full(5, 0.2), 0.0

    def ahead(self, now: float) -> list[str]:
        """The messages a page that joins now still needs."""
        self.sent = [(end, m) for end, m in self.sent if end > now]
        return [m for _, m in self.sent]

    def hear(self, piece: dict, now: float, who=None) -> str | None:
        """The mouth message for a piece of her voice ({"at", "rate", "pcm"} or {"at", "every", "loudness"}, docs/live.md),
        or None: too short to say anything yet, or someone else's line is newer. who: whose piece it is, anything that
        tells one sender from another. at and now: seconds since 1970."""
        at = float(piece.get("at", max(now, self.lines.get(who, (0, now))[1])))
        if not abs(at - now) <= FURTHEST:
            raise ValueError("at")
        if "pcm" in piece:
            rate = int(piece["rate"])
            sound = np.frombuffer(base64.b64decode(piece["pcm"]), "<i2").astype(np.float32) / 32768.0
            if not (8000 <= rate <= 96000 and len(sound) <= LONGEST * rate):
                raise ValueError("rate or length")
            hop, size, seconds = round(rate * STEP), round(rate * WINDOW), len(sound) / rate
            if not self._turn(who, at, seconds, now):
                return None
            if rate != self.rate:
                self.bands = self._bands(rate, size)
            if begun := self._begins(at, seconds, rate):  # the first row is where the sound begins
                self.rest = np.zeros(size // 2, np.float32)
            sound = np.concatenate([self.rest, sound])
            start = self.end - (len(self.rest) - size // 2) / rate
            self.end += (len(sound) - len(self.rest)) / rate
            count = max(0, (len(sound) - size) // hop + 1)
            self.rest = sound[count * hop:].copy()
            every = hop / rate
            heard = self._spectrum(np.lib.stride_tricks.sliding_window_view(sound, size)[::hop][:count]) if count else ()
        else:
            loudness, every = np.asarray(piece["loudness"], np.float64).reshape(-1), float(piece["every"])
            count = len(loudness)
            seconds = count * every
            if not (0.005 <= every <= 0.1 and seconds <= LONGEST and np.isfinite(loudness).all()):
                raise ValueError("every or loudness")
            if not self._turn(who, at, seconds, now):
                return None
            begun = self._begins(at, seconds, 0)
            start = self.end
            self.end += seconds
            level = 20 * np.log10(np.clip(loudness, 1e-6, 1.0))
            heard = level, level, *(np.full(count, v) for v in PLAIN), np.zeros(count)
        if not count:
            return None
        behind = now - (start - LEAD)
        self.late *= math.exp(-seconds / CATCH)
        if self.late < behind <= LATE and not (begun and behind <= min(MISSED, seconds)):
            self.late = behind + 0.01  # a little over, so that the next piece does not come late again
        message = json.dumps({"type": "mouth", "at": round(start - LEAD + self.late, 4), "every": every,
                              "shapes": self._ease(*heard, every), **({"fresh": True} if self.fresh else {})})
        self.fresh = False
        self.ahead(now)
        self.sent.append((self.end + self.late, message))
        return message

    def _turn(self, who, at: float, seconds: float, now: float) -> bool:
        """Of several who speak at once the one whose line began last is heard: False if that is another one. When it
        becomes this one, what the one before had still to say is forgotten, on the pages too (fresh)."""
        mine = self.lines.setdefault(who, [now, at])
        if at > mine[1] + LINE:
            mine[0] = now
        mine[1] = at + seconds
        if who is self.who:
            return True
        if self.who in self.lines and self.lines[self.who][1] > now and self.lines[self.who][0] > mine[0]:
            return False
        self.who, self.fresh = who, True
        self.sent.clear()
        self.rate, self.end = 0, -math.inf
        return True

    def _begins(self, at: float, seconds: float, rate: int) -> bool:
        """Sets the count to where a piece dated at goes on: True if she begins to speak with it, after a pause or anew."""
        off = at - self.end
        if rate != self.rate or off > JOIN:
            self._still()
            self.rate, self.end = rate, at
            return True
        self.end += off if off < -JOIN else off * (1 - math.exp(-seconds / SETTLE))
        return False

    @staticmethod
    def _bands(rate: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        """The window's shape, and what of each frequency counts to each of BANDS and to the middle of the two last."""
        shape, hz = np.hanning(size).astype(np.float32), np.fft.rfftfreq(size, 1.0 / rate)
        parts = [((hz >= low) & (hz < high)) * 2.0 / (size * float((shape ** 2).sum())) for low, high in BANDS]
        return shape, np.stack(parts + [part * hz for part in parts[-2:]], 1)

    def _spectrum(self, windows: np.ndarray) -> tuple:
        """For each window: the level (dB of full scale), the level without the hum that goes on behind
        closed lips, how open the vowel is, how far forward, how much it hisses."""
        shape, bands = self.bands
        power = (np.abs(np.fft.rfft(windows * shape)) ** 2 @ bands + 1e-12).T
        level, body, under, over, voice, hiss = 10 * np.log10(power[:6])
        low, high = power[8:] / power[6:8]
        front = over - under
        return (level, body, np.log2(np.maximum(low, 1) / 440) / 0.6, (front + 14) / 8 + np.log2(np.maximum(high, 1) / 1900) / 0.35,
                np.maximum(_rise(hiss - voice, -12, -2), _rise(front, -2, 4)))

    def _ease(self, level, body, opened, front, hiss, every: float) -> list[list[float]]:
        """The rows of weights: the parts of each window followed as a jaw and lips follow."""
        wide, mid, fore = _soft(opened - 0.6, 0.15), _soft(opened + 0.15, 0.2), _soft(front, 0.35)
        wide, mid, fore = wide * (1 - hiss), mid * (1 - hiss), fore + (1 - fore) * hiss
        mixes = np.stack([wide, (1 - wide) * (1 - mid) * fore, (1 - wide) * (1 - mid) * (1 - fore),
                          (1 - wide) * mid * fore, (1 - wide) * mid * (1 - fore)], 1)

        def share(seconds):
            return 1 - math.exp(-every / seconds)

        opening, closing, shutting, changing = share(0.025), share(0.045), share(0.012), share(0.03)
        rows = []
        for db, over, mix, hissing in zip(level.tolist(), body.tolist(), mixes, hiss.tolist()):
            self.loud = max(self.loud - 1.0 * every, QUIETEST)
            self.loud += max(0.0, db - self.loud) * share(0.15)  # not for one knock
            self.peak = max(over, self.peak - 60 * every)
            goal = float(_rise(db, max(self.loud - RANGE, SILENT), self.loud)) * (1 - 0.75 * hissing)
            shut = float(_rise(self.peak - over, 6, 12))
            self.jaw += (goal - self.jaw) * (opening if goal > self.jaw else closing)
            self.lips += (1 - shut - self.lips) * shutting
            self.mix = self.mix + (mix - self.mix) * changing * min(1.0, 3 * goal)  # a vowel is judged by its loud part
            rows.append([round(w, 3) for w in (self.mix * self.jaw * self.lips).tolist()])
        return rows
