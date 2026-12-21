"""Source-audio policy for replay programs (sample-accurate, click-free).

* live (1x playback): original audio, ducked under dialogue intervals
* slow motion / fast:  'mute' (default) or 'resample' (pitch follows speed)
* paused / ended:      silence
Runs are joined with short fades, so seeks and pauses never click, and dialogue is never
repeated because only the *source* clock rewinds, not the dialogue track.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

SR = 48000


def _ramp(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32))


def build_source_audio(timeline, clip_audio: np.ndarray | None, *, duration: float, fps: int,
                       policy: dict | None = None, dialogue: list[tuple[float, float]] = (),
                       sr: int = SR) -> np.ndarray:
    """Return float32 stereo (n, 2) for the program's output clock."""
    policy = {"slow_motion": "mute", "duck_db": -14.0, "fade_ms": 6.0, **(policy or {})}
    n_total = int(round(duration * sr))
    out = np.zeros((n_total, 2), np.float32)
    if clip_audio is None or len(clip_audio) == 0:
        return out
    fade = max(1, int(sr * policy["fade_ms"] / 1000))
    nframes = int(round(duration * fps))
    # group output frames into runs of identical (status, rate) with continuous source time
    runs = []
    for k in range(nframes):
        t = Fraction(k, fps)
        pb = timeline.playback(t)
        key = (pb.status, pb.rate)
        if runs and runs[-1]["key"] == key and key[0] in ("live", "replay"):
            exp = runs[-1]["s0"] + (t - runs[-1]["t0"]) * key[1]
            if abs(exp - pb.source_time) < Fraction(1, 2 * fps):
                runs[-1]["t1"] = t + Fraction(1, fps)
                continue
        runs.append({"key": key, "t0": t, "t1": t + Fraction(1, fps), "s0": pb.source_time})
    for r in runs:
        status, rate = r["key"]
        if status not in ("live", "replay"):
            continue
        a, b = int(round(r["t0"] * sr)), min(n_total, int(round(r["t1"] * sr)))
        if b <= a:
            continue
        s0 = int(round(r["s0"] * sr))
        if rate == 1:
            seg = clip_audio[s0:s0 + (b - a)]
        elif policy["slow_motion"] == "resample":
            span = int(round((b - a) * float(rate)))
            src = clip_audio[s0:s0 + max(2, span)]
            if len(src) < 2:
                continue
            x = np.linspace(0, len(src) - 1, b - a)
            seg = np.stack([np.interp(x, np.arange(len(src)), src[:, c]) for c in range(2)], axis=1).astype(np.float32)
        else:
            continue  # muted slow motion
        seg = seg[: b - a].copy()
        if len(seg) == 0:
            continue
        f = min(fade, len(seg) // 2)
        if f > 0:
            seg[:f] *= _ramp(f)[:, None]
            seg[-f:] *= _ramp(f)[::-1, None]
        out[a:a + len(seg)] += seg
    if dialogue:
        gain = np.ones(n_total, np.float32)
        duck = 10 ** (policy["duck_db"] / 20)
        ramp = int(sr * 0.08)
        for d0, d1 in dialogue:
            a, b = max(0, int(d0 * sr) - ramp), min(n_total, int(d1 * sr) + ramp)
            if b <= a:
                continue
            env = np.full(b - a, duck, np.float32)
            r = min(ramp, (b - a) // 2)
            if r > 0:
                env[:r] = 1 - (1 - duck) * _ramp(r)
                env[-r:] = duck + (1 - duck) * _ramp(r)
            gain[a:b] = np.minimum(gain[a:b], env)
        out *= gain[:, None]
    return out


def mix(*tracks: np.ndarray, limit: float = 0.98) -> np.ndarray:
    n = max(len(t) for t in tracks)
    out = np.zeros((n, 2), np.float32)
    for t in tracks:
        out[: len(t)] += t
    peak = float(np.abs(out).max()) if len(out) else 0.0
    if peak > limit:
        out *= limit / peak
    return out
