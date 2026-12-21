# SPDX-License-Identifier: Apache-2.0
"""Pure numpy audio helpers for voice takes (mono float32 in [-1, 1]).

Everything here is deterministic and runtime-free so the guards can be unit-tested with synthetic audio.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

FRAME_S = 0.010          # 10 ms analysis frames
CLIP_LEVEL = 0.999       # |x| at or above this counts as a clipped sample


# ------------------------------------------------------------------------------------------- I/O
def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float32 audio and its sample rate. Uses soundfile when present, else the stdlib ``wave``
    module (PCM16/PCM32) or scipy (float WAVs)."""
    p = str(path)
    try:
        import soundfile as sf  # type: ignore
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        return np.ascontiguousarray(x.mean(axis=1), dtype=np.float32), int(sr)
    except (ImportError, OSError):
        pass
    try:
        with wave.open(p, "rb") as w:
            sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
        if width == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported sample width {width}")
        return x.reshape(-1, ch).mean(axis=1).astype(np.float32), int(sr)
    except (wave.Error, ValueError):
        from scipy.io import wavfile  # float WAVs (e.g. build_v3 takes)
        sr, x = wavfile.read(p)
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float32) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        return x, int(sr)


def save_wav(path: str | Path, x: np.ndarray, sr: int, *, overwrite: bool = False) -> Path:
    """Write mono PCM16. Refuses to overwrite an existing file unless ``overwrite`` (the studio rule: never
    overwrite existing takes)."""
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(x, dtype=np.float64), -1.0, 32767 / 32768)
    pcm = np.round(y * 32768.0).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return p


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(target))
    return resample_poly(np.asarray(x, dtype=np.float64), target // g, sr // g).astype(np.float32)


# ------------------------------------------------------------------------------------- levels
def db(v: float) -> float:
    return 20.0 * math.log10(max(float(v), 1e-10))


def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -200.0
    return db(math.sqrt(float(np.mean(np.asarray(x, dtype=np.float64) ** 2))))


def frame_db(x: np.ndarray, sr: int, frame_s: float = FRAME_S) -> np.ndarray:
    """RMS level (dBFS) of consecutive frames; a trailing partial frame is included."""
    n = max(1, int(round(sr * frame_s)))
    m = int(math.ceil(len(x) / n))
    if m == 0:
        return np.zeros(0)
    pad = np.zeros(m * n, dtype=np.float64)
    pad[: len(x)] = x
    fr = pad.reshape(m, n)
    # the last frame's RMS is over its real samples only
    counts = np.full(m, n, dtype=np.float64)
    counts[-1] = len(x) - (m - 1) * n
    rms = np.sqrt((fr ** 2).sum(axis=1) / np.maximum(counts, 1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def voiced_mask(levels: np.ndarray, floor_dbfs: float = -55.0, rel_db: float = 40.0) -> tuple[np.ndarray, float]:
    """Frames within ``rel_db`` of the loudest frame and above ``floor_dbfs`` (the bake-off eval rule)."""
    if len(levels) == 0:
        return np.zeros(0, dtype=bool), floor_dbfs
    thr = max(floor_dbfs, float(levels.max()) - rel_db)
    return levels > thr, thr


def speech_span(x: np.ndarray, sr: int, floor_dbfs: float = -55.0, rel_db: float = 40.0,
                min_island_s: float = 0.03) -> tuple[float, float] | None:
    """(start_s, end_s) of voiced audio, ignoring isolated islands shorter than ``min_island_s`` (clicks)."""
    lv = frame_db(x, sr)
    v, _ = voiced_mask(lv, floor_dbfs, rel_db)
    runs = runs_of(v, True)
    min_fr = max(1, int(round(min_island_s / FRAME_S)))
    runs = [r for r in runs if r[1] - r[0] >= min_fr] or runs
    if not runs:
        return None
    return runs[0][0] * FRAME_S, min(len(x) / sr, runs[-1][1] * FRAME_S)


def runs_of(mask: np.ndarray, value: bool) -> list[tuple[int, int]]:
    """[(start, end_exclusive)] runs of ``value`` in a boolean array."""
    out, start = [], None
    for i, m in enumerate(mask):
        if bool(m) == value:
            if start is None:
                start = i
        elif start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def internal_gaps(x: np.ndarray, sr: int, min_gap_s: float = 0.25, floor_dbfs: float = -55.0,
                  rel_db: float = 40.0) -> list[tuple[float, float]]:
    """Silent gaps of at least ``min_gap_s`` strictly inside the voiced span, as (start_s, end_s)."""
    lv = frame_db(x, sr)
    v, _ = voiced_mask(lv, floor_dbfs, rel_db)
    idx = np.flatnonzero(v)
    if len(idx) == 0:
        return []
    first, last = int(idx[0]), int(idx[-1])
    out = []
    for a, b in runs_of(v[first:last + 1], False):
        if (b - a) * FRAME_S >= min_gap_s - 1e-9:
            out.append(((first + a) * FRAME_S, (first + b) * FRAME_S))
    return out


def clipped_samples(x: np.ndarray, level: float = CLIP_LEVEL) -> int:
    return int(np.sum(np.abs(x) >= level))


def peak_dbfs(x: np.ndarray) -> float:
    return db(float(np.max(np.abs(x)))) if len(x) else -200.0


# ------------------------------------------------------------------------- BS.1770 loudness
def _k_weight(sr: int):
    def shelf(G, Q, fc):
        A = 10 ** (G / 40); w0 = 2 * math.pi * fc / sr; al = math.sin(w0) / (2 * Q); c = math.cos(w0)
        b = [A * ((A + 1) + (A - 1) * c + 2 * math.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - 2 * math.sqrt(A) * al)]
        a = [(A + 1) - (A - 1) * c + 2 * math.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
             (A + 1) - (A - 1) * c - 2 * math.sqrt(A) * al]
        return np.array(b) / a[0], np.array(a) / a[0]

    def hp(Q, fc):
        w0 = 2 * math.pi * fc / sr; al = math.sin(w0) / (2 * Q); c = math.cos(w0)
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + al, -2 * c, 1 - al]
        return np.array(b) / a[0], np.array(a) / a[0]
    return [shelf(4.0, 1 / math.sqrt(2), 1500.0), hp(0.5, 38.0)]


def lufs(x: np.ndarray, sr: int) -> float | None:
    """Integrated loudness (BS.1770 K-weighting, 400 ms blocks, absolute -70 and relative -10 gates).
    The gating measures active speech, so leading/trailing silence barely moves it."""
    from scipy.signal import lfilter
    y = np.asarray(x, dtype=np.float64)
    if len(y) == 0:
        return None
    for b, a in _k_weight(sr):
        y = lfilter(b, a, y)
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < blk:
        z = float(np.mean(y ** 2))
        return round(-0.691 + 10 * math.log10(z + 1e-20), 2) if z > 0 else None
    zs = np.array([np.mean(y[i:i + blk] ** 2) for i in range(0, len(y) - blk + 1, hop)])
    lk = -0.691 + 10 * np.log10(zs + 1e-20)
    g = zs[lk > -70]
    if len(g) == 0:
        return None
    rel = -0.691 + 10 * math.log10(float(np.mean(g))) - 10
    g2 = zs[(lk > -70) & (lk > rel)]
    return round(-0.691 + 10 * math.log10(float(np.mean(g2))), 2)


def normalize_loudness(x: np.ndarray, sr: int, target_lufs: float = -21.0,
                       ceiling_dbfs: float = -1.0) -> tuple[np.ndarray, dict]:
    """Linear gain to ``target_lufs`` (measured on gated active speech), limited so the sample peak stays at or
    under ``ceiling_dbfs``. No compression or limiting: if the peak ceiling bites, the take lands quieter
    and the info says so."""
    l0 = lufs(x, sr)
    if l0 is None:
        return x.copy(), {"lufs_before": None, "gain_db": 0.0, "lufs_after": None, "peak_limited": False}
    gain = target_lufs - l0
    pk = peak_dbfs(x)
    limited = pk + gain > ceiling_dbfs
    if limited:
        gain = ceiling_dbfs - pk
    y = (x * (10 ** (gain / 20))).astype(np.float32)
    return y, {"lufs_before": l0, "gain_db": round(gain, 2), "lufs_after": lufs(y, sr), "peak_limited": bool(limited)}


# ---------------------------------------------------------------------------- edits
def trim_to_speech(x: np.ndarray, sr: int, keep_head_s: float = 0.08, keep_tail_s: float = 0.10,
                   floor_dbfs: float = -55.0, rel_db: float = 40.0) -> tuple[np.ndarray, dict]:
    """Cut leading/trailing silence to a natural ``keep_*`` margin, never into speech. An edge with less
    silence than the margin is padded with digital silence up to it, so every take gets the same margins."""
    span = speech_span(x, sr, floor_dbfs, rel_db)
    if span is None:
        return x.copy(), {"trimmed": False, "reason": "no speech found", "cut_head_s": 0.0, "cut_tail_s": 0.0}
    want0, want1 = int(round((span[0] - keep_head_s) * sr)), int(round((span[1] + keep_tail_s) * sr))
    s0, s1 = max(0, want0), min(len(x), want1)
    y = np.concatenate([np.zeros(s0 - want0, dtype=np.float32), np.asarray(x[s0:s1], dtype=np.float32),
                        np.zeros(want1 - s1, dtype=np.float32)])
    return y, {"trimmed": True, "cut_head_s": round(s0 / sr, 3), "cut_tail_s": round((len(x) - s1) / sr, 3),
               "pad_head_s": round((s0 - want0) / sr, 3), "pad_tail_s": round((want1 - s1) / sr, 3),
               "speech_start_s": round(span[0], 3), "speech_end_s": round(span[1], 3)}


def apply_fades(x: np.ndarray, sr: int, fade_in_ms: float = 8.0, fade_out_ms: float = 12.0) -> np.ndarray:
    """Raised-cosine fade in and out (kills clicks at the cut points)."""
    y = np.asarray(x, dtype=np.float32).copy()
    for ms, head in ((fade_in_ms, True), (fade_out_ms, False)):
        n = min(len(y), int(round(sr * ms / 1000.0)))
        if n <= 1:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n))).astype(np.float32)
        if head:
            y[:n] *= ramp
        else:
            y[-n:] *= ramp[::-1]
    return y


def insert_silence(x: np.ndarray, sr: int, at_s: float, dur_s: float, ramp_ms: float = 5.0) -> np.ndarray:
    """Insert ``dur_s`` of digital silence at ``at_s`` with short ramps on both sides of the cut."""
    i = int(round(min(max(at_s, 0.0), len(x) / sr) * sr))
    a, b = np.asarray(x[:i], dtype=np.float32).copy(), np.asarray(x[i:], dtype=np.float32).copy()
    n = int(round(sr * ramp_ms / 1000.0))
    if n > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n))).astype(np.float32)
        if len(a) >= n:
            a[-n:] *= ramp[::-1]
        if len(b) >= n:
            b[:n] *= ramp
    return np.concatenate([a, np.zeros(int(round(dur_s * sr)), dtype=np.float32), b])


def quietest_point(x: np.ndarray, sr: int, t0: float, t1: float) -> float:
    """Time (s) of the quietest 10 ms frame inside [t0, t1]: where to open a pause."""
    lv = frame_db(x, sr)
    a = max(0, int(t0 / FRAME_S))
    b = min(len(lv), max(a + 1, int(math.ceil(t1 / FRAME_S))))
    if b <= a:
        return t0
    return (a + int(np.argmin(lv[a:b])) + 0.5) * FRAME_S
