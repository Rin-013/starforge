"""Loudness of the assembled mix: measuring, limiting, normalising and the encoded check."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

LIMITER_MARGIN_DB = 0.5     # first limiter threshold sits this far under the true-peak ceiling
LIMITER_LOOKAHEAD_MS = 5.0  # attack: gain ramps down over 2x this before a peak
LIMITER_HOLD_MS = 25.0      # release: gain stays down this long after a peak (> one 40 Hz cycle)
NORMALIZE_PASSES = 8
MAX_GAIN_STEP_DB = 12.0
LOUDNESS_STEP_TOL = 0.3     # stop refining once the mix is this close to target
SATURATION_SLOPE = 0.25     # LU gained per dB of gain below which the limiter is eating the gain
LOUDNESS_TOLERANCE_LU = 1.0  # warn when the output misses the target by more than this
TRUE_PEAK_TOLERANCE_DB = 0.05
AAC_PASSES = 5


# ----------------------------------------------------------------------------------------------
# loudness
# ----------------------------------------------------------------------------------------------
_I_RE = re.compile(r"I:\s+(-?inf|-?[\d.]+)\s+LUFS")
_LRA_RE = re.compile(r"LRA:\s+(-?inf|-?[\d.]+)\s+LU")
_TP_RE = re.compile(r"Peak:\s+(-?inf|-?[\d.]+)\s+dBFS")


def measure_loudness(path: str | Path) -> dict:
    """Integrated loudness (LUFS), loudness range (LU) and true peak (dBTP) of a file's first audio
    stream, measured by FFmpeg's EBU R128 filter. Silence gives ``integrated_lufs=None``."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
           "-af", "ebur128=peak=true", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ebur128 measurement failed for {path}: {r.stderr[-800:]}")
    text = r.stderr[r.stderr.rfind("Summary:"):]

    def grab(rx):
        m = rx.findall(text)
        if not m or "inf" in m[-1]:
            return None
        return float(m[-1])

    i = grab(_I_RE)
    if i is not None and i <= -70.0:
        i = None
    return {"integrated_lufs": i, "lra_lu": grab(_LRA_RE), "true_peak_dbtp": grab(_TP_RE)}


def _sliding_min(x: np.ndarray, k: int) -> np.ndarray:
    """``out[i] = min(x[i:i+k])`` for every full window, in O(n) (van Herk / Gil-Werman)."""
    n = len(x)
    nb = -(-n // k)
    xp = np.concatenate([x, np.full(nb * k - n, np.inf, x.dtype)]).reshape(nb, k)
    pre = np.minimum.accumulate(xp, axis=1).ravel()
    suf = np.minimum.accumulate(xp[:, ::-1], axis=1)[:, ::-1].ravel()
    m = n - k + 1
    return np.minimum(suf[:m], pre[k - 1:k - 1 + m])


def _limit(x: np.ndarray, thr_db: float, rate: int) -> np.ndarray:
    """Look-ahead peak limiter, O(n), processed in chunks.

    Per-sample required gain ``g`` -> min over ``[t - hold, t + lookahead]`` -> box blur of
    ``2*lookahead + 1``. The gain is already down when a peak arrives (lookahead), never above
    what any peak needs (the blur window lies inside the min window), and is held for
    ``LIMITER_HOLD_MS`` after a peak instead of recovering at once, so the gain does not ripple
    inside a low-frequency cycle (that ripple is audible distortion and makes AAC overshoot)."""
    thr = np.float32(10 ** (thr_db / 20))
    n = len(x)
    if not n:
        return x
    L = max(1, int(rate * LIMITER_LOOKAHEAD_MS / 1000))
    R = max(L, int(rate * LIMITER_HOLD_MS / 1000))
    k = 2 * L + 1
    out = np.empty_like(x, dtype=np.float32)
    C = max(rate * 30, 4 * (R + L))
    for c0 in range(0, n, C):
        c1 = min(n, c0 + C)
        a, b = c0 - L - R, c1 + 2 * L            # g is needed on [a, b)
        lo, hi = max(0, a), min(n, b)
        pk = np.abs(x[lo:hi]).max(axis=1)
        if pk.max() <= thr:
            out[c0:c1] = x[c0:c1]
            continue
        g = np.minimum(np.float32(1.0), thr / np.maximum(pk, np.float32(1e-12))).astype(np.float32)
        g = np.concatenate([np.ones(lo - a, np.float32), g, np.ones(b - hi, np.float32)])
        m = _sliding_min(g, R + L + 1)           # m[i] covers g[i .. i+R+L]  ->  time t = a + R + i
        cs = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
        i0 = (c0 - L) - (a + R)
        cnt = c1 - c0
        s = ((cs[i0 + k:i0 + k + cnt] - cs[i0:i0 + cnt]) / k).astype(np.float32)
        s = np.minimum(s, g[c0 - a:c1 - a])      # float rounding guard
        out[c0:c1] = x[c0:c1] * s[:, None]
    return out


def _normalize(mix: np.ndarray, rate: int, target: float, ceiling: float, tmp: Path) -> tuple[np.ndarray, dict]:
    """Gain + limiter so the float mix measures ``target`` LUFS with true peak <= ``ceiling``.

    The loop refines the gain with a secant step (when the limiter eats gain, loudness rises
    slower than the gain does) and lowers the limiter threshold by any true-peak overshoot. If
    it cannot meet both within ``NORMALIZE_PASSES``, ``info['warnings']`` says so."""
    wav = tmp / "measure.wav"

    def meas(x):
        sf.write(str(wav), x, rate, subtype="FLOAT")
        return measure_loudness(wav)

    before = meas(mix)
    info = {"before": before, "target_lufs": target, "true_peak_ceiling_db": ceiling, "passes": [], "warnings": []}
    if before["integrated_lufs"] is None:
        info["note"] = "mix is silent (below the -70 LUFS gate); no loudness normalisation applied"
        info["after_mix"] = before
        info["gain_db"], info["limiter_threshold_db"] = 0.0, None
        return mix, info
    gain = target - before["integrated_lufs"]
    thr = ceiling - LIMITER_MARGIN_DB
    y, m = mix, before
    hist: list[tuple[float, float]] = []  # (gain, measured I) at the current threshold
    good: list[tuple[float, float, float, dict]] = []  # passes that respect the ceiling
    ok = saturated = False
    for _ in range(NORMALIZE_PASSES):
        y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
        m = meas(y)
        info["passes"].append({"gain_db": round(gain, 3), "limiter_threshold_db": round(thr, 3), **m})
        if m["integrated_lufs"] is None:
            break
        tp_ok = m["true_peak_dbtp"] is None or m["true_peak_dbtp"] <= ceiling
        err = target - m["integrated_lufs"]
        if tp_ok:
            good.append((gain, thr, m["integrated_lufs"], m))
            if abs(err) <= LOUDNESS_STEP_TOL:
                ok = True
                break
        if not tp_ok:
            thr -= (m["true_peak_dbtp"] - ceiling) + 0.1
            hist.clear()  # the loudness curve changes with the threshold
            continue
        hist.append((gain, m["integrated_lufs"]))
        slope = 1.0
        if len(hist) >= 2 and hist[-1][0] != hist[-2][0]:
            slope = (hist[-1][1] - hist[-2][1]) / (hist[-1][0] - hist[-2][0])
            if err > 0 and slope < SATURATION_SLOPE:
                saturated = True  # more gain only feeds the limiter: the target is out of reach
                break
            slope = min(1.0, max(SATURATION_SLOPE, slope))
        gain += max(-MAX_GAIN_STEP_DB, min(MAX_GAIN_STEP_DB, err / slope))
    if not ok and good:
        # closest pass to the target; among near-equals the least gain (= least limiting)
        best = min(abs(g[2] - target) for g in good)
        gain, thr, _i, m = min((g for g in good if abs(g[2] - target) <= best + 0.1), key=lambda g: g[0])
        if info["passes"][-1]["gain_db"] != round(gain, 3) or info["passes"][-1]["limiter_threshold_db"] != round(thr, 3):
            y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
        info["chosen_pass"] = {"gain_db": round(gain, 3), "limiter_threshold_db": round(thr, 3), **m}
    if not ok:
        i = m["integrated_lufs"]
        if i is None or abs(i - target) > LOUDNESS_TOLERANCE_LU:
            why = ("more gain only drives the limiter harder" if saturated else
                   f"not reached in {NORMALIZE_PASSES} passes")
            info["warnings"].append(
                f"mix loudness {i} LUFS misses the target {target} LUFS by more than {LOUDNESS_TOLERANCE_LU} LU "
                f"({why}: the material is too peaky for this target at a {ceiling} dBTP ceiling)")
    info["gain_db"] = round(gain, 3)
    info["limiter_threshold_db"] = round(thr, 3)
    info["after_mix"] = m
    return y, info


def _encode_audio(mix: np.ndarray, y: np.ndarray, rate: int, loud: dict, tmp: Path) -> tuple[Path, list[str]]:
    """Encode the normalised mix to AAC and make sure the *encoded* true peak respects the ceiling.

    AAC can overshoot the float mix's true peak (by several dB on heavily limited material). The
    encoded file is measured; on overshoot the limiter threshold is lowered by the overshoot plus a
    margin and the mix is re-limited and re-encoded. The returned .m4a is muxed with ``-c:a copy``."""
    ceiling = loud["true_peak_ceiling_db"]
    gain, thr = loud.get("gain_db", 0.0), loud.get("limiter_threshold_db")
    wav, m4a = tmp / "program.wav", tmp / "program.m4a"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(wav),
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(m4a)]
    loud["encode_passes"] = []
    for attempt in range(AAC_PASSES):
        sf.write(str(wav), y, rate, subtype="FLOAT")
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg audio encode failed: {r.stderr[-1500:]}")
        m = measure_loudness(m4a)
        loud["encode_passes"].append({"limiter_threshold_db": thr if thr is None else round(thr, 3), **m})
        tp = m["true_peak_dbtp"]
        if thr is None or tp is None or tp <= ceiling or attempt == AAC_PASSES - 1:
            break
        thr -= (tp - ceiling) + 0.2
        y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
    loud["limiter_threshold_db"] = thr if thr is None else round(thr, 3)
    loud["after_encode"] = m
    return m4a, cmd


def _loudness_warnings(loud: dict) -> list[str]:
    w = list(loud.get("warnings", []))
    out = loud.get("after_output") or {}
    target, ceiling = loud["target_lufs"], loud["true_peak_ceiling_db"]
    i, tp = out.get("integrated_lufs"), out.get("true_peak_dbtp")
    if loud["before"].get("integrated_lufs") is None:
        return w
    if i is None or abs(i - target) > LOUDNESS_TOLERANCE_LU:
        w.append(f"output integrated loudness {i} LUFS is outside target {target} +- {LOUDNESS_TOLERANCE_LU} LU")
    if tp is not None and tp > ceiling + TRUE_PEAK_TOLERANCE_DB:
        w.append(f"output true peak {tp} dBTP exceeds the {ceiling} dBTP ceiling")
    return list(dict.fromkeys(w))
