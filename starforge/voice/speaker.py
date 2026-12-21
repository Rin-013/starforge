# SPDX-License-Identifier: Apache-2.0
"""Speaker drift score: how much a take sounds like the frozen reference, beyond how much it sounds like
"any of our reference voices".

The Qwen3-TTS speaker encoder separates voices weakly (0.91-0.98 raw cosine even across different people), so a raw threshold cannot catch drift. The score is
cohort-normalised:

    drift = cos(take, frozen_ref) - mean_i cos(take, cohort_i)

with the cohort = the 15 VoiceDesign references plus the 3 bake-off references (cohort members that are
the same speaker as the frozen reference, e.g. the untrimmed source of a trimmed reference, are excluded from the
mean). ``centred_cosine`` (subtract the cohort mean embedding, then cosine; the voice-design eval's method)
is reported alongside. Higher is better; the gate threshold is calibrated per host (``suggest_threshold``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from starforge.project import ROOT


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(unit(a) @ unit(b))


def drift_score(take: np.ndarray, ref: np.ndarray, cohort: Sequence[np.ndarray]) -> float:
    """cos(take, ref) minus the mean cosine of the take to the cohort."""
    if len(cohort) == 0:
        return cosine(take, ref)
    t = unit(take)
    C = np.stack([unit(c) for c in cohort])
    return float(t @ unit(ref) - float(np.mean(C @ t)))


def centred_cosine(take: np.ndarray, ref: np.ndarray, cohort: Sequence[np.ndarray]) -> float:
    """Cosine after subtracting the cohort's mean embedding from both vectors."""
    if len(cohort) == 0:
        return cosine(take, ref)
    mu = np.mean(np.stack([unit(c) for c in cohort]), axis=0)
    return cosine(unit(take) - mu, unit(ref) - mu)


def scores(take: np.ndarray, ref: np.ndarray, cohort: Sequence[np.ndarray]) -> dict:
    return {"drift": round(drift_score(take, ref, cohort), 4), "raw_cos": round(cosine(take, ref), 4),
            "centred_cos": round(centred_cosine(take, ref, cohort), 4)}


def suggest_threshold(own: Iterable[float], impostor: Iterable[float]) -> dict:
    """Equal-error-rate threshold between the host's own good takes and impostor takes (other voices, or the
    same text in a different voice). Reports the false-reject rate on ``own`` and false-accept rate on
    ``impostor`` at that threshold, and the separation d'."""
    o, i = np.sort(np.asarray(list(own), dtype=float)), np.sort(np.asarray(list(impostor), dtype=float))
    if len(o) == 0 or len(i) == 0:
        return {"threshold": None, "reason": "need both own and impostor scores"}
    cands = np.unique(np.concatenate([o, i]))
    best = None
    for t in cands:
        frr = float(np.mean(o < t))
        far = float(np.mean(i >= t))
        key = (abs(frr - far), frr + far)
        if best is None or key < best[0]:
            best = (key, float(t), frr, far)
    _, t, frr, far = best
    # midpoint between the EER score and the next score below it, so the threshold is not a data point
    lower = cands[cands < t]
    thr = 0.5 * (t + float(lower[-1])) if len(lower) else t
    d = (o.mean() - i.mean()) / np.sqrt(0.5 * (o.var() + i.var()) + 1e-12)
    return {"threshold": round(thr, 4), "frr": round(float(np.mean(o < thr)), 3),
            "far": round(float(np.mean(i >= thr)), 3), "d_prime": round(float(d), 2),
            "own": {"n": int(len(o)), "min": round(float(o[0]), 4), "p5": round(float(np.percentile(o, 5)), 4),
                    "median": round(float(np.median(o)), 4)},
            "impostor": {"n": int(len(i)), "max": round(float(i[-1]), 4),
                         "p95": round(float(np.percentile(i, 95)), 4), "median": round(float(np.median(i)), 4)}}


# ----------------------------------------------------------------------------------- encoder
class QwenSpeakerEncoder:
    """The speaker encoder bundled in Qwen3-TTS Base (the embedding the clone is conditioned on). Pass a
    loaded ``Qwen3TTSModel`` to reuse its weights, or a snapshot path to load one."""

    SR = 24000

    def __init__(self, model=None, snapshot: str | Path | None = None, device: str | None = None):
        import torch
        if model is None:
            from qwen_tts import Qwen3TTSModel
            device = device or "cuda:0"
            model = Qwen3TTSModel.from_pretrained(str(snapshot), device_map=device, dtype=torch.bfloat16)
        self._model = model
        self.enc = model.model.speaker_encoder.float().eval()
        self.device = next(self.enc.parameters()).device

    def embed(self, x: np.ndarray, sr: int) -> np.ndarray:
        import torch
        from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
        from .audio import resample
        a = np.ascontiguousarray(resample(np.asarray(x, dtype=np.float32), sr, self.SR), dtype=np.float32)
        with torch.inference_mode():
            mels = mel_spectrogram(torch.from_numpy(a).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=self.SR,
                                   hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
            e = self.enc(mels.to(self.device).float())[0].float().cpu().numpy()
        return unit(e)

    def embed_file(self, path: str | Path) -> np.ndarray:
        from .audio import load_wav
        x, sr = load_wav(path)
        return self.embed(x, sr)


def cohort_embeddings(encoder: QwenSpeakerEncoder, entries: Sequence[dict], encoder_id: str,
                      cache_dir: Path | None = None) -> np.ndarray:
    """Embeddings of the cohort wavs (``entries``: [{wav, sha256}]), cached by encoder id + wav hashes in a new
    file under output/.starforge/voice/cohort_cache (an existing cache file is read, never rewritten)."""
    key = hashlib.sha256(json.dumps([encoder_id, [e["sha256"] for e in entries]]).encode()).hexdigest()[:16]
    d = cache_dir or ROOT / "output" / ".starforge" / "voice" / "cohort_cache"
    f = d / f"cohort_{key}.npz"
    if f.is_file():
        z = np.load(f)
        if z["E"].shape[0] == len(entries):
            return z["E"]
    E = np.stack([encoder.embed_file(ROOT / e["wav"]) for e in entries])
    d.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        np.savez(f, E=E, wavs=np.array([e["wav"] for e in entries]))
    return E
