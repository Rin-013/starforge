# SPDX-License-Identifier: Apache-2.0
"""Local Whisper word timings for the take guards. Offline only: HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1
are forced before any model library is imported, and models are loaded from a local snapshot folder only.

Backends (first available wins with ``backend='auto'``):
  transformers    openai/whisper-large-v3-turbo (multilingual: English + Mandarin) from the HF cache; the
                  Qwen venv (tools/qwen3-tts-venv) has it.
  faster-whisper  Systran/faster-whisper-base.en (English only) from local-models/whisper; the Pocket voice
                  runtime (tools/starforge-voice-python) has it.

GPU: CUDA is used only when CUDA_VISIBLE_DEVICES pins one card; otherwise CPU.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from starforge.project import ROOT
DEFAULT_TRANSFORMERS_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_FASTER_MODEL = "Systran/faster-whisper-base.en"


def hub_dirs() -> list[Path]:
    out = []
    for v in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(v):
            out.append(Path(os.environ[v]))
    out += [Path.home() / ".cache" / "huggingface" / "hub", ROOT / "local-models" / "huggingface" / "hub",
            ROOT / "local-models" / "whisper"]
    return out


def snapshot(repo: str) -> Path | None:
    """The newest local snapshot folder of ``repo`` (never downloads)."""
    name = "models--" + repo.replace("/", "--")
    for hub in hub_dirs():
        d = hub / name / "snapshots"
        if d.is_dir():
            snaps = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
            if snaps:
                return snaps[-1]
    return None


def gpu_allowed() -> bool:
    return os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().isdigit()


class LocalWhisper:
    """``LocalWhisper()(audio, sr, language) -> [{word, start, end}]`` (times in seconds)."""

    def __init__(self, backend: str = "auto", model: str | None = None):
        self.backend, self.model, self._impl, self.identity = backend, model, None, {}

    def _load(self) -> None:
        errs = []
        order = [self.backend] if self.backend != "auto" else ["transformers", "faster-whisper"]
        for b in order:
            try:
                if b == "transformers":
                    import torch
                    from transformers import pipeline
                    repo = self.model or DEFAULT_TRANSFORMERS_MODEL
                    snap = snapshot(repo)
                    if snap is None:
                        raise FileNotFoundError(f"{repo} is not in a local HF cache")
                    dev = "cuda:0" if gpu_allowed() and torch.cuda.is_available() else "cpu"
                    dt = torch.float16 if dev.startswith("cuda") else torch.float32
                    self._impl = ("transformers", pipeline("automatic-speech-recognition", model=str(snap),
                                                           dtype=dt, device=dev))
                    self.identity = {"backend": b, "model": repo, "snapshot": snap.name, "device": dev}
                    return
                if b == "faster-whisper":
                    from faster_whisper import WhisperModel
                    repo = self.model or DEFAULT_FASTER_MODEL
                    snap = snapshot(repo)
                    if snap is None:
                        raise FileNotFoundError(f"{repo} is not in a local model folder")
                    dev = "cuda" if gpu_allowed() else "cpu"
                    self._impl = ("faster-whisper", WhisperModel(str(snap), device=dev,
                                                                 compute_type="float16" if dev == "cuda" else "int8"))
                    self.identity = {"backend": b, "model": repo, "snapshot": snap.name, "device": dev}
                    return
                raise ValueError(f"unknown ASR backend {b!r}")
            except Exception as e:  # try the next backend
                errs.append(f"{b}: {type(e).__name__}: {e}")
        raise RuntimeError("no local Whisper backend available (offline): " + " | ".join(errs))

    def __call__(self, x: np.ndarray, sr: int, language: str = "en") -> Sequence[dict]:
        if self._impl is None:
            self._load()
        from .audio import resample
        y = resample(np.asarray(x, dtype=np.float32), sr, 16000)
        kind, impl = self._impl
        if kind == "transformers":
            r = impl({"raw": y, "sampling_rate": 16000}, return_timestamps="word",
                     generate_kwargs={"language": language, "task": "transcribe"})
            out = []
            for c in r.get("chunks") or []:
                s, e = c["timestamp"]
                out.append({"word": c["text"].strip(), "start": float(s or 0.0), "end": float(e if e is not None else s or 0.0)})
            return out
        if language not in ("en", "english"):
            raise RuntimeError(f"{self.identity.get('model')} is English-only; Mandarin needs the transformers backend")
        segs, _ = impl.transcribe(y, language="en", beam_size=5, word_timestamps=True)
        return [{"word": w.word.strip(), "start": float(w.start), "end": float(w.end)}
                for s in segs for w in (s.words or [])]


_DEFAULT: LocalWhisper | None = None


def local_whisper(x: np.ndarray, sr: int, language: str = "en") -> Sequence[dict]:
    """Module-level default ASR (lazily loaded once)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LocalWhisper(os.environ.get("STARFORGE_VOICE_ASR", "auto"))
    return _DEFAULT(x, sr, language)


def default_identity() -> dict:
    return dict(_DEFAULT.identity) if _DEFAULT is not None else {}
