# SPDX-License-Identifier: Apache-2.0
"""starforge.voice: voice-take QA guards and a frozen-reference Qwen3-TTS generation wrapper.

Modules
    audio     pure numpy signal tools: frame levels, voice-activity trim, fades, BS.1770 loudness, pauses
    text      script normalisation, WER/CER alignment, scripted-pause positions, expected duration
    guards    ``check_take`` / ``process_take``: the take guards for ANY engine (Pocket or Qwen)
    asr       local Whisper word timings (offline only: HF_HUB_OFFLINE=1)
    speaker   speaker-similarity drift score against a frozen reference, normalised by a reference cohort
    registry  ``presenters/<host>/voice/qwen_ref.json`` (wav + text + sha256 + model revision + settings)
    qwen      Qwen3-TTS line generator: fixed seeds, N candidates, guards, drift gate, K regenerations
    cli       ``python -m starforge.voice check|generate-line|drift|calibrate``  (prog name: voice-qa)

The guards and the drift maths are pure numpy and unit-tested with synthetic audio
(tests/starforge/test_voice_guards.py). Only ``asr``, ``speaker.QwenSpeakerEncoder`` and ``qwen`` need
the heavy runtimes, and they import them lazily.
"""
from __future__ import annotations

from .guards import GuardConfig, TakeReport, check_take, process_take

__all__ = ["GuardConfig", "TakeReport", "check_take", "process_take"]
