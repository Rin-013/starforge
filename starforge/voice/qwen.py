# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS line generator with a frozen reference and a speaker-drift gate (any host whose
presenters/<host>/voice/qwen_ref.json exists).

Left alone, Qwen does not hold one voice from line to line. So every line is made like this:

1. the frozen reference from ``presenters/<host>/voice/qwen_ref.json`` (sha256-verified, ICL clone prompt);
2. fixed seeds (``seed_base + round * N + k``) and lower talker temperature/top-p than the repo defaults;
3. a hard ``max_new_tokens`` derived from the text (no more 164 s babble takes);
4. N candidates per round (default 3), each through the take guards (``starforge.voice.guards``);
5. the drift score of each guard-passing candidate against the frozen reference, cohort-normalised;
6. pick the guard-passing candidate with the highest drift score if it clears the threshold, else run
   another round of N new seeds, up to K rounds (default 3); then FAIL LOUDLY (``VoiceGateFailed``, CLI
   exit 3). Every candidate (raw and processed) and the full report are kept in a new folder.

Runtime rules (asserted): the venv ``tools/qwen3-tts-venv`` only, CUDA_VISIBLE_DEVICES set to one card,
HF_HUB_OFFLINE=1, and that card's lane lock (``starforge.jobs.GpuLock``) held while generating.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import audio as A
from . import registry as R
from .guards import MAJOR, GuardConfig, process_take
from .speaker import QwenSpeakerEncoder, cohort_embeddings, scores
from .text import is_cjk, max_new_tokens_for

from starforge.project import ROOT
VENV = ROOT / "tools" / "qwen3-tts-venv"
AUTHOR = os.environ.get("STARFORGE_VOICE_AUTHOR", "")   # provenance in reports
FRAME_RATE_HZ = 12.5                     # Qwen3-TTS-12Hz codec frames per second of audio


class VoiceGateFailed(RuntimeError):
    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


def assert_runtime() -> None:
    """Rules for Qwen: its own venv only, one pinned card, offline only."""
    import qwen_tts
    v = str(VENV.resolve()).lower()
    if str(Path(sys.prefix).resolve()).lower() != v:
        raise RuntimeError(f"run Qwen only from {VENV} (this is {sys.prefix})")
    if not str(Path(qwen_tts.__file__).resolve()).lower().startswith(v + os.sep):
        raise RuntimeError(f"qwen_tts imported from outside its venv: {qwen_tts.__file__}")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().isdigit():
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to one card")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("set HF_HUB_OFFLINE=1 (offline only)")


def seed_all(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)          # lazy: never initialises a CUDA device by itself


def _sync() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


def model_snapshot(repo: str, revision: str) -> Path:
    from .asr import hub_dirs
    for hub in hub_dirs():
        p = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if p.is_dir():
            return p
    raise FileNotFoundError(f"{repo}@{revision} is not in a local HF cache (offline only)")


def guard_config(doc: dict, language: str) -> GuardConfig:
    g = dict(doc.get("guards") or {})
    rates = g.pop("rate", {}) or {}
    cfg = GuardConfig(**{k: v for k, v in g.items() if k in GuardConfig.__dataclass_fields__})
    cfg.rate = rates.get("zh" if language == "zh" else "en")
    return cfg


class QwenLineGenerator:
    def __init__(self, host: str, registry_file: str | Path | None = None, asr=None):
        assert_runtime()
        import torch
        from qwen_tts import Qwen3TTSModel
        self.host = host
        self.doc = R.load(host, registry_file)
        m = self.doc["model"]
        self.snap = model_snapshot(m["repo"], m["revision"])
        self.model = Qwen3TTSModel.from_pretrained(str(self.snap), device_map="cuda:0",
                                                   dtype=getattr(torch, m.get("dtype", "bfloat16")),
                                                   attn_implementation=m.get("attn_implementation", "sdpa"))
        ref = self.doc["ref"]
        self.prompt = self.model.create_voice_clone_prompt(ref_audio=str(R.project_path(ref["wav"])),
                                                           ref_text=ref["text"], x_vector_only_mode=False)
        self.encoder = QwenSpeakerEncoder(model=self.model)
        enc_id = f"{m['repo']}@{m['revision']}:speaker_encoder"
        self.e_ref = self.encoder.embed_file(R.project_path(ref["wav"]))
        self.cohort = cohort_embeddings(self.encoder, R.cohort_for_mean(self.doc), enc_id)
        if asr is None:
            from .asr import LocalWhisper
            asr = LocalWhisper("transformers")
        self.asr = asr

    def drift(self, x: np.ndarray, sr: int) -> dict:
        return scores(self.encoder.embed(x, sr), self.e_ref, self.cohort)

    def generate_line(self, text: str, out: str | Path, *, language: str | None = None, n: int | None = None,
                      k: int | None = None, threshold: float | None = None, line_id: str | None = None) -> dict:
        out = Path(out)
        if threshold is None and self.doc["drift_gate"].get("threshold") is None:
            raise R.RegistryError(f"{self.host}: the drift gate has no threshold yet (calibrate first)")
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
        work = out.parent / f"{out.stem}.candidates"
        if work.exists():
            raise FileExistsError(f"refusing to reuse {work}: pick a new --out")
        work.mkdir(parents=True)
        lang = language or ("zh" if is_cjk(text) else "en")
        s = self.doc["settings"]
        gate = self.doc["drift_gate"]
        n = int(n or s.get("candidates", 3))
        k = int(k or s.get("max_rounds", 3))
        thr = float(threshold if threshold is not None else gate["threshold"])
        cfg = guard_config(self.doc, lang)
        mnt = max_new_tokens_for(text, cfg.rate, FRAME_RATE_HZ)
        sampling = dict(s["sampling"], max_new_tokens=mnt)
        rep = {"schema": "starforge.voice.qwen_line/1", "host": self.host, "line_id": line_id, "text": text,
               "language": lang, "registry": os.path.relpath(self.doc["_path"], ROOT).replace("\\", "/"),
               "registry_sha256": R.sha256(self.doc["_path"]), "model": self.doc["model"],
               "ref_sha256": self.doc["ref"]["sha256"], "sampling": sampling, "candidates_per_round": n,
               "max_rounds": k, "threshold": thr, "threshold_status": gate.get("threshold_status"),
               "guard_config": cfg.to_dict(), "asr": None, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "authored_by": AUTHOR, "candidates": [], "chosen": None, "ok": False}
        chosen = None
        for r in range(k):
            for c in range(n):
                seed = int(s.get("seed_base", 20261203)) + r * n + c
                seed_all(seed)
                t0 = time.perf_counter()
                wavs, sr = self.model.generate_voice_clone(
                    text=text, language="Chinese" if lang == "zh" else "English", voice_clone_prompt=self.prompt,
                    non_streaming_mode=bool(s.get("non_streaming_mode", False)), **sampling)
                _sync()
                gen_s = time.perf_counter() - t0
                raw = np.asarray(wavs[0], dtype=np.float32)
                tag = f"r{r}c{c}_s{seed}"
                A.save_wav(work / f"{tag}.raw.wav", raw, sr)
                y, tr = process_take(raw, sr, text, cfg, asr=self.asr, language=lang)
                hit_cap = len(raw) / sr >= mnt / FRAME_RATE_HZ - 0.25
                if hit_cap and "runaway" not in tr.codes(MAJOR):
                    tr.flag("token_cap", MAJOR, f"generation hit max_new_tokens={mnt} ({len(raw) / sr:.1f} s)")
                A.save_wav(work / f"{tag}.wav", y, sr)
                d = self.drift(y, sr) if tr.ok else None
                rec = {"round": r, "index": c, "seed": seed, "raw_wav": _rel(work / f"{tag}.raw.wav"),
                       "wav": _rel(work / f"{tag}.wav"), "gen_s": round(gen_s, 2), "raw_s": round(len(raw) / sr, 3),
                       "hit_token_cap": bool(hit_cap), "guards_ok": tr.ok, "guards": tr.to_dict(), "drift": d,
                       "gate_ok": bool(tr.ok and d is not None and d["drift"] >= thr)}
                rep["candidates"].append(rec)
                print(f"[voice] {tag}: guards={'ok' if tr.ok else ','.join(tr.codes(MAJOR))} "
                      f"drift={d['drift'] if d else '-'} heard={(tr.asr or {}).get('heard')!r}", file=sys.stderr, flush=True)
            if rep["asr"] is None:
                rep["asr"] = getattr(self.asr, "identity", None)
            passing = [x for x in rep["candidates"] if x["gate_ok"]]
            if passing:
                chosen = max(passing, key=lambda x: x["drift"]["drift"])
                break
        guarded = [x for x in rep["candidates"] if x["guards_ok"]]
        rep["best_drift"] = max((x["drift"]["drift"] for x in guarded), default=None)
        if chosen is None:
            why = (f"no candidate of {len(rep['candidates'])} passed the guards" if not guarded else
                   f"best drift {rep['best_drift']} < threshold {thr} after {k} round(s) of {n}")
            rep["failure"] = why
            _write_json(out.parent / f"{out.stem}.qa.json", rep)
            raise VoiceGateFailed(f"{self.host}: {why}; candidates kept in {work}", rep)
        x, sr = A.load_wav(ROOT / chosen["wav"])
        A.save_wav(out, x, sr)
        rep.update(ok=True, chosen={"round": chosen["round"], "index": chosen["index"], "seed": chosen["seed"],
                                    "wav": chosen["wav"], "drift": chosen["drift"]},
                   out=_rel(out), out_sha256=R.sha256(out))
        _write_json(out.parent / f"{out.stem}.qa.json", rep)
        return rep


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _write_json(p: Path, doc: dict) -> None:
    if p.exists():
        raise FileExistsError(f"refusing to overwrite {p}")
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                 encoding="utf-8")
