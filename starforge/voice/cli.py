# SPDX-License-Identifier: Apache-2.0
"""voice-qa: ``python -m starforge.voice <command>``

  check <wav> --text "..."                      run the take guards on any take (Pocket or Qwen); prints JSON.
        [--out processed.wav] [--language en|zh] [--no-asr] [--asr transformers|faster-whisper|auto]
        exit 0 = no major flag, 1 = major flag(s)
  generate-line --host <host> --text "..." --out <new.wav>
        [--language en|zh] [--candidates N] [--rounds K] [--threshold X] [--line-id ID] [--registry PATH]
        Qwen3-TTS with the frozen reference + guards + drift gate. exit 0 = chosen, 3 = gate failed (loud)
  generate-batch --host <host> --lines lines.json --out-dir <new dir>
        [--candidates N] [--rounds K] [--threshold X]   one model load; lines.json = [{"id", "text", "language"?}]
        writes <id>.wav + <id>.qa.json per line and batch_report.json. exit 0 = all chosen, 3 = any failed
  drift --host <host> <wav>...                  drift scores of existing takes against the frozen reference
  calibrate --host <host> --own <glob>... --impostor <glob>... --out <new.json>
        drift distributions + equal-error-rate threshold suggestion (writes a new JSON; never overwrites)

Qwen commands (generate-line, drift, calibrate) need the venv tools/qwen3-tts-venv, CUDA_VISIBLE_DEVICES
set to one card and HF_HUB_OFFLINE=1; they hold that card's lane lock while the model is loaded.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from starforge.project import ROOT


def _dump(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


@contextlib.contextmanager
def _gpu1(purpose: str):
    from starforge.jobs import GpuLock
    with GpuLock(job_id=f"voice-qa-{os.getpid()}", purpose=purpose, timeout=1800, wait_external=False, device=int(os.environ["CUDA_VISIBLE_DEVICES"])):
        yield


def cmd_check(a) -> int:
    from . import audio as A
    from .guards import GuardConfig, process_take
    x, sr = A.load_wav(a.wav)
    asr = None
    if not a.no_asr:
        from .asr import LocalWhisper
        asr = LocalWhisper(a.asr)
    # without --out nothing is written, so report the take as it is: a missing scripted '...' is flagged
    # (scripted_pause_missing) rather than repaired in audio that is thrown away
    y, rep = process_take(x, sr, a.text, GuardConfig(insert_pauses=bool(a.out)), asr=asr, language=a.language)
    doc = {"wav": a.wav, **rep.to_dict(), "asr_model": getattr(asr, "identity", None)}
    if a.out:
        A.save_wav(a.out, y, sr)
        doc["out"] = a.out
    print(_dump(doc))
    return 0 if rep.ok else 1


def cmd_generate(a) -> int:
    from .qwen import QwenLineGenerator, VoiceGateFailed
    with _gpu1("tts-qwen"):
        with contextlib.redirect_stdout(sys.stderr):      # qwen_tts prints a banner; keep stdout pure JSON
            g = QwenLineGenerator(a.host, a.registry)
        try:
            rep = g.generate_line(a.text, a.out, language=a.language, n=a.candidates, k=a.rounds,
                                  threshold=a.threshold, line_id=a.line_id)
        except VoiceGateFailed as e:
            print(_dump({"ok": False, "error": str(e), "report": str(Path(a.out).with_suffix("")) + ".qa.json"}))
            print(f"VOICE GATE FAILED: {e}", file=sys.stderr)
            return 3
    print(_dump({"ok": True, "out": rep["out"], "chosen": rep["chosen"], "candidates": len(rep["candidates"]),
                 "report": str(Path(a.out).with_suffix("")) + ".qa.json"}))
    return 0


def cmd_batch(a) -> int:
    """Many lines with one model load (the steadiness test, or an episode's lines for one host)."""
    from .qwen import QwenLineGenerator, VoiceGateFailed, _write_json
    out_dir = Path(a.out_dir)
    if out_dir.exists():
        raise SystemExit(f"refusing to reuse {out_dir}: pick a new --out-dir")
    lines = json.loads(Path(a.lines).read_text(encoding="utf-8"))
    lines = lines.get("lines", lines) if isinstance(lines, dict) else lines
    out_dir.mkdir(parents=True)
    results = []
    with _gpu1("tts-qwen-batch"):
        with contextlib.redirect_stdout(sys.stderr):
            g = QwenLineGenerator(a.host, a.registry)
        for ln in lines:
            lid, text = str(ln["id"]), ln["text"]
            try:
                rep = g.generate_line(text, out_dir / f"{lid}.wav", language=ln.get("language"), n=a.candidates,
                                      k=a.rounds, threshold=a.threshold, line_id=lid)
            except VoiceGateFailed as e:
                rep = e.report
            results.append({"id": lid, "ok": rep["ok"], "chosen": rep.get("chosen"), "best_drift": rep.get("best_drift"),
                            "failure": rep.get("failure"), "candidates": len(rep["candidates"]),
                            "guard_fail_codes": sorted({c for x in rep["candidates"] for c in x["guards"]["major"]}),
                            "drifts": [x["drift"]["drift"] for x in rep["candidates"] if x["drift"]]})
    drifts = [d for r in results for d in r["drifts"]]
    summary = {"lines": len(results), "ok": sum(r["ok"] for r in results),
               "failed": [r["id"] for r in results if not r["ok"]],
               "candidates": sum(r["candidates"] for r in results),
               "guard_pass_candidates": len(drifts),
               "drift": {"min": min(drifts, default=None), "max": max(drifts, default=None),
                         "mean": round(sum(drifts) / len(drifts), 4) if drifts else None}}
    _write_json(out_dir / "batch_report.json", {"schema": "starforge.voice.qwen_batch/1", "host": a.host,
                                                 "lines_file": a.lines, "summary": summary, "results": results})
    print(_dump(summary))
    return 0 if not summary["failed"] else 3


def _drift_setup(host: str, registry_file):
    from . import registry as R
    from .qwen import assert_runtime, model_snapshot
    from .speaker import QwenSpeakerEncoder, cohort_embeddings
    with contextlib.redirect_stdout(sys.stderr):          # qwen_tts prints a banner; keep stdout pure JSON
        assert_runtime()
    doc = R.load(host, registry_file)
    m = doc["model"]
    with contextlib.redirect_stdout(sys.stderr):
        enc = QwenSpeakerEncoder(snapshot=model_snapshot(m["repo"], m["revision"]))
    e_ref = enc.embed_file(R.project_path(doc["ref"]["wav"]))
    cohort = cohort_embeddings(enc, R.cohort_for_mean(doc), f"{m['repo']}@{m['revision']}:speaker_encoder")
    return doc, enc, e_ref, cohort


def _expand(patterns) -> list[str]:
    out = []
    for p in patterns or []:
        hits = sorted(glob.glob(p, recursive=True))
        out.extend(hits if hits else [p])
    return out


def cmd_drift(a) -> int:
    from .speaker import scores
    with _gpu1("voice-drift"):
        doc, enc, e_ref, cohort = _drift_setup(a.host, a.registry)
        rows = [{"wav": w, **scores(enc.embed_file(w), e_ref, cohort)} for w in _expand(a.wavs)]
    print(_dump({"host": a.host, "threshold": doc["drift_gate"].get("threshold"), "scores": rows}))
    return 0


def cmd_calibrate(a) -> int:
    from .speaker import scores, suggest_threshold
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    with _gpu1("voice-calibrate"):
        doc, enc, e_ref, cohort = _drift_setup(a.host, a.registry)
        own = [{"wav": w, **scores(enc.embed_file(w), e_ref, cohort)} for w in _expand(a.own)]
        imp = [{"wav": w, **scores(enc.embed_file(w), e_ref, cohort)} for w in _expand(a.impostor)]
    res = {"schema": "starforge.voice.drift_calibration/1", "host": a.host, "registry": doc["_path"],
           "current_threshold": doc["drift_gate"].get("threshold"),
           "suggestion": suggest_threshold([r["drift"] for r in own], [r["drift"] for r in imp]),
           "own": own, "impostor": imp}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_dump(res), encoding="utf-8")
    print(_dump({k: res[k] for k in ("host", "current_threshold", "suggestion")}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="voice-qa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="run the take guards on a wav")
    c.add_argument("wav")
    c.add_argument("--text", required=True)
    c.add_argument("--language", choices=["en", "zh"])
    c.add_argument("--out", help="write the trimmed/faded/normalised take here (new file only)")
    c.add_argument("--no-asr", action="store_true")
    c.add_argument("--asr", default=os.environ.get("STARFORGE_VOICE_ASR", "auto"),
                   choices=["auto", "transformers", "faster-whisper"])
    c.set_defaults(fn=cmd_check)
    g = sub.add_parser("generate-line", help="Qwen3-TTS line with frozen reference, guards and drift gate")
    g.add_argument("--host", required=True)
    g.add_argument("--text", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--language", choices=["en", "zh"])
    g.add_argument("--candidates", type=int)
    g.add_argument("--rounds", type=int)
    g.add_argument("--threshold", type=float)
    g.add_argument("--line-id")
    g.add_argument("--registry")
    g.set_defaults(fn=cmd_generate)
    bt = sub.add_parser("generate-batch", help="many lines, one model load: lines.json = [{id, text, language?}]")
    bt.add_argument("--host", required=True)
    bt.add_argument("--lines", required=True)
    bt.add_argument("--out-dir", required=True)
    bt.add_argument("--candidates", type=int)
    bt.add_argument("--rounds", type=int)
    bt.add_argument("--threshold", type=float)
    bt.add_argument("--registry")
    bt.set_defaults(fn=cmd_batch)
    d = sub.add_parser("drift", help="drift scores of existing wavs")
    d.add_argument("--host", required=True)
    d.add_argument("--registry")
    d.add_argument("wavs", nargs="+")
    d.set_defaults(fn=cmd_drift)
    k = sub.add_parser("calibrate", help="calibrate the drift threshold")
    k.add_argument("--host", required=True)
    k.add_argument("--registry")
    k.add_argument("--own", nargs="+", required=True)
    k.add_argument("--impostor", nargs="+", required=True)
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_calibrate)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)
