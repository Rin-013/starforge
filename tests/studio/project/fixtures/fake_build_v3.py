"""Test double for starforge/voice/tts/build_v3.py (same CLI subset, same result.json contract).

Writes one deterministic PCM16 WAV per script line (a tone whose length follows the text), a
timeline.json and result.json under --out, and appends the synthesized line ids to
``<STARFORGE_STATE_DIR>/fake_tts_calls.jsonl`` so tests can see exactly which lines were synthesized.
Env FAKE_TTS_FAIL=1 makes it fail like a missing model (result.json ok=false, E_TTS_FAILED). Lines named
in --rerender get a different tone on each call (a new take), unless env FAKE_TTS_DETERMINISTIC=1 (real
Pocket TTS: the same seed gives the same take); a non-zero --seed shifts the tone (another seed, another
take). Every call also records the offline env vars (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE) in
``fake_tts_env.jsonl``.
"""
import argparse
import json
import math
import os
import struct
import sys
import wave
from pathlib import Path

from starforge.project import ENGINE, ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir")
    ap.add_argument("--rerender", default="")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    script = json.loads((ROOT / a.script).read_text(encoding="utf-8"))
    state = ROOT / os.environ.get("STARFORGE_STATE_DIR", "output/.starforge")
    calls = state / "fake_tts_calls.jsonl"
    ncalls = len(calls.read_text(encoding="utf-8").splitlines()) if calls.is_file() else 0
    with open(calls, "a", encoding="utf-8") as f:
        f.write(json.dumps({"lines": [ln["id"] for ln in script["lines"]], "rerender": a.rerender,
                            "seed": a.seed, "takes": a.takes}) + "\n")
    with open(state / "fake_tts_env.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE")}) + "\n")
    rerender = {x for x in a.rerender.split(",") if x}
    if os.environ.get("FAKE_TTS_FAIL") == "1":
        res = {"ok": False, "timeline": None, "mix": None, "stt_report": None,
               "issues": [{"code": "E_TTS_FAILED", "severity": "error", "path": "", "auto_fixable": False,
                           "message": "Pocket TTS weights could not be downloaded from huggingface: network unreachable"}]}
        (out / "result.json").write_text(json.dumps(res), encoding="utf-8")
        print(json.dumps(res))
        return 2
    rate = 16000
    lines, t = [], 0.3
    for ln in script["lines"]:
        dur = round(0.4 + 0.05 * len(ln["text"]), 3)
        n = int(dur * rate)
        freq = 180 + (sum(map(ord, ln["text"])) % 200)
        if a.seed:                         # another seed is another take (Pocket TTS is seeded per take)
            freq += 3 * a.seed
        if ln["id"] in rerender and os.environ.get("FAKE_TTS_DETERMINISTIC") != "1":
            freq += 7 + 13 * ncalls        # a re-take sounds different (unless the fake plays deterministic TTS)
        p = out / f"{ln['id']}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * freq * i / rate)))
                                   for i in range(n)))
        lines.append({"id": ln["id"], "speaker": ln["speaker"], "text": ln["text"], "start": t, "duration": dur,
                      "audio_path": p.relative_to(ROOT).as_posix()})
        t += dur + 0.25
    tl = {"schema_version": 3, "title": script.get("title"), "mix": None, "duration": round(t, 3), "lines": lines,
          "events": [], "cast": script.get("cast")}
    (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    res = {"ok": True, "timeline": (out / "timeline.json").relative_to(ROOT).as_posix(), "mix": None,
           "stt_report": None, "issues": []}
    (out / "result.json").write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
