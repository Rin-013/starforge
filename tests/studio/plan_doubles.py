"""Stand-ins shared by the engine review tests: speech, mouth shapes and word timings are fakes, Blender is
``fixtures/fake_blender.py``; the preflight and the compiler are the real ones. The legacy backend
(production/v3/studio_vocab.py preflight) is pinned whatever renderer a show's config selects, and the engine state
goes to a fresh ``output/.starforge/tests/engine_review/<run>/`` (env STARFORGE_STATE_DIR). Nothing launches Blender
or a speech model, and every subprocess is a short Python sleeper that is cleaned up.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ROOT

from starforge import api, cache, render
from starforge.jobs import gpu
from starforge.plan import pipeline

import hermetic
import test_contract_render_doc as contract

FIX = ROOT / "fixtures"
FAKE_TTS = FIX / "fake_build_v3.py"
FAKE_BLENDER = FIX / "fake_blender.py"
PROD_VOCAB = ROOT / "production" / "v3" / "studio_vocab.json"
TIMELINE = FIX / "timeline_v3.json"
FULL_MIX = "output/demo-001/audio/mix.wav"
STATE_REL = "output/.starforge/tests/engine_review/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
_saved_env: dict = {}
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]
_PIN = hermetic.pin(renderer="legacy")


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "FAKE_TTS_FAIL", "FAKE_BLENDER_SLEEP", "FAKE_BLENDER_FAIL",
              "STARFORGE_TTS_MODEL_READY"):
        _saved_env[k] = os.environ.get(k)
        os.environ.pop(k, None)
    os.environ["STARFORGE_STATE_DIR"] = STATE_REL
    (ROOT / STATE_REL).mkdir(parents=True, exist_ok=True)
    _PIN.start()


def tearDownModule():
    _PIN.stop()
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def state() -> Path:
    return ROOT / STATE_REL


def _jsonl(name: str) -> list[dict]:
    p = state() / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []


def tts_calls() -> list[dict]:
    return _jsonl("fake_tts_calls.jsonl")


CALLS: dict = {"visemes": [], "words": []}


def fake_visemes(wav, text, fps, line_id):
    CALLS["visemes"].append(line_id)
    d = state() / "fake_visemes"
    d.mkdir(exist_ok=True)
    p = d / f"{cache.sha256_json([cache.sha256_file(wav), text, fps, line_id])}.json"
    hit = p.is_file()
    p.write_text(json.dumps({"schema": "starforge.visemes/1", "line_id": line_id, "text": text}), encoding="utf-8")
    return {"path": str(p), "backend": "fake-1", "frame_count": 1, "duration": 1.0, "cache_hit": hit}


def fake_words(wav):
    CALLS["words"].append(Path(wav).name)
    return [{"word": "hello", "start": 0.05, "end": 0.3}]


class Fakes:
    """Patch the pipeline's external steps; ``voices_ok=False`` keeps the real voice-prompt check."""

    def __init__(self, tts_ok: bool = True, voices_ok: bool = True):
        self.tts_ok, self.voices_ok = tts_ok, voices_ok

    def __enter__(self):
        R = pipeline.RUNTIME
        self.patches = [
            mock.patch.object(R, "tts_command", lambda: [sys.executable, str(FAKE_TTS)]),
            mock.patch.object(R, "tts_available", (lambda: (True, "fake")) if self.tts_ok else
                              (lambda: (False, "no TTS model cached under local-models/huggingface (test)"))),
            mock.patch.object(R, "tts_version", lambda: {"fake": 1}),
            mock.patch.object(R, "visemes", fake_visemes),
            mock.patch.object(R, "visemes_version", lambda: {"fake": 1}),
            mock.patch.object(R, "words", fake_words),
            mock.patch.dict(os.environ, {"STARFORGE_STUDIO_VOCAB": str(PROD_VOCAB)}),
        ]
        if self.voices_ok:
            self.patches.append(mock.patch.object(R, "voice_prompt_status", lambda prompt: (True, None)))
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class FakeBlender:
    def __enter__(self):
        orig = render.blender_command

        def cmd(blender, **kw):
            real = orig(blender, **kw)
            return [sys.executable, str(FAKE_BLENDER)] + real[real.index("--"):]
        self.patches = [mock.patch.object(render, "find_blender", lambda: Path(sys.executable)),
                        mock.patch.object(render, "blender_command", cmd)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


def three_line_scene(sid: str, tag: str = "") -> dict:
    doc = api.scaffold_scene("demo_show", scene_id=sid)["scene"]
    doc["lines"] = [{"id": "L1", "speaker": "cy", "text": f"It will rain, says the almanac{tag}."},
                    {"id": "L2", "speaker": "ada", "text": f"Nobody trusts the almanac{tag}."},
                    {"id": "L3", "speaker": "bo", "text": f"I print the almanac{tag}, actually."}]
    return doc


def write_scene(doc: dict, name: str) -> str:
    p = state() / "scenes" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return p.relative_to(ROOT).as_posix()


def pilot_slice(renderable: bool = True, sid: str | None = None) -> dict:
    sc = contract.pilot_slice_scene(renderable=renderable)
    sc["show"] = "demo_show"
    if sid:
        sc["id"] = sid
    return sc


def stage(r: dict, name: str) -> dict:
    return next(s for s in r["stages"] if s["name"] == name)


def codes(r: dict) -> list[str]:
    return [i["code"] for i in r.get("issues") or []]


def sleeper() -> subprocess.Popen:
    return subprocess.Popen(SLEEP, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def wait_for(pred, timeout: float = 20.0, step: float = 0.1):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(step)
    return None


def write_record(doc: dict) -> None:
    gpu.lock_path().parent.mkdir(parents=True, exist_ok=True)
    gpu.lock_path().write_text(json.dumps(doc), encoding="utf-8")
