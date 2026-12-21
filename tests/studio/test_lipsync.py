"""starforge.lipsync (C4): Rhubarb -> starforge.visemes/1, cache, structured errors; offline word_timings.

Runs the pinned Rhubarb binary (env STARFORGE_RHUBARB_EXE, else the project's tools/rhubarb) on 4 s of speech-like tones.
Backend tests skip cleanly when the executable is missing. Caches go to output/.starforge/lipsync-tests/.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

from starforge import lipsync  # noqa: E402
from starforge.lipsync import rhubarb as rb  # noqa: E402
from starforge.lipsync.errors import LipsyncError  # noqa: E402
from starforge.replay import cues  # noqa: E402

FIX = ROOT / "fixtures"
WAV = FIX / "lipsync_speech.wav"
META = json.loads((FIX / "lipsync_speech.json").read_text(encoding="utf-8"))
TEST_CACHE = ROOT / "output" / ".starforge" / "lipsync-tests"
HAVE_EXE = rb.find_exe() is not None


class TestMapAndWeights(unittest.TestCase):
    def test_map_is_valid_data(self):
        m = lipsync.load_map()
        self.assertEqual(m["channels"], list(lipsync.CHANNELS))
        self.assertEqual(set(m["shapes"]), set("ABCDEFGHX"))
        for s in "AX":
            self.assertEqual(sum(m["shapes"][s]["weights"].values()), 0.0, f"{s} must be closed")
        for s in "BCDEFGH":
            self.assertGreater(sum(m["shapes"][s]["weights"].values()), 0.2, f"{s} must open the mouth")
        self.assertTrue(40 <= m["smoothing"]["attack_ms"] <= 80 and 40 <= m["smoothing"]["release_ms"] <= 80)
        self.assertRegex(m["sha256"], "^[0-9a-f]{64}$")

    def test_smoothing_is_zero_lag_and_bounded(self):
        m = lipsync.load_map()
        cue_list = [{"start": 0.0, "end": 0.5, "shape": "X"}, {"start": 0.5, "end": 1.0, "shape": "D"},
                    {"start": 1.0, "end": 1.03, "shape": "F"}, {"start": 1.03, "end": 1.5, "shape": "X"}]
        fps = 1000
        w = lipsync.weights_from_cues(cue_list, m, fps=fps, duration=1.5)
        aa = lipsync.CHANNELS.index("aa")
        self.assertEqual(len(w), 1500)
        self.assertEqual(w[400][aa], 0.0)                 # before the attack ramp
        self.assertAlmostEqual(w[500][aa], 0.5, places=2)   # boundary is the ramp midpoint: no lag
        self.assertEqual(w[700][aa], 1.0)                 # holds the shape inside a long cue
        ou = lipsync.CHANNELS.index("ou")
        self.assertGreater(w[1015][ou], 0.85)             # a 30 ms cue still reaches its shape
        self.assertTrue(all(0.0 <= v <= 1.0 for row in w for v in row))

    def test_import_is_light(self):
        code = ("import sys; import starforge.lipsync; "
                "print(sorted(m for m in ('warp','torch','bpy','newton') if m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class TestStructuredErrors(unittest.TestCase):
    def test_unknown_backend_has_fix(self):
        with self.assertRaises(LipsyncError) as cm:
            lipsync.run(WAV, "hi", backend="rubarb")
        it = cm.exception.issues[0]
        self.assertEqual((it["code"], it["path"]), ("E_LIPSYNC_UNKNOWN_BACKEND", "/backend"))
        self.assertEqual(it["did_you_mean"], ["rhubarb"])
        self.assertEqual(it["fix"], [{"op": "replace", "path": "/backend", "value": "rhubarb"}])
        self.assertTrue(it["auto_fixable"])

    def test_missing_wav_suggests_neighbour(self):
        with self.assertRaises(LipsyncError) as cm:
            lipsync.run(FIX / "lipsync_speeh.wav")
        it = cm.exception.issues[0]
        self.assertEqual((it["code"], it["path"]), ("E_LIPSYNC_WAV_NOT_FOUND", "/wav"))
        self.assertIn("lipsync_speech.wav", it["did_you_mean"])

    def test_bad_fps(self):
        with self.assertRaises(LipsyncError) as cm:
            lipsync.run(WAV, fps=23.976)
        it = cm.exception.issues[0]
        self.assertEqual(it["code"], "E_LIPSYNC_BAD_FPS")
        self.assertEqual(it["fix"][0]["value"], 24)

    def test_missing_exe_is_runtime_missing(self):
        with mock.patch.dict(os.environ, {rb.ENV_EXE: str(ROOT / "tools" / "rhubarb" / "nope" / "rhubarb.exe")}):
            with self.assertRaises(LipsyncError) as cm:
                lipsync.run(WAV, "hi")
        self.assertEqual(cm.exception.code, "E_LIPSYNC_BACKEND_MISSING")
        self.assertEqual(cm.exception.exit_code, 4)

    @unittest.skipUnless(HAVE_EXE, "rhubarb executable not installed")
    def test_unreadable_audio(self):
        TEST_CACHE.mkdir(parents=True, exist_ok=True)
        junk = TEST_CACHE / "junk.wav"
        junk.write_bytes(b"this is not audio")
        with self.assertRaises(LipsyncError) as cm:
            lipsync.run(junk, cache_dir=TEST_CACHE, refresh=True)
        self.assertEqual(cm.exception.code, "E_LIPSYNC_WAV_UNREADABLE")


@unittest.skipUnless(HAVE_EXE, "rhubarb executable not installed (tools/rhubarb/SOURCE.json)")
class TestRhubarbRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t0 = time.perf_counter()
        cls.res = lipsync.run_detailed(WAV, META["text"], line_id=META["line_id"], cache_dir=TEST_CACHE, refresh=True)
        cls.runtime = time.perf_counter() - t0
        cls.doc = json.loads(Path(cls.res["path"]).read_text(encoding="utf-8"))
        print(f"\n[lipsync] rhubarb run on {META['duration']} s line: {cls.runtime:.2f} s "
              f"({cls.res['frame_count']} frames)", file=sys.stderr)

    def test_output_validates_against_schema(self):
        import jsonschema
        schema = json.loads((ENGINE / "schemas" / "visemes.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.validate(self.doc, schema)
        self.assertEqual(lipsync.validate_visemes(self.doc), [])
        self.assertEqual(lipsync.validate_visemes({**self.doc, "weights": [[2.0] * 5]})[0]["path"], "/weights/0/0")

    def test_provenance_and_shape(self):
        d = self.doc
        info = rb.exe_info(rb.find_exe())
        self.assertEqual(d["schema"], "starforge.visemes/1")
        self.assertEqual(d["backend"], f"rhubarb-{info['version']}")
        self.assertEqual(d["backend_info"]["version_output"], info["version_output"])
        self.assertEqual(d["backend_info"]["exe_sha256"], info["sha256"])
        self.assertEqual(d["backend_info"]["release_zip_sha256"], rb.source_record()["zip_sha256"])
        self.assertEqual(d["line_id"], META["line_id"])
        self.assertEqual(d["timebase"], "line_relative_seconds")
        self.assertEqual(d["channels"], ["aa", "ih", "ou", "ee", "oh"])
        import hashlib
        self.assertEqual(d["wav_sha256"], hashlib.sha256(WAV.read_bytes()).hexdigest())
        self.assertEqual(d["text_sha256"], hashlib.sha256(META["text"].encode("utf-8")).hexdigest())
        self.assertEqual(d["frame_count"], math.ceil(META["duration"] * 24 - 1e-9))
        self.assertEqual(len(d["weights"]), d["frame_count"])
        self.assertTrue(all(len(r) == 5 and all(0.0 <= v <= 1.0 for v in r) for r in d["weights"]))
        self.assertEqual(d["cues"][0]["start"], 0.0)
        self.assertAlmostEqual(d["cues"][-1]["end"], META["duration"], places=2)
        self.assertTrue(all(a["end"] == b["start"] for a, b in zip(d["cues"], d["cues"][1:])))
        self.assertEqual(Path(self.res["path"]).parent, TEST_CACHE.resolve())
        self.assertEqual(Path(self.res["path"]).stem, d["cache_key"])

    def test_speech_opens_mouth_and_silence_closes_it(self):
        import numpy as np
        import soundfile as sf
        audio, sr = sf.read(str(WAV), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        w = np.asarray(self.doc["weights"])
        fps = self.doc["frames_fps"]
        rms = np.array([np.sqrt(np.mean(audio[int(k / fps * sr):int((k + 1) / fps * sr)] ** 2) or 0.0)
                        for k in range(len(w))])
        loud = rms > 0.1 * rms.max()
        self.assertGreater(int(loud.sum()), 10)
        self.assertGreaterEqual(float((w.sum(axis=1)[loud] > 0.05).mean()), 0.8,
                                "most clearly voiced frames must have the mouth open")
        any_open = False
        for c in self.doc["cues"]:
            frames = [k for k in range(len(w)) if c["start"] + 0.05 <= k / fps <= c["end"] - 0.05]
            if c["shape"] == "X" and c["end"] - c["start"] >= 0.15:
                self.assertTrue(all(w[k].max() < 0.1 for k in frames), f"mouth open during silence {c}")
            if c["shape"] in "BCDEFGH" and frames:
                any_open = True
                self.assertTrue(all(w[k].sum() > 0.2 for k in frames), f"closed mouth inside cue {c}")
        self.assertTrue(any_open)

    def test_second_call_is_cache_hit(self):
        t0 = time.perf_counter()
        res2 = lipsync.run_detailed(WAV, META["text"], line_id=META["line_id"], cache_dir=TEST_CACHE)
        hit_time = time.perf_counter() - t0
        self.assertTrue(res2["cache_hit"])
        self.assertEqual(res2["path"], self.res["path"])
        self.assertFalse(self.res["cache_hit"])
        self.assertLess(hit_time, 1.0)
        self.assertEqual(lipsync.run(WAV, META["text"], line_id=META["line_id"], cache_dir=TEST_CACHE),
                         Path(self.res["path"]))
        # a different transcript, fps or map is a different key
        other = lipsync.run_detailed(WAV, META["text"], line_id=META["line_id"], cache_dir=TEST_CACHE, fps=30)
        self.assertNotEqual(other["cache_key"], self.res["cache_key"])

    def test_without_transcript(self):
        res = lipsync.run_detailed(WAV, None, cache_dir=TEST_CACHE)
        d = json.loads(Path(res["path"]).read_text(encoding="utf-8"))
        self.assertIsNone(d["text_sha256"])
        self.assertFalse(d["backend_info"]["dialog_file"])
        self.assertEqual(lipsync.validate_visemes(d), [])

    def test_cli_json(self):
        cmd = [sys.executable, "-m", "starforge.lipsync", str(WAV), "--text", META["text"], "--line-id",
               META["line_id"], "--cache-dir", str(TEST_CACHE), "--json"]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout)
        self.assertTrue(res["ok"] and res["cache_hit"])
        bad = subprocess.run(cmd[:4] + ["--backend", "rubarb", "--json"], cwd=ROOT, capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(json.loads(bad.stdout)["issues"][0]["code"], "E_LIPSYNC_UNKNOWN_BACKEND")

    def test_doctor(self):
        rep = lipsync.doctor()
        self.assertTrue(rep["available"])
        self.assertFalse(rep["network"])
        self.assertRegex(rep["exe_sha256"], "^[0-9a-f]{64}$")


class TestWordTimingsOffline(unittest.TestCase):
    """cues.word_timings must never download: local_files_only=True, caches under output/.starforge/."""

    def _fake_module(self, calls, *, missing=False):
        class Word:
            def __init__(self, word, start, end):
                self.word, self.start, self.end = word, start, end

        class WhisperModel:
            def __init__(self, size, **kw):
                calls.append(kw)
                if missing:
                    raise FileNotFoundError("not in local cache")

            def transcribe(self, path, **kw):
                return [types.SimpleNamespace(words=[Word(" Three", 0.1, 0.3), Word(" is", 0.3, 0.4)])], None

        return types.SimpleNamespace(WhisperModel=WhisperModel)

    def test_never_downloads_and_names_fetch(self):
        calls = []
        with mock.patch.dict(sys.modules, {"faster_whisper": self._fake_module(calls, missing=True)}):
            with self.assertRaises(cues.WordTimingsUnavailable) as cm:
                cues.word_timings(WAV, model_size="small", cache=False)
        self.assertEqual(cm.exception.code, "E_WHISPER_MODEL_NOT_CACHED")
        self.assertIn("WhisperModel('small'", cm.exception.fetch)
        self.assertTrue(calls and all(kw["local_files_only"] is True for kw in calls))
        self.assertEqual(Path(calls[0]["download_root"]), cues.WHISPER_MODELS_DIR)
        self.assertTrue(cues.WHISPER_MODELS_DIR.is_relative_to(ROOT / "output" / ".starforge"))

    def test_cache_lives_under_output_starforge(self):
        calls = []
        cache_dir = TEST_CACHE / "words"
        with mock.patch.dict(sys.modules, {"faster_whisper": self._fake_module(calls)}), \
                mock.patch.object(cues, "WORDS_CACHE_DIR", cache_dir):
            words = cues.word_timings(WAV, model_size="fake-offline-test")
            again = cues.word_timings(WAV, model_size="fake-offline-test")
        self.assertEqual(words, [{"word": "Three", "start": 0.1, "end": 0.3}, {"word": "is", "start": 0.3, "end": 0.4}])
        self.assertEqual(again, words)
        self.assertLessEqual(len(calls), 1)  # second call (and reruns of this test) are cache hits
        self.assertTrue(all(kw["local_files_only"] is True for kw in calls))
        cached = list(cache_dir.glob("*.fake-offline-test.json"))
        self.assertEqual(len(cached), 1)
        self.assertFalse(WAV.with_suffix(".wav.words.json").exists())  # nothing written beside the WAV


if __name__ == "__main__":
    unittest.main()
