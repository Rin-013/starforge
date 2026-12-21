"""Data-level QA gates (starforge.qa): run_qa through the package, api, CLI and MCP.

Synthetic audio and visemes are written to temporary folders (core gates take ``root=``); API/CLI
tests that need studio paths write under output/.starforge/test_qa/ and clean up. The
acceptance test (speech-like audio, visemes offset by 3 frames -> lipsync.offset fails naming the line)
needs the pinned Rhubarb binary and skips cleanly without it; the synthetic variant always runs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from starforge.project import ENGINE, ROOT

from starforge import api, qa  # noqa: E402
from starforge.qa import gates as G  # noqa: E402
from starforge.qa.report import validate_report  # noqa: E402
from starforge.validate.jsonpatch import apply_patch  # noqa: E402

FIX = ROOT / "fixtures"
SPEECH_WAV = FIX / "lipsync_speech.wav"
SPEECH_META = json.loads((FIX / "lipsync_speech.json").read_text(encoding="utf-8"))
WORK_BASE = ROOT / "output" / ".starforge" / "test_qa"
FPS = 24
HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def have_rhubarb() -> bool:
    try:
        from starforge.lipsync import doctor
        return bool(doctor().get("available"))
    except Exception:
        return False


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def synth_speech(path: Path, *, seconds: float = 4.0, sr: int = 16000, seed: int = 7) -> np.ndarray:
    """Syllable-like tone bursts with irregular lengths; returns the per-frame envelope (0..1).

    Frame k of the envelope is centred on t = k/FPS, the convention of starforge.lipsync (weights are
    sampled at k/fps), so visemes built from the returned envelope are exactly in sync with the audio."""
    rng = np.random.default_rng(seed)
    n_frames = int(round(seconds * FPS))
    env = np.zeros(n_frames)
    k = 3
    while k < n_frames - 4:
        dur = int(rng.integers(3, 9))
        amp = float(rng.uniform(0.35, 1.0))
        env[k:k + dur] = amp
        k += dur + int(rng.integers(2, 7))
    t = np.arange(int(seconds * sr)) / sr
    per_sample = env[np.clip(np.round(t * FPS).astype(int), 0, n_frames - 1)]
    per_sample = np.convolve(per_sample, np.ones(80) / 80, mode="same")  # 5 ms ramps
    carrier = np.sin(2 * np.pi * 180 * t) * 0.6 + np.sin(2 * np.pi * 720 * t) * 0.25
    sf.write(str(path), (0.8 * per_sample * carrier).astype(np.float32), sr, subtype="PCM_16")
    return env / env.max()


def visemes_doc(wav: Path, mouth, *, fps: int = FPS, line_id: str = "L1") -> dict:
    rows = [[round(float(min(1.0, max(0.0, w))), 4), 0.0, 0.0, 0.0, 0.0] for w in mouth]
    info = sf.info(str(wav))
    return {"schema": "starforge.visemes/1", "line_id": line_id, "wav_sha256": sha(wav), "backend": "synthetic-test",
            "timebase": "line_relative_seconds", "frames_fps": fps, "frame_count": len(rows),
            "duration": round(info.frames / info.samplerate, 6), "channels": ["aa", "ih", "ou", "ee", "oh"],
            "weights": rows}


def shifted(doc: dict, frames: int) -> dict:
    """Positive = visemes late (mouth after the voice); length unchanged."""
    out = copy.deepcopy(doc)
    w, z = doc["weights"], [[0.0] * len(doc["channels"])]
    out["weights"] = z * frames + w[:len(w) - frames] if frames >= 0 else w[-frames:] + z * (-frames)
    return out


def one_line_scene(audio_rel: str, *, text: str = "one two three four five six seven eight nine ten",
                   duration: float = 4.0, line_id: str = "L1") -> dict:
    return {"schema": "starforge.scene/1", "id": "qa-test", "fps": FPS, "cast": [{"id": "host_a"}],
            "lines": [{"id": line_id, "speaker": "host_a", "text": text,
                       "timing": {"start": 0.0, "duration": duration, "audio": audio_rel}}]}


def gate(doc: dict, gid: str) -> dict:
    return next(g for g in doc["gates"] if g["id"] == gid)


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def run_qa(self, scene=None, **kw) -> dict:
        kw.setdefault("root", self.tmp)
        kw.setdefault("lipsync_cache", None)
        doc = qa.run(scene, **kw)
        self.assertEqual(validate_report(doc), [], "starforge.qa/1 schema")
        return doc


class CatalogueTests(unittest.TestCase):
    def test_catalogue_shape_and_dispatch(self):
        cat = qa.catalogue()
        ids = [g["id"] for g in cat]
        self.assertEqual(len(ids), len(set(ids)))
        for g in cat:
            self.assertRegex(g["id"], r"^[a-z0-9_]+\.[a-z0-9_]+$")
            self.assertIn(g["cost"], ("cheap", "medium", "expensive"))
            self.assertIn(g["status"], ("implemented", "planned"))
            for k in ("description", "threshold", "inputs", "needs"):
                self.assertIn(k, g, g["id"])
            if g["status"] == "planned":
                self.assertTrue(g.get("depends_on"), g["id"])
        self.assertEqual(set(qa.implemented_ids()), set(G.GATES))
        for gid in ("audio.loudness", "audio.clipping", "lipsync.coverage", "lipsync.offset", "timing.overlap",
                    "timing.dead_air", "pacing.words_per_minute", "performance.density", "refs.unresolved"):
            self.assertIn(gid, G.GATES)
        planned = {g["id"]: g for g in cat if g["status"] == "planned"}
        for gid in ("framing.speaker_in_frame", "gaze.sightline", "pixel.flicker", "vlm.advisory"):
            self.assertIn(gid, planned)
        self.assertIn("pose_trace", planned["gaze.sightline"]["depends_on"])
        self.assertIn("render_manifest", planned["framing.headroom"]["depends_on"])

    def test_loudness_threshold_is_the_assembler_target(self):
        audio = qa.assembler_audio_defaults()
        self.assertEqual(audio["target_lufs"], -16.0)
        g = G.resolve_thresholds(G.select(["audio.loudness"]), None)[0]
        self.assertEqual(g["threshold_resolved"]["target_lufs"], audio["target_lufs"])
        self.assertEqual(g["threshold_resolved"]["true_peak_db"], audio["true_peak_db"])
        caps = api.describe(section="qa_gates")["capabilities"]["qa_gates"]
        self.assertEqual([c["id"] for c in caps], [g["id"] for g in qa.catalogue()])
        self.assertEqual(next(c for c in caps if c["id"] == "audio.loudness")["threshold"]["target_lufs"], -16.0)

    def test_selection_families_aliases_and_unknown(self):
        self.assertEqual([g["id"] for g in G.select(["lipsync"])][:2], ["lipsync.coverage", "lipsync.offset"])
        self.assertEqual([g["id"] for g in G.select(["audio.silence_gap"])], ["timing.dead_air"])
        self.assertEqual([g["id"] for g in G.select("timing.*")], ["timing.overlap", "timing.dead_air"])
        with self.assertRaises(G.QAError) as cm:
            G.select(["lipsync.ofset"])
        iss = cm.exception.issues[0]
        self.assertEqual((iss["code"], iss["path"], iss["did_you_mean"][0]), ("E_UNKNOWN_QA_GATE", "/gates/0",
                                                                             "lipsync.offset"))
        self.assertEqual(iss["fix"], [{"op": "replace", "path": "/gates/0", "value": "lipsync.offset"}])
        with self.assertRaises(G.QAError) as cm:
            G.resolve_thresholds(G.select(None), {"timing.dead_air": {"max_gap": 2}})
        self.assertEqual(cm.exception.issues[0]["did_you_mean"], ["max_gap_s"])

    def test_import_is_light(self):
        code = ("import sys, starforge.qa as q; q.catalogue(); from starforge.registry import describe; "
                "describe(section='qa_gates'); print([m for m in ('numpy', 'soundfile', 'av', 'cv2') if m in sys.modules])")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "[]")


class LipsyncGateTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.wav = self.tmp / "line.wav"
        self.mouth = synth_speech(self.wav)
        self.vis = visemes_doc(self.wav, self.mouth)
        self.scene = one_line_scene("line.wav")

    def write(self, doc: dict, name: str = "vis.json") -> Path:
        p = self.tmp / name
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def test_aligned_visemes_pass(self):
        r = self.run_qa(self.scene, gates=["lipsync"], visemes={"L1": self.write(self.vis)})
        self.assertEqual(gate(r, "lipsync.coverage")["status"], "pass")
        off = gate(r, "lipsync.offset")
        self.assertEqual(off["status"], "pass", off["message"])
        self.assertLess(abs(off["measured"]["lines"]["L1"]["lag_frames"]), 0.5)
        self.assertGreater(off["measured"]["lines"]["L1"]["r"], 0.8)
        self.assertTrue(r["ok"])

    def test_offset_by_three_frames_fails_naming_the_line(self):
        for frames, word in ((3, "late"), (-3, "early")):
            r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(shifted(self.vis, frames))})
            off = gate(r, "lipsync.offset")
            self.assertEqual(off["status"], "fail", frames)
            self.assertFalse(r["ok"])
            self.assertAlmostEqual(off["measured"]["lines"]["L1"]["lag_frames"], frames, delta=0.6)
            self.assertIn("'L1'", off["fix_hint"])
            self.assertIn(word, off["fix_hint"])
            self.assertEqual(off["path"], "/lines/0")
            iss = off["issues"][0]
            self.assertEqual((iss["code"], iss["severity"], iss["path"]), ("E_QA_LIPSYNC_OFFSET", "error", "/lines/0"))
            self.assertEqual(off["fix_calls"][0]["tool"], "lipsync")
            self.assertTrue(off["fix_calls"][0]["arguments"]["refresh"])
        # limit: 1 frame late / 1.5 frames early (gates.json threshold_notes); 2 frames fail both ways
        for frames in (2, -2):
            r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(shifted(self.vis, frames))})
            self.assertEqual(gate(r, "lipsync.offset")["status"], "fail", f"{frames} frames is outside the limit")
        r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(shifted(self.vis, 0))})
        self.assertEqual(gate(r, "lipsync.offset")["status"], "pass")

    def test_zero_offset_has_no_half_frame_bias(self):
        """Regression (review P1): the RMS window is centred on k/fps, so perfectly synced visemes measure ~0."""
        mouth, env, _fps = G._envelopes(self.vis, *G._read_samples(self.wav))
        lag, r, _ = G._lag(mouth, env, 24)
        self.assertLess(abs(lag), 0.15, lag)
        self.assertGreater(r, 0.8)

    def test_large_offsets_are_unmeasurable_not_misdirected(self):
        """Regression (review P1): +-8-frame window made a 12-frame offset read as 8 and a 30-frame one as EARLY."""
        r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(shifted(self.vis, 12))})
        off = gate(r, "lipsync.offset")
        self.assertEqual(off["status"], "fail")
        self.assertAlmostEqual(off["measured"]["lines"]["L1"]["lag_frames"], 12, delta=0.6)
        self.assertIn("late", off["fix_hint"])
        # a shift that destroys the correlation: no direction and no shift advice, only a regenerate call
        noise = copy.deepcopy(self.vis)
        rng = np.random.default_rng(3)
        noise["weights"] = [[round(float(x), 4), 0.0, 0.0, 0.0, 0.0] for x in rng.uniform(0, 1, len(noise["weights"]))]
        r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(noise, "noise.json")})
        off = gate(r, "lipsync.offset")
        self.assertEqual(off["status"], "warn", off["message"])
        self.assertFalse(off["measured"]["lines"]["L1"]["measurable"])
        self.assertNotIn("E_QA_LIPSYNC_OFFSET", [i["code"] for i in off["issues"]])
        self.assertNotIn("earlier", off["fix_hint"])
        self.assertNotIn("later", off["fix_hint"])
        self.assertEqual(off["fix_calls"][0]["tool"], "lipsync")

    def test_threshold_override(self):
        r = self.run_qa(self.scene, gates=["lipsync.offset"], visemes={"L1": self.write(shifted(self.vis, 3))},
                        thresholds={"lipsync.offset": {"max_lag_frames": 4}})
        g = gate(r, "lipsync.offset")
        self.assertEqual((g["status"], g["threshold"]["max_lag_frames"]), ("pass", 4))

    def test_coverage_missing_stale_fps_duration(self):
        r = self.run_qa(self.scene, gates=["lipsync"])
        cov = gate(r, "lipsync.coverage")
        self.assertEqual(cov["status"], "fail")
        self.assertEqual(cov["issues"][0]["code"], "E_QA_VISEMES_MISSING")
        self.assertEqual(cov["fix_calls"][0], {"tool": "lipsync", "arguments": {
            "wav": "line.wav", "text": self.scene["lines"][0]["text"], "line_id": "L1", "fps": FPS}})
        self.assertEqual(gate(r, "lipsync.offset")["status"], "skipped")

        stale = dict(self.vis, wav_sha256="0" * 64)
        r = self.run_qa(self.scene, gates=["lipsync.coverage"], visemes={"L1": self.write(stale)})
        self.assertEqual([i["code"] for i in gate(r, "lipsync.coverage")["issues"]], ["E_QA_VISEMES_STALE"])
        self.assertTrue(gate(r, "lipsync.coverage")["fix_calls"][0]["arguments"]["refresh"])

        short = copy.deepcopy(self.vis)
        short["weights"], short["frame_count"] = short["weights"][:-3], len(short["weights"]) - 3
        r = self.run_qa(self.scene, gates=["lipsync.coverage"], visemes={"L1": self.write(short)})
        cov = gate(r, "lipsync.coverage")
        self.assertEqual([i["code"] for i in cov["issues"]], ["E_QA_VISEMES_DURATION_MISMATCH"])
        self.assertAlmostEqual(cov["measured"]["lines"]["L1"]["duration_error_frames"], 3.0, delta=0.1)
        one_off = copy.deepcopy(self.vis)
        one_off["weights"], one_off["frame_count"] = one_off["weights"][:-1], len(one_off["weights"]) - 1
        r = self.run_qa(self.scene, gates=["lipsync.coverage"], visemes={"L1": self.write(one_off)})
        self.assertEqual(gate(r, "lipsync.coverage")["status"], "pass", "within one frame")

        r = self.run_qa(dict(self.scene, fps=30), gates=["lipsync.coverage"], visemes={"L1": self.write(self.vis)})
        self.assertIn("E_QA_VISEMES_FPS_MISMATCH", [i["code"] for i in gate(r, "lipsync.coverage")["issues"]])

        bad = self.write({"schema": "starforge.visemes/1"}, "bad.json")
        r = self.run_qa(self.scene, gates=["lipsync.coverage"], visemes={"L1": bad})
        self.assertEqual(gate(r, "lipsync.coverage")["issues"][0]["code"], "E_QA_VISEMES_INVALID")

        missing = copy.deepcopy(self.scene)
        missing["lines"][0]["timing"]["audio"] = "gone.wav"
        r = self.run_qa(missing, gates=["lipsync.coverage"])
        iss = gate(r, "lipsync.coverage")["issues"][0]
        self.assertEqual((iss["code"], iss["path"]), ("E_QA_AUDIO_MISSING", "/lines/0/timing/audio"))

    def test_cache_lookup_by_wav_hash(self):
        cache = self.tmp / "cache"
        cache.mkdir()
        (cache / "abc.json").write_text(json.dumps(self.vis, separators=(",", ":")), encoding="utf-8")
        r = self.run_qa(self.scene, gates=["lipsync"], lipsync_cache=cache)
        cov = gate(r, "lipsync.coverage")
        self.assertEqual(cov["status"], "pass")
        self.assertEqual(cov["measured"]["lines"]["L1"]["source"], "cache")

    def test_no_audio_is_skipped_with_reason(self):
        scene = copy.deepcopy(self.scene)
        del scene["lines"][0]["timing"]["audio"]
        r = self.run_qa(scene, gates=["lipsync"])
        self.assertEqual({g["status"] for g in r["gates"]}, {"skipped"})
        self.assertIn("timing.audio", gate(r, "lipsync.coverage")["message"])


@unittest.skipUnless(have_rhubarb(), "rhubarb executable not installed")
class RealSpeechAcceptanceTests(unittest.TestCase):
    """Acceptance: offset real Rhubarb visemes by 3 frames -> lipsync.offset fails with a fix_hint."""

    @classmethod
    def setUpClass(cls):
        from starforge import lipsync
        cls.work = WORK_BASE / uuid.uuid4().hex[:10]
        cls.work.mkdir(parents=True)
        lid = SPEECH_META["line_id"]
        res = lipsync.run_detailed(SPEECH_WAV, SPEECH_META["text"], line_id=lid, fps=FPS, cache_dir=cls.work / "lip")
        cls.real = Path(res["path"])
        cls.doc = json.loads(cls.real.read_text(encoding="utf-8"))
        cls.late = cls.work / "late3.json"
        cls.late.write_text(json.dumps(shifted(cls.doc, 3)), encoding="utf-8")
        rel = SPEECH_WAV.relative_to(ROOT).as_posix()
        cls.scene = one_line_scene(rel, text=SPEECH_META["text"], duration=SPEECH_META["duration"], line_id=lid)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def rel(self, p: Path) -> str:
        return p.relative_to(ROOT).as_posix()

    def test_real_visemes_in_sync(self):
        r = api.run_qa(self.scene, gates=["lipsync"], visemes={SPEECH_META["line_id"]: self.rel(self.real)})
        self.assertTrue(r["ok"], r.get("message"))
        off = gate(r, "lipsync.offset")["measured"]["lines"][SPEECH_META["line_id"]]
        self.assertLessEqual(abs(off["lag_frames"]), 1.0)

    def test_three_frame_offset_fails_with_fix_hint(self):
        lid = SPEECH_META["line_id"]
        r = api.run_qa(self.scene, gates=["lipsync"], visemes={lid: self.rel(self.late)})
        self.assertFalse(r["ok"])
        self.assertEqual((r["code"], api.exit_code(r)), ("E_QA_FAILED", 2))
        off = gate(r, "lipsync.offset")
        self.assertEqual(off["status"], "fail")
        self.assertIn(repr(lid), off["fix_hint"])
        self.assertIn("late", off["fix_hint"])
        self.assertGreater(off["measured"]["lines"][lid]["lag_frames"], 2.0)
        self.assertIn("E_QA_LIPSYNC_OFFSET", [i["code"] for i in r["issues"]])
        self.assertEqual(validate_report(dict(r)), [])


class TimingGateTests(_Tmp):
    def scene(self, lines, gestures=(), **extra) -> dict:
        doc = {"schema": "starforge.scene/1", "id": "qa-timing", "fps": FPS,
               "cast": [{"id": "host_a"}, {"id": "host_b"}], "lines": [], "tracks": {"gestures": list(gestures)}}
        for i, (sp, start, dur, text) in enumerate(lines):
            doc["lines"].append({"id": f"L{i + 1}", "speaker": sp, "text": text,
                                 "timing": {"start": start, "duration": dur}})
        doc.update(extra)
        return doc

    def test_gesture_overlap_warns_and_fix_resolves_it(self):
        doc = self.scene([("host_a", 0.0, 6.0, "word " * 15)],
                         [{"actor": "host_a", "at": 1.0, "gesture": "point", "hold": 2.0},
                          {"actor": "host_a", "at": 2.0, "gesture": "nod"},
                          {"actor": "host_b", "at": 1.5, "gesture": "nod", "hold": 3.0}])
        r = self.run_qa(doc, gates=["timing.overlap"])
        g = gate(r, "timing.overlap")
        self.assertEqual(g["status"], "warn")
        self.assertTrue(r["ok"], "warnings never fail")
        self.assertEqual(g["measured"]["overlaps"], 1)
        iss = g["issues"][0]
        self.assertEqual((iss["code"], iss["path"]), ("W_QA_GESTURE_OVERLAP", "/tracks/gestures/1/at"))
        self.assertEqual(iss["fix"], [{"op": "replace", "path": "/tracks/gestures/0/hold", "value": 1.0}])
        fixed = apply_patch(doc, iss["fix"])
        self.assertEqual(gate(self.run_qa(fixed, gates=["timing.overlap"]), "timing.overlap")["status"], "pass")

    def test_dead_air(self):
        lines = [("host_a", 0.0, 2.0, "a b c"), ("host_b", 5.0, 2.0, "d e f")]
        r = self.run_qa(self.scene(lines), gates=["timing.dead_air"])
        g = gate(r, "timing.dead_air")
        self.assertEqual(g["status"], "warn")
        self.assertEqual(g["measured"]["gaps"][0]["gap_s"], 3.0)
        iss = g["issues"][0]
        self.assertEqual((iss["code"], iss["path"]), ("W_QA_DEAD_AIR", "/lines/1"))
        # resolved (audio) timing: pause_before does not move the line, so no patch is offered (review P1)
        self.assertIsNone(iss.get("fix"))
        self.assertIn("audio stage", g["fix_hint"])
        # estimated timing: the gap is pause_before, and applying the fix clears the warning
        est = {"schema": "starforge.scene/1", "id": "qa-est", "fps": FPS, "cast": [{"id": "host_a"}, {"id": "host_b"}],
               "lines": [{"id": "L1", "speaker": "host_a", "text": "a b c"},
                         {"id": "L2", "speaker": "host_b", "text": "d e f", "pause_before": 3.0}]}
        g = gate(self.run_qa(est, gates=["timing.dead_air"]), "timing.dead_air")
        fix = g["issues"][0]["fix"]
        self.assertEqual(fix[0]["path"], "/lines/1/pause_before")
        self.assertLess(fix[0]["value"], 1.5)
        self.assertEqual(gate(self.run_qa(apply_patch(est, fix), gates=["timing.dead_air"]), "timing.dead_air")
                         ["status"], "pass")
        beat = self.scene(lines, tracks={"gestures": [], "sfx": [{"at": 3.5, "name": "drumroll"}]})
        g = gate(self.run_qa(beat, gates=["timing.dead_air"]), "timing.dead_air")
        self.assertEqual(g["status"], "pass")
        self.assertEqual(g["measured"]["excused"][0]["beat"], "/tracks/sfx/0/at")
        r = self.run_qa(self.scene(lines), gates=["timing.dead_air"], thresholds={"timing.dead_air": {"max_gap_s": 4}})
        self.assertEqual(gate(r, "timing.dead_air")["status"], "pass")

    def test_auto_entries_never_excuse_dead_air(self):
        """Regression (review P1): a planner nod (auto: true) in a silent gap hid real dead air."""
        lines = [("host_a", 0.0, 2.0, "a b c"), ("host_b", 5.0, 2.0, "d e f")]
        nod = {"actor": "host_b", "at": "L1.end+0.15", "gesture": "nod", "hold": 0.5, "auto": True}
        g = gate(self.run_qa(self.scene(lines, [nod]), gates=["timing.dead_air"]), "timing.dead_air")
        self.assertEqual(g["status"], "warn")
        self.assertEqual(g["measured"]["auto_beats_ignored"], 1)
        authored = {k: v for k, v in nod.items() if k != "auto"}
        g = gate(self.run_qa(self.scene(lines, [authored]), gates=["timing.dead_air"]), "timing.dead_air")
        self.assertEqual(g["status"], "pass")

    def test_coincident_overlap_fix_moves_the_second_gesture(self):
        doc = self.scene([("host_a", 0.0, 6.0, "word " * 15)],
                         [{"actor": "host_a", "at": "L1.start+1", "gesture": "point", "hold": 1.0},
                          {"actor": "host_a", "at": "L1.start+1.05", "gesture": "shrug"}])
        g = gate(self.run_qa(doc, gates=["timing.overlap"]), "timing.overlap")
        fix = g["issues"][0]["fix"]
        self.assertEqual(fix[0]["op"], "replace")
        self.assertEqual(fix[0]["path"], "/tracks/gestures/1/at")
        self.assertTrue(fix[0]["value"].startswith("L1.start+"), fix)
        self.assertEqual(gate(self.run_qa(apply_patch(doc, fix), gates=["timing.overlap"]), "timing.overlap")
                         ["status"], "pass")

    def test_words_per_minute(self):
        fast = self.scene([("host_a", 0.0, 6.0, "word " * 30), ("host_b", 6.5, 6.0, "word " * 15)])
        g = gate(self.run_qa(fast, gates=["pacing"]), "pacing.words_per_minute")
        self.assertEqual(g["status"], "warn")
        self.assertEqual(g["measured"]["speakers"]["host_a"]["wpm"], 300.0)
        self.assertEqual(g["measured"]["speakers"]["host_b"]["wpm"], 150.0)
        self.assertEqual([i["path"] for i in g["issues"]], ["/cast/0"])
        self.assertIn("host_a", g["fix_hint"])
        est = {"schema": "starforge.scene/1", "id": "x", "fps": FPS, "cast": [{"id": "host_a"}],
               "lines": [{"id": "L1", "speaker": "host_a", "text": "word " * 40}]}
        g = gate(self.run_qa(est, gates=["pacing"]), "pacing.words_per_minute")
        self.assertEqual(g["status"], "skipped")
        self.assertIn("real line timing", g["message"])

    def test_performance_density(self):
        lines = [("host_a", 0.0, 12.0, "word " * 30), ("host_b", 12.5, 12.0, "word " * 30)]
        gestures = [{"actor": "host_b", "at": t, "gesture": "nod"} for t in (13.0, 16.0, 19.0)]
        g = gate(self.run_qa(self.scene(lines, gestures), gates=["performance.density"]), "performance.density")
        self.assertEqual(g["status"], "warn")
        self.assertEqual(g["measured"]["speakers"]["host_a"]["per_min"], 0.0)
        self.assertEqual(g["measured"]["speakers"]["host_b"]["per_min"], 15.0)
        self.assertEqual([i["code"] for i in g["issues"]], ["W_QA_PERFORMANCE_DENSITY"])
        self.assertIn("add about 2 gesture(s) for 'host_a'", g["fix_hint"])
        self.assertIn("plan_performance", g["fix_hint"])
        # thresholds are the planner's own ($plan.beats.*)
        from starforge.plan import load_rules
        beats = load_rules()["beats"]
        self.assertEqual((g["threshold"]["min_per_min"], g["threshold"]["max_per_min"]),
                         (beats["min_per_min"], beats["max_per_min"]))

    def test_density_counts_only_gestures_in_own_lines(self):
        """Regression (review P1): listener nods during someone else's line were charged to the listener."""
        lines = [("host_a", 0.0, 12.0, "word " * 30), ("host_b", 12.5, 12.0, "word " * 30)]
        own = [{"actor": "host_a", "at": t, "gesture": "point"} for t in (1.0, 4.0, 7.0)]
        listen = [{"actor": "host_a", "at": 13.0 + k, "gesture": "nod", "auto": True} for k in range(8)]
        own_b = [{"actor": "host_b", "at": t, "gesture": "point"} for t in (13.0, 16.0, 19.0)]
        g = gate(self.run_qa(self.scene(lines, own + listen + own_b), gates=["performance.density"]),
                 "performance.density")
        self.assertEqual(g["status"], "pass", g["message"])
        a = g["measured"]["speakers"]["host_a"]
        self.assertEqual((a["gestures"], a["listener_gestures"], a["per_min"]), (3, 8, 15.0))

    def test_density_over_ceiling_fix_patch_clears_it(self):
        lines = [("host_a", 0.0, 12.0, "word " * 30)]
        crowd = [{"actor": "host_a", "at": round(0.5 + 0.9 * k, 2), "gesture": "point", "hold": 0.3, "auto": True}
                 for k in range(12)]
        doc = self.scene(lines, crowd)
        g = gate(self.run_qa(doc, gates=["performance.density"]), "performance.density")
        self.assertEqual(g["status"], "warn")
        self.assertEqual(g["measured"]["speakers"]["host_a"]["gestures"], 12)
        self.assertTrue(all(op["op"] == "remove" for op in g["fix_patch"]))
        fixed = apply_patch(doc, g["fix_patch"])
        self.assertEqual(gate(self.run_qa(fixed, gates=["performance.density"]), "performance.density")["status"],
                         "pass")

    def test_refs_hint_names_issues_without_a_fix(self):
        doc = self.scene([("host_a", 0.0, 3.0, "a b c")])   # cast ids that are no registry presenter: no fix
        g = gate(self.run_qa(doc, gates=["refs"]), "refs.unresolved")
        self.assertEqual(g["status"], "fail")
        manual = [i for i in g["issues"] if i["severity"] == "error" and not i.get("fix")]
        self.assertTrue(manual)
        self.assertIn("no automatic fix", g["fix_hint"])
        self.assertNotIn("apply each issue's 'fix'", g["fix_hint"])
        section = manual[0]["allowed_ref"].rsplit("/", 1)[-1]
        self.assertIn(f"describe section={section}", g["fix_hint"])
        self.assertIn({"tool": "describe", "arguments": {"section": section}}, g["fix_calls"])

    def test_nothing_measured_is_not_a_pass(self):
        """Regression (review P1): gates=[] and planned-only selections reported status 'pass'."""
        doc = self.scene([("host_a", 0.0, 3.0, "a b c")])
        with self.assertRaises(G.QAError) as cm:
            self.run_qa(doc, gates=[])
        self.assertEqual(cm.exception.issues[0]["path"], "/gates")
        r = self.run_qa(doc, gates=["lipsync.closed_in_silence"])
        self.assertEqual(r["status"], "skipped")
        self.assertIn("W_QA_NOTHING_MEASURED", [i["code"] for i in r["issues"]])
        r = api.run_qa(doc, gates=[])
        self.assertEqual((r["ok"], r["code"]), (False, "E_BAD_ARGUMENT"))

    def test_refs_delegates_to_validate_scene(self):
        broken = json.loads((FIX / "scene_c3_broken.json").read_text(encoding="utf-8"))
        r = self.run_qa(broken, gates=["refs"])
        g = gate(r, "refs.unresolved")
        self.assertEqual(g["status"], "fail")
        self.assertIn("E_UNKNOWN_GESTURE", [i["code"] for i in g["issues"]])
        self.assertTrue(any(i.get("fix") for i in g["issues"]))
        r = self.run_qa({"schema": "starforge.scene/1", "id": "empty"}, gates=["refs"])
        self.assertIn(gate(r, "refs.unresolved")["status"], ("pass", "warn"))
        self.assertTrue(r["ok"])


class AudioGateTests(_Tmp):
    def wav(self, name: str, data, sr: int = 48000, subtype: str = "FLOAT") -> Path:
        p = self.tmp / name
        sf.write(str(p), np.asarray(data, dtype=np.float32), sr, subtype=subtype)
        return p

    def noise(self, seconds: float = 6.0, sr: int = 48000):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(int(seconds * sr))
        return np.convolve(x, np.ones(4) / 4, mode="same") * 0.1

    def test_clipping(self):
        x = self.noise()
        clean = self.wav("clean.wav", x)
        g = gate(self.run_qa(None, mix=clean, gates=["audio.clipping"]), "audio.clipping")
        self.assertEqual(g["status"], "pass")
        y = x.copy()
        y[1000:1005] = 1.0
        r = self.run_qa(None, mix=self.wav("clip.wav", y), gates=["audio.clipping"])
        g = gate(r, "audio.clipping")
        self.assertEqual(g["status"], "fail")
        self.assertEqual(g["issues"][0]["code"], "E_QA_CLIPPING")
        self.assertEqual(g["issues"][0]["path"], "/mix")
        self.assertEqual(g["measured"]["clip.wav"]["longest_full_scale_run"] if "clip.wav" in g["measured"]
                         else next(iter(g["measured"].values()))["longest_full_scale_run"], 5)
        z = x.copy()
        z[2000] = 1.0
        g = gate(self.run_qa(None, mix=self.wav("touch.wav", z, subtype="PCM_16"), gates=["audio.clipping"]),
                 "audio.clipping")
        self.assertEqual((g["status"], g["issues"][0]["code"]), ("warn", "W_QA_FULL_SCALE_SAMPLES"))
        o = x.copy()
        o[3000] = 1.4
        g = gate(self.run_qa(None, mix=self.wav("over.wav", o), gates=["audio.clipping"]), "audio.clipping")
        self.assertEqual(g["status"], "fail")
        # line WAVs are scanned when no mix is given; the fix lowers that line's gain by 3 dB
        self.wav("line.wav", y)
        scene = one_line_scene("line.wav", duration=6.0)
        g = gate(self.run_qa(scene, gates=["audio.clipping"]), "audio.clipping")
        self.assertEqual(g["issues"][0]["path"], "/lines/0")
        self.assertEqual(g["issues"][0]["fix"], [{"op": "add", "path": "/lines/0/gain", "value": 0.708}])

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg (ebur128) not on PATH")
    def test_loudness_target_tolerance_true_peak_and_precedence(self):
        from starforge.edit import measure_loudness
        x = self.noise()
        probe = self.wav("probe.wav", x)
        i0 = measure_loudness(probe)["integrated_lufs"]
        on = x * 10 ** ((-16.0 - i0) / 20)
        on_p = self.wav("on.wav", on)
        r = self.run_qa(None, mix=on_p, gates=["audio.loudness"])
        g = gate(r, "audio.loudness")
        self.assertEqual(g["status"], "pass", g["message"])
        self.assertAlmostEqual(g["measured"]["on.wav"]["integrated_lufs"] if "on.wav" in g["measured"] else
                               next(iter(g["measured"].values()))["integrated_lufs"], -16.0, delta=0.3)
        self.assertEqual((g["threshold"]["target_lufs"], g["threshold"]["true_peak_db"]), (-16.0, -1.0))

        quiet = self.wav("quiet.wav", on * 10 ** (-14 / 20))
        g = gate(self.run_qa(None, mix=quiet, gates=["audio.loudness"]), "audio.loudness")
        self.assertEqual((g["status"], g["issues"][0]["code"], g["issues"][0]["path"]),
                         ("fail", "E_QA_LOUDNESS_OFF_TARGET", "/mix"))
        self.assertIn("assemble_episode", g["fix_hint"])
        # scene target and run_qa override both move the threshold
        scene = {"schema": "starforge.scene/1", "id": "s", "audio": {"target_lufs": -30.0, "true_peak_db": -1.0}}
        g = gate(self.run_qa(scene, mix=quiet, gates=["audio.loudness"]), "audio.loudness")
        self.assertEqual((g["status"], g["threshold"]["target_lufs"]), ("pass", -30.0))
        g = gate(self.run_qa(None, mix=quiet, gates=["audio.loudness"],
                             thresholds={"audio.loudness": {"target_lufs": -30}}), "audio.loudness")
        self.assertEqual(g["status"], "pass")
        # an assembled file's report target wins over the scene
        asm = self.wav("ep.wav", on * 10 ** (-14 / 20))
        (self.tmp / "ep.report.json").write_text(json.dumps({"audio": {"loudness": {
            "target_lufs": -30.0, "true_peak_ceiling_db": -1.0}}}), encoding="utf-8")
        g = gate(self.run_qa({"schema": "starforge.scene/1", "id": "s"}, assembled=asm, gates=["audio.loudness"]),
                 "audio.loudness")
        self.assertEqual(g["status"], "pass")
        self.assertIn("assembler report", next(iter(g["measured"].values()))["target_source"])
        # a near-full-scale spike breaks the true-peak ceiling without moving the integrated loudness
        spike = on.copy()
        spike[48000] = 0.99
        g = gate(self.run_qa(None, mix=self.wav("spike.wav", spike), gates=["audio.loudness"]), "audio.loudness")
        self.assertIn("E_QA_TRUE_PEAK_OVER", [i["code"] for i in g["issues"]])

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg (ebur128) not on PATH")
    def test_scene_premaster_mix_warns_never_blocks(self):
        """Regression: the scene's raw audio.mix is pre-master; only assembled/mix= can fail."""
        quiet = self.wav("premaster.wav", self.noise() * 0.05)
        scene = {"schema": "starforge.scene/1", "id": "s", "audio": {"mix": "premaster.wav"}}
        r = self.run_qa(scene, gates=["audio.loudness"])
        g = gate(r, "audio.loudness")
        self.assertEqual(g["status"], "warn", g["message"])
        self.assertTrue(r["ok"])
        self.assertEqual({i["code"] for i in g["issues"]}, {"W_QA_LOUDNESS_PREMASTER"})
        self.assertEqual(r["inputs"]["scene_mix"], "premaster.wav")
        self.assertIn("assembled=", g["fix_hint"])
        g = gate(self.run_qa(scene, mix=quiet, gates=["audio.loudness"]), "audio.loudness")
        self.assertEqual(g["status"], "fail", "an explicit mix= is checked as delivered audio")

    def test_no_audio_inputs_skip(self):
        g = gate(self.run_qa({"schema": "starforge.scene/1", "id": "s"}, gates=["audio"]), "audio.loudness")
        self.assertEqual(g["status"], "skipped")
        self.assertIn("mix=", g["message"])


class FrontDoorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = WORK_BASE / uuid.uuid4().hex[:10]
        cls.work.mkdir(parents=True)
        cls.wav = cls.work / "line.wav"
        mouth = synth_speech(cls.wav)
        cls.vis = cls.work / "vis.json"
        cls.vis.write_text(json.dumps(visemes_doc(cls.wav, mouth)), encoding="utf-8")
        cls.late = cls.work / "late.json"
        cls.late.write_text(json.dumps(shifted(visemes_doc(cls.wav, mouth), 3)), encoding="utf-8")
        cls.scene = one_line_scene(cls.rel(cls.wav))
        cls.scene_path = cls.work / "scene.json"
        cls.scene_path.write_text(json.dumps(cls.scene), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    @staticmethod
    def rel(p: Path) -> str:
        return p.relative_to(ROOT).as_posix()

    def test_api(self):
        r = api.run_qa(path=self.rel(self.scene_path), gates=["lipsync"], visemes={"L1": self.rel(self.vis)})
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual((r["schema"], r["scene_path"], api.exit_code(r)), ("starforge.qa/1", self.rel(self.scene_path), 0))
        r = api.run_qa(self.scene, gates=["lipsync"], visemes={"L1": self.rel(self.late)})
        self.assertEqual((r["ok"], r["code"], r["error_kind"], api.exit_code(r)), (False, "E_QA_FAILED", "invalid", 2))
        self.assertIn("lipsync.offset", r["message"])
        self.assertEqual(validate_report(r), [])
        self.assertEqual(api.run_qa({"schema": "x"})["code"], "E_NOT_A_SCENE")
        self.assertEqual(api.run_qa()["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.run_qa(self.scene, mix="C:/Windows/win.ini")["code"], "E_PATH_OUTSIDE_STUDIO")
        miss = api.run_qa(self.scene, visemes={"L1": self.rel(self.work / "vis2.json")})
        self.assertEqual((miss["code"], miss["issues"][0]["path"]), ("E_FILE_NOT_FOUND", "/visemes/L1"))
        bad = api.run_qa(self.scene, gates=["lipsync.ofset"])
        self.assertEqual((bad["code"], bad["issues"][0]["did_you_mean"][0]), ("E_UNKNOWN_QA_GATE", "lipsync.offset"))
        self.assertTrue(api.get_schema("qa")["ok"])
        self.assertEqual(api.get_schema("qa")["schema"]["title"], "starforge.qa/1")

    def test_call_tool_and_registry_status(self):
        r = api.call_tool("run_qa", {"scene": self.scene, "gates": ["lipsync"], "visemes": {"L1": self.rel(self.vis)}})
        self.assertTrue(r["ok"], r.get("message"))
        r = api.call_tool("run_qa", {"scene": self.scene, "gate": ["x"]})
        self.assertEqual(r["issues"][0]["did_you_mean"][0], "gates")
        self.assertNotIn("run_qa", api.PLANNED)
        tools = {t["name"]: t for t in api.describe(detail="full")["capabilities"]["tools"]}
        self.assertEqual(tools["run_qa"]["status"], "implemented")
        desc = api.TOOLS["run_qa"]["description"]
        for word in ("fix_hint", "skipped", "E_QA_FAILED", "lipsync.offset"):
            self.assertIn(word, desc)

    def test_cli_exit_codes(self):
        def cli(*args):
            return subprocess.run([sys.executable, "-m", "starforge", "qa", *args], cwd=ROOT, capture_output=True,
                                  text=True, encoding="utf-8", timeout=300)
        r = cli(self.rel(self.scene_path), "--gates", "lipsync", "--visemes", f"L1={self.rel(self.vis)}", "--json")
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertEqual(json.loads(r.stdout)["status"], "pass")
        r = cli(self.rel(self.scene_path), "--gates", "lipsync", "--visemes", f"L1={self.rel(self.late)}", "--json")
        self.assertEqual(r.returncode, 2, r.stderr[-1500:])
        self.assertEqual(json.loads(r.stdout)["code"], "E_QA_FAILED")
        r = cli(self.rel(self.scene_path), "--gates", "lipsync", "--visemes", f"L1={self.rel(self.late)}",
                "--threshold", "lipsync.offset.max_lag_frames=4", "--json")
        self.assertEqual(r.returncode, 0, r.stdout[-1500:])
        r = cli(self.rel(self.scene_path), "--gates", "lipsync", "--visemes", f"L1={self.rel(self.late)}")
        self.assertEqual(r.returncode, 2)
        self.assertRegex(r.stdout, r"fail\s+lipsync\.offset")
        self.assertIn("fix:", r.stdout)
        r = cli("--threshold", "nonsense", "--json")
        self.assertEqual((r.returncode, json.loads(r.stdout)["issues"][0]["path"]), (2, "/thresholds"))

    def test_mcp(self):
        from starforge import mcp_server
        s = mcp_server.Server()
        s.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        names = [t["name"] for t in s.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
        self.assertIn("run_qa", names)
        res = s.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run_qa", "arguments": {
            "scene": self.scene, "gates": ["lipsync"], "visemes": {"L1": self.rel(self.late)}}}})["result"]
        self.assertTrue(res["isError"])
        sc = res["structuredContent"]
        self.assertEqual((sc["schema"], sc["code"]), ("starforge.qa/1", "E_QA_FAILED"))
        self.assertEqual(gate(sc, "lipsync.offset")["status"], "fail")


class HygieneTests(unittest.TestCase):
    def files(self):
        return sorted((ENGINE / "qa").glob("*.py")) + [ENGINE / "qa" / "gates.json",
                                                                    ENGINE / "schemas" / "qa.schema.json"]

    def test_codes_catalogued(self):
        from starforge.validate import catalogue
        cat = catalogue()
        found = set()
        for p in self.files():
            found |= set(re.findall(r"[\"']([EWI]_[A-Z][A-Z0-9_]+)[\"']", p.read_text(encoding="utf-8")))
        self.assertEqual(sorted(found - set(cat)), [])
        for code in found:
            self.assertEqual(cat[code]["severity"], {"E": "error", "W": "warning", "I": "info"}[code[0]])

    def test_no_show_or_presenter_names(self):
        from starforge.registry import describe
        names = [p["id"] for p in describe(section="presenters")["presenters"]]
        names += [s["id"] for s in describe(section="shows")["shows"]]
        for p in self.files():
            text = p.read_text(encoding="utf-8").lower()
            for n in names:
                self.assertIsNone(re.search(rf"\b{re.escape(n.lower())}\b", text), f"{n!r} in {p.name}")


if __name__ == "__main__":
    unittest.main()
