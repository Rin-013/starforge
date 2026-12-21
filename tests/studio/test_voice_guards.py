# SPDX-License-Identifier: Apache-2.0
"""starforge.voice: take guards, text alignment, drift maths and the frozen-reference registry, all with
synthetic audio (no TTS, no ASR model, no GPU).

The ASR is a fake that "hears" one given word per voiced burst of the (trimmed) take, so word timings
are exact and each test controls what was heard.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starforge.project import ROOT

from starforge.voice import audio as A  # noqa: E402
from starforge.voice import registry as R  # noqa: E402
from starforge.voice import speaker as S  # noqa: E402
from starforge.voice.guards import GuardConfig, process_take  # noqa: E402
from starforge.voice.text import (align, expected_duration_s, max_new_tokens_for, normalize_tokens,  # noqa: E402
                                  runaway_limit_s, script_units)

SR = 24000


def tone(dur: float, level_db: float = -20.0, f0: float = 140.0, ramp_in: float = 0.01, ramp_out: float = 0.01,
         sr: int = SR) -> np.ndarray:
    """A voiced 'word': six harmonics at an RMS of ``level_db`` dBFS with short linear ramps."""
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    x = sum(np.sin(2 * math.pi * f0 * k * t + k) / k for k in range(1, 7))
    x = x / np.sqrt(np.mean(x ** 2)) * 10 ** (level_db / 20)
    env = np.ones(n)
    a, b = int(ramp_in * sr), int(ramp_out * sr)
    if a:
        env[:a] = np.linspace(0, 1, a)
    if b:
        env[-b:] = np.linspace(1, 0, b)
    return (x * env).astype(np.float32)


def sil(dur: float) -> np.ndarray:
    return np.zeros(int(round(dur * SR)), dtype=np.float32)


def speech(words: list, lead: float = 0.3, trail: float = 0.3, gap: float = 0.1) -> np.ndarray:
    """``words``: [dur | (dur, level_db) | (dur, level_db, gap_after)]."""
    parts = [sil(lead)]
    for i, w in enumerate(words):
        w = w if isinstance(w, tuple) else (w,)
        parts.append(tone(w[0], w[1] if len(w) > 1 else -20.0))
        if i < len(words) - 1:
            parts.append(sil(w[2] if len(w) > 2 else gap))
    parts.append(sil(trail))
    return np.concatenate(parts)


class FakeASR:
    """Hears ``words[i]`` on the i-th voiced burst (bursts closer than 50 ms merge); extra bursts are 'uh'."""

    def __init__(self, words: list[str]):
        self.words, self.calls = words, 0

    def __call__(self, x, sr, language="en"):
        self.calls += 1
        lv = A.frame_db(x, sr)
        v, _ = A.voiced_mask(lv)
        runs = A.runs_of(v, True)
        merged: list = []
        for a, b in runs:
            if merged and (a - merged[-1][1]) * A.FRAME_S < 0.05:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        out = []
        for i, (a, b) in enumerate(merged):
            w = self.words[i] if i < len(self.words) else "uh"
            out.append({"word": w, "start": a * A.FRAME_S, "end": b * A.FRAME_S})
        return out


def run(x, text, heard, **cfg):
    return process_take(x, SR, text, GuardConfig(**cfg), asr=FakeASR(heard))


# ------------------------------------------------------------------------------------------ text
class TestText(unittest.TestCase):
    def test_numbers_and_spelling_normalise_symmetrically(self):
        self.assertEqual(normalize_tokens("Forty-three. Two had blue lids."),
                         ["forty", "three", "two", "had", "blue", "lids"])
        self.assertEqual(normalize_tokens("43, 2 had blue lids"), normalize_tokens("Forty three, two had blue lids"))
        self.assertEqual(normalize_tokens("N. B. A."), ["nba"])
        self.assertEqual(normalize_tokens("I've met you."), ["ive", "met", "you"])
        self.assertEqual(normalize_tokens("the centre"), normalize_tokens("The center"))

    def test_script_pauses(self):
        su = script_units("Maybe... turn it off?")
        self.assertEqual(su.tokens, ["maybe", "turn", "it", "off"])
        self.assertEqual(su.pause_after, {0: "ellipsis"})
        self.assertFalse(su.leading_pause)
        su = script_units("...By the way, I'd have shut the gate too.")
        self.assertTrue(su.leading_pause)
        self.assertEqual(su.pause_after, {})
        su = script_units("Was that—")
        self.assertTrue(su.ends_with_dash)
        self.assertEqual(su.pause_after, {})
        su = script_units("Three — water, two.")
        self.assertEqual(su.pause_after, {0: "dash"})
        su = script_units("天气预报……明天早，我们一起浇水吧。")
        self.assertTrue(su.cjk)
        self.assertEqual(su.pause_after, {3: "ellipsis"})
        self.assertEqual(len(su.tokens), 14)

    def test_alignment_wer_and_edges(self):
        al = align(normalize_tokens("Okay. I'd have planted one."), normalize_tokens("of okay id have planted one"))
        self.assertEqual(al.counts(), {"sub": 0, "del": 0, "ins": 1})
        self.assertAlmostEqual(al.wer, 1 / 5)
        al = align(["a", "b", "c"], ["a", "x", "c"])
        self.assertEqual(al.counts()["sub"], 1)
        self.assertEqual(al.ref_to_hyp(), {0: 0, 1: 1, 2: 2})

    def test_expected_duration_runaway_limit_and_token_cap(self):
        su = script_units("One two three.")
        self.assertAlmostEqual(expected_duration_s(su), 1.0)
        self.assertAlmostEqual(runaway_limit_s(1.0), 5.0)             # max(2.5 x 1, 1 + 4)
        self.assertAlmostEqual(runaway_limit_s(10.0), 25.0)           # max(25, 14)
        cap = max_new_tokens_for("One two three.")
        self.assertEqual(cap, math.ceil((5.0 + 2.0) * 12.5))
        # a runaway Mandarin take would stop at about 10 s for a 15-character line
        zh = max_new_tokens_for("天气预报……明天早，我们一起浇水吧。")
        self.assertLess(zh / 12.5, 12.0)
        self.assertLess(cap, 2048)


# --------------------------------------------------------------------------------------- guards
class TestGuards(unittest.TestCase):
    TEXT = "One two three four."
    HEARD = ["one", "two", "three", "four"]

    def test_clean_take_is_trimmed_faded_normalised_and_passes(self):
        x = speech([0.3, 0.3, 0.3, 0.3], lead=0.6, trail=0.8)
        y, rep = run(x, self.TEXT, self.HEARD)
        self.assertTrue(rep.ok, rep.to_dict())
        self.assertEqual(rep.n_minor, 0, rep.flags)
        # natural 60-120 ms margins kept
        span = A.speech_span(y, SR)
        self.assertGreaterEqual(span[0], 0.06 - 0.011)
        self.assertLessEqual(span[0], 0.12 + 0.011)
        self.assertGreaterEqual(len(y) / SR - span[1], 0.06 - 0.011)
        self.assertLessEqual(len(y) / SR - span[1], 0.12 + 0.011)
        # fades: the edges are exactly zero and ramp up
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y[-1]), 0.0)
        # loudness lands on target, measured after the trim
        self.assertAlmostEqual(A.lufs(y, SR), -21.0, delta=0.3)
        ops = [e["op"] for e in rep.edits]
        self.assertLess(ops.index("trim"), ops.index("loudness"))
        self.assertLess(ops.index("fade"), ops.index("loudness"))
        self.assertEqual(rep.metrics["wer"], 0.0)

    def test_fade_lengths_are_within_5_to_15_ms(self):
        cfg = GuardConfig()
        self.assertTrue(5 <= cfg.fade_in_ms <= 15 and 5 <= cfg.fade_out_ms <= 15)
        self.assertTrue(0.06 <= cfg.keep_head_s <= 0.12 and 0.06 <= cfg.keep_tail_s <= 0.12)
        y = A.apply_fades(np.ones(SR, dtype=np.float32), SR, 10, 10)
        self.assertEqual(y[0], 0.0)
        self.assertAlmostEqual(float(y[int(0.010 * SR)]), 1.0, places=5)

    def test_margins_are_padded_when_the_take_has_none(self):
        x = np.concatenate([tone(0.3, ramp_in=0.005), sil(0.1), tone(0.3), sil(0.1), tone(0.3), sil(0.1), tone(0.3)])
        y, rep = run(x, self.TEXT, self.HEARD)
        span = A.speech_span(y, SR)
        self.assertGreaterEqual(span[0], 0.06 - 0.011)
        self.assertGreaterEqual(len(y) / SR - span[1], 0.06 - 0.011)
        trim = next(e for e in rep.edits if e["op"] == "trim")
        self.assertGreater(trim["pad_head_s"], 0)
        self.assertGreater(trim["pad_tail_s"], 0)

    def test_silence_is_rejected(self):
        y, rep = run(sil(2.0), self.TEXT, [])
        self.assertFalse(rep.ok)
        self.assertIn("near_silent", rep.codes("major"))

    def test_clipping_is_rejected(self):
        x = speech([0.3, 0.3, 0.3, 0.3])
        x = np.clip(x * 20, -1.0, 1.0)
        _, rep = run(x, self.TEXT, self.HEARD)
        self.assertIn("clipping", rep.codes("major"))
        self.assertGreater(rep.metrics["clipped_samples"], 100)

    def test_cut_off_tail_is_rejected(self):
        x = np.concatenate([sil(0.3), tone(0.3), sil(0.1), tone(0.3), sil(0.1), tone(0.3), sil(0.1),
                            tone(0.3, ramp_out=0.0)])                  # ends at full level on the last sample
        _, rep = run(x, self.TEXT, self.HEARD)
        self.assertIn("cutoff_tail", rep.codes("major"))

    def test_cut_off_is_allowed_on_an_interrupted_line(self):
        x = np.concatenate([sil(0.3), tone(0.3), sil(0.1), tone(0.3, ramp_out=0.0)])
        _, rep = run(x, "Was that—", ["was", "that"])
        self.assertNotIn("cutoff_tail", rep.codes("major"))
        self.assertIn("cutoff_tail", rep.codes("info"))

    def test_cut_onset_is_rejected(self):
        x = np.concatenate([tone(0.3, ramp_in=0.0), sil(0.1), tone(0.3), sil(0.1), tone(0.3), sil(0.1), tone(0.3), sil(0.3)])
        _, rep = run(x, self.TEXT, self.HEARD)
        self.assertIn("cutoff_onset", rep.codes("major"))

    def test_quiet_last_word_is_rejected(self):
        x = speech([0.3, 0.3, 0.3, (0.3, -36.0)])
        _, rep = run(x, self.TEXT, self.HEARD)
        self.assertIn("last_word_quiet", rep.codes("major"))
        self.assertGreater(rep.flags[[f["code"] for f in rep.flags].index("last_word_quiet")]["drop_db"], 10)

    def test_stall_is_rejected(self):
        x = speech([(0.3, -20, 0.1), (0.3, -20, 1.0), (0.3, -20, 0.1), 0.3])
        _, rep = run(x, self.TEXT, self.HEARD)
        self.assertIn("stall", rep.codes("major"))

    def test_long_gap_at_a_scripted_ellipsis_or_dash_is_not_a_stall(self):
        x = speech([(0.3, -20, 0.1), (0.3, -20, 0.9), (0.3, -20, 0.1), 0.3])
        for text in ("One two... three four.", "One two — three four."):
            _, rep = run(x, text, self.HEARD)
            self.assertNotIn("stall", rep.codes(), text)
            self.assertTrue(rep.ok, (text, rep.flags))

    def test_stall_without_asr_counts_scripted_pauses(self):
        x = speech([(0.3, -20, 0.1), (0.3, -20, 1.0), (0.3, -20, 0.1), 0.3])
        _, rep = process_take(x, SR, self.TEXT)
        self.assertIn("stall", rep.codes("major"))
        self.assertIn("asr_skipped", rep.codes("info"))
        _, rep = process_take(x, SR, "One two... three four.")
        self.assertNotIn("stall", rep.codes("major"))

    def test_runaway_is_rejected(self):
        x = speech([0.3] * 20)                                       # ~8 s of babble for a 3-word line
        _, rep = run(x, "One two three.", ["one", "two", "three"] + ["uh"] * 17)
        self.assertIn("runaway", rep.codes("major"))
        self.assertGreater(rep.metrics["raw_duration_s"], rep.metrics["runaway_limit_s"])

    def test_too_short_is_rejected(self):
        x = speech([0.25])
        _, rep = run(x, "One two three four five six seven eight nine ten.", ["one"])
        self.assertIn("too_short", rep.codes("major"))

    def test_asr_word_checks(self):
        x = speech([0.3, 0.3, 0.3, 0.3, 0.3])
        _, rep = run(x, self.TEXT, ["of"] + self.HEARD)               # a leaked reference word at the start
        self.assertIn("first_word", rep.codes("major"))
        self.assertIn("asr_mismatch", rep.codes())
        x = speech([0.3, 0.3, 0.3, 0.3])
        _, rep = run(x, self.TEXT, ["one", "two", "three", "for"])
        self.assertIn("last_word", rep.codes("major"))
        _, rep = run(x, "One two three four five six seven eight.", ["one", "two", "three", "four"])
        self.assertIn("asr_mismatch", rep.codes("major"))
        self.assertAlmostEqual(rep.metrics["wer"], 0.5)

    def test_untranscribed_sound_outside_the_word_span(self):
        x = speech([0.3, 0.3, 0.3, (0.3, -20, 0.5), 0.15])
        _, rep = run(x, self.TEXT, self.HEARD)                       # the trailing burst is heard as 'uh'
        self.assertIn("asr_mismatch", rep.codes())

    def test_leading_ellipsis_gets_a_pause(self):
        x = speech([0.3, 0.3, 0.3, 0.3])
        y, rep = run(x, "...One two three four.", self.HEARD)
        self.assertTrue(rep.ok, rep.flags)
        self.assertIn("pause_inserted", rep.codes("info"))
        self.assertGreaterEqual(A.speech_span(y, SR)[0], 0.45 + 0.06)

    def test_ignored_internal_ellipsis_gets_a_pause(self):
        x = speech([0.3, 0.3, 0.3, 0.3])                            # 0.1 s gaps everywhere
        y, rep = run(x, "One two... three four.", self.HEARD)
        self.assertTrue(rep.ok, rep.flags)
        ins = [e for e in rep.edits if e["op"] == "insert_pause"]
        self.assertEqual(len(ins), 1)
        gaps = A.internal_gaps(y, SR, min_gap_s=0.3)
        self.assertEqual(len(gaps), 1)
        self.assertGreaterEqual(gaps[0][1] - gaps[0][0], 0.42)
        # the pause sits between word 2 and word 3 (after ~2 x 0.3 s of speech plus a 0.1 s gap)
        self.assertGreater(gaps[0][0], 0.08 + 0.6)
        self.assertLess(gaps[0][0], 0.08 + 0.8)

    def test_kept_ellipsis_is_left_alone(self):
        x = speech([(0.3, -20, 0.1), (0.3, -20, 0.5), (0.3, -20, 0.1), 0.3])
        _, rep = run(x, "One two... three four.", self.HEARD)
        self.assertFalse([e for e in rep.edits if e["op"] == "insert_pause"])

    def test_pause_insertion_can_be_disabled(self):
        x = speech([0.3, 0.3, 0.3, 0.3])
        _, rep = run(x, "One two... three four.", self.HEARD, insert_pauses=False)
        self.assertIn("scripted_pause_missing", rep.codes("minor"))

    def test_report_only_check_flags_a_missing_pause(self):
        """check_take discards the audio, so it must flag the ignored '...' instead of repairing it."""
        from starforge.voice.guards import check_take
        x = speech([0.3, 0.3, 0.3, 0.3])
        rep = check_take(x, SR, "One two... three four.", GuardConfig(), asr=FakeASR(self.HEARD))
        self.assertIn("scripted_pause_missing", rep.codes("minor"))
        self.assertNotIn("pause_inserted", rep.codes("info"))

    def test_loudness_respects_the_peak_ceiling(self):
        x = speech([0.3, 0.3, 0.3, 0.3])
        x[int(0.5 * SR)] = 0.98                                       # one spike
        y, rep = run(x, self.TEXT, self.HEARD, target_lufs=-6.0)
        self.assertLessEqual(A.peak_dbfs(y), -1.0 + 1e-3)
        self.assertTrue(rep.edits[-1]["peak_limited"])

    def test_report_is_json_serialisable(self):
        x = speech([0.3, 0.3, 0.3, 0.3])
        _, rep = run(x, self.TEXT, self.HEARD)
        json.dumps(rep.to_dict())


# ------------------------------------------------------------------------------------------ io
class TestAudioIO(unittest.TestCase):
    def test_save_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.wav"
            A.save_wav(p, tone(0.2), SR)
            x, sr = A.load_wav(p)
            self.assertEqual(sr, SR)
            self.assertAlmostEqual(A.rms_db(x), -20.0, delta=0.5)   # ramps take a little
            with self.assertRaises(FileExistsError):
                A.save_wav(p, tone(0.2), SR)


# ---------------------------------------------------------------------------------------- drift
class TestDrift(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.base = rng.normal(size=192)                              # what every voice shares (encoder bias)
        self.ref_raw = self.base + 0.35 * rng.normal(size=192)
        self.ref = S.unit(self.ref_raw)
        self.cohort = [S.unit(self.base + 0.35 * rng.normal(size=192)) for _ in range(17)]
        self.rng = rng

    def test_raw_cosine_is_high_for_everyone_but_drift_separates(self):
        same = S.unit(self.ref_raw + 0.1 * self.rng.normal(size=192))
        other = S.unit(self.base + 0.35 * self.rng.normal(size=192))
        self.assertGreater(S.cosine(other, self.ref), 0.85)           # the weak-encoder problem
        self.assertGreater(S.drift_score(same, self.ref, self.cohort), 0.05)
        self.assertLess(abs(S.drift_score(other, self.ref, self.cohort)), 0.05)
        self.assertGreater(S.centred_cosine(same, self.ref, self.cohort), S.centred_cosine(other, self.ref, self.cohort))

    def test_drift_definition(self):
        t = S.unit(self.rng.normal(size=192))
        want = float(t @ self.ref) - float(np.mean([t @ c for c in self.cohort]))
        self.assertAlmostEqual(S.drift_score(t, self.ref, self.cohort), want, places=9)
        self.assertAlmostEqual(S.drift_score(t, self.ref, []), S.cosine(t, self.ref), places=9)

    def test_threshold_suggestion(self):
        own = [S.drift_score(S.unit(self.ref_raw + 0.15 * self.rng.normal(size=192)), self.ref, self.cohort) for _ in range(30)]
        imp = [S.drift_score(S.unit(self.base + 0.35 * self.rng.normal(size=192)), self.ref, self.cohort) for _ in range(30)]
        s = S.suggest_threshold(own, imp)
        self.assertGreater(s["d_prime"], 3)
        self.assertLess(max(imp), s["threshold"])
        self.assertLess(s["threshold"], min(own))
        self.assertEqual((s["frr"], s["far"]), (0.0, 0.0))
        self.assertIsNone(S.suggest_threshold([], imp)["threshold"])


# ------------------------------------------------------------------------------------- registry
class TestRegistry(unittest.TestCase):
    def _doc(self, wav: Path, sha: str) -> dict:
        return {"schema": R.SCHEMA, "host": "unit", "ref": {"wav": str(wav), "sha256": sha, "text": "x"},
                "model": {"repo": "r", "revision": "v"}, "settings": {}, "drift_gate": {"threshold": 0.1, "cohort": [
                    {"wav": str(wav), "sha256": sha, "same_speaker": True}, {"wav": str(wav), "sha256": sha}]}}

    def test_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as d:
            wav = A.save_wav(Path(d) / "ref.wav", tone(0.3), SR)
            sha = R.sha256(wav)
            p = Path(d) / "qwen_ref.json"
            p.write_text(json.dumps(self._doc(wav, sha)), encoding="utf-8")
            doc = R.load("unit", p)
            self.assertEqual(len(R.cohort_for_mean(doc)), 1)          # the same-speaker entry is excluded
            p2 = Path(d) / "bad.json"
            p2.write_text(json.dumps(self._doc(wav, "0" * 64)), encoding="utf-8")
            with self.assertRaises(R.RegistryError):
                R.load("unit", p2)
            with self.assertRaises(R.RegistryError):
                R.load("other", p)

    def test_live_frozen_references_verify(self):
        for host_dir in sorted((ROOT / "presenters").glob("*/voice/qwen_ref.json")):
            host = host_dir.parents[1].name
            doc = R.load(host)
            self.assertEqual(doc["ref"]["sha256"], R.sha256(R.project_path(doc["ref"]["wav"])))
            self.assertTrue(doc["ref"]["text"].strip())
            self.assertEqual(len(doc["model"]["revision"]), 40)
            self.assertGreaterEqual(len(doc["drift_gate"]["cohort"]), 18)
            s = doc["settings"]["sampling"]
            self.assertLess(s["temperature"], 0.9)
            self.assertLess(s["top_p"], 1.0)


# ------------------------------------------------------------------------------ Qwen generator loop
class FakeQwen:
    """Stands in for Qwen3TTSModel.generate_voice_clone: returns the next scripted take."""

    def __init__(self, takes):
        self.takes, self.calls = list(takes), []

    def generate_voice_clone(self, text, language, voice_clone_prompt, non_streaming_mode, **kw):
        self.calls.append(kw)
        return [self.takes.pop(0)], SR


class TestQwenGeneratorLoop(unittest.TestCase):
    TEXT = "One two three four."
    GOOD = staticmethod(lambda: speech([0.3, 0.3, 0.3, 0.3]))
    STALL = staticmethod(lambda: speech([(0.3, -20, 0.1), (0.3, -20, 1.0), (0.3, -20, 0.1), 0.3]))

    def make(self, d: Path, takes, drifts, threshold=0.015, n=3, k=2):
        from starforge.voice import qwen as Q
        reg = d / "qwen_ref.json"
        reg.write_text("{}", encoding="utf-8")
        g = object.__new__(Q.QwenLineGenerator)
        g.host = "unit"
        g.doc = {"_path": str(reg), "model": {"repo": "r", "revision": "v"}, "ref": {"sha256": "x"},
                 "settings": {"seed_base": 100, "candidates": n, "max_rounds": k, "sampling": {"temperature": 0.7, "top_p": 0.85}},
                 "drift_gate": {"threshold": threshold, "threshold_status": "unit"}, "guards": {}}
        g.model, g.prompt, g.asr = FakeQwen(takes), object(), FakeASR(["one", "two", "three", "four"])
        seq = list(drifts)
        g.drift = lambda x, sr: {"drift": seq.pop(0), "raw_cos": 0.9, "centred_cos": 0.5}
        return g

    def test_picks_the_best_guard_passing_candidate(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            g = self.make(d, [self.GOOD(), self.STALL(), self.GOOD()], [0.02, 0.04])
            rep = g.generate_line(self.TEXT, d / "line.wav")
            self.assertTrue(rep["ok"])
            self.assertEqual((rep["chosen"]["index"], rep["chosen"]["seed"]), (2, 102))
            self.assertFalse(rep["candidates"][1]["guards_ok"])       # the stalled take never reaches the gate
            self.assertIsNone(rep["candidates"][1]["drift"])
            self.assertTrue((d / "line.wav").is_file() and (d / "line.qa.json").is_file())
            self.assertEqual(len(list((d / "line.candidates").glob("*.wav"))), 6)    # raw + processed, all kept
            # the hard token cap derived from the text reaches the model; sampling comes from the registry
            self.assertEqual(g.model.calls[0]["max_new_tokens"], max_new_tokens_for(self.TEXT))
            self.assertEqual(g.model.calls[0]["temperature"], 0.7)
            with self.assertRaises(FileExistsError):                  # never overwrite
                g.generate_line(self.TEXT, d / "line.wav")

    def test_regenerates_below_threshold_with_new_fixed_seeds(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            g = self.make(d, [self.GOOD() for _ in range(6)], [0.001, 0.002, 0.003, 0.010, 0.030, 0.020])
            rep = g.generate_line(self.TEXT, d / "line.wav")
            self.assertEqual([c["seed"] for c in rep["candidates"]], [100, 101, 102, 103, 104, 105])
            self.assertEqual((rep["chosen"]["round"], rep["chosen"]["index"]), (1, 1))

    def test_fails_loudly_after_k_rounds(self):
        from starforge.voice.qwen import VoiceGateFailed
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            g = self.make(d, [self.GOOD() for _ in range(4)], [0.001, 0.002, 0.003, 0.004], n=2, k=2)
            with self.assertRaises(VoiceGateFailed) as cm:
                g.generate_line(self.TEXT, d / "line.wav")
            self.assertFalse(cm.exception.report["ok"])
            self.assertIn("threshold", cm.exception.report["failure"])
            self.assertEqual(cm.exception.report["best_drift"], 0.004)
            self.assertFalse((d / "line.wav").exists())
            self.assertFalse(json.loads((d / "line.qa.json").read_text(encoding="utf-8"))["ok"])

    def test_uncalibrated_gate_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            g = self.make(d, [self.GOOD()], [0.1], threshold=None)
            with self.assertRaises(R.RegistryError):
                g.generate_line(self.TEXT, d / "line.wav")


if __name__ == "__main__":
    unittest.main()
