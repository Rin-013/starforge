"""plan_shots voice stages against the real studio contracts.

Three engine fixes found by voicing a whole episode through ``python -m starforge plan_shots``:

1. tts: scenes whose cast says ``"voice": "profile"`` (every scaffolded scene) reached build_v3 with string
   cast entries, and the real build_v3 (starforge.voice.tts.build_data.resolve_cast) stopped with
   ``E_BAD_ARGUMENT "Cast entries must be objects."``. The fake build_v3 never checked the cast, so the suite
   passed. The script the pipeline writes is now checked against the real resolve_cast (read-only import).
2. words: the stage only looked for Whisper 'small' under output/.starforge/models/faster-whisper, so a
   project's offline base.en (local-models/whisper) was never used and words were always skipped.
3. retakes: ``force=['tts:L2']`` re-ran build_v3 with the same seed, and Pocket TTS is deterministic per seed,
   so a "re-take" was byte-identical. ``lines[].tts_seed`` now asks for a different take of one line (each seed
   cached separately, so an earlier seed picks its take back up), and an identical forced take is reported
   (I_TTS_RETAKE_SAME) with the seed fix.

TTS runs through ``fixtures/fake_build_v3.py`` (FAKE_TTS_DETERMINISTIC=1 plays deterministic TTS); visemes and
words are in-process fakes. State goes to a fresh ``output/.starforge/tests/plan_voice/<run>/``.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

from starforge import api, cache  # noqa: E402
from starforge.plan import pipeline  # noqa: E402
from starforge.replay import cues  # noqa: E402

import hermetic  # noqa: E402

FIX = ROOT / "fixtures"
FAKE_TTS = FIX / "fake_build_v3.py"
PROD_VOCAB = ROOT / "production" / "v3" / "studio_vocab.json"
STATE_REL = "output/.starforge/tests/plan_voice/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
_PIN = hermetic.pin(presenters="baseline", renderer="legacy")
_saved_env: dict = {}


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "FAKE_TTS_FAIL", "FAKE_TTS_DETERMINISTIC", "STARFORGE_WORDS_MODEL"):
        _saved_env[k] = os.environ.get(k)
        os.environ.pop(k, None)
    os.environ["STARFORGE_STATE_DIR"] = STATE_REL
    (ROOT / STATE_REL).mkdir(parents=True, exist_ok=False)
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


def tts_calls() -> list[dict]:
    p = state() / "fake_tts_calls.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []


def fake_visemes(wav, text, fps, line_id):
    d = state() / "fake_visemes"
    d.mkdir(exist_ok=True)
    p = d / f"{cache.sha256_json([cache.sha256_file(wav), text, fps, line_id])}.json"
    p.write_text(json.dumps({"schema": "starforge.visemes/1", "line_id": line_id, "text": text}), encoding="utf-8")
    return {"path": str(p), "backend": "fake-1", "frame_count": 1, "duration": 1.0}


class Fakes:
    def __init__(self, deterministic: bool = False):
        self.deterministic = deterministic

    def __enter__(self):
        R = pipeline.RUNTIME
        env = {"STARFORGE_STUDIO_VOCAB": str(PROD_VOCAB)}
        if self.deterministic:
            env["FAKE_TTS_DETERMINISTIC"] = "1"
        self.patches = [
            mock.patch.object(R, "tts_command", lambda: [sys.executable, str(FAKE_TTS)]),
            mock.patch.object(R, "tts_available", lambda: (True, "fake")),
            mock.patch.object(R, "tts_version", lambda: {"fake": 1}),
            mock.patch.object(R, "visemes", fake_visemes),
            mock.patch.object(R, "visemes_version", lambda: {"fake": 1}),
            mock.patch.object(R, "words", lambda wav: [{"word": "hello", "start": 0.05, "end": 0.3}]),
            mock.patch.object(R, "words_version", lambda: {"fake": 1}),
            mock.patch.object(R, "voice_prompt_status", lambda prompt: (True, None)),
            mock.patch.dict(os.environ, env),
        ]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


def scene(sid: str, tag: str) -> dict:
    doc = api.scaffold_scene("demo_sports", scene_id=sid)["scene"]
    for c in doc["cast"]:
        c["voice"] = "profile"
    doc["lines"] = [{"id": "L1", "speaker": "ada", "text": f"The panel is watered now{tag}."},
                    {"id": "L2", "speaker": "bo", "text": f"Leave the gate open first{tag}."},
                    {"id": "L3", "speaker": "cy", "text": f"The numbers are ready{tag}."}]
    return doc


def stage(r: dict, name: str) -> dict:
    return next(s for s in r["stages"] if s["name"] == name)


def line_audio(r: dict) -> dict:
    rs = json.loads((ROOT / r["resolved_scene"]).read_text(encoding="utf-8"))
    return {ln["id"]: ln["timing"]["audio"] for ln in rs["lines"]}


def job_tts_scripts(job_id: str) -> list[dict]:
    hits = list((state() / "jobs").glob(f"{job_id}/tts/script*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(hits)]


# ============================================================================================== cast
class BuildV3CastTests(unittest.TestCase):
    def test_string_voices_become_objects(self):
        doc = {"cast": [{"id": "a", "presenter": "ada"}, {"id": "bo", "presenter": "bo"},
                        {"id": "v"}]}
        got = pipeline._build_v3_cast(doc, {"a": "profile", "bo": "marius", "v": None, "x": {"voice": "w.wav"}})
        self.assertEqual(got, {"a": {"voice": "profile", "presenter": "ada"}, "bo": {"voice": "marius"},
                               "v": {"voice": "profile"}, "x": {"voice": "w.wav"}})

    def test_written_script_passes_the_real_build_v3_cast_check(self):
        """The script handed to build_v3 is accepted by the real build_data.resolve_cast,
        and 'profile' resolves each presenter's profile voice and tempo."""
        from starforge.voice.tts import build_data
        doc = scene("voice-cast", " (cast)")
        with Fakes():
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        scripts = job_tts_scripts(r["job_id"])
        self.assertEqual(len(scripts), 1)
        sc = scripts[0]
        self.assertTrue(all(isinstance(v, dict) for v in sc["cast"].values()), sc["cast"])
        resolved = build_data.resolve_cast(ROOT, sc)
        for actor in ("ada", "bo", "cy"):
            prof = json.loads((ROOT / "presenters" / actor / "profile.json").read_text(encoding="utf-8"))["voice"]
            self.assertEqual(resolved[actor]["voice"], prof["prompt"], actor)
            self.assertEqual(resolved[actor]["tempo"], prof.get("tempo", 1.0), actor)


# ============================================================================================= words
class WordsModelTests(unittest.TestCase):
    def _studio(self, sizes: list[str]) -> Path:
        d = state() / "whisper_studio" / "_".join(sizes or ["none"])
        for size in sizes:
            snap = d / f"models--Systran--faster-whisper-{size}" / "snapshots" / "abc"
            snap.mkdir(parents=True, exist_ok=True)
            (snap / "model.bin").write_bytes(b"x")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_local_models_whisper_is_a_studio_folder(self):
        self.assertEqual(cues.STUDIO_MODEL_DIRS, (cues.WHISPER_MODELS_DIR, ROOT / "local-models" / "whisper"))

    def test_best_cached_model_is_chosen_and_env_wins(self):
        base = self._studio(["base.en"])
        both = self._studio(["small", "base.en"])
        empty = self._studio([])
        with mock.patch.object(cues, "STUDIO_MODEL_DIRS", (empty, base)):
            self.assertEqual(cues.studio_words_model(), "base.en")
            self.assertEqual(cues.cached_model("base.en"), base)
            self.assertIsNone(cues.cached_model("small"))
            with mock.patch.dict(os.environ, {"STARFORGE_WORDS_MODEL": "tiny.en"}):
                self.assertEqual(cues.studio_words_model(), "tiny.en")
        with mock.patch.object(cues, "STUDIO_MODEL_DIRS", (both,)):
            self.assertEqual(cues.studio_words_model(), "small")
        with mock.patch.object(cues, "STUDIO_MODEL_DIRS", (empty,)):
            self.assertEqual(cues.studio_words_model(), "small")     # absent: 'small' names the one-time fetch
        partial = state() / "whisper_studio" / "partial"
        (partial / "models--Systran--faster-whisper-base.en" / "snapshots" / "abc").mkdir(parents=True, exist_ok=True)
        with mock.patch.object(cues, "STUDIO_MODEL_DIRS", (partial,)):
            self.assertIsNone(cues.cached_model("base.en"))          # no model.bin: not a usable copy

    def test_runtime_uses_and_keys_on_the_chosen_model(self):
        seen = {}
        with mock.patch.object(cues, "studio_words_model", lambda: "base.en"), \
                mock.patch.object(cues, "word_timings", lambda wav, **kw: seen.update(kw) or []):
            pipeline.Runtime().words(Path("x.wav"))
            v = pipeline.Runtime().words_version()
        self.assertEqual(seen, {"model_size": "base.en", "device": "cpu", "studio_only": True})
        self.assertEqual(v["model"], "base.en")

    def test_studio_only_tries_both_studio_folders_and_nothing_else(self):
        tried = []

        class FakeWhisper:
            def __init__(self, size, device=None, compute_type=None, download_root=None, local_files_only=None):
                tried.append((size, download_root, local_files_only))
                raise FileNotFoundError("not cached")
        with mock.patch.dict(sys.modules, {"faster_whisper": type(sys)("faster_whisper")}):
            sys.modules["faster_whisper"].WhisperModel = FakeWhisper
            with self.assertRaises(cues.WordTimingsUnavailable):
                cues._load_whisper("base.en", "cpu", studio_only=True)
        self.assertEqual(tried, [("base.en", str(d), True) for d in cues.STUDIO_MODEL_DIRS])


# =========================================================================================== retakes
class RetakeSeedTests(unittest.TestCase):
    def test_line_tts_seed_is_a_retake_of_that_line_only(self):
        doc = scene("voice-retake", " (retake)")
        with Fakes(deterministic=True):
            r0 = api.plan_shots(doc)
            self.assertTrue(r0["ok"], r0.get("message"))
            a0 = line_audio(r0)
            n0 = len(tts_calls())
            doc["lines"][1]["tts_seed"] = 3
            r1 = api.plan_shots(doc)
            self.assertTrue(r1["ok"], r1.get("message"))
            calls = tts_calls()[n0:]
            self.assertEqual([(c["lines"], c["seed"]) for c in calls], [(["L2"], 3)])
            a1 = line_audio(r1)
            self.assertEqual(a1["L1"], a0["L1"])
            self.assertEqual(a1["L3"], a0["L3"])
            self.assertNotEqual(cache.sha256_file(ROOT / a1["L2"]), cache.sha256_file(ROOT / a0["L2"]))
            entry = json.loads((ROOT / a1["L2"]).parent.joinpath("manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(entry["outputs"]["tts_seed"], 3)
            # going back to the scene seed picks the first take up again, from the cache
            n1 = len(tts_calls())
            del doc["lines"][1]["tts_seed"]
            r2 = api.plan_shots(doc)
            self.assertEqual(len(tts_calls()), n1)
            self.assertEqual(stage(r2, "tts")["hits"], 3)
            self.assertEqual(line_audio(r2)["L2"], a0["L2"])
            # and the retake is cached too
            doc["lines"][1]["tts_seed"] = 3
            r3 = api.plan_shots(doc)
            self.assertEqual(len(tts_calls()), n1)
            self.assertEqual(line_audio(r3)["L2"], a1["L2"])

    def test_mixed_seeds_run_one_build_per_seed(self):
        doc = scene("voice-seeds", " (seeds)")
        doc["plan"] = {"tts_seed": 0}
        doc["lines"][0]["tts_seed"] = 6
        doc["lines"][2]["tts_seed"] = 6
        with Fakes(deterministic=True):
            n0 = len(tts_calls())
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(sorted((c["seed"], c["lines"]) for c in tts_calls()[n0:]),
                         [(0, ["L2"]), (6, ["L1", "L3"])])

    def test_line_seed_equal_to_scene_seed_shares_the_cache_entry(self):
        doc = scene("voice-same-seed", " (same seed)")
        with Fakes(deterministic=True):
            r0 = api.plan_shots(doc)
            n0 = len(tts_calls())
            doc["lines"][0]["tts_seed"] = 0
            r1 = api.plan_shots(doc)
        self.assertEqual(len(tts_calls()), n0)
        self.assertEqual(line_audio(r0), line_audio(r1))

    def test_identical_forced_take_says_how_to_get_a_new_one(self):
        doc = scene("voice-force-same", " (force)")
        with Fakes(deterministic=True):
            api.plan_shots(doc)
            r = api.plan_shots(doc, force=["tts:L2"])
        self.assertTrue(r["ok"], r.get("message"))
        same = [i for i in r["issues"] if i["code"] == "I_TTS_RETAKE_SAME"]
        self.assertEqual(len(same), 1)
        self.assertEqual(same[0]["path"], "/lines/1")
        self.assertEqual(same[0]["fix"], [{"op": "add", "path": "/lines/1/tts_seed", "value": 3}])
        with Fakes(deterministic=False):           # a take that does differ is not reported
            r2 = api.plan_shots(doc, force=["tts:L2"])
        self.assertNotIn("I_TTS_RETAKE_SAME", [i["code"] for i in r2["issues"]])

    def test_tts_seed_is_validated_and_catalogued(self):
        doc = scene("voice-bad-seed", "")
        doc["lines"][0]["tts_seed"] = -1
        r = api.validate_scene(doc, level="schema")
        self.assertIn("/lines/0/tts_seed", [i["path"] for i in r["issues"] if i["severity"] == "error"])
        cat = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
        self.assertEqual(cat["I_TTS_RETAKE_SAME"]["severity"], "info")
        sch = json.loads((ENGINE / "schemas/scene.schema.json").read_text(encoding="utf-8"))
        self.assertIn("tts_seed", sch["$defs"]["Line"]["properties"])


# ===================================================================================== profile voices
class ProfileVoiceCacheTests(unittest.TestCase):
    """A cast voice of ``"profile"`` means "the presenter profile's prompt, tempo and trim settings", but the TTS
    cache key only held the string 'profile', so a profile tempo change (Ada
    1.0 -> 0.92, Cy 1.05 -> 0.97) was a cache hit on the old take. The key now carries the profile's acoustic
    settings; a take cached before that is reused only when build_v3's line cache shows it was made with the
    profile's current settings."""

    def presenters(self, name: str, tempo: dict | None = None) -> Path:
        """A copy of the baseline presenter set under the test state, with some voice tempos changed."""
        import shutil
        d = state() / "presenters" / name
        if not d.exists():
            shutil.copytree(hermetic.presenters_dir("baseline"), d)
        for pid, t in (tempo or {}).items():
            p = d / pid / "profile.json"
            prof = json.loads(p.read_text(encoding="utf-8"))
            prof["voice"]["tempo"] = t
            p.write_text(json.dumps(prof, indent=1), encoding="utf-8")
        return d

    def pin(self, d: Path):
        return mock.patch.dict(os.environ, {hermetic.PRESENTERS_ENV: str(d)})

    def test_profile_tempo_change_resynthesizes_only_that_speakers_lines(self):
        d = self.presenters("tempo")
        doc = scene("voice-profile-tempo", " (tempo)")
        with Fakes(deterministic=True), self.pin(d):
            r0 = api.plan_shots(doc)
            self.assertTrue(r0["ok"], r0.get("message"))
            a0 = line_audio(r0)
            n0 = len(tts_calls())
            self.presenters("tempo", {"ada": 0.92})
            r1 = api.plan_shots(doc)
            self.assertTrue(r1["ok"], r1.get("message"))
            self.assertEqual([c["lines"] for c in tts_calls()[n0:]], [["L1"]])
            t = stage(r1, "tts")
            self.assertEqual((t["hits"], t["misses"], t["missed"]), (2, 1, ["L1"]))
            a1 = line_audio(r1)
            self.assertNotEqual(a1["L1"], a0["L1"])
            self.assertEqual((a1["L2"], a1["L3"]), (a0["L2"], a0["L3"]))
            entry = json.loads((ROOT / a1["L1"]).parent.joinpath("manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(entry["outputs"]["voice_settings"]["tempo"], 0.92)
            # back to the old tempo: the old take is still cached under its own settings
            n1 = len(tts_calls())
            self.presenters("tempo", {"ada": 1.0})
            r2 = api.plan_shots(doc)
            self.assertEqual(len(tts_calls()), n1)
            self.assertEqual(line_audio(r2), a0)

    def test_inline_voice_keys_are_unchanged(self):
        from starforge.spec import parse_scene
        from starforge.spec.compile import cast_to_v3
        doc = scene("voice-inline", "")
        doc["cast"][0]["voice"] = {"prompt": "marius", "tempo": 0.9}
        voices = cast_to_v3(parse_scene(doc))
        got = pipeline._profile_voice_settings(doc, voices)
        self.assertEqual(sorted(got), ["bo", "cy"])
        self.assertEqual(got["bo"]["prompt"], "marius")
        self.assertNotIn("licence", got["cy"])

    def test_take_cached_before_the_fix_is_reused_only_when_its_settings_match(self):
        from starforge.spec import parse_scene
        from starforge.spec.compile import cast_to_v3
        d = self.presenters("legacy", {"ada": 0.92})
        doc = scene("voice-profile-legacy", " (legacy)")
        with Fakes(deterministic=True), self.pin(d):
            voices = cast_to_v3(parse_scene(doc))
            prompts = pipeline._speaker_prompts(doc, voices)
            settings = pipeline._profile_voice_settings(doc, voices)
            versions = {"stage": pipeline.STAGE_VERSIONS["tts"], **pipeline.RUNTIME.tts_version(),
                        "takes": pipeline.TTS_TAKES, "seed": 0}
            for k, ln in enumerate(doc["lines"]):
                spk = ln["speaker"]
                key = cache.make_key("tts", {"text": ln["text"], "speaker": spk, "voice": voices.get(spk),
                                             "prompt": prompts.get(spk), "gain": None, "prompt_sha256": None},
                                     versions=versions)        # the old key: no voice settings
                wav = f"RIFF fake old take {k}".encode()
                e = cache.put("tts", key, {"duration": 1.0, "wav_sha256": cache.sha256_bytes(wav), "text": ln["text"],
                                           "speaker": spk, "spec": {"text": ln["text"], "speaker": spk,
                                                                    "voice": "profile"}}, files={"line.wav": wav})
                if spk == "cy":
                    continue                    # no record of how cy's old take was made
                # build_v3's record: the profile settings over its defaults (extra_pause is not recorded);
                # ada's take was made at tempo 1.0 (now 0.92), bo's with its current settings
                made = {**{"tempo": 1.0, "frames_after_eos": 4, "trim_threshold": 0.01, "trim_pad": 0.03},
                        **{x: v for x, v in settings[spk].items() if x in ("frames_after_eos", "trim_threshold",
                                                                          "trim_pad", "tempo")}}
                if spk == "ada":
                    made["tempo"] = 1.0
                g = state() / "tts_lines" / f"legacy{k}" / "gen"
                g.mkdir(parents=True)
                (g / "metadata.json").write_text(json.dumps({"wav_sha256": e.outputs["wav_sha256"], "payload": {
                    "voice": settings[spk]["prompt"], "settings": made}}), encoding="utf-8")
            n0 = len(tts_calls())
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual([c["lines"] for c in tts_calls()[n0:]], [["L1", "L3"]])
        t = stage(r, "tts")
        self.assertEqual(t["outputs"]["verified_earlier_takes"], ["L2"])
        why = t["outputs"]["synthesized_why"]
        self.assertIn("tempo 1.0 -> 0.92", why["L1"])
        self.assertIn("no record", why["L3"])
        a = line_audio(r)
        self.assertEqual((ROOT / a["L2"]).read_bytes(), b"RIFF fake old take 1")


# ========================================================================================== tts_text
class TtsTextTests(unittest.TestCase):
    """build_v3 synthesizes ``line['text']`` and never reads ``tts_text``, so approved pronunciations were
    silently ignored ('at 0:07.00' still read as digits with tts_text 'at seven seconds'),
    while the cache stored that audio under the tts_text key. The pipeline now hands build_v3 the tts_text as the
    words to say, and keys such lines apart from the entries made before."""

    def test_build_v3_is_given_the_tts_text_to_say(self):
        doc = scene("voice-tts-text", " (tts text)")
        doc["lines"][2]["text"] = "Watering at 0:07.00 (tts text)."
        doc["lines"][2]["tts_text"] = "Watering at seven seconds (tts text)."
        doc["lines"][1]["tts_text"] = doc["lines"][1]["text"]           # same as the text: nothing changes
        with Fakes(deterministic=True):
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        sent = {ln["id"]: ln for s in job_tts_scripts(r["job_id"]) for ln in s["lines"]}
        self.assertEqual(sent["L3"]["text"], "Watering at seven seconds (tts text).")
        self.assertEqual(sent["L2"]["text"], doc["lines"][1]["text"])
        self.assertEqual(sent["L1"]["text"], doc["lines"][0]["text"])
        rs = json.loads((ROOT / r["resolved_scene"]).read_text(encoding="utf-8"))
        self.assertEqual(rs["lines"][2]["text"], "Watering at 0:07.00 (tts text).")   # the scene keeps its text

    def test_take_stored_before_the_fix_is_not_reused(self):
        from starforge.spec import parse_scene
        from starforge.spec.compile import cast_to_v3
        doc = scene("voice-tts-text-old", " (old)")
        doc["lines"][0]["tts_text"] = "The panel is watrd now (old)."
        with Fakes(deterministic=True):
            voices = cast_to_v3(parse_scene(doc))
            prompts = pipeline._speaker_prompts(doc, voices)
            settings = pipeline._profile_voice_settings(doc, voices)
            versions = {"stage": pipeline.STAGE_VERSIONS["tts"], **pipeline.RUNTIME.tts_version(),
                        "takes": pipeline.TTS_TAKES, "seed": 0}
            ln = doc["lines"][0]
            old_key = cache.make_key("tts", {"text": ln["tts_text"], "speaker": "ada", "voice": voices["ada"],
                                             "prompt": prompts.get("ada"), "gain": None, "prompt_sha256": None,
                                             "voice_settings": settings["ada"]}, versions=versions)
            cache.put("tts", old_key, {"duration": 1.0, "wav_sha256": cache.sha256_bytes(b"script text audio"),
                                       "text": ln["text"], "speaker": "ada"}, files={"line.wav": b"script text audio"})
            n0 = len(tts_calls())
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual([c["lines"] for c in tts_calls()[n0:]], [["L1", "L2", "L3"]])
        self.assertNotEqual((ROOT / line_audio(r)["L1"]).read_bytes(), b"script text audio")


# ===================================================================================== misheard anchors
class MisheardAnchorTests(unittest.TestCase):
    """A word ref names a script word, but the timed words come from a recognizer that can mishear it (a
    take of 'I'm Ada Lane' transcribed "i'm amber lane", and the whole plan
    failed in compile on 'L4.word:Ada', so the take could not even be QA'd and retaken). The ref is now placed
    by aligning the script to the heard words, with a W_TIME_REF_WORD_ALIGNED warning."""

    @staticmethod
    def table(heard: str, script: str) -> dict:
        words = [{"word": w, "start": 1.0 + k, "end": 1.0 + k + 0.8} for k, w in enumerate(heard.split())]
        return {"L4": {"start": 1.0, "end": 1.0 + len(words), "words": words, "script": [script]}}

    def test_misheard_word_lands_on_the_word_heard_in_its_place(self):
        from starforge.spec import timeref as tr
        tab = self.table("good evening i'm amber lane tonight", "Good evening. I'm Ada Lane tonight.")
        notes: list = []
        self.assertEqual(tr.resolve("L4.word:Ada", tab, notes=notes), 4.0)     # 'amber' starts at 4.0
        self.assertEqual(tr.resolve({"cue": "L4", "phrase": "Ada", "edge": "end"}, tab), 4.8)
        self.assertEqual(notes, [{"line": "L4", "phrase": "Ada", "occurrence": 1, "heard": "amber",
                                  "time": 4.0}])
        notes2: list = []
        self.assertEqual(tr.resolve("L4.word:lane", tab, notes=notes2), 5.0)  # heard as written: exact
        self.assertEqual(notes2, [])

    def test_dropped_word_sits_between_its_neighbours(self):
        from starforge.spec import timeref as tr
        tab = self.table("i'm lane tonight", "I'm Ada Lane tonight.")
        notes: list = []
        t = tr.resolve("L4.word:Ada", tab, notes=notes)
        self.assertTrue(1.8 <= t <= 2.0, t)
        self.assertEqual(notes[0]["heard"], "(not heard)")

    def test_a_word_not_in_the_script_still_fails(self):
        from starforge.spec import timeref as tr
        tab = self.table("i'm amber lane tonight", "I'm Ada Lane tonight.")
        with self.assertRaises(tr.TimeRefError) as cm:
            tr.resolve("L4.word:Addaa", tab)
        self.assertEqual(cm.exception.code, "E_TIME_REF_UNRESOLVED")
        with self.assertRaises(tr.TimeRefError):
            tr.resolve("L4.word:Ada#2", tab)

    def test_plan_completes_with_a_warning_when_an_anchor_word_is_misheard(self):
        doc = scene("voice-misheard-anchor", " (anchor)")
        doc["tracks"]["gestures"] = [{"actor": "ada", "at": "L1.word:panel", "gesture": "nod"}]
        with Fakes(deterministic=True):              # the fake recognizer hears only "hello" in every line
            r = api.plan_shots(doc, stages=["words", "visemes"], strict=False)  # gesture support is not the point
        self.assertTrue(r["ok"], r.get("message"))
        w = [i for i in r["issues"] if i["code"] == "W_TIME_REF_WORD_ALIGNED"]
        self.assertEqual(len(w), 1, r["issues"])
        self.assertIn("L1.word:panel", w[0]["message"])
        cat = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
        self.assertEqual(cat["W_TIME_REF_WORD_ALIGNED"]["severity"], "warning")


# ============================================================================================ timing
class OverlapTimingTests(unittest.TestCase):
    """overlap_prev = seconds this line overlaps the previous one. The timing stage used to add the default
    pause first (start = end + 0.25 - overlap), so a 0.4 s overlap came out as 0.15 s and a scene's
    '<prev>.end-0.4' cut markers sat 0.25 s before the voice came in."""

    def layout(self, doc):
        with Fakes(deterministic=True):
            r = api.plan_shots(doc)
        self.assertTrue(r["ok"], r.get("message"))
        rs = json.loads((ROOT / r["resolved_scene"]).read_text(encoding="utf-8"))
        return {ln["id"]: (ln["timing"]["start"], ln["timing"]["start"] + ln["timing"]["duration"])
                for ln in rs["lines"]}, r

    def test_overlap_starts_exactly_overlap_before_the_previous_end(self):
        doc = scene("voice-overlap", " (overlap)")
        doc["lines"][1]["overlap_prev"] = 0.4
        doc["lines"][2]["pause_before"] = 0.1
        t, _ = self.layout(doc)
        self.assertAlmostEqual(t["L2"][0], t["L1"][1] - 0.4, places=5)
        self.assertAlmostEqual(t["L3"][0], max(t["L1"][1], t["L2"][1]) + 0.1, places=5)

    def test_overlap_ignores_pause_before_and_matches_validate_estimate(self):
        from starforge.validate import scene as vscene
        doc = scene("voice-overlap-pause", " (overlap and pause)")
        doc["lines"][1]["overlap_prev"] = 0.3
        doc["lines"][1]["pause_before"] = 0.5
        t, _ = self.layout(doc)
        self.assertAlmostEqual(t["L2"][0], t["L1"][1] - 0.3, places=5)
        # the validator's estimated table places the same line the same way relative to its own previous end
        est, estimated, _d = vscene._cue_table(doc)
        self.assertTrue(estimated)
        self.assertAlmostEqual(est["L2"]["start"], est["L1"]["end"] - 0.3, places=5)

    def test_a_short_overlapping_line_does_not_pull_the_next_line_early(self):
        doc = scene("voice-overlap-short", " (short overlap)")
        doc["lines"][0]["text"] = "This first line is a good deal longer than the one that cuts across it (short)."
        doc["lines"][1]["text"] = "Hm (short)."
        doc["lines"][1]["overlap_prev"] = 2.5
        t, _ = self.layout(doc)
        self.assertLess(t["L2"][1], t["L1"][1])             # the interjection ends inside the first line
        self.assertAlmostEqual(t["L3"][0], t["L1"][1] + pipeline.DEFAULT_PAUSE_S, places=5)


if __name__ == "__main__":
    unittest.main()
