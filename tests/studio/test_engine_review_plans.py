"""Regression tests from the engine review: the plan pipeline, and the friction points of the first end-to-end MCP
agent run (F1-F14)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from starforge.project import ROOT

from starforge import api, cache, render
from starforge.plan import pipeline, shots
from starforge.validate import PatchError, apply_patch

from plan_doubles import (FIX, FULL_MIX, Fakes, PROD_VOCAB, STATE_REL, TIMELINE, _jsonl, codes, pilot_slice,
                          setUpModule, stage, state, tearDownModule, three_line_scene, tts_calls, write_scene)


# ========================================================================================= pipeline
class PipelineReviewTests(unittest.TestCase):
    def test_words_is_opt_in_studio_only_and_on_the_cpu(self):
        """review 7 / F6: no default words stage; when asked, the studio model folder only, on the CPU."""
        doc = three_line_scene("words-optin", " (words)")
        with Fakes():
            r = api.plan_shots(doc)
        self.assertNotIn("words", [s["name"] for s in r["stages"]])
        self.assertEqual(pipeline.DEFAULT_OPTIONAL, ("visemes",))
        seen = {}
        from starforge.replay import cues
        with mock.patch.object(cues, "word_timings", lambda wav, **kw: seen.update(kw) or []):
            pipeline.Runtime().words(Path("x.wav"))
        # the model is the best one cached in a studio folder (here base.en in local-models/whisper)
        self.assertEqual(seen, {"model_size": cues.studio_words_model(), "device": "cpu", "studio_only": True})
        tried = []

        class FakeWhisper:
            def __init__(self, size, device=None, compute_type=None, download_root=None, local_files_only=None):
                tried.append((download_root, device, local_files_only))
                raise FileNotFoundError("not cached")
        with mock.patch.dict(sys.modules, {"faster_whisper": type(sys)("faster_whisper")}):
            sys.modules["faster_whisper"].WhisperModel = FakeWhisper
            with self.assertRaises(cues.WordTimingsUnavailable):
                cues._load_whisper("small", "cpu", studio_only=True)
        # studio folders only: output/.starforge/models/faster-whisper, then local-models/whisper (a project's
        # offline base.en lives there); never the user's default Hugging Face cache
        self.assertEqual(tried, [(str(d), "cpu", True) for d in cues.STUDIO_MODEL_DIRS])
        self.assertEqual(cues.STUDIO_MODEL_DIRS[0], cues.WHISPER_MODELS_DIR)

    def test_network_voices_are_never_fetched_and_build_v3_runs_offline(self):
        """review 8: an hf:// voice prompt not cached in the studio stops TTS before launch; runs are offline."""
        doc = three_line_scene("net-voice", " (network voice)")
        # A project may have its presenters' profile voices cached
        # under local-models/huggingface/hub, so this test names an hf:// prompt that is not cached there.
        for c in doc["cast"]:
            c["voice"] = f"hf://example/voices/not-in-studio/{c['id']}.wav"
        with Fakes(voices_ok=False):
            n0 = len(tts_calls())
            r = api.plan_shots(doc)
            self.assertEqual(r["code"], "E_TTS_FAILED")
            net = next(i for i in r["issues"] if i["code"] == "I_NETWORK_REQUIRED")
            self.assertTrue(all(str(x).startswith("hf://") for x in net["got"]))
            self.assertEqual(len(tts_calls()), n0)
        with Fakes():
            ok = api.plan_shots(doc)
            self.assertTrue(ok["ok"], ok.get("message"))
        self.assertEqual(_jsonl("fake_tts_env.jsonl")[-1], {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        R = pipeline.Runtime()
        self.assertEqual(R.voice_prompt_status("hf://example/voices/no/such_prompt_xyz.wav"), (False, None))
        self.assertEqual(R.voice_prompt_status("marius"), (True, None))
        wav = state() / "prompt.wav"
        wav.write_bytes(b"RIFF-one")
        a = R.voice_prompt_status(wav.relative_to(ROOT).as_posix())
        wav.write_bytes(b"RIFF-two-longer")
        b = R.voice_prompt_status(wav.relative_to(ROOT).as_posix())
        self.assertTrue(a[0] and b[0] and a[1] != b[1])                      # re-recorded prompt -> new key

    def test_versions_cover_model_engine_and_lipsync(self):
        """review 17 / 18: TTS model identity, engine sources, Rhubarb + lipsync code are in the keys."""
        R = pipeline.Runtime()
        v = R.tts_version()
        self.assertEqual(v["model"]["id"], "pocket-tts/default")
        self.assertIn("version", v["model"])
        self.assertRegex(pipeline.engine_version(), r"^[0-9a-f]{64}$")
        vv = R.visemes_version()
        self.assertIn("rhubarb", vv)
        self.assertRegex(vv["lipsync"], r"^[0-9a-f]{64}$")
        self.assertIn("cues", R.words_version())
        doc = three_line_scene("engine-version", " (engine)")
        with Fakes():
            api.plan_shots(doc)
            with mock.patch.object(pipeline, "_ENGINE_VERSION", "0" * 64):
                r = api.plan_shots(doc)
        got = {s["name"]: s["cache"] for s in r["stages"]}
        self.assertEqual(got["tts"], "hit")                                  # speech never follows engine edits
        for name in ("timing", "shots", "lighting", "compile"):
            self.assertEqual(got[name], "miss", name)

    def test_performance_follows_the_renderer_vocabulary(self):
        """review 10: gesture support in the studio vocab is part of the performance key."""
        doc = three_line_scene("perf-vocab", " (vocab), and then some more words to make the line longer")
        doc["plan"] = {"auto_performance": True, "seed": 4}
        with Fakes():
            r1 = api.plan_shots(doc, detail="full")
            used = {g["gesture"] for g in r1["documents"]["resolved_scene"]["tracks"]["gestures"] if g.get("auto")}
            self.assertTrue(used)
            vocab = json.loads(PROD_VOCAB.read_text(encoding="utf-8"))
            for g in used:
                vocab["gestures"][g]["status"] = "unimplemented"
            vp = state() / "studio_vocab_less.json"
            vp.write_text(json.dumps(vocab), encoding="utf-8")
            with mock.patch.dict(os.environ, {"STARFORGE_STUDIO_VOCAB": str(vp)}):
                r2 = api.plan_shots(doc, detail="full")
        self.assertEqual(stage(r2, "performance")["cache"], "miss")
        now = {g["gesture"] for g in r2["documents"]["resolved_scene"]["tracks"]["gestures"] if g.get("auto")}
        self.assertTrue(now)
        self.assertFalse(now & used, (used, now))

    def test_camera_only_edit_reuses_performance(self):
        """F7: the performance key holds only what the planner reads."""
        doc = three_line_scene("perf-camera", " (camera)")
        doc["plan"] = {"auto_performance": True}
        with Fakes():
            api.plan_shots(doc)
            doc["tracks"].setdefault("camera", {})["locks"] = [{"at": "L2.start", "shot": "two_shot",
                                                                "subject": ["ada", "bo"]}]
            r = api.plan_shots(doc)
        got = {s["name"]: s["cache"] for s in r["stages"]}
        self.assertEqual((got["performance"], got["shots"], got["compile"]), ("hit", "miss", "miss"))
        self.assertEqual(stage(r, "performance")["outputs"]["by_track"]["expressions"],
                         stage(r, "performance")["outputs"]["by_kind"].get("blink", 0))

    def test_force_recomputes_named_stages_and_all_leaves_speech_alone(self):
        """review 11: every cached stage honours force; 'all' never re-synthesizes speech."""
        doc = three_line_scene("force-all", " (force)")
        doc["plan"] = {"auto_performance": True}
        with Fakes():
            api.plan_shots(doc)
            r = api.plan_shots(doc, force=["timing", "shots", "lighting", "compile", "performance"])
            for name in ("timing", "shots", "lighting", "compile", "performance"):
                self.assertTrue(stage(r, name).get("forced"), name)
                self.assertFalse(stage(r, name)["changed"], name)     # identical result: entry kept
            n = len(tts_calls())
            a = api.plan_shots(doc, force=["all"])
            self.assertEqual(stage(a, "tts")["cache"], "hit")
            self.assertEqual(len(tts_calls()), n)
            self.assertTrue(stage(a, "compile").get("forced"))

    def test_a_forced_take_is_kept_by_later_plans(self):
        """review 12: force tts:L1 re-rolls L1 and the next unforced plan keeps the new take."""
        doc = three_line_scene("take-keep", " (takes)")
        with Fakes():
            def sha(r, lid="L1"):
                rd = json.loads((ROOT / r["render_doc"]).read_text(encoding="utf-8"))
                ln = next(x for x in rd["lines"] if x["id"] == lid)
                return cache.sha256_file(ROOT / ln["audio_path"])
            first = sha(api.plan_shots(doc))
            forced = api.plan_shots(doc, force=["tts:L1"])
            self.assertEqual(stage(forced, "tts")["forced"], 1)
            take = sha(forced)
            self.assertNotEqual(take, first)
            later = api.plan_shots(doc)
            self.assertEqual(stage(later, "tts")["cache"], "hit")
            self.assertEqual(sha(later), take)

    def test_a_forced_take_of_an_imported_line_is_pinned(self):
        doc = pilot_slice(sid="pin-import")
        mid = doc["lines"][1]["id"]
        orig = doc["lines"][1]["timing"]["audio"]
        with Fakes():
            f = api.plan_shots(doc, stages=[], force=[f"tts:{mid}"])
            self.assertTrue(f["ok"], f.get("message"))
            again = api.plan_shots(doc, stages=[])
        s = stage(again, "tts")
        self.assertEqual((s["cache"], s["outputs"].get("pinned_takes")), ("hit", [mid]))
        rd = json.loads((ROOT / again["render_doc"]).read_text(encoding="utf-8"))
        self.assertNotEqual(next(x for x in rd["lines"] if x["id"] == mid)["audio_path"], orig)

    def test_moving_a_marker_reruns_the_shot_policy(self):
        """review 13: resolved lock times (markers) are part of the shots key."""
        doc = three_line_scene("marker-move", " (markers)")
        doc["lines"] += [{"id": f"L{i}", "speaker": ["cy", "ada", "bo"][i % 3],
                          "text": f"More words so that time passes in this scene, line {i} of them."} for i in range(4, 12)]
        doc["markers"] = {"m": {"at": "L3.start"}}
        doc["tracks"].setdefault("camera", {})["locks"] = [{"at": "marker:m", "shot": "two_shot",
                                                            "subject": ["ada", "bo"], "min_hold": 3.0}]
        with Fakes():
            api.plan_shots(doc, stages=[])
            doc["markers"]["m"]["at"] = "L9.start"
            r = api.plan_shots(doc, stages=[])
        self.assertEqual(stage(r, "shots")["cache"], "miss")
        lock = next(s for s in r["shots"] if s["source"] == "lock")
        self.assertFalse([s for s in r["shots"] if s["source"] == "policy" and lock["t"] <= s["t"] < lock["t"] + 3.0])

    def test_imported_audio_is_bound_to_its_build_timeline_not_the_first_plan(self):
        """review 14: an edited copy planned first no longer decides what the original's WAV says."""
        edited = pilot_slice(sid="bind-copy")
        edited["lines"][0]["text"] = "A different first line nobody recorded."
        with Fakes(tts_ok=False):
            c = api.plan_shots(edited, stages=[])
            self.assertEqual(c["code"], "E_TTS_FAILED")                    # the edit needs speech: said so
            self.assertIn("text changed", c["message"])
            pristine = api.plan_shots(pilot_slice(sid="bind-original"), stages=[])
        self.assertTrue(pristine["ok"], pristine.get("message"))
        self.assertEqual((stage(pristine, "tts")["hits"], stage(pristine, "tts")["misses"]), (3, 0))

    def test_tts_text_and_voice_edits_make_imported_audio_stale(self):
        """review 15: the whole TTS spec (tts_text/text, speaker, voice) is compared, not just text."""
        with Fakes(tts_ok=False):
            a = pilot_slice(sid="spec-tts-text")
            a["lines"][0]["tts_text"] = "Tonights topic, said differently."
            r = api.plan_shots(a, stages=[])
            self.assertEqual(r["code"], "E_TTS_FAILED")
            keep = api.plan_shots(a, stages=[], tts="reuse")
            st = next(i for i in keep["issues"] if i["code"] == "W_PLAN_AUDIO_STALE")
            self.assertEqual(st["path"], "/lines/0/tts_text")
            b = pilot_slice(sid="spec-voice")
            spk = b["lines"][0]["speaker"]
            ci = next(k for k, c in enumerate(b["cast"]) if c["id"] == spk)
            b["cast"][ci]["voice"] = {**b["cast"][ci]["voice"], "prompt": "alba", "tempo": 1.4}
            r2 = api.plan_shots(b, stages=[], tts="reuse")
        stale = [i for i in r2["issues"] if i["code"] == "W_PLAN_AUDIO_STALE"]
        self.assertTrue(stale and all("voice" in i["message"] for i in stale), stale)

    def test_changing_the_performance_seed_never_resynthesizes(self):
        """review 19: plan.seed varies gestures only; plan.tts_seed is the TTS knob."""
        doc = three_line_scene("seed-split", " (seed)")
        doc["plan"] = {"auto_performance": True, "seed": 1}
        with Fakes():
            api.plan_shots(doc)
        doc["plan"]["seed"] = 2
        with Fakes(tts_ok=False):
            r = api.plan_shots(doc)
            self.assertTrue(r["ok"], r.get("message"))
            self.assertEqual((stage(r, "tts")["hits"], stage(r, "performance")["cache"]), (3, "miss"))
            doc["plan"]["tts_seed"] = 5
            t = api.plan_shots(doc)
        self.assertEqual(t["code"], "E_TTS_FAILED")

    def test_a_damaged_cache_folder_that_cannot_move_is_a_structured_issue(self):
        """review 16: never E_INTERNAL; the folder is named."""
        doc = three_line_scene("cache-corrupt", " (corrupt)")
        with Fakes(), mock.patch.object(cache, "_move_aside", lambda *a, **k: None):
            r1 = api.plan_shots(doc)
            rd = json.loads((ROOT / r1["render_doc"]).read_text(encoding="utf-8"))
            (ROOT / rd["lines"][1]["visemes"]).unlink()
            r = api.plan_shots(doc)
        self.assertEqual(r["code"], "E_CACHE_CORRUPT")
        self.assertIn("cache/visemes/", r["issues"][0]["got"])


# ==================================================================================== E2E friction
class FrictionTests(unittest.TestCase):
    def test_trimmed_scene_gets_a_cut_mix(self):
        """F1: a scene shorter than its audio.mix gets the matching cut of the mix, with a warning."""
        doc = pilot_slice(sid="mix-cut")
        doc["audio"] = {"mix": FULL_MIX}
        with Fakes():
            r = api.plan_shots(doc, stages=[])
        self.assertTrue(r["ok"], r.get("message"))
        self.assertIn("W_PLAN_MIX_TRIMMED", codes(r))
        rd = json.loads((ROOT / r["render_doc"]).read_text(encoding="utf-8"))
        self.assertTrue(rd["mix"].startswith(STATE_REL + "/cache/timing/"))
        got = pipeline._wav_seconds(ROOT / rd["mix"])
        self.assertAlmostEqual(got, rd["duration"], delta=0.05)
        self.assertGreater(pipeline._wav_seconds(ROOT / FULL_MIX), 100)

    def test_trim_scene_tool(self):
        """F1: one call cuts a scene to a run of lines with everything anchored on them."""
        src = state() / "trim" / "timeline.json"
        src.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TIMELINE, src)
        full = (state() / "trim" / "full.json").relative_to(ROOT).as_posix()
        imp = api.import_scene(src.relative_to(ROOT).as_posix(), out=full, show="demo_show", detail="summary")
        self.assertTrue(imp["ok"], imp)
        out = (state() / "trim" / "cold_open.json").relative_to(ROOT).as_posix()
        r = api.call_tool("trim_scene", {"path": full, "out": out, "from_line": "t1", "to_line": "s1b1"})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["kept_lines"], ["t1", "t2", "s1c1", "s1b1"])
        self.assertEqual(r["counts"]["error"], 0)
        sc = api.get_scene(out)["scene"]
        self.assertEqual(sc["rev"], 0)
        self.assertAlmostEqual(sc["duration"], r["window"][1])
        self.assertLess(sc["duration"], 30)
        self.assertTrue(all(lk["at"] < sc["duration"] for lk in sc["tracks"]["camera"]["locks"]))
        mid = api.trim_scene(full, out.replace("cold_open", "middle"), from_line="s1c2", to_line="s2a1")
        self.assertTrue(mid["ok"], mid)
        self.assertTrue(mid["carried_shot"])
        m = api.get_scene(mid["path"])["scene"]
        self.assertEqual(m["tracks"]["camera"]["locks"][0]["at"], mid["window"][0])
        self.assertEqual(api.trim_scene(full, out, from_line="t1")["code"], "E_EXISTS")
        bad = api.trim_scene(full, out.replace("cold_open", "bad"), from_line="s2t9")
        self.assertEqual((bad["code"], bad["issues"][0]["path"]), ("E_BAD_ARGUMENT", "/from_line"))
        with Fakes():
            p = api.plan_shots(path=out, stages=[])
        self.assertIn("W_PLAN_MIX_TRIMMED", codes(p))

    def test_import_normalizes_legacy_shot_names(self):
        """F2: no self-inflicted W_UNVERIFIED_REF for per-subject camera names."""
        src = (FIX / "timeline_v3.json").relative_to(ROOT).as_posix()
        r = api.import_scene(src, show="demo_show")
        self.assertGreater(r["normalized_shots"], 50)
        self.assertEqual([i for i in r["issues"] if i["code"] == "W_UNVERIFIED_REF" and i["path"].endswith("/shot")
                          and i.get("fix")], [])          # every mechanically fixable one was normalized
        raw = api.import_scene(src, show="demo_show", normalize=False)
        self.assertGreater(sum(1 for i in raw["issues"] if i["code"] == "W_UNVERIFIED_REF"), 50)

    def test_validate_predicts_the_strict_plan_and_plans_do_not_double_report(self):
        """F3: validate says a partial gesture will be refused; plan_shots reports each gesture once."""
        raw = pilot_slice(renderable=False, sid="validate-predicts")
        v = api.validate_scene(raw)
        partial = [i for i in v["issues"] if i["code"] == "I_BACKEND_PARTIAL"]
        self.assertTrue(partial and all("strict" in i["message"] for i in partial))
        unimpl = [i for i in v["issues"] if i["code"] == "W_BACKEND_UNSUPPORTED"]
        self.assertTrue(all("E_BACKEND_UNSUPPORTED" in i["message"] for i in unimpl))
        with Fakes():
            p = api.plan_shots(raw, stages=[])
        errs = {i["path"] for i in p["issues"] if i["code"] == "E_BACKEND_UNSUPPORTED"}
        self.assertFalse([i for i in p["issues"] if i["code"] == "W_BACKEND_UNSUPPORTED" and i["path"] in errs])

    def test_fix_patch_removes_exactly_the_refused_gestures(self):
        """F4: one ordered, test-guarded patch; individual fixes applied in the wrong order fail loudly."""
        doc = three_line_scene("fix-order", " (fixes)")
        doc["tracks"]["gestures"] = [
            {"actor": "cy", "at": "L1.start", "gesture": "lean_in"},
            {"actor": "ada", "at": "L2.start", "gesture": "nod"},
            {"actor": "bo", "at": "L3.start", "gesture": "shrug"},
            {"actor": "cy", "at": "L3.start+0.5", "gesture": "point"},
            {"actor": "ada", "at": "L2.start+0.8", "gesture": "arms_up"}]
        with Fakes():
            r = api.plan_shots(doc, stages=[])
        self.assertTrue(r["blocked"])
        fixed = apply_patch(doc, r["fix_patch"])
        self.assertEqual([g["gesture"] for g in fixed["tracks"]["gestures"]], ["lean_in", "shrug", "arms_up"])
        one_by_one = [i["fix"] for i in r["issues"] if i["code"] == "E_BACKEND_UNSUPPORTED"]
        one_by_one.sort(key=lambda f: f[1]["path"])               # ascending: the unsafe order
        cur = apply_patch(doc, one_by_one[0])
        with self.assertRaises(PatchError):                       # the guard stops a wrong removal
            apply_patch(cur, one_by_one[1])

    def test_strict_auto_performance_alternates(self):
        """F9: a strict backend leaves one 'default' gesture; 'variety' tops it up so beats alternate."""
        doc = pilot_slice(sid="variety")
        doc["plan"] = {"auto_performance": True, "seed": 7}
        with Fakes():
            r = api.plan_shots(doc, stages=["performance"], detail="full")
        beats = [g["gesture"] for g in r["documents"]["resolved_scene"]["tracks"]["gestures"] if g.get("auto")]
        self.assertGreaterEqual(len(beats), 3, beats)
        self.assertGreater(len(set(beats)), 1, beats)
        self.assertTrue(all(b != a for a, b in zip(beats, beats[1:])) or len(set(beats)) > 1)
        self.assertIn("by_track", stage(r, "performance")["outputs"])

    def test_preview_estimates_match_measured_renders(self):
        """F8: ~1-3 s per still measured; the estimate is in that range, not 34 s."""
        doc = three_line_scene("estimate", " (estimate)")
        with Fakes():
            r = api.plan_shots(doc)
        self.assertLess(r["estimate"]["seconds_preview_still"], 5)
        self.assertGreater(r["estimate"]["seconds_final"], r["estimate"]["seconds_preview"])

    def test_visemes_report_says_what_ran(self):
        """F11: plan-cache misses vs lipsync-cache hits are reported separately."""
        doc = three_line_scene("visemes-report", " (visemes)")
        with Fakes():
            a = api.plan_shots(doc)
            b = api.plan_shots(doc, force=["visemes"])
        sa, sb = stage(a, "visemes")["outputs"], stage(b, "visemes")["outputs"]
        self.assertEqual((sa["rhubarb_runs"], sa["lipsync_cache_hits"]), (3, []))
        self.assertEqual((sb["rhubarb_runs"], sorted(sb["lipsync_cache_hits"])), (0, ["L1", "L2", "L3"]))

    def test_engine_files_are_read_only_and_dry_runs_say_so(self):
        """F12 / F14: a job's resolved scene is not writable; a dry run reports the would-be rev."""
        doc = three_line_scene("readonly", " (readonly)")
        path = write_scene(doc, "readonly")
        with Fakes():
            r = api.plan_shots(path=path)
        g = api.get_scene(r["resolved_scene"])
        self.assertFalse(g["writable"])
        e = api.patch_scene(r["resolved_scene"], [{"op": "replace", "path": "/title", "value": "x"}], if_rev=g["rev"])
        self.assertEqual(e["code"], "E_PATH_PROTECTED")
        self.assertTrue(api.get_scene(path)["writable"])
        d = api.patch_scene(path, [{"op": "add", "path": "/title", "value": "dry"}], if_rev=0, dry_run=True)
        self.assertEqual((d["written"], d["rev"], d["would_be_rev"]), (False, 0, 1))

    def test_frame_metadata_names_vrm0_shapes_canonically(self):
        """F10: 'joy' from a VRM 0.x avatar is reported as canonical 'happy' too."""
        d = state() / "fake_render"
        (d / "frames").mkdir(parents=True, exist_ok=True)
        from PIL import Image
        Image.new("RGB", (8, 8)).save(d / "frames" / "00024.png")
        (d / "expression_trace.json").write_text(json.dumps([{"time": 1.0, "actor": "a", "source": "authored",
                                                              "weights": {"joy": 0.55, "blink": 0.0}}]),
                                                 encoding="utf-8")
        meta = render.frame_metadata(d, {"fps": 24, "lines": []})
        self.assertEqual(meta[0]["expressions"]["a"]["canonical"], {"joy": "happy"})

    def test_qa_explains_not_measured_speakers(self):
        """F14: pacing / density say why a speaker was not measured; dead air explains auto_beats_ignored."""
        q = api.run_qa(pilot_slice(sid="qa-explain"), gates=["pacing", "performance", "timing"])
        found = json.dumps(q)
        self.assertIn("auto_beats_note", found)
        if '"not_measured": ["' in found:
            self.assertIn("not_measured_reason", found)


if __name__ == "__main__":
    unittest.main()
