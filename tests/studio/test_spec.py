"""Scene spec starforge.scene/1: models, schemas, time refs, importers and compilers (offline, no GPU)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jsonschema

from starforge.project import ENGINE, ROOT

from starforge import spec  # noqa: E402
from starforge.replay import cues  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.spec import importers as im  # noqa: E402
from starforge.spec import timeref as tr  # noqa: E402
from starforge.spec.models import AvatarSidecar, Issue, Visemes  # noqa: E402

FIX = ROOT / "fixtures"
SCRIPT = FIX / "script_v3.json"
TIMELINE = FIX / "timeline_v3.json"
PROGRAM = FIX / "replay_program.json"
SCENE_MIN = FIX / "scene_min.json"


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _errors(issues):
    return [i for i in issues if i["severity"] == "error"]


class TestSchemas(unittest.TestCase):
    def test_committed_schemas_match_models(self):
        with tempfile.TemporaryDirectory() as d:
            written = spec.export_schemas(d)
            self.assertEqual(sorted(p.name for p in written),
                             ["avatar.schema.json", "issue.schema.json", "scene.schema.json", "visemes.schema.json"])
            for p in written:
                committed = ENGINE / "schemas" / p.name
                self.assertTrue(committed.is_file(), f"run python -m starforge.spec schema ({p.name} missing)")
                self.assertEqual(json.loads(committed.read_text(encoding="utf-8")), json.loads(p.read_text(encoding="utf-8")),
                                 f"{p.name} is stale; run python -m starforge.spec schema")

    def test_schemas_are_valid_draft_2020_12_and_documented(self):
        for name in ("scene", "issue", "visemes", "avatar"):
            s = spec.json_schema(name)
            jsonschema.Draft202012Validator.check_schema(s)
            self.assertEqual(s["$id"], f"starforge://schema/{name}")
            nodes = [s] + list(s.get("$defs", {}).values())
            undocumented = [k for n in nodes for k, v in n.get("properties", {}).items() if "description" not in v]
            self.assertEqual(undocumented, [], f"{name}: every field needs a description (agents read these)")

    def test_audio_default_matches_assembler(self):
        from starforge.edit.assemble import AUDIO_DEFAULTS
        self.assertEqual(spec.Scene.model_fields["audio"].default_factory().target_lufs, AUDIO_DEFAULTS["target_lufs"])

    def test_import_is_light(self):
        code = ("import sys, starforge.spec, starforge.spec.importers, starforge.spec.compile; "
                "print([m for m in ('warp','torch','bpy','newton','faster_whisper') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class TestSceneMin(unittest.TestCase):
    def test_validates_with_zero_issues(self):
        doc = _load(SCENE_MIN)
        self.assertEqual(spec.check(doc), [])
        jsonschema.Draft202012Validator(spec.json_schema("scene")).validate(doc)

    def test_load_dump_idempotent(self):
        scene = spec.load_scene(SCENE_MIN)
        d1 = spec.dump(scene)
        d2 = spec.dump(spec.parse_scene(json.loads(json.dumps(d1))))
        self.assertEqual(spec.canonical_json(d1), spec.canonical_json(d2))
        self.assertEqual(d1["tracks"]["expressions"][0]["from"], "L1.start")
        self.assertEqual(d1["schema"], "starforge.scene/1")

    def test_render_doc_resolves_words_markers_offsets(self):
        scene = spec.load_scene(SCENE_MIN)
        words = [{"word": w, "start": 2.0 + 0.3 * i, "end": 2.25 + 0.3 * i}
                 for i, w in enumerate(["Nobody", "trusts", "the", "almanac"])]
        resolved = {"lines": {"L1": {"start": 0.3, "duration": 1.5, "audio_path": "a/L1.wav"},
                              "L2": {"start": 2.0, "duration": 1.4, "words": words},
                              "L3": {"start": 3.2, "duration": 1.0}}}
        doc = cp.to_render_doc(scene, resolved)
        self.assertEqual((doc["schema"], doc["schema_version"]), ("starforge.render/1", 4))
        self.assertEqual(doc["performance"][0]["time"], 2.9)          # L2.word:almanac
        self.assertEqual(doc["motion_cues"][0]["time"], 4.0)          # marker:punch-0.2 = L3.end - 0.2
        types = [e["type"] for e in doc["events"]]
        self.assertIn("prop_state", types)
        times = [e["time"] for e in doc["events"]]
        self.assertEqual(times, sorted(times))
        self.assertEqual(doc["overlays"]["replay"][0]["time"], 5.7)    # marker:replay_in = punch + 1.5
        self.assertEqual(doc["lines"][0]["audio_path"], "a/L1.wav")
        self.assertEqual(doc["stage"]["cast"][0]["avatar"], "ada@v1")

    def test_render_doc_reports_unresolved(self):
        scene = spec.load_scene(SCENE_MIN)
        with self.assertRaises(spec.SpecError) as cm:
            cp.to_render_doc(scene, {"lines": {"L1": {"start": 0, "duration": 1}}})
        codes = {i["code"] for i in cm.exception.issues}
        self.assertIn("E_TIME_REF_UNRESOLVED", codes)
        self.assertTrue(all(i["path"].startswith("/") for i in cm.exception.issues))


class TestTimeRef(unittest.TestCase):
    TABLE = {"L1": {"start": 1.0, "end": 3.0, "words": [
        {"word": "the", "start": 1.0, "end": 1.2}, {"word": "wall", "start": 1.2, "end": 1.6},
        {"word": "is", "start": 1.6, "end": 1.8}, {"word": "the", "start": 1.8, "end": 2.0},
        {"word": "wall.", "start": 2.0, "end": 2.4}]},
        "L2": {"start": 3.5, "end": 5.0, "words": []}}

    def test_grammar_accepts(self):
        r = tr.parse("L2.word:the wall#2-0.05")
        self.assertEqual((r.kind, r.line, r.word, r.occurrence, r.offset), ("line", "L2", "the wall", 2, -0.05))
        self.assertEqual(tr.parse("marker:punch+0.2").offset, 0.2)
        self.assertEqual(tr.parse(4).seconds, 4.0)
        self.assertEqual(tr.parse("12.5").seconds, 12.5)
        self.assertEqual(tr.parse({"cue": "L1", "edge": "end"}).edge, "end")
        self.assertEqual(tr.parse("L3.end-0.25").text(), "L3.end-0.25")

    def test_grammar_rejects(self):
        for bad in ("punch-0.2", "punch", "demo-ep.start", "L1.word:a-b", "L1.word:#2", "L1.middle", "marker:",
                    "marker:a-b", -1, float("nan"), True, None, "L1.start+", {"cue": "L1", "edge": "mid"},
                    {"cue": "L1", "word": "almanac"}, {"cue": "L1", "bogus": 1}):
            with self.assertRaises(tr.TimeRefError, msg=repr(bad)) as cm:
                tr.parse(bad)
            self.assertEqual(cm.exception.code, "E_TIME_REF")

    def test_resolve_wraps_cues(self):
        T = self.TABLE
        self.assertEqual(tr.resolve("L1.start", T), 1.0)
        self.assertEqual(tr.resolve("L1.end+0.5", T), 3.5)
        self.assertEqual(tr.resolve("L1.word:wall", T), 1.2)
        self.assertEqual(tr.resolve("L1.word:wall#2", T), 2.0)
        self.assertEqual(tr.resolve("L1.word:the wall#2", T), 1.8)
        self.assertEqual(tr.resolve("L1.start-5", T), 0.0)            # clamped like cues.resolve_time
        spec_dict = {"cue": "L1", "phrase": "the wall", "edge": "end"}
        self.assertEqual(tr.resolve(spec_dict, T), cues.resolve_time(spec_dict, T))
        self.assertEqual(tr.to_cue_spec("L1.word:wall-0.1"), {"cue": "L1", "edge": "start", "phrase": "wall",
                                                              "offset": -0.1})

    def test_markers_chain_and_cycle(self):
        markers = {"punch": {"at": "L1.end"}, "after": {"at": "marker:punch+1"}, "a": "marker:b", "b": "marker:a"}
        self.assertEqual(tr.resolve("marker:after-0.5", self.TABLE, markers), 3.5)
        with self.assertRaises(tr.TimeRefError) as cm:
            tr.resolve("marker:a", self.TABLE, markers)
        self.assertEqual(cm.exception.code, "E_MARKER_CYCLE")
        with self.assertRaises(tr.TimeRefError) as cm:
            tr.resolve("marker:puch", self.TABLE, markers)
        self.assertEqual((cm.exception.code, cm.exception.did_you_mean[0]), ("E_TIME_REF_UNRESOLVED", "punch"))

    def test_unresolved_has_did_you_mean(self):
        with self.assertRaises(tr.TimeRefError) as cm:
            tr.resolve("L3.start", self.TABLE)
        self.assertEqual(cm.exception.code, "E_TIME_REF_UNRESOLVED")
        with self.assertRaises(tr.TimeRefError) as cm:
            tr.resolve("L1.word:wall#3", self.TABLE)
        self.assertEqual(cm.exception.code, "E_TIME_REF_UNRESOLVED")
        with self.assertRaises(tr.TimeRefError):
            tr.resolve("L2.word:anything", self.TABLE)                # no word timings

    def test_iter_time_refs_skips_programs_and_legacy(self):
        refs = dict(tr.iter_time_refs(_load(SCENE_MIN)))
        self.assertEqual(refs["/markers/punch/at"], "L3.end")
        self.assertEqual(refs["/tracks/expressions/0/from"], "L1.start")
        self.assertIn("/lighting/moods/0/at", refs)
        self.assertFalse(any("/program" in p for p in refs))


class TestV3Script(unittest.TestCase):
    def test_round_trip_is_lossless(self):
        src = _load(SCRIPT)
        scene_doc = im.from_v3_script(src, show="demo_show")
        self.assertEqual(_errors(spec.check(scene_doc)), [])
        stored = json.loads(json.dumps(spec.dump(spec.parse_scene(scene_doc))))   # through canonical scene JSON
        report: list = []
        back = cp.to_v3_script(spec.parse_scene(stored), report=report)
        self.assertEqual(spec.canonical_json(back), spec.canonical_json(src))
        self.assertEqual(report, [])
        self.assertEqual(im.V3_SCRIPT_DROPPED_KEYS, ())

    def test_round_trip_with_promoted_fields(self):
        src = _load(SCRIPT)
        doc = im.from_v3_script(src, prop_fields=("fan",), flag_fields=("gust",))
        self.assertEqual(spec.check(doc), [])
        n_prop = sum("fan" in ln for ln in src["lines"])
        self.assertEqual(len(doc["tracks"]["props"]), n_prop)
        self.assertEqual(len([e for e in doc["tracks"]["events"] if e["type"] == "gust"]), 2)
        self.assertFalse(any("fan" in (ln.get("x_legacy") or {}) for ln in doc["lines"]))
        self.assertEqual(spec.canonical_json(cp.to_v3_script(doc)), spec.canonical_json(src))

    def test_mapping_shape(self):
        doc = im.from_v3_script(_load(SCRIPT))
        first = doc["lines"][0]
        self.assertEqual(first["segment"], 1)
        self.assertNotIn("gesture", first)
        g = doc["tracks"]["gestures"][0]
        self.assertEqual((g["actor"], g["at"]), (first["speaker"], f"{first['id']}.start"))
        self.assertEqual(doc["tracks"]["camera"]["locks"][0], {"at": f"{first['id']}.start", "camera": "wide",
                                                               "shot": "ext_wide"})
        self.assertTrue(any(s.get("mode") == "under" for s in doc["tracks"]["sfx"]))
        self.assertTrue(any(ln.get("caption") for ln in doc["lines"]))
        self.assertTrue(any(ln.get("gain") == 0.3 for ln in doc["lines"]))
        self.assertIn("fan", [p["id"] for p in doc["props"]])           # look_at target declared as prop
        cast = {c["id"]: c for c in doc["cast"]}
        self.assertTrue(all(isinstance(c["voice"], dict) and c["voice"].get("prompt") for c in cast.values()))

    def test_unrepresentable_entries_are_reported(self):
        doc = im.from_v3_script(_load(SCRIPT))
        lid = doc["lines"][0]["id"]
        doc["tracks"]["gestures"].append({"actor": doc["lines"][0]["speaker"], "at": f"{lid}.start+0.4",
                                          "gesture": "shrug"})
        doc["tracks"]["motion"] = [{"actor": doc["lines"][0]["speaker"], "at": 1.0, "pose": "arms_up"}]
        report: list = []
        cp.to_v3_script(doc, report=report)
        paths = {(i["code"], i["path"]) for i in report}
        n = len(doc["tracks"]["gestures"]) - 1
        self.assertIn(("W_V3_UNREPRESENTABLE", f"/tracks/gestures/{n}"), paths)
        self.assertIn(("W_V3_UNREPRESENTABLE", "/tracks/motion/0"), paths)
        for i in report:
            Issue.model_validate(i)


class TestV3Timeline(unittest.TestCase):
    def test_scene_validates_with_zero_errors(self):
        doc = im.from_v3_timeline(TIMELINE, show="demo_show")
        self.assertEqual(_errors(spec.check(doc)), [])
        self.assertEqual(spec.check(doc), [])
        scene = spec.parse_scene(doc)
        self.assertEqual(len(scene.lines), len(_load(TIMELINE)["lines"]))
        self.assertTrue(all(ln.timing is not None for ln in scene.lines))

    def test_render_doc_is_superset_of_timeline_v3(self):
        tl = _load(TIMELINE)
        scene = spec.parse_scene(im.from_v3_timeline(tl))
        doc = cp.to_render_doc(scene, cp.resolved_from_timeline(tl))
        for k, v in tl.items():
            if k in ("lines", "events", "schema_version"):
                continue
            self.assertEqual(doc.get(k), v, k)
        self.assertEqual(len(doc["lines"]), len(tl["lines"]))
        for a, b in zip(tl["lines"], doc["lines"]):
            for k, v in a.items():
                self.assertEqual(b.get(k), v, f"{a['id']}.{k}")
        have = {spec.canonical_json(e) for e in doc["events"]}
        missing = [e for e in tl["events"] if spec.canonical_json(e) not in have]
        self.assertEqual(missing, [])
        self.assertEqual(len(doc["events"]), len(tl["events"]))

    def test_render_doc_from_scene_timing_alone(self):
        scene = spec.parse_scene(im.from_v3_timeline(TIMELINE))
        doc = cp.to_render_doc(scene)
        self.assertEqual(doc["lines"][0]["start"], _load(TIMELINE)["lines"][0]["start"])


class TestReplayProgram(unittest.TestCase):
    def test_wrap_is_lossless(self):
        prog = _load(PROGRAM)
        doc = im.from_replay_program(PROGRAM)
        self.assertEqual(spec.check(doc), [])
        self.assertEqual(cp.to_replay_program(doc), prog)
        self.assertEqual(doc["show"], prog["show"])
        self.assertEqual([c["id"] for c in doc["cast"]], ["bo", "cy"])

    def test_reference_mode(self):
        doc = im.from_replay_program(ROOT / "shows" / "demo_sports" / "segments" / "replay_demo" / "program.json",
                                     embed=False)
        self.assertEqual(doc["tracks"]["replay"][0]["program"], "shows/demo_sports/segments/replay_demo/program.json")
        self.assertEqual(cp.to_replay_program(doc)["events"][0]["id"], "tc1")


class TestIssues(unittest.TestCase):
    def _bad(self):
        doc = copy.deepcopy(_load(SCENE_MIN))
        doc["tracks"]["gestures"][1]["gestrue"] = "nod"
        doc["captions"]["mode"] = "spken"
        doc["tracks"]["sfx"][0]["at"] = "punch-0.2"
        doc["lines"][0]["id"] = "L-1"
        del doc["lines"][1]["text"]
        return doc

    def test_schema_issues_have_pointers_codes_and_fixes(self):
        issues = spec.schema_issues(self._bad())
        by_path = {i["path"]: i for i in issues}
        typo = by_path["/tracks/gestures/1/gestrue"]
        self.assertEqual(typo["code"], "E_SCHEMA_UNKNOWN_FIELD")
        self.assertEqual(typo["did_you_mean"], ["gesture"])
        # 'gesture' is already set on this entry: a JSON Patch 'move' would overwrite it, so the fix only
        # removes the stray key and is not auto-fixable (review finding; see test_review_fixes.py)
        self.assertEqual(typo["fix"], [{"op": "remove", "path": "/tracks/gestures/1/gestrue"}])
        self.assertFalse(typo["auto_fixable"])
        self.assertEqual(by_path["/captions/mode"]["fix"][0]["value"], "spoken")
        self.assertTrue(by_path["/captions/mode"]["auto_fixable"])
        self.assertEqual(by_path["/tracks/sfx/0/at"]["code"], "E_TIME_REF")
        self.assertEqual(by_path["/lines/0/id"]["code"], "E_SCHEMA_ID")
        self.assertEqual(by_path["/lines/1/text"]["code"], "E_SCHEMA_MISSING")
        for i in issues:
            Issue.model_validate(i)
        jsonschema.Draft202012Validator(spec.json_schema("issue")).validate(issues[0])

    def test_load_scene_raises_spec_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text(json.dumps(self._bad()), encoding="utf-8")
            with self.assertRaises(spec.SpecError) as cm:
                spec.load_scene(p)
            self.assertGreaterEqual(len(cm.exception.issues), 5)
            p.write_text("{nope", encoding="utf-8")
            with self.assertRaises(spec.SpecError) as cm:
                spec.load_scene(p)
            self.assertEqual(cm.exception.issues[0]["code"], "E_JSON")

    def test_consistency_issues(self):
        doc = copy.deepcopy(_load(SCENE_MIN))
        doc["lines"][2]["speaker"] = "boo"
        doc["lines"].append(dict(doc["lines"][0]))
        doc["tracks"]["gestures"][1]["at"] = "L9.start"
        doc["tracks"]["sfx"][0]["at"] = "marker:puncj"
        doc["markers"]["loop_a"] = {"at": "marker:loop_b"}
        doc["markers"]["loop_b"] = {"at": "marker:loop_a"}
        doc["tracks"]["gaze"][1]["actor"] = "cyy"
        issues = spec.check(doc)
        got = {(i["code"], i["path"]) for i in issues}
        self.assertIn(("E_UNKNOWN_SPEAKER", "/lines/2/speaker"), got)
        self.assertIn(("E_DUPLICATE_ID", "/lines/3/id"), got)
        self.assertIn(("E_UNKNOWN_LINE", "/tracks/gestures/1/at"), got)
        self.assertIn(("E_TIME_REF_UNRESOLVED", "/tracks/sfx/0/at"), got)
        self.assertIn(("E_MARKER_CYCLE", "/markers/loop_a/at"), got)
        self.assertIn(("E_UNKNOWN_ACTOR", "/tracks/gaze/1/actor"), got)
        spk = next(i for i in issues if i["code"] == "E_UNKNOWN_SPEAKER")
        self.assertEqual(spk["fix"], [{"op": "replace", "path": "/lines/2/speaker", "value": "bo"}])
        marker = next(i for i in issues if i["path"] == "/tracks/sfx/0/at")
        self.assertEqual(marker["did_you_mean"][0], "punch")

    def test_cli_check_exit_codes(self):
        ok = subprocess.run([sys.executable, "-m", "starforge.spec", "check", str(SCENE_MIN)], cwd=ROOT,
                            capture_output=True, text=True, timeout=120)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout), {"ok": True, "issues": []})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text(json.dumps(self._bad()), encoding="utf-8")
            bad = subprocess.run([sys.executable, "-m", "starforge.spec", "check", str(p)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(bad.returncode, 2)
        self.assertFalse(json.loads(bad.stdout)["ok"])


class TestSidecarModels(unittest.TestCase):
    def test_visemes(self):
        v = {"schema": "starforge.visemes/1", "line_id": "L3", "wav_sha256": "a" * 64, "backend": "rhubarb-x",
             "frames_fps": 24, "channels": ["aa", "ih", "ou", "ee", "oh"], "weights": [[0, 0.2, 0, 0, 0]] * 3,
             "cues": [{"start": 0.0, "end": 0.12, "shape": "B"}]}
        Visemes.model_validate(v)
        jsonschema.Draft202012Validator(spec.json_schema("visemes")).validate(v)
        bad = dict(v, weights=[[0, 0.2]])
        issues = spec.schema_issues(bad, model=Visemes)
        self.assertEqual(issues[0]["code"], "E_SCHEMA_SHAPE")

    def test_avatar_sidecar_keeps_native_names_and_fingers_separate(self):
        a = {"schema": "starforge.avatar/1", "vrm": "shared_assets/avatars/vrm/x.vrm", "vrm_sha256": "b" * 64,
             "vrm_version": "0.x", "licence": "CC0", "commercial_ok": True, "fingers": True,
             "motion_schema_joints": 21, "native_expressions": {"joy": {"binds": 2}, "a": {"binds": 1}},
             "canonical_map": {"joy": "happy", "a": "aa"}, "missing_expressions": ["surprised"],
             "spring_groups": [{"name": "hair", "joints": 12}]}
        m = AvatarSidecar.model_validate(a)
        self.assertEqual(m.status, "candidate")
        jsonschema.Draft202012Validator(spec.json_schema("avatar")).validate(a)


if __name__ == "__main__":
    unittest.main()
