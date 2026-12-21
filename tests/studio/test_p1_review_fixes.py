"""Regression tests for the review of the planner / QA / validator / AI front doors.

Each test names the review finding it pins. The registry is hermetic (no live renderer export or show
vocab layer); tests that need renderer support data pass the committed fixture vocab explicitly.
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

from starforge.project import ROOT

import jsonschema  # noqa: E402

from starforge import api, mcp_server, qa  # noqa: E402
from starforge.plan import PlanError, load_rules, plan_performance  # noqa: E402
from starforge.plan import performance as perf  # noqa: E402
from starforge.registry import describe  # noqa: E402
from starforge.spec.importers import from_v3_timeline  # noqa: E402

FIX = ROOT / "fixtures"
TIMELINE = FIX / "timeline_v3.json"
SCENE_MIN = FIX / "scene_min.json"
TMP_ROOT = ROOT / "output" / ".starforge" / "tests"


def pilot() -> dict:
    doc = from_v3_timeline(TIMELINE)
    known = {g["id"] for g in describe()["gestures"]}
    doc["tracks"]["gestures"] = [g for g in doc["tracks"]["gestures"] if g["gesture"] in known]
    return doc


def gate(doc: dict, gid: str) -> dict:
    return next(g for g in doc["gates"] if g["id"] == gid)


class PlanThenQaAgreeTests(unittest.TestCase):
    """Review: default plan_performance output always tripped run_qa performance.density."""

    @classmethod
    def setUpClass(cls):
        cls.scene = pilot()

    def test_every_density_passes_the_density_gate(self):
        for density in ("normal", "low", "high", 3):
            res = plan_performance(self.scene, seed=0, density=density, apply=True)
            g = gate(qa.run(res["scene"], gates=["performance.density"]), "performance.density")
            self.assertEqual(g["status"], "pass", (density, g["message"]))
            ceiling = load_rules()["beats"]["max_per_min"]
            for sp, st in res["stats"]["speakers"].items():
                self.assertLessEqual(st["gestures_per_min"], ceiling, (density, sp))
                # the planner's own count and the gate's count are the same definition
                self.assertEqual(st["gestures_in_speech"], g["measured"]["speakers"][sp]["gestures"], (density, sp))

    def test_default_plan_still_meets_one_gesture_per_6s(self):
        res = plan_performance(self.scene, seed=0)
        for sp, st in res["stats"]["speakers"].items():
            self.assertTrue(st["met"], (sp, st))
            self.assertLessEqual(st["max_speech_gap_s"], 6.0 + 1e-3)

    def test_authored_gestures_over_the_ceiling_are_reported_not_removed(self):
        doc = copy.deepcopy(self.scene)
        line = max(doc["lines"], key=lambda ln: ln["timing"]["duration"])
        n = int(line["timing"]["duration"] / 1.3)
        doc["tracks"]["gestures"] += [{"actor": line["speaker"], "at": f"{line['id']}.start+{1.3 * k:.2f}",
                                       "gesture": "point", "hold": 0.5} for k in range(n)]
        res = plan_performance(doc, seed=0, apply=True)
        kept = [e for e in res["scene"]["tracks"]["gestures"] if not e.get("auto")]
        self.assertEqual(kept, doc["tracks"]["gestures"])

    def test_auto_nods_do_not_hide_dead_air(self):
        """Review: after planning, listener nods (auto) excused real silence."""
        doc = copy.deepcopy(self.scene)
        for k in ("gestures", "sfx", "events"):
            doc["tracks"].pop(k, None)
        doc["tracks"]["camera"] = {}
        for ln in doc["lines"][10:]:
            ln["timing"]["start"] = round(ln["timing"]["start"] + 3.0, 3)
        before = gate(qa.run(doc, gates=["timing.dead_air"]), "timing.dead_air")
        self.assertEqual(before["status"], "warn")
        res = plan_performance(doc, seed=0, apply=True)
        after = gate(qa.run(res["scene"], gates=["timing.dead_air"]), "timing.dead_air")
        self.assertEqual(after["status"], "warn", after["message"])
        self.assertEqual(len(after["measured"]["gaps"]), len(before["measured"]["gaps"]))
        self.assertGreater(after["measured"]["auto_beats_ignored"], 0)
        # resolved timing: no pause_before patch that could never clear the warning
        self.assertTrue(all(i.get("fix") is None for i in after["issues"]))


class RulesValidationTests(unittest.TestCase):
    """Review: rules overrides crashed (E_INTERNAL / traceback) or produced runaway output silently."""

    def setUp(self):
        self.doc = json.loads(SCENE_MIN.read_text(encoding="utf-8"))

    def bad(self, rules) -> dict:
        with self.assertRaises(PlanError) as cm:
            plan_performance(self.doc, rules=rules)
        self.assertEqual(cm.exception.code, "E_PLAN_RULES_INVALID")
        return cm.exception.issue

    def test_types_ranges_and_pointers(self):
        cases = [({"nods": {"probability": "x"}}, "/rules/nods/probability"),
                 ({"nods": {"probability": 1.5}}, "/rules/nods/probability"),
                 ({"beats": {"gestures": ["wave"]}}, "/rules/beats/gestures"),
                 ({"blinks": {"interval_s": 3}}, "/rules/blinks/interval_s"),
                 ({"blinks": {"interval_s": [0, 0]}}, "/rules/blinks/interval_s/0"),
                 ({"blinks": {"interval_s": [-1, 2]}}, "/rules/blinks/interval_s/0"),
                 ({"blinks": {"interval_s": [6, 2]}}, "/rules/blinks/interval_s"),
                 ({"spacing": {"min_same_actor_s": "x"}}, "/rules/spacing/min_same_actor_s"),
                 ({"spacing": {"min_same_acter_s": 1}}, "/rules/spacing/min_same_acter_s")]
        defaults = load_rules()
        for rules, ptr in cases:
            iss = self.bad(rules)
            self.assertEqual(iss["path"], ptr, rules)
            self.assertEqual(iss["severity"], "error")
            self.assertIn("performance_rules", iss["message"])
            self.assertTrue(iss.get("fix"), rules)
            op = iss["fix"][0]
            self.assertEqual(op["path"], ptr)
            if op["op"] == "replace":   # the fix restores the default value
                node = defaults
                for part in ptr.split("/")[2:]:
                    node = node[int(part)] if isinstance(node, list) else node[part]
                self.assertEqual(op["value"], node)

    def test_front_doors_never_crash(self):
        r = api.plan_performance(path="fixtures/scene_min.json", rules={"nods": {"probability": "x"}})
        self.assertEqual((r["ok"], r["code"]), (False, "E_PLAN_RULES_INVALID"))
        self.assertEqual(r["issues"][0]["path"], "/rules/nods/probability")
        out = api.call_tool("plan_performance", {"path": "fixtures/scene_min.json",
                                                 "rules": {"beats": {"gestures": ["wave_hnd"]}}})
        self.assertEqual(out["code"], "E_PLAN_RULES_INVALID")
        proc = subprocess.run([sys.executable, "-m", "starforge", "plan_performance",
                               "fixtures/scene_min.json", "--rules", '{"nods":{"probability":"x"}}',
                               "--json"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["code"], "E_PLAN_RULES_INVALID")

    def test_schema_published_and_defaults_valid(self):
        r = api.get_schema("performance_rules")
        self.assertTrue(r["ok"], r)
        jsonschema.Draft202012Validator.check_schema(r["schema"])
        jsonschema.validate(load_rules(), r["schema"])
        self.assertIn("get_schema name=performance_rules",
                      api.TOOLS["plan_performance"]["input_schema"]["properties"]["rules"]["description"])

    def test_valid_partial_overrides_still_work(self):
        res = plan_performance(self.doc, rules={"beats": {"gestures": {"default": {"lean_in": 3, "point": 1}}},
                                                "nods": {"probability": 0.5}})
        self.assertTrue(res["proposed"])


class TimingWarningTests(unittest.TestCase):
    def test_no_lines_no_estimate_warning_and_no_cue_table_advice(self):
        """Review: W_PLAN_TIMING_ESTIMATED told callers to pass cue_table (not a tool argument), even with no lines."""
        res = plan_performance({"schema": "starforge.scene/1", "id": "empty", "cast": [], "lines": []})
        codes = {i["code"] for i in res["issues"]}
        self.assertIn("W_PLAN_NO_LINES", codes)
        self.assertNotIn("W_PLAN_TIMING_ESTIMATED", codes)
        res = plan_performance(json.loads(SCENE_MIN.read_text(encoding="utf-8")))
        msg = next(i["message"] for i in res["issues"] if i["code"] == "W_PLAN_TIMING_ESTIMATED")
        self.assertNotIn("cue_table", msg)
        self.assertNotIn("cue_table", json.dumps(api.TOOLS["plan_performance"]))


class BackendTests(unittest.TestCase):
    """Review: most proposed gestures were invisible in the only renderer; no way to restrict the plan."""

    @classmethod
    def setUpClass(cls):
        cls.reg = describe(studio_vocab=FIX / "registry" / "studio_vocab.json")
        cls.backend = "studio_blender"
        cls.status = {g["id"]: (g.get("backends") or {}).get(cls.backend) for g in cls.reg["gestures"]}

    def test_backend_limits_vocabulary_and_reports_renderable_density(self):
        res = plan_performance(pilot(), seed=0, registry=self.reg, backend=self.backend)
        names = {p["entry"]["gesture"] for p in res["proposed"] if p["track"] == "gestures"}
        self.assertTrue(names)
        self.assertTrue(all(self.status.get(n) in ("implemented", "partial") for n in names), names)
        self.assertIn("I_PLAN_BACKEND_FILTERED", {i["code"] for i in res["issues"]})
        for st in res["stats"]["speakers"].values():
            self.assertEqual(st["renderable"]["backend"], self.backend)
        plain = plan_performance(pilot(), seed=0, registry=self.reg)
        self.assertTrue({p["entry"]["gesture"] for p in plain["proposed"] if p["track"] == "gestures"} - names)

    def test_unknown_backend_is_a_bad_argument_with_did_you_mean(self):
        with self.assertRaises(PlanError) as cm:
            plan_performance(pilot(), registry=self.reg, backend="studio_blendr")
        self.assertEqual(cm.exception.code, "E_BAD_ARGUMENT")
        self.assertEqual(cm.exception.issue["did_you_mean"], [self.backend])
        self.assertIn("backend", api.TOOLS["plan_performance"]["input_schema"]["properties"])


class TypedPathSuggestionTests(unittest.TestCase):
    """Review: E_FILE_NOT_FOUND suggested unrelated files (a .txt as assembled, a meta.json as visemes)."""

    @classmethod
    def setUpClass(cls):
        cls.d = TMP_ROOT / f"paths_{uuid.uuid4().hex[:8]}"
        cls.d.mkdir(parents=True)
        (cls.d / "mixx.txt").write_text("not audio", encoding="utf-8")
        (cls.d / "mix.wav").write_bytes(b"RIFF")
        (cls.d / "t1.json").write_text(json.dumps({"schema": "starforge.other/1"}), encoding="utf-8")
        (cls.d / "t1_vis.json").write_text(json.dumps({"schema": "starforge.visemes/1"}), encoding="utf-8")
        cls.rel = cls.d.relative_to(ROOT).as_posix()
        cls.scene = {"schema": "starforge.scene/1", "id": "x"}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_suggestions_have_the_right_type(self):
        r = api.run_qa(self.scene, mix=f"{self.rel}/mixx.wav")
        self.assertEqual(r["code"], "E_FILE_NOT_FOUND")
        self.assertEqual(r["issues"][0]["did_you_mean"][0], f"{self.rel}/mix.wav")
        self.assertFalse(any(d.endswith(".txt") for d in r["issues"][0]["did_you_mean"]))
        r = api.run_qa(self.scene, assembled=f"{self.rel}/mixx.mp4")
        self.assertFalse(any(d.endswith(".txt") for d in (r["issues"][0].get("did_you_mean") or [])))
        r = api.run_qa(self.scene, visemes={"t1": f"{self.rel}/t1x.json"})
        dym = r["issues"][0].get("did_you_mean") or []
        self.assertNotIn(f"{self.rel}/t1.json", dym)          # a JSON file, but not starforge.visemes/1
        self.assertIn(f"{self.rel}/t1_vis.json", dym)
        r = api.plan_performance(path=f"{self.rel}/t1x.json")
        self.assertIsNone(r["issues"][0].get("fix"))             # no scene file nearby: no bogus fix


class ImportSceneTests(unittest.TestCase):
    """Review: an MCP-only agent could not turn the pilot timeline into a scene."""

    def test_import_timeline_api_cli_mcp(self):
        rel = TIMELINE.relative_to(ROOT).as_posix()
        r = api.import_scene(rel, detail="summary")
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual((r["kind"], r["timing"], r["lines"]), ("v3_timeline", "audio", 63))
        self.assertNotIn("scene", r)
        self.assertIn("import_scene", {t["name"] for t in mcp_server.tool_list()})
        self.assertEqual({t["id"]: t for t in describe(section="tools")["tools"]}["import_scene"]["status"],
                         "implemented")
        d = TMP_ROOT / f"import_{uuid.uuid4().hex[:8]}"
        try:
            out = (d / "pilot_scene.json").relative_to(ROOT).as_posix()
            w = api.call_tool("import_scene", {"src": rel, "out": out, "agent_id": "test:import"})
            self.assertTrue(w["ok"], w.get("message"))
            saved = json.loads((ROOT / out).read_text(encoding="utf-8"))
            self.assertEqual(saved["provenance"]["last_editor"], "test:import")
            planned = api.plan_performance(path=out, detail="summary")
            self.assertTrue(planned["ok"])
            self.assertEqual(planned["stats"]["timing"], "lines.timing")
            again = api.import_scene(rel, out)
            self.assertEqual(again["code"], "E_EXISTS")
            proc = subprocess.run([sys.executable, "-m", "starforge", "import", rel, "--summary", "--json"], cwd=ROOT,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["kind"], "v3_timeline")
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(api.import_scene(rel, "shows/x.json")["code"], "E_PATH_PROTECTED")
        self.assertEqual(api.import_scene(rel, kind="timeline")["issues"][0]["did_you_mean"], ["v3_timeline"])


class RegistryShowScopeTests(unittest.TestCase):
    def test_show_tagged_renderer_gesture_hidden_without_a_show(self):
        """Review: a renderer gesture tagged for one show must not appear in show-less describe()."""
        fixture = FIX / "registry" / "studio_vocab.json"
        ids = {g["id"] for g in describe(studio_vocab=fixture)["gestures"]}
        self.assertNotIn("grab_dial", ids)
        shows = [s["id"] for s in describe(section="shows")["shows"]]
        tagged = json.loads(fixture.read_text(encoding="utf-8"))["gestures"]["grab_dial"]["show"]
        if tagged in shows:
            ids = {g["id"] for g in describe(show=tagged, studio_vocab=fixture)["gestures"]}
            self.assertIn("grab_dial", ids)


if __name__ == "__main__":
    unittest.main()
