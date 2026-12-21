"""Tests for the auto-performance planner (starforge.plan.performance) and its api / CLI / MCP doors.

Uses a whole episode's timings: fixtures/timeline_v3.json imported with
starforge.spec.importers.from_v3_timeline (63 lines, 308 s, every line with an authored gesture,
gaze and expression).
"""
from __future__ import annotations

import copy
import io
import json
import re
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

from starforge.project import ENGINE, ROOT

from starforge import api, mcp_server  # noqa: E402
from starforge.plan import KINDS, RULES_PATH, PlanError, plan_performance, propose_performance  # noqa: E402
from starforge.plan import performance as perf  # noqa: E402
from starforge.registry import describe  # noqa: E402
from starforge.spec import parse_scene  # noqa: E402
from starforge.spec import timeref as tr  # noqa: E402
from starforge.spec.importers import from_v3_timeline  # noqa: E402
from starforge.validate import validate_scene  # noqa: E402

FIX = ROOT / "fixtures"
TIMELINE = FIX / "timeline_v3.json"
SCENE_MIN = FIX / "scene_min.json"
TMP_ROOT = ROOT / "output" / ".starforge" / "tests"


def pilot(clean: bool = True) -> dict:
    """The pilot scene; clean=True drops the authored gestures the generic registry does not know."""
    doc = from_v3_timeline(TIMELINE)
    if clean:
        known = {g["id"] for g in describe()["gestures"]}
        doc["tracks"]["gestures"] = [g for g in doc["tracks"]["gestures"] if g["gesture"] in known]
    return doc


def resolved(doc: dict, track: str, key: str = "at") -> list[tuple[dict, float]]:
    table = tr.cue_table_from_lines(doc["lines"])
    out = []
    for e in doc.get("tracks", {}).get(track, []):
        out.append((e, tr.resolve(e[key], table, doc.get("markers") or {})))
    return out


def errors(issues) -> list:
    return [i for i in issues if (i["severity"] if isinstance(i, dict) else i.severity) == "error"]


class PilotPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = pilot()
        cls.original = copy.deepcopy(cls.scene)
        cls.res = plan_performance(cls.scene, seed=0, apply=True)
        cls.patched = cls.res["scene"]

    def test_input_not_mutated(self):
        self.assertEqual(self.scene, self.original)

    def test_every_entry_is_auto_and_registry_named(self):
        caps = describe()
        gestures = {g["id"] for g in caps["gestures"]}
        expressions = {e["id"] for e in caps["expressions"]}
        cast = {c["id"] for c in self.scene["cast"]}
        self.assertGreater(len(self.res["proposed"]), 100)
        for p in self.res["proposed"]:
            e = p["entry"]
            self.assertIs(e["auto"], True)
            self.assertIn(p["track"], ("gestures", "gaze", "expressions"))
            self.assertIn(e["actor"], cast)
            if p["track"] == "gestures":
                self.assertIn(e["gesture"], gestures)
            if p["track"] == "expressions":
                self.assertIn(e["expression"], expressions)
            for k in ("at", "from", "to"):
                if k in e:
                    self.assertTrue(tr.is_valid(e[k]), e[k])
        kinds = self.res["stats"]["by_kind"]
        for k in ("beat", "nod", "head_tilt", "listener_gaze", "blink"):
            self.assertGreater(kinds.get(k, 0), 0, k)

    def test_patched_scene_validates_clean(self):
        self.assertEqual(errors(validate_scene(self.original)), [])
        parse_scene(self.patched)                       # pydantic model accepts 'auto'
        self.assertEqual(errors(validate_scene(self.patched)), [])
        self.assertEqual(self.res["stats"]["validation"]["new_entry_errors"], 0)
        self.assertFalse([i for i in self.res["issues"] if i["severity"] == "error"])

    def test_authored_entries_untouched(self):
        for track in ("gestures", "gaze", "expressions"):
            kept = [e for e in self.patched["tracks"][track] if not e.get("auto")]
            self.assertEqual(kept, self.original["tracks"][track], track)
        for k in self.original:
            if k != "tracks":
                self.assertEqual(self.patched[k], self.original[k], k)

    def test_density_at_least_one_gesture_per_6s_per_speaker(self):
        speakers = self.res["stats"]["speakers"]
        self.assertEqual(set(speakers), {ln["speaker"] for ln in self.scene["lines"]})
        for s, v in speakers.items():
            self.assertGreaterEqual(v["gestures_per_6s"], 1.0, s)
            self.assertLessEqual(v["max_speech_gap_s"], 6.0 + 1e-3, s)
            self.assertTrue(v["met"], s)
        self.assertFalse([i for i in self.res["issues"] if i["code"] == "W_PLAN_DENSITY_UNMET"])

    def test_no_overlaps_and_spacing(self):
        hold_default = perf.load_rules()["locked"]["default_hold_s"]
        gs = [(e["actor"], t, e.get("hold", hold_default), bool(e.get("auto")))
              for e, t in resolved(self.patched, "gestures")]
        locked = [g for g in gs if not g[3]]
        for a, t, h, auto in gs:
            if not auto:
                continue
            for b, t2, h2, auto2 in gs:
                if (b, t2) == (a, t) and auto2:
                    continue
                if b == a:   # same actor: 1.2 s apart and windows disjoint
                    self.assertGreaterEqual(abs(t - t2), 1.2 - 1e-3, (a, t, t2))
                    self.assertFalse(t < t2 + h2 - 1e-6 and t2 < t + h - 1e-6, (a, t, t2))
            for b, t2, h2, _ in locked:  # never during anyone's locked gesture
                self.assertFalse(t < t2 + h2 - 1e-6 and t2 < t + h - 1e-6, (a, t, b, t2))
        self.assertFalse([i for i in validate_scene(self.patched) if i.code == "W_GESTURE_OVERLAP"
                          and int(i.path.split("/")[3]) >= len(self.original["tracks"]["gestures"])])

    def test_listener_gaze_targets_the_speaker_and_respects_overrides(self):
        by_id = {ln["id"]: ln for ln in self.scene["lines"]}
        table = tr.cue_table_from_lines(self.scene["lines"])
        windows: dict = {}
        for e, t in resolved(self.original, "gaze"):
            own = [ln for ln in self.scene["lines"] if ln["speaker"] == e["actor"]
                   and table[ln["id"]]["start"] - 1e-6 <= t <= table[ln["id"]]["end"]]
            end = max([t + 2.0] + [table[ln["id"]]["end"] for ln in own])
            windows.setdefault(e["actor"], []).append((t, end))
        n = 0
        for p in self.res["proposed"]:
            if p["kind"] != "listener_gaze":
                continue
            n += 1
            spk = by_id[p["line"]]["speaker"]
            self.assertEqual(p["entry"]["target"], spk)
            self.assertNotEqual(p["entry"]["actor"], spk)
            for a, b in windows.get(p["entry"]["actor"], ()):
                self.assertFalse(a + 1e-6 < p["t"] < b - 1e-6, (p, a, b))
        self.assertGreater(n, 50)
        # every line here has an authored speaker gaze, so no speaker gaze is proposed
        self.assertEqual(self.res["stats"]["by_kind"].get("speaker_gaze", 0), 0)

    def test_head_tilt_on_questions_and_nods_on_listeners(self):
        q_lines = {ln["id"] for ln in self.scene["lines"] if "?" in ln["text"]}
        tilts = [p for p in self.res["proposed"] if p["kind"] == "head_tilt"]
        self.assertTrue(tilts)
        by_id = {ln["id"]: ln for ln in self.scene["lines"]}
        for p in tilts:
            self.assertIn(p["line"], q_lines)
            self.assertEqual(p["entry"]["actor"], by_id[p["line"]]["speaker"])
        for p in self.res["proposed"]:
            if p["kind"] == "nod":
                self.assertNotEqual(p["entry"]["actor"], by_id[p["line"]]["speaker"])

    def test_blinks_seeded_intervals(self):
        rules = perf.load_rules()["blinks"]
        lo, hi = rules["interval_s"]
        per_actor: dict = {}
        for e, t in resolved(self.patched, "expressions", "from"):
            if e.get("auto"):
                per_actor.setdefault(e["actor"], []).append(t)
        self.assertEqual(set(per_actor), {c["id"] for c in self.scene["cast"]})
        for a, ts in per_actor.items():
            gaps = [b - a_ for a_, b in zip(ts, ts[1:])]
            self.assertGreaterEqual(min(gaps), lo - 1e-3, a)
            self.assertLessEqual(max(gaps), hi + 1e-3, a)       # no visemes here, so no peak shifts
            rate = self.res["stats"]["blinks_per_min"][a]
            self.assertTrue(8 <= rate <= 25, (a, rate))

    def test_patch_reproduces_apply(self):
        from starforge.validate import apply_patch
        self.assertEqual(apply_patch(self.scene, self.res["patch"]), self.patched)


class DeterminismAndReplanTests(unittest.TestCase):
    def test_same_seed_same_plan_other_seed_differs(self):
        doc = pilot()
        a = propose_performance(doc, seed=7)
        b = propose_performance(copy.deepcopy(doc), seed=7)
        c = propose_performance(doc, seed=8)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertNotEqual(json.dumps(a, sort_keys=True), json.dumps(c, sort_keys=True))

    def test_deterministic_across_processes(self):
        code = ("import json,sys; sys.path.insert(0, '.'); from starforge.spec.importers import from_v3_timeline; "
                "from starforge.plan import propose_performance; "
                "d = from_v3_timeline('fixtures/timeline_v3.json'); "
                "print(json.dumps(propose_performance(d, seed=3), sort_keys=True))")
        outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                               timeout=120).stdout for _ in range(2)]
        self.assertTrue(outs[0].strip())
        self.assertEqual(outs[0], outs[1])

    def test_replan_replaces_only_auto_entries(self):
        doc = pilot()
        first = plan_performance(doc, seed=1, apply=True)
        again = plan_performance(first["scene"], seed=1, apply=True)
        self.assertEqual(again["stats"]["replaced_auto"], len(first["proposed"]))
        self.assertIn("I_PLAN_AUTO_REPLACED", {i["code"] for i in again["issues"]})
        self.assertEqual(again["proposed"], first["proposed"])
        self.assertEqual(again["scene"], first["scene"])
        kept = plan_performance(first["scene"], seed=1, replace_auto=False, validate=False)
        self.assertEqual(kept["stats"]["replaced_auto"], 0)
        self.assertFalse([op for op in kept["patch"] if op["op"] == "remove"])

    def test_density_scales(self):
        doc = pilot()
        low = plan_performance(doc, density="low", validate=False)["stats"]["by_kind"]
        high = plan_performance(doc, density="high", validate=False)["stats"]["by_kind"]
        self.assertLess(low["beat"], high["beat"])
        with self.assertRaises(PlanError) as cm:
            plan_performance(doc, density="hgh")
        self.assertEqual(cm.exception.issue["did_you_mean"], ["high"])
        with self.assertRaises(PlanError):
            plan_performance(doc, density=0)


class InputsAndRulesTests(unittest.TestCase):
    def test_locked_gesture_wins_for_every_actor(self):
        doc = pilot()
        line = next(ln for ln in doc["lines"] if ln["timing"]["duration"] > 6)
        listener = next(c["id"] for c in doc["cast"] if c["id"] != line["speaker"])
        doc["tracks"]["gestures"].append({"actor": listener, "at": f"{line['id']}.start+2", "gesture": "shrug",
                                          "hold": 2.5})
        t0 = line["timing"]["start"] + 2
        res = plan_performance(doc, seed=0)
        for p in res["proposed"]:
            if p["track"] == "gestures":
                h = p["entry"]["hold"]
                self.assertFalse(p["t"] < t0 + 2.5 - 1e-6 and t0 < p["t"] + h - 1e-6, p)

    def test_viseme_peaks_push_blinks_and_words_drive_beats(self):
        doc = pilot()
        spk = doc["lines"][0]["speaker"]
        vis = {}
        for ln in doc["lines"]:
            if ln["speaker"] == spk:
                n = int(ln["timing"]["duration"] * 24) + 1
                vis[ln["id"]] = {"schema": "starforge.visemes/1", "line_id": ln["id"], "wav_sha256": "0" * 64,
                                 "backend": "test", "frames_fps": 24, "channels": ["aa"],
                                 "weights": [[0.9]] * n}
        first = doc["lines"][0]
        dur = first["timing"]["duration"]
        words = {first["id"]: [{"word": w, "start": round(k * dur / 4, 3), "end": round((k + 1) * dur / 4, 3)}
                               for k, w in enumerate(["Tonight's", "TOPIC", "is", "fans."])]}
        res = plan_performance(doc, visemes=vis, words=words, seed=0)
        self.assertEqual(res["stats"]["words"]["words"], 1)
        self.assertEqual(res["stats"]["visemes_lines"], len(vis))
        table = tr.cue_table_from_lines(doc["lines"])
        spans = [(table[l]["start"], table[l]["end"]) for l in vis]
        for p in res["proposed"]:
            if p["kind"] == "blink" and p["entry"]["actor"] == spk:
                t1 = p["t"] + perf.load_rules()["blinks"]["duration_s"]
                for a, b in spans:
                    self.assertFalse(p["t"] < b - 1e-3 and a < t1 - 1e-3, (p, a, b))
        beats = [p for p in res["proposed"] if p["kind"] == "beat" and p["line"] == first["id"]]
        self.assertTrue(any("TOPIC" in p["reason"] for p in beats), beats)

    def test_unusable_inputs_are_warnings(self):
        doc = pilot()
        res = plan_performance(doc, visemes={"nope": {"schema": "x"}}, words={"L_missing": []}, validate=False)
        codes = [i["code"] for i in res["issues"]]
        self.assertEqual(codes.count("W_PLAN_INPUT_UNUSABLE"), 2)

    def test_unknown_rule_vocab_never_emitted(self):
        doc = pilot()
        res = plan_performance(doc, rules={"beats": {"gestures": {"default": {"jazz_hands": 50}}}}, validate=False)
        iss = [i for i in res["issues"] if i["code"] == "W_PLAN_UNKNOWN_VOCAB"]
        self.assertEqual(iss[0]["path"], "/rules/beats/gestures/default/jazz_hands")
        self.assertNotIn("jazz_hands", json.dumps(res["proposed"]))
        with self.assertRaises(PlanError) as cm:
            plan_performance(doc, rules={"beatz": {}})
        self.assertEqual(cm.exception.issue["did_you_mean"], ["beats"])

    def test_rules_file_names_only_registry_vocabulary(self):
        rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        known = {g["id"] for g in describe()["gestures"]}
        names = [n for m in rules["beats"]["gestures"].values() for n in m]
        names += [rules["nods"]["gesture"], rules["head_tilt"]["gesture"]]
        self.assertEqual(sorted(set(names) - known), [])
        self.assertIn(rules["blinks"]["expression"], {e["id"] for e in describe()["expressions"]})

    def test_speaker_gaze_alternates_or_follows_show_config(self):
        doc = pilot()
        doc["tracks"]["gaze"] = []
        res = plan_performance(doc, include=["speaker_gaze"], validate=False)
        sg = [p for p in res["proposed"] if p["kind"] == "speaker_gaze"]
        self.assertEqual(len(sg), len(doc["lines"]))
        self.assertTrue(all(p["entry"]["target"] != "camera" for p in sg))
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        cfg = TMP_ROOT / f"show_{uuid.uuid4().hex[:8]}.json"
        try:
            cfg.write_text(json.dumps({"performance": {"speaker_gaze": "camera"}}), encoding="utf-8")
            reg = copy.deepcopy(describe())
            reg["shows"] = [{"id": "test_show", "config": cfg.relative_to(ROOT).as_posix()}]
            doc["show"] = "test_show"
            res = plan_performance(doc, include=["speaker_gaze"], registry=reg, validate=False)
            sg = [p for p in res["proposed"] if p["kind"] == "speaker_gaze"]
            self.assertTrue(sg and all(p["entry"]["target"] == "camera" for p in sg))
            self.assertEqual(res["stats"]["speaker_gaze_mode"]["mode"], "camera")
        finally:
            cfg.unlink(missing_ok=True)

    def test_estimated_timing_and_include(self):
        doc = json.loads(SCENE_MIN.read_text(encoding="utf-8"))
        res = plan_performance(doc, include=["blinks"], apply=True)
        self.assertIn("W_PLAN_TIMING_ESTIMATED", {i["code"] for i in res["issues"]})
        self.assertEqual(set(res["stats"]["by_kind"]), {"blink"})
        self.assertEqual(errors(validate_scene(res["scene"])), [])
        with self.assertRaises(PlanError):
            plan_performance(doc, include=["blink"])
        self.assertEqual(set(KINDS), {"beats", "head_tilts", "nods", "listener_gaze", "speaker_gaze", "blinks"})


class FrontDoorTests(unittest.TestCase):
    def test_api_inline_and_path(self):
        r = api.plan_performance(scene=pilot(), apply=True)
        self.assertTrue(r["ok"], r.get("message"))
        self.assertIn("scene", r)
        self.assertEqual(r["counts"]["error"], 0)
        r = api.plan_performance(path="fixtures/scene_min.json", detail="summary")
        self.assertTrue(r["ok"])
        self.assertNotIn("proposed", r)
        self.assertEqual(r["rev"], 0)
        self.assertIn("patch_scene", r["next_step"])
        bad = api.plan_performance(scene={"schema": "starforge.scene/1", "id": "x", "lines": [{"id": "L1"}]})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["code"], "E_SCENE_INVALID")
        self.assertEqual(api.plan_performance(scene={"schema": "other"})["code"], "E_NOT_A_SCENE")

    def test_patch_scene_round_trip(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        d = TMP_ROOT / f"plan_{uuid.uuid4().hex[:8]}"
        d.mkdir()
        try:
            p = d / "scene.json"
            p.write_text(json.dumps(pilot(), indent=1), encoding="utf-8")
            rel = p.relative_to(ROOT).as_posix()
            r = api.plan_performance(path=rel, seed=2)
            w = api.patch_scene(rel, r["patch"], if_rev=r["rev"], agent_id="test:plan")
            self.assertTrue(w["ok"], w.get("message"))
            saved = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(sum(1 for t in ("gestures", "gaze", "expressions") for e in saved["tracks"][t]
                                 if e.get("auto")), len(r["proposed"]))
            again = api.plan_performance(path=rel, seed=2)
            self.assertEqual(again["rev"], 1)
            self.assertEqual(again["stats"]["replaced_auto"], len(r["proposed"]))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_tool_registered_for_mcp_and_describe(self):
        self.assertIn("plan_performance", api.TOOLS)
        self.assertNotIn("plan_performance", api.PLANNED)
        names = {t["name"]: t for t in mcp_server.tool_list()}
        self.assertIn("auto", names["plan_performance"]["description"])
        tools = {t["name"]: t for t in describe(section="tools")["tools"]}
        self.assertEqual(tools["plan_performance"]["status"], "implemented")
        bad = api.call_tool("plan_performance", {"path": "fixtures/scene_min.json", "sed": 1})
        self.assertEqual(bad["issues"][0]["fix"][0]["path"], "/seed")

    def test_mcp_call(self):
        srv = mcp_server.Server()
        srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        out = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "plan_performance", "arguments": {"path": "fixtures/scene_min.json",
                                                      "seed": 4, "density": "high"}}})
        self.assertFalse(out["result"]["isError"])
        body = out["result"]["structuredContent"]
        self.assertTrue(body["ok"])
        self.assertTrue(all(op["value"]["auto"] for op in body["patch"] if op["op"] == "add"))

    def test_cli(self):
        def run(*args):
            r = subprocess.run([sys.executable, "-m", "starforge", "plan_performance", *args], cwd=ROOT,
                               capture_output=True, text=True, timeout=120)
            return r.returncode, r.stdout
        code, out = run("fixtures/scene_min.json", "--summary", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])
        code, out = run("fixtures/scene_min.json", "--density", "hgh", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["issues"][0]["did_you_mean"], ["high"])

    def test_issue_codes_catalogued(self):
        from starforge.validate import catalogue
        cat = catalogue()
        src = "".join(p.read_text(encoding="utf-8") for p in (ENGINE / "plan").glob("performance*.py"))
        found = set(re.findall(r"[\"']([EWI]_[A-Z][A-Z0-9_]+)[\"']", src))
        self.assertTrue(found)
        self.assertEqual(sorted(found - set(cat)), [])

    def test_plan_code_names_no_show_or_presenter(self):
        names = [p["id"] for p in describe(section="presenters")["presenters"]]
        names += [s["id"] for s in describe(section="shows")["shows"]]
        for p in list((ENGINE / "plan").glob("*.py")) + [RULES_PATH]:
            text = p.read_text(encoding="utf-8").lower()
            for n in names:
                self.assertIsNone(re.search(rf"\b{re.escape(n.lower())}\b", text), f"{n!r} in {p.name}")


if __name__ == "__main__":
    unittest.main()
