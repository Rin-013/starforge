"""Validator (Issues + JSON-Patch fixes), api tool surface, CLI and the stdio MCP server.

Files written by these tests go under ``output/.starforge/test_c3/``; each run uses fresh names.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import time
import unittest
import uuid
from pathlib import Path

from starforge.project import ENGINE, ROOT

from starforge import api  # noqa: E402
from starforge.registry import describe  # noqa: E402
from starforge.validate import apply_fixes, catalogue, problems_to_issues, validate_scene  # noqa: E402
from starforge.validate.jsonpatch import PatchError, apply_patch, resolve_pointer  # noqa: E402

import hermetic  # noqa: E402

FIX = ROOT / "fixtures"
SCENE_MIN = FIX / "scene_min.json"
BROKEN = FIX / "scene_c3_broken.json"
WORK = ROOT / "output" / ".starforge" / "test_c3"
HEAVY = ("warp", "torch", "bpy", "newton")


# Hermetic presenters (env STARFORGE_PRESENTERS_DIR, see hermetic.py): fixture profiles with exactly one approved
# variant v1 per presenter, so 'cy@v9' in the broken fixture has one fix ('cy@v1') however many variants
# the live profiles register. Subprocesses (CLI/MCP) inherit the pin; it never leaks past this module.
# The renderer is pinned to the legacy studio backend: W_BACKEND_UNSUPPORTED on 'point' + target
# and the 'nod' warning are facts about studio_blender. validate_scene follows the show's configured backend
# (both shows now select 'stage', which plays both), see test_scene_stage_set.py.
_PIN = hermetic.pin(presenters="baseline", renderer="legacy")


def setUpModule():
    _PIN.start()


def tearDownModule():
    _PIN.stop()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def errors(issues) -> list[dict]:
    return [i.to_dict() if hasattr(i, "to_dict") else i for i in issues
            if (i.severity if hasattr(i, "severity") else i["severity"]) == "error"]


def run_cli(*args, stdin: str | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "starforge", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", input=stdin, timeout=timeout)


class _Caps:
    caps = None

    @classmethod
    def get(cls) -> dict:
        if cls.caps is None:
            cls.caps = describe(show="demo_show")
        return copy.deepcopy(cls.caps)


# ----------------------------------------------------------------------------------- JSON Patch
class JsonPatchTests(unittest.TestCase):
    DOC = {"a": {"b": [1, 2, 3], "c/d": 1, "e~f": 2}, "x": None}

    def test_ops(self):
        d = apply_patch(self.DOC, [
            {"op": "add", "path": "/a/b/-", "value": 4},
            {"op": "add", "path": "/a/b/0", "value": 0},
            {"op": "remove", "path": "/a/b/1"},
            {"op": "replace", "path": "/a/c~1d", "value": 9},
            {"op": "move", "from": "/a/e~0f", "path": "/moved"},
            {"op": "copy", "from": "/a/b", "path": "/copy"},
            {"op": "test", "path": "/x", "value": None},
        ])
        self.assertEqual(d["a"]["b"], [0, 2, 3, 4])
        self.assertEqual(d["a"]["c/d"], 9)
        self.assertEqual(d["moved"], 2)
        self.assertNotIn("e~f", d["a"])
        self.assertEqual(d["copy"], [0, 2, 3, 4])
        self.assertEqual(self.DOC["a"]["b"], [1, 2, 3], "input must not be mutated")
        self.assertEqual(resolve_pointer(d, "/a/b/3"), 4)

    def test_errors_point_into_patch(self):
        with self.assertRaises(PatchError) as cm:
            apply_patch(self.DOC, [{"op": "add", "path": "/a/b/0", "value": 1},
                                   {"op": "replace", "path": "/nope/x", "value": 1}])
        self.assertEqual(cm.exception.issue["code"], "E_PATCH_PATH")
        self.assertEqual(cm.exception.issue["path"], "/1/path")
        with self.assertRaises(PatchError) as cm:
            apply_patch(self.DOC, [{"op": "test", "path": "/a/b/0", "value": 7}])
        self.assertEqual(cm.exception.code, "E_PATCH_TEST_FAILED")
        with self.assertRaises(PatchError) as cm:
            apply_patch(self.DOC, [{"op": "replase", "path": "/x", "value": 1}])
        self.assertEqual(cm.exception.issue["path"], "/0/op")
        self.assertIn("replace", cm.exception.issue["message"])
        with self.assertRaises(PatchError):
            apply_patch(self.DOC, [{"op": "add", "path": "/a/b/9", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch(self.DOC, {"op": "add"})


# ------------------------------------------------------------------------------------ validator
class ValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caps = _Caps.get()

    def v(self, doc, **kw):
        return validate_scene(doc, registry=self.caps, **kw)

    def test_scene_min_has_no_errors_and_flags_point_target(self):
        issues = validate_scene(load(SCENE_MIN))  # default registry + level plan
        self.assertEqual(errors(issues), [])
        codes = {(i.code, i.path) for i in issues}
        self.assertIn(("W_BACKEND_UNSUPPORTED", "/tracks/gestures/0/target"), codes)

    def test_broken_fixture_three_errors_with_pointers(self):
        errs = errors(validate_scene(load(BROKEN)))
        self.assertEqual(len(errs), 3, errs)
        by_path = {e["path"]: e for e in errs}
        self.assertEqual(set(by_path), {"/tracks/gestures/1/gesture", "/cast/2/avatar", "/tracks/expressions/0/to"})
        g = by_path["/tracks/gestures/1/gesture"]
        self.assertEqual(g["code"], "E_UNKNOWN_GESTURE")
        self.assertEqual(g["did_you_mean"][0], "nod")
        self.assertEqual(g["fix"], [{"op": "replace", "path": "/tracks/gestures/1/gesture", "value": "nod"}])
        self.assertTrue(g["auto_fixable"])
        self.assertEqual(g["allowed_ref"], "starforge://capabilities#/gestures")
        a = by_path["/cast/2/avatar"]
        self.assertEqual(a["code"], "E_UNKNOWN_AVATAR")
        self.assertIn("cy@v1", a["did_you_mean"])
        t = by_path["/tracks/expressions/0/to"]
        self.assertEqual(t["code"], "E_TIME_REF")
        self.assertEqual(t["got"], "L1.ending")
        for e in errs:
            self.assertTrue(e["message"])

    def test_levels(self):
        doc = load(BROKEN)
        self.assertEqual([e["code"] for e in errors(self.v(doc, level="schema"))], ["E_TIME_REF"])
        self.assertEqual(len(errors(self.v(doc, level="refs"))), 3)
        bad = validate_scene(doc, level="everything")
        self.assertEqual(bad[0].code, "E_BAD_ARGUMENT")

    def test_apply_fixes_repairs_gesture(self):
        doc = load(BROKEN)
        fixed, applied, skipped = apply_fixes(doc, self.v(doc))
        self.assertEqual(fixed["tracks"]["gestures"][1]["gesture"], "nod")
        self.assertEqual(fixed["cast"][2]["avatar"], "cy@v1")
        self.assertEqual(doc["tracks"]["gestures"][1]["gesture"], "nodd", "input untouched")
        self.assertEqual(skipped, [])
        self.assertEqual({a["code"] for a in applied}, {"E_UNKNOWN_GESTURE", "E_UNKNOWN_AVATAR"})
        rest = self.v(fixed)
        self.assertEqual([e["code"] for e in errors(rest)], ["E_TIME_REF"])
        self.assertIn(("W_BACKEND_UNSUPPORTED", "/tracks/gestures/1/gesture"), {(i.code, i.path) for i in rest})

    def test_issues_match_published_issue_schema_and_catalogue(self):
        import jsonschema
        schema = load(ENGINE / "schemas" / "issue.schema.json")
        cat = catalogue()
        for i in self.v(load(BROKEN)):
            d = i.to_dict()
            jsonschema.validate(d, schema)
            self.assertIn(d["code"], cat)
            self.assertEqual(cat[d["code"]]["severity"], d["severity"])

    def test_catalogue_covers_every_code_in_the_engine(self):
        cat = catalogue()
        found = set()
        files = [p for d in ("spec", "registry", "validate", "lipsync") for p in (ENGINE / d).rglob("*.py")]
        files += [*ENGINE.glob("api*.py"), *(ENGINE / f for f in ("cli.py", "mcp_server.py", "replay/cues.py"))]
        for p in files:
            found |= set(re.findall(r"[\"']([EWI]_[A-Z][A-Z0-9_]+)[\"']", p.read_text(encoding="utf-8")))
        self.assertEqual(sorted(found - set(cat)), [])
        for code, rec in cat.items():
            self.assertEqual(rec["severity"], {"E": "error", "W": "warning", "I": "info"}[code[0]], code)
            self.assertTrue(rec["description"])
            self.assertIsInstance(rec["auto_fixable"], bool)

    def test_registry_refs(self):
        doc = load(SCENE_MIN)
        doc["show"] = "demo_shw"
        doc["lighting"]["preset"] = "broadcast_neutrall"
        doc["tracks"]["expressions"][0]["expression"] = "joy"
        doc["tracks"]["motion"][0]["pose"] = "arms_upp"
        doc["cast"][0]["presenter"] = "adae"
        doc["tracks"]["gestures"].append({"actor": "bo", "at": "L3.end", "gesture": "point_right"})
        got = {i.path: i.to_dict() for i in self.v(doc)}
        self.assertEqual(got["/show"]["code"], "E_UNKNOWN_SHOW")
        self.assertEqual(got["/show"]["fix"][0]["value"], "demo_show")
        self.assertEqual(got["/lighting/preset"]["code"], "E_UNKNOWN_LIGHTING_PRESET")
        self.assertEqual(got["/lighting/preset"]["did_you_mean"], ["broadcast_neutral"])
        e = got["/tracks/expressions/0/expression"]
        self.assertEqual((e["code"], e["did_you_mean"], e["auto_fixable"]), ("E_UNKNOWN_EXPRESSION", ["happy"], True))
        self.assertEqual(got["/tracks/motion/0/pose"]["code"], "E_UNKNOWN_POSE")
        self.assertEqual(got["/cast/0/presenter"]["code"], "E_UNKNOWN_PRESENTER")
        alias = got["/tracks/gestures/2/gesture"]
        self.assertEqual((alias["code"], alias["fix"][0]["value"], alias["auto_fixable"]), ("W_GESTURE_ALIAS", "point", True))

    def test_word_refs(self):
        doc = load(SCENE_MIN)
        doc["tracks"]["gestures"][0]["at"] = "L2.word:almanak+0.1"
        doc["tracks"]["gestures"][1]["at"] = "L2.word:the#3"
        got = {i.path: i.to_dict() for i in self.v(doc, level="refs")}
        w = got["/tracks/gestures/0/at"]
        self.assertEqual(w["code"], "E_TIME_REF_WORD_NOT_FOUND")
        self.assertEqual(w["did_you_mean"], ["almanac"])
        self.assertEqual(w["fix"], [{"op": "replace", "path": "/tracks/gestures/0/at", "value": "L2.word:almanac+0.1"}])
        self.assertEqual(got["/tracks/gestures/1/at"]["code"], "E_TIME_REF_OCCURRENCE")
        doc["markers"]["replay_in"]["at"] = "marker:punchh"
        got = {i.path: i.to_dict() for i in self.v(doc, level="refs")}
        self.assertEqual(got["/markers/replay_in/at"]["code"], "E_TIME_REF_UNRESOLVED")
        self.assertIn("punch", got["/markers/replay_in/at"]["did_you_mean"])

    def test_replay_programs_wrapped(self):
        doc = load(SCENE_MIN)
        prog = load(FIX / "replay_program.json")
        prog["events"][2]["type"] = "cirle"
        prog["events"][3]["at"] = -1
        doc["tracks"]["replay"][0]["program"] = prog
        errs = [e for e in errors(self.v(doc, level="refs")) if e["code"] == "E_REPLAY_EVENT"]
        paths = {e["path"] for e in errs}
        self.assertIn("/tracks/replay/0/program/events/2/type", paths)
        self.assertIn("/tracks/replay/0/program/events/3/at", paths)
        doc["tracks"]["replay"][0]["program"] = "shows/missing_dir/program.json"
        got = {i.path: i.code for i in self.v(doc, level="refs")}
        self.assertEqual(got["/tracks/replay/0/program"], "E_REPLAY_PROGRAM_MISSING")
        # the committed path-referenced program is valid
        self.assertEqual([e for e in errors(validate_scene(load(SCENE_MIN), level="refs")) if e["code"] == "E_REPLAY_EVENT"], [])

    def test_timing_sanity(self):
        doc = load(SCENE_MIN)
        doc["tracks"]["gestures"].append({"actor": "bo", "at": "L3.start+0.1", "gesture": "shrug"})
        doc["tracks"]["expressions"][0].update({"from": "L1.end", "to": "L1.start"})
        got = {i.path: i.to_dict() for i in self.v(doc)}
        self.assertEqual(got["/tracks/gestures/2/at"]["code"], "W_GESTURE_OVERLAP")
        self.assertEqual(got["/tracks/expressions/0/to"]["code"], "E_TIME_ORDER")
        self.assertEqual(got["/tracks/expressions/0/to"]["severity"], "warning")  # estimated timing
        # with real timing the order problem is an error, and events past a declared duration warn
        t = 0.0
        for ln in doc["lines"]:
            ln["timing"] = {"start": t, "duration": 1.5}
            t += 1.6
        doc["duration"] = 4.0
        got = {i.path: i.to_dict() for i in self.v(doc)}
        self.assertEqual(got["/tracks/expressions/0/to"]["severity"], "error")
        self.assertEqual(got["/tracks/replay/0/at"]["code"], "W_EVENT_PAST_END")

    def test_licence_gate(self):
        caps = _Caps.get()
        for a in caps["avatars"]:
            if a["id"] == "bo@v1":
                a["licence"]["commercial_ok"] = False
            if a["id"] == "cy@v1":
                a["status"] = "approved"
            # The v1 VRMs have approved conformance sidecars, so
            # cast/0's avatar is made unverified here to keep exercising W_AVATAR_UNAPPROVED.
            if a["id"] == "ada@v1":
                a["status"] = "unverified"
        doc = load(SCENE_MIN)
        doc["tracks"]["broll"] = [{"from": "L1.start", "to": "L1.end", "path": "fixtures/scene_min.json",
                                   "licence": "CC-BY-NC-4.0"}]
        got = {(i.code, i.path) for i in validate_scene(doc, registry=caps)}
        self.assertIn(("E_AVATAR_NOT_COMMERCIAL", "/cast/1/avatar"), got)
        self.assertIn(("W_AVATAR_UNAPPROVED", "/cast/0/avatar"), got)
        self.assertNotIn(("W_AVATAR_UNAPPROVED", "/cast/2/avatar"), got)
        self.assertIn(("E_LICENCE_BLOCKED", "/tracks/broll/0/licence"), got)
        self.assertIn(("W_CREDIT_MISSING", "/tracks/broll/0/credit"), got)

    def test_never_raises_on_garbage(self):
        for junk in (None, [], "scene", 3, {}, {"schema": 1, "cast": "x", "tracks": [1], "lines": {"a": 1}},
                     {"schema": "starforge.scene/1", "id": "x", "tracks": {"gestures": [None, 3, {"actor": 1}]},
                      "markers": {"a": {"at": "marker:a"}}}):
            issues = validate_scene(junk)
            self.assertTrue(errors(issues), junk)

    def test_problems_to_issues(self):
        iss = problems_to_issues(["event[3] (c1): 'at' must be a finite number >= 0", "event[4] (x): unknown type 'q'",
                                  "items[2] (intro): duplicate id", "audio.rate must be an integer", "weird"],
                                 code="E_REPLAY_EVENT", base="/p", source="t", list_keys={"event": "events"},
                                 known_keys=("audio",))
        self.assertEqual([i.path for i in iss], ["/p/events/3/at", "/p/events/4/type", "/p/items/2/id",
                                                 "/p/audio/rate", "/p"])


# ------------------------------------------------------------------------------------------ api
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)

    def fresh_scene(self) -> Path:
        p = WORK / f"scene_{uuid.uuid4().hex[:10]}.json"
        p.write_text(SCENE_MIN.read_text(encoding="utf-8"), encoding="utf-8")
        return p

    def test_validate_scene_tool(self):
        r = api.validate_scene(path=BROKEN.relative_to(ROOT).as_posix())
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "E_SCENE_INVALID")
        self.assertEqual(r["counts"]["error"], 3)
        self.assertEqual(api.exit_code(r), 2)
        r = api.validate_scene(load(BROKEN), fix=True)
        self.assertEqual(r["patched"]["tracks"]["gestures"][1]["gesture"], "nod")
        self.assertEqual(r["counts"]["error"], 1)
        self.assertIn({"op": "replace", "path": "/tracks/gestures/1/gesture", "value": "nod"}, r["fix_patch"])
        r = api.validate_scene(json.dumps(load(SCENE_MIN)))
        self.assertTrue(r["ok"], r.get("issues"))
        r = api.validate_scene(path="fixtures/scene_mni.json")
        self.assertEqual(r["code"], "E_FILE_NOT_FOUND")
        self.assertIn("fixtures/scene_min.json", r["issues"][0]["did_you_mean"])
        self.assertEqual(api.validate_scene(path="../outside.json")["code"], "E_PATH_OUTSIDE_STUDIO")

    def test_patch_scene_concurrency_and_backup(self):
        p = self.fresh_scene()
        rel = p.relative_to(ROOT).as_posix()
        patch = [{"op": "replace", "path": "/tracks/gestures/1/gesture", "value": "shrug"}]
        stale = api.patch_scene(rel, patch, if_rev=7, agent_id="test:c3")
        self.assertFalse(stale["ok"])
        self.assertEqual((stale["code"], stale["current_rev"], api.exit_code(stale)), ("E_REV_CONFLICT", 0, 5))
        self.assertEqual(load(p)["rev"], 0, "nothing written on conflict")
        ok = api.patch_scene(rel, patch, if_rev=0, agent_id="test:c3")
        self.assertTrue(ok["ok"], ok)
        new = load(p)
        self.assertEqual(new["rev"], 1)
        self.assertEqual(new["tracks"]["gestures"][1]["gesture"], "shrug")
        self.assertEqual(new["provenance"]["last_editor"], "test:c3")
        bak = ROOT / ok["backup"]
        self.assertTrue(bak.is_file())
        self.assertEqual(load(bak)["rev"], 0)
        self.assertEqual(load(bak)["tracks"]["gestures"][1]["gesture"], "lean_in")
        # stale again after the bump
        self.assertEqual(api.patch_scene(rel, patch, if_rev=0)["code"], "E_REV_CONFLICT")
        # an invalid result is refused and leaves the file alone
        bad = api.patch_scene(rel, [{"op": "replace", "path": "/tracks/gestures/0/gesture", "value": "nodd"}], if_rev=1)
        self.assertEqual(bad["code"], "E_SCENE_INVALID")
        self.assertEqual(bad["issues"][0]["code"], "E_UNKNOWN_GESTURE")
        self.assertEqual(load(p)["rev"], 1)
        # a broken patch points into the patch
        broken = api.patch_scene(rel, [{"op": "replace", "path": "/tracks/nope/0", "value": 1}], if_rev=1)
        self.assertEqual((broken["code"], broken["issues"][0]["path"]), ("E_PATCH_PATH", "/patch/0/path"))
        # dry run validates without writing; force saves despite errors
        dry = api.patch_scene(rel, patch, if_rev=1, dry_run=True)
        self.assertTrue(dry["ok"] and not dry["written"])
        self.assertEqual(load(p)["rev"], 1)
        forced = api.patch_scene(rel, [{"op": "replace", "path": "/tracks/gestures/0/gesture", "value": "nodd"}],
                                 if_rev=1, force=True, agent_id="test:c3")
        self.assertTrue(forced["ok"] and forced["forced"])
        self.assertEqual(load(p)["rev"], 2)

    def test_scaffold_scene(self):
        r = api.scaffold_scene("demo_show", agent_id="test:c3")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["counts"]["error"], 0)
        scene = r["scene"]
        self.assertEqual([c["id"] for c in scene["cast"]], ["ada", "bo", "cy"])
        self.assertEqual(errors(validate_scene(scene)), [])
        out = (WORK / f"scaffold_{uuid.uuid4().hex[:10]}.json").relative_to(ROOT).as_posix()
        r = api.scaffold_scene("demo_sports", cast=["bo"], out=out, scene_id="c3-scaffold")
        self.assertTrue(r["ok"], r)
        self.assertEqual(load(ROOT / out)["id"], "c3-scaffold")
        again = api.scaffold_scene("demo_sports", out=out)
        self.assertEqual((again["code"], api.exit_code(again)), ("E_EXISTS", 3))
        bad = api.scaffold_scene("demo_show", cast=["bor"])
        self.assertEqual(bad["issues"][0]["did_you_mean"], ["bo"])
        self.assertEqual(api.scaffold_scene("demo_shw")["issues"][0]["fix"][0]["value"], "demo_show")

    def test_discovery_tools(self):
        r = api.describe(section="gestures")
        self.assertTrue(r["ok"])
        self.assertIn("nod", [g["id"] for g in r["capabilities"]["gestures"]])
        full = api.describe(detail="full")["capabilities"]
        tools = {t["name"]: t["status"] for t in full["tools"]}
        for name in ("get_schema", "validate_scene", "patch_scene", "scaffold_scene", "assemble_episode", "doctor"):
            self.assertEqual(tools[name], "implemented", name)
        self.assertEqual(tools["plan_shots"], "implemented")
        self.assertEqual(tools["register_asset"], "planned")
        self.assertIn("bones", full["avatars"][0])
        self.assertNotIn("bones", api.describe()["capabilities"]["avatars"][0])
        self.assertEqual(api.list_assets("gestur")["code"], "E_UNKNOWN_KIND")
        s = api.get_schema("scene")
        self.assertEqual(s["schema"]["$id"], "starforge://schema/scene")
        self.assertIn("E_UNKNOWN_GESTURE", api.get_schema("issue_codes")["schema"]["codes"])
        self.assertEqual(api.get_schema("scen")["issues"][0]["fix"][0]["value"], "scene")
        self.assertEqual(api.get_schema("render_doc")["code"], "E_NOT_IMPLEMENTED")

    def test_planned_and_dispatch(self):
        r = api.register_asset("x")
        self.assertEqual((r["ok"], r["code"], r["status"], api.exit_code(r)), (False, "E_NOT_IMPLEMENTED", "planned", 4))
        self.assertEqual(api.call_tool("synthesize_lines", {})["code"], "E_NOT_IMPLEMENTED")
        r = api.call_tool("validate_scene", {"pth": "x"})
        self.assertEqual(r["issues"][0]["did_you_mean"], ["path"])
        self.assertEqual(api.call_tool("get_schema", {})["issues"][0]["path"], "/name")
        self.assertEqual(api.call_tool("describe", {"detail": "ful"})["issues"][0]["did_you_mean"], ["full"])
        self.assertEqual(api.call_tool("validat_scene", {})["code"], "E_UNKNOWN_TOOL")
        self.assertEqual(api.call_tool("lipsync", {"wav": "output/.starforge/test_c3/none.wav"})["code"], "E_FILE_NOT_FOUND")

    def test_rundown_problems_reemitted(self):
        r = api.assemble_episode({"schema_version": 1, "width": 15, "items": []}, validate_only=True)
        self.assertEqual(r["code"], "E_RUNDOWN_INVALID")
        paths = {i["path"] for i in r["issues"]}
        self.assertIn("/width", paths)
        self.assertIn("/items", paths)
        self.assertEqual(api.assemble_episode("fixtures/scene_min.json")["code"], "E_BAD_ARGUMENT")

    def test_doctor(self):
        d = api.doctor()
        self.assertTrue(d["ok"])
        self.assertTrue(d["dependencies"]["pydantic"]["present"])
        for k in ("rhubarb", "blender", "ffmpeg", "ffprobe", "vrm_addon", "local_vlm"):
            self.assertIn(k, d["runtimes"])
        self.assertIsInstance(d["network_needed"], list)
        json.dumps(d)


# ------------------------------------------------------------------------------------------ CLI
class CliTests(unittest.TestCase):
    def test_validate_exit_codes(self):
        r = run_cli("validate", str(BROKEN.relative_to(ROOT)), "--json")
        self.assertEqual(r.returncode, 2, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(sorted(i["path"] for i in out["issues"] if i["severity"] == "error"),
                         ["/cast/2/avatar", "/tracks/expressions/0/to", "/tracks/gestures/1/gesture"])
        r = run_cli("validate", str(SCENE_MIN), "--json")
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertTrue(json.loads(r.stdout)["valid"])
        r = run_cli("validate", str(BROKEN))  # human output
        self.assertEqual(r.returncode, 2)
        self.assertIn("E_UNKNOWN_GESTURE", r.stdout)

    def test_other_commands(self):
        self.assertEqual(run_cli("register_asset", "--json").returncode, 4)
        self.assertEqual(run_cli("plan_shots", "--json").returncode, 2)  # missing SCENE argument
        r = run_cli("schema", "issue", "--json")
        self.assertEqual(r.returncode, 0)
        self.assertEqual(json.loads(r.stdout)["schema"]["$id"], "starforge://schema/issue")
        r = run_cli("list", "gesture", "--query", "lean", "--json")
        self.assertEqual([x["id"] for x in json.loads(r.stdout)["items"]], ["lean_in"])
        self.assertEqual(run_cli("list", "gestur", "--json").returncode, 2)
        WORK.mkdir(parents=True, exist_ok=True)
        p = WORK / f"cli_{uuid.uuid4().hex[:10]}.json"
        p.write_text(SCENE_MIN.read_text(encoding="utf-8"), encoding="utf-8")
        patch = json.dumps([{"op": "replace", "path": "/title", "value": "patched"}])
        r = run_cli("patch", str(p), "-", "--if-rev", "3", "--json", stdin=patch)
        self.assertEqual(r.returncode, 5, r.stdout)
        r = run_cli("patch", str(p), "-", "--if-rev", "0", "--agent-id", "test:cli", "--json", stdin=patch)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(load(p)["title"], "patched")
        r = run_cli("doctor", "--json")
        self.assertEqual(r.returncode, 0)
        self.assertIn("runtimes", json.loads(r.stdout))


# ------------------------------------------------------------------------------------------ MCP
class McpTests(unittest.TestCase):
    def converse(self, messages: list, timeout: float = 120) -> list[dict]:
        proc = subprocess.Popen([sys.executable, "-m", "starforge", "mcp"], cwd=ROOT, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        payload = b"".join((m if isinstance(m, bytes) else json.dumps(m).encode("utf-8")) + b"\n" for m in messages)
        out, err = proc.communicate(payload, timeout=timeout)
        self.assertEqual(proc.returncode, 0, err.decode("utf-8", "replace"))
        self.assertIn(b"[starforge-mcp]", err, "logs go to stderr")
        lines = [ln for ln in out.split(b"\n") if ln.strip()]
        self.assertNotIn(b"\r", out)
        return [json.loads(ln) for ln in lines]

    def test_stdio_session(self):
        t0 = time.time()
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "c3-test", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "describe",
                                                                         "arguments": {"section": "gestures"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "validate_scene", "arguments": {"path": BROKEN.relative_to(ROOT).as_posix()}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "validate_scene", "arguments": {"scene": load(SCENE_MIN)}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "register_asset", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 7, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
            b"{not json",
            {"jsonrpc": "2.0", "id": 9, "method": "ping"},
        ]
        resp = {r.get("id"): r for r in self.converse(msgs)}
        init = resp[1]["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertEqual(init["capabilities"], {"tools": {}})
        self.assertEqual(init["serverInfo"]["name"], "starforge")
        tools = {t["name"]: t for t in resp[2]["result"]["tools"]}
        for name in ("describe", "list_assets", "get_schema", "validate_scene", "patch_scene", "scaffold_scene",
                     "lipsync", "assemble_episode", "doctor"):
            self.assertIn(name, tools)
            self.assertEqual(tools[name]["inputSchema"]["type"], "object")
            self.assertGreater(len(tools[name]["description"]), 80)
        self.assertEqual(tools["patch_scene"]["inputSchema"]["required"], ["path", "patch", "if_rev"])
        self.assertNotIn("register_asset", tools)
        self.assertIn("plan_shots", tools)
        d = resp[3]["result"]
        self.assertFalse(d["isError"])
        self.assertEqual(d["content"][0]["type"], "text")
        body = json.loads(d["content"][0]["text"])
        self.assertIn("nod", [g["id"] for g in body["capabilities"]["gestures"]])
        self.assertEqual(d["structuredContent"], body)
        v = resp[4]["result"]
        self.assertTrue(v["isError"])
        vb = json.loads(v["content"][0]["text"])
        self.assertEqual(sorted(i["path"] for i in vb["issues"] if i["severity"] == "error"),
                         ["/cast/2/avatar", "/tracks/expressions/0/to", "/tracks/gestures/1/gesture"])
        ok = resp[5]["result"]
        self.assertFalse(ok["isError"], ok["content"][0]["text"][:500])
        self.assertTrue(json.loads(ok["content"][0]["text"])["valid"])
        pl = resp[6]["result"]
        self.assertTrue(pl["isError"])
        self.assertEqual(json.loads(pl["content"][0]["text"])["code"], "E_NOT_IMPLEMENTED")
        self.assertEqual(resp[7]["error"]["code"], -32601)
        self.assertEqual(resp[8]["error"]["code"], -32602)
        self.assertEqual(resp[None]["error"]["code"], -32700)
        self.assertEqual(resp[9]["result"], {})
        self.assertNotIn(None, [r.get("jsonrpc") for r in resp.values()])
        self.assertLess(time.time() - t0, 60)

    def test_old_protocol_version_is_echoed(self):
        resp = self.converse([{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "old", "version": "0"}}},
            {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}])
        self.assertEqual(resp[0]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(resp[1]["result"]["protocolVersion"], "2025-06-18")


# ------------------------------------------------------------------------------------- hygiene
class HygieneTests(unittest.TestCase):
    def test_no_heavy_imports(self):
        # The heavy-module check is independent of whether the calls succeed (a data change must not
        # hide it), and it covers the P1 tools too: plan_performance and the data-level run_qa gates.
        code = ("import sys, json; from starforge import api, cli, mcp_server; import starforge.validate as v; "
                "import starforge.plan, starforge.qa; "
                "S = 'fixtures/scene_min.json'; "
                "r = api.validate_scene(path=S); api.describe(); api.get_schema('scene'); "
                "p = api.plan_performance(path=S, detail='summary'); "
                "q = api.run_qa(path=S, gates=['refs.unresolved', 'timing', 'pacing', 'performance']); "
                f"print(json.dumps([[r['ok'], p['ok'], 'gates' in q], [m for m in {list(HEAVY)!r} if m in sys.modules]]))")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        oks, heavy = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(heavy, [])
        self.assertEqual(oks, [True, True, True])

    def test_no_show_names_in_new_code(self):
        names = [p["id"] for p in describe(section="presenters")["presenters"]]
        names += [s["id"] for s in describe(section="shows")["shows"]]
        files = [*ENGINE.glob("api*.py"), *(ENGINE / f for f in ("cli.py", "__main__.py", "mcp_server.py"))]
        files += list((ENGINE / "validate").glob("*.py"))
        files += [ENGINE / "schemas" / "issue_codes.json", ENGINE.parent / "docs" / "mcp.md"]
        for p in files:
            text = p.read_text(encoding="utf-8").lower()
            for n in names:
                self.assertIsNone(re.search(rf"\b{re.escape(n.lower())}\b", text), f"{n!r} in {p.name}")


if __name__ == "__main__":
    unittest.main()
