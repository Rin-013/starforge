"""Regression tests for the reviewer findings on the AI tool layer (spec, validate, api, cli, mcp).

One test class per finding, numbered in review order. Files written here go under ``output/.starforge/test_review/``
with fresh names.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

from starforge.project import ROOT

from starforge import api, cli, mcp_server  # noqa: E402
from starforge import spec  # noqa: E402
from starforge.registry import describe  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.spec import importers as im  # noqa: E402
from starforge.spec import timeref as tr  # noqa: E402
from starforge.validate import validate_scene  # noqa: E402
from starforge.validate.issues import problem_pointer  # noqa: E402
from starforge.validate.paths import lexical, write_problem  # noqa: E402

FIX = ROOT / "fixtures"
SCENE_MIN = FIX / "scene_min.json"
BROKEN = FIX / "scene_c3_broken.json"
PILOT = FIX / "script_v3.json"
REG_FIX = FIX / "registry"
WORK = ROOT / "output" / ".starforge" / "test_review"


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def scene() -> dict:
    return load(SCENE_MIN)


def by(issues, path: str | None = None, code: str | None = None) -> list[dict]:
    out = []
    for i in issues:
        d = i.to_dict() if hasattr(i, "to_dict") else dict(i)
        if (path is None or d["path"] == path) and (code is None or d["code"] == code):
            out.append(d)
    return out


def errors(issues) -> list[dict]:
    return [d for d in by(issues) if d["severity"] == "error"]


def run_cli(*args, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "starforge", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout)


class _Caps:
    real = None
    fixture = None

    @classmethod
    def get(cls) -> dict:
        if cls.real is None:
            cls.real = describe(show="demo_show")
        return copy.deepcopy(cls.real)

    @classmethod
    def with_fixture_vocab(cls) -> dict:
        if cls.fixture is None:
            cls.fixture = describe(show="demo_show", studio_vocab=REG_FIX / "studio_vocab.json",
                                   show_vocab={"demo_show": REG_FIX / "show_vocab_demo_show.json"},
                                   cache_dir=ROOT / "output" / ".starforge" / "test_review" / "regcache")
        return copy.deepcopy(cls.fixture)


def v(doc, level="plan", caps=None):
    return validate_scene(doc, level=level, registry=caps if caps is not None else _Caps.get())


def fresh(name: str, content: str) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / f"{name}_{uuid.uuid4().hex[:10]}.json"
    p.write_text(content, encoding="utf-8")
    return p


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


# 1 + 15 ------------------------------------------------------------------------------------------
class T01UnknownFieldNeverOverwrites(unittest.TestCase):
    def test_existing_target_gets_remove_not_move(self):
        doc = scene()
        doc["lines"][0]["speakr"] = "ada"          # speaker 'cy' is already set
        iss = by(spec.schema_issues(doc), "/lines/0/speakr")[0]
        self.assertEqual(iss["fix"], [{"op": "remove", "path": "/lines/0/speakr"}])
        self.assertFalse(iss["auto_fixable"])
        r = api.validate_scene(doc, fix=True)
        self.assertEqual(r["patched"]["lines"][0]["speaker"], "cy", "the real value must survive")
        self.assertFalse(r["valid"])

    def test_whole_track_is_not_wiped(self):
        doc = scene()
        doc["tracks"]["gesture"] = [{"actor": "ada", "at": "L1.start", "gesture": "nod"}]
        r = api.validate_scene(doc, fix=True)
        self.assertEqual(len(r["patched"]["tracks"]["gestures"]), 2)
        self.assertNotIn({"op": "move", "from": "/tracks/gesture", "path": "/tracks/gestures"}, r["fix_patch"])

    def test_absent_target_still_moves(self):
        doc = scene()
        doc["tracks"]["gestures"][1]["gestur"] = doc["tracks"]["gestures"][1].pop("gesture")
        iss = by(spec.schema_issues(doc), "/tracks/gestures/1/gestur")[0]
        self.assertEqual(iss["fix"], [{"op": "move", "from": "/tracks/gestures/1/gestur",
                                       "path": "/tracks/gestures/1/gesture"}])
        self.assertTrue(iss["auto_fixable"])

    def test_non_scene_documents_get_no_auto_fixes(self):
        reg = load(ROOT / "shows" / "registry.json")
        r = api.validate_scene(reg, fix=True)
        self.assertEqual(r["fix_patch"], [])
        self.assertEqual(r["skipped_fixes"][0]["code"], "E_NOT_A_SCENE")
        self.assertFalse(any(i["auto_fixable"] for i in r["issues"] if i["code"] == "E_SCHEMA_UNKNOWN_FIELD"))

    def test_tool_arguments(self):
        iss = api.check_arguments("validate_scene", {"path": "a.json", "pth": "b.json"})[0]
        self.assertEqual((iss["fix"], iss["auto_fixable"]), ([{"op": "remove", "path": "/pth"}], False))
        iss = api.check_arguments("validate_scene", {"pth": "b.json"})[0]
        self.assertEqual(iss["fix"][0]["op"], "move")


# 2 -----------------------------------------------------------------------------------------------
class T02EmptyRegistryNeverSilent(unittest.TestCase):
    def test_shot_typo_caught_without_cameras(self):
        doc = scene()
        doc["tracks"]["camera"]["locks"][0]["shot"] = "cu_singel"
        e = by(v(doc), "/tracks/camera/locks/0/shot", "E_UNKNOWN_CAMERA")[0]
        self.assertEqual(e["fix"][0]["value"], "cu_single")

    def test_camera_auto_typo(self):
        doc = scene()
        doc["tracks"]["camera"]["auto"] = "cinematographr"
        e = by(v(doc), "/tracks/camera/auto")[0]
        self.assertEqual((e["code"], e["fix"][0]["value"]), ("E_SCHEMA_ENUM", "cinematographer"))

    def test_unverifiable_names_warn(self):
        doc = scene()
        doc["stage"] = {"set": "booth/main"}
        doc["props"].append({"id": "fna", "asset": "props/fna"})
        got = {(d["code"], d["path"]) for d in by(v(doc))}
        for path in ("/tracks/sfx/0/name", "/props/1/asset", "/stage/set", "/cast/0/mark", "/props/0/mark"):
            self.assertIn(("W_UNVERIFIED_REF", path), got)
        self.assertEqual(errors(v(scene())), [], "the committed fixture stays error-free")

    def test_undeclared_prop_without_props_list(self):
        doc = scene()
        doc.pop("props")
        doc["tracks"]["props"][0]["prop"] = "fna"
        w = by(spec.check(doc), "/tracks/props/0/prop", "W_UNDECLARED_PROP")[0]
        self.assertEqual(w["fix"], [{"op": "add", "path": "/props", "value": [{"id": "fna"}]}])

    def test_registry_with_lists_still_errors(self):
        caps = _Caps.with_fixture_vocab()
        doc = scene()
        doc["tracks"]["sfx"][0]["name"] = "drumrol"
        doc["cast"][0]["mark"] = "seat_lft"
        got = {(d["code"], d["path"]): d for d in by(v(doc, caps=caps))}
        self.assertEqual(got[("E_UNKNOWN_SFX", "/tracks/sfx/0/name")]["fix"][0]["value"], "drumroll")
        self.assertEqual(got[("E_UNKNOWN_MARK", "/cast/0/mark")]["fix"][0]["value"], "seat_left")


# 3 -----------------------------------------------------------------------------------------------
class T03ScaffoldOnlyValid(unittest.TestCase):
    def test_bad_inputs_write_nothing(self):
        WORK.mkdir(parents=True, exist_ok=True)
        out = rel(WORK / f"scaf_{uuid.uuid4().hex[:10]}.json")
        r = api.scaffold_scene("demo_show", scene_id="cold open!", out=out)
        self.assertEqual((r["ok"], r["code"], r["issues"][0]["path"]), (False, "E_BAD_ARGUMENT", "/scene_id"))
        self.assertEqual(r["issues"][0]["fix"][0]["value"], "cold-open")
        self.assertFalse((ROOT / out).exists())
        r = api.scaffold_scene("demo_show", cast=["ada", "ada"], out=out)
        self.assertEqual((r["ok"], r["issues"][0]["code"]), (False, "E_DUPLICATE_ID"))
        self.assertFalse((ROOT / out).exists())
        txt = out[:-5] + ".txt"
        r = api.scaffold_scene("demo_show", out=txt)
        self.assertEqual((r["code"], r["issues"][0]["fix"][0]["value"]), ("E_BAD_ARGUMENT", out))
        self.assertFalse((ROOT / txt).exists())
        r = api.scaffold_scene("demo_show", out=out)
        self.assertTrue(r["ok"], r)
        self.assertTrue((ROOT / out).is_file())


# 4 -----------------------------------------------------------------------------------------------
class T04ReplayCueRefs(unittest.TestCase):
    def prog_doc(self, at):
        doc = scene()
        prog = load(FIX / "replay_program.json")
        prog["events"][6]["at"] = at
        doc["tracks"]["replay"][0]["program"] = prog
        return doc

    def test_cue_refs_resolve(self):
        for at in ({"cue": "L2", "phrase": "almanac"}, {"cue": "L1", "edge": "end", "offset": 0.1}, "L3.start"):
            issues = by(v(self.prog_doc(at), level="refs"))
            self.assertEqual([i for i in issues if "/program/events/6" in i["path"] and i["severity"] == "error"], [],
                             at)

    def test_bad_cue_refs_point_at_the_event(self):
        e = by(v(self.prog_doc({"cue": "L9"}), level="refs"), "/tracks/replay/0/program/events/6/at")[0]
        self.assertEqual(e["code"], "E_UNKNOWN_LINE")
        e = by(v(self.prog_doc({"cue": "L2", "phrase": "almanak"}), level="refs"),
               "/tracks/replay/0/program/events/6/at")[0]
        self.assertEqual((e["code"], e["fix"][0]["path"]), ("E_TIME_REF_WORD_NOT_FOUND",
                                                            "/tracks/replay/0/program/events/6/at/phrase"))


# 5 -----------------------------------------------------------------------------------------------
class T05RundownPointers(unittest.TestCase):
    def test_problem_pointer_uses_real_keys(self):
        self.assertEqual(problem_pointer("items[0] (a): file not found: x.mp4"), "/items/0/path")
        self.assertEqual(problem_pointer("items[1] (b): audio file not found: y.wav"), "/items/1/audio")
        self.assertEqual(problem_pointer("items[1] (b): missing path"), "/items/1/path")
        self.assertEqual(problem_pointer("transitions[0] (a->b): sting video not found: s"), "/transitions/0/video")
        self.assertEqual(problem_pointer("event[2] (x): speed 3 not in allowed [1.0]", list_keys={"event": "events"}),
                         "/events/2/speed")

    def test_assemble_reports_missing_file_and_unknown_keys(self):
        r = api.assemble_episode({"schema_version": 1, "items": [{"id": "a", "type": "media", "path": "x.mp4"}]},
                                 validate_only=True)
        self.assertEqual(r["code"], "E_RUNDOWN_INVALID")
        self.assertIn("/items/0/path", {i["path"] for i in r["issues"]})
        r = api.assemble_episode({"schema_version": 1, "transiton": [], "items": [
            {"id": "a", "kind": "media", "type": "media", "path": "x.mp4", "bogus": 1}]}, validate_only=True)
        got = {i["path"]: i for i in r["issues"]}
        self.assertEqual(got["/transiton"]["did_you_mean"], ["transitions"])
        self.assertEqual(got["/transiton"]["fix"][0]["op"], "move")
        self.assertEqual(got["/items/0/kind"]["code"], "E_RUNDOWN_UNKNOWN_FIELD")
        self.assertIn("/items/0/bogus", got)


# 6 -----------------------------------------------------------------------------------------------
class T06ReadScenes(unittest.TestCase):
    def test_get_scene_list_and_conflict_payload(self):
        p = fresh("read", SCENE_MIN.read_text(encoding="utf-8"))
        r = api.get_scene(rel(p))
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["rev"], r["scene"]["id"], r["writable"]), (0, "demo-scene", True))
        self.assertEqual(api.call_tool("get_scene", {"path": rel(p)})["rev"], 0)
        self.assertEqual(api.get_scene("shows/registry.json")["code"], "E_NOT_A_SCENE")
        lst = api.list_assets("scene", query=p.stem)
        self.assertEqual([x["path"] for x in lst["items"]], [rel(p)])
        vr = api.validate_scene(path=rel(p))
        self.assertEqual((vr["rev"], vr["last_editor"]), (0, "demo:author"))
        c = api.patch_scene(rel(p), [], if_rev=4)
        self.assertEqual((c["code"], c["scene"]["rev"]), ("E_REV_CONFLICT", 0))
        self.assertIn("get_scene", {t["name"] for t in mcp_server.tool_list()})


# 7 -----------------------------------------------------------------------------------------------
class T07RundownSchemaAndWorkflow(unittest.TestCase):
    def test_rundown_schema_published(self):
        import jsonschema
        r = api.get_schema("rundown")
        self.assertTrue(r["ok"], r)
        jsonschema.Draft202012Validator.check_schema(r["schema"])
        for ex in r["schema"]["examples"]:
            jsonschema.validate(ex, r["schema"])
        self.assertIn("rundown", mcp_server.INSTRUCTIONS)
        self.assertIn("plan_shots", mcp_server.INSTRUCTIONS)
        self.assertIn("plan_shots", api.TOOLS["assemble_episode"]["description"])


# 8 -----------------------------------------------------------------------------------------------
class T08GestureAndGraphicParams(unittest.TestCase):
    def test_gesture_params(self):
        doc = scene()
        doc["tracks"]["gestures"].append({"actor": "cy", "at": "L1.end", "gesture": "facepalm",
                                          "params": {"side": "left"}})
        self.assertEqual(errors(v(doc)), [])
        doc["tracks"]["gestures"][2]["params"] = {"side": "up", "cnt": 2}
        got = {d["path"]: d for d in by(v(doc))}
        self.assertEqual(got["/tracks/gestures/2/params/side"]["code"], "E_PARAM_VALUE")
        self.assertIn(got["/tracks/gestures/2/params/side"]["fix"][0]["value"], ("left", "right"))
        self.assertEqual(got["/tracks/gestures/2/params/cnt"]["code"], "E_UNKNOWN_PARAM")
        doc["tracks"]["gestures"][2]["params"] = {"sid": "left"}
        p = by(v(doc), "/tracks/gestures/2/params/sid")[0]
        self.assertEqual((p["fix"][0]["op"], p["auto_fixable"]), ("move", True))
        doc["tracks"]["gestures"][2].update(gesture="nod", params={"count": "two"})
        self.assertEqual(by(v(doc), "/tracks/gestures/2/params/count")[0]["code"], "E_PARAM_VALUE")

    def test_graphic_params(self):
        doc = scene()
        doc["tracks"]["graphics"][0]["params"] = {"nme": "Someone", "role": "Host"}
        p = by(v(doc), "/tracks/graphics/0/params/nme")[0]
        self.assertEqual((p["code"], p["did_you_mean"]), ("E_UNKNOWN_PARAM", ["name"]))


# 9 -----------------------------------------------------------------------------------------------
class T09CameraSubject(unittest.TestCase):
    def lock(self, **kw):
        doc = scene()
        doc["tracks"]["camera"]["locks"] = [{"at": "L2.start", **kw}]
        return {d["path"]: d for d in by(v(doc))}

    def test_subject(self):
        got = self.lock(shot="cu_single", subject="ada")
        self.assertFalse([p for p, d in got.items() if p.startswith("/tracks/camera") and d["severity"] == "error"])
        got = self.lock(shot="cu_single", subject="adda")
        self.assertEqual(got["/tracks/camera/locks/0/subject"]["fix"][0]["value"], "ada")
        self.assertEqual(self.lock(shot="ext_wide", subject="ada")["/tracks/camera/locks/0/subject"]["code"],
                         "E_CAMERA_SUBJECT")
        self.assertEqual(self.lock(shot="two_shot", subject="ada")["/tracks/camera/locks/0/subject"]["code"],
                         "E_CAMERA_SUBJECT")
        self.assertNotIn("/tracks/camera/locks/0/subject", self.lock(shot="two_shot", subject=["ada", "bo"]))
        self.assertEqual(self.lock(shot="insert_prop", subject="fan").get("/tracks/camera/locks/0/subject"), None)

    def test_instance_name_gets_canonical_fix(self):
        w = self.lock(shot="cu_ada")["/tracks/camera/locks/0/shot"]
        self.assertEqual(w["code"], "W_UNVERIFIED_REF")
        self.assertEqual(w["fix"], [{"op": "replace", "path": "/tracks/camera/locks/0/shot", "value": "cu_single"},
                                    {"op": "add", "path": "/tracks/camera/locks/0/subject", "value": "ada"}])


# 10 ----------------------------------------------------------------------------------------------
class T10AvatarIdsAndAliases(unittest.TestCase):
    def test_registry_ids_and_aliases_are_usable(self):
        caps = _Caps.get()
        bare = next(a["id"] for a in caps["avatars"] if "@" not in a["id"])
        alias_rec = next(a for a in caps["avatars"] if a.get("aliases"))
        doc = scene()
        doc["cast"][0]["avatar"] = bare
        self.assertEqual([d for d in errors(v(doc, level="refs")) if d["path"] == "/cast/0/avatar"], [])
        doc["cast"][0]["avatar"] = alias_rec["aliases"][0]
        w = by(v(doc, level="refs"), "/cast/0/avatar", "W_AVATAR_ALIAS")[0]
        self.assertEqual((w["fix"][0]["value"], w["auto_fixable"]), (alias_rec["id"], True))
        doc["cast"][0]["avatar"] = "ada@v2"
        e = by(v(doc, level="refs"), "/cast/0/avatar", "E_UNKNOWN_AVATAR")[0]
        self.assertEqual(e["fix"][0]["value"], "ada@v1")


# 11 + 22 -----------------------------------------------------------------------------------------
class T11TimeRefSuggestions(unittest.TestCase):
    def at(self, ref, path="/tracks/gestures/1/at"):
        doc = scene()
        doc["tracks"]["gestures"][1]["at"] = ref
        return by(v(doc, level="refs"), path)

    def test_whole_ref_fixes(self):
        cases = {"L2.finish": "L2.end", "L2.strat": "L2.start", "punch": "marker:punch",
                 "L2.end + 0.5": "L2.end+0.5", "l2.end": "L2.end", "marker:punh": "marker:punch",
                 "mark:punch-0.2": "marker:punch-0.2"}
        for ref, want in cases.items():
            iss = self.at(ref)
            self.assertTrue(iss, ref)
            self.assertEqual(iss[0]["fix"], [{"op": "replace", "path": "/tracks/gestures/1/at", "value": want}], ref)
            self.assertEqual(iss[0]["got"], ref)
        self.assertTrue(self.at("L2.end + 0.5")[0]["auto_fixable"])
        self.assertTrue(self.at("l2.end")[0]["auto_fixable"])
        self.assertTrue(self.at("L4.end")[0]["did_you_mean"])

    def test_actor_group_and_invalid_ids(self):
        doc = scene()
        doc["tracks"]["gaze"][0]["actor"] = "*listener"
        iss = by(v(doc, level="refs"), "/tracks/gaze/0/actor")
        self.assertEqual([d["code"] for d in iss], ["E_SCHEMA_ID"])
        self.assertEqual(iss[0]["fix"][0]["value"], "*listeners")
        doc = scene()
        doc["lines"][2]["id"] = "L-3"
        doc["lines"].append({"id": "L4", "speaker": "bo", "text": "x"})
        doc["tracks"]["gestures"][1]["at"] = "L3.start"
        e = by(spec.check(doc) or spec.consistency_issues(doc), "/tracks/gestures/1/at")
        e = by(spec.consistency_issues(doc), "/tracks/gestures/1/at")[0]
        self.assertNotIn("L-3", e.get("did_you_mean") or [])


# 12 ----------------------------------------------------------------------------------------------
class T12HyphenatedWordRefs(unittest.TestCase):
    def test_hyphen_message_and_fix(self):
        doc = scene()
        doc["lines"][1]["text"] = "A well-known gate."
        doc["tracks"]["gestures"][0]["at"] = "L2.word:well-known"
        e = by(v(doc, level="refs"), "/tracks/gestures/0/at")[0]
        self.assertIn("word text cannot contain", e["message"])
        self.assertEqual((e["fix"][0]["value"], e["auto_fixable"]), ("L2.word:well known", True))
        self.assertIn("never contains '+', '-' or '#'", spec.json_schema("scene")["$defs"]["Gesture"]["properties"]["at"]
                      ["description"])


# 13 ----------------------------------------------------------------------------------------------
class T13ReplayStudioEvents(unittest.TestCase):
    def doc(self, events, **prog):
        d = scene()
        d["tracks"]["replay"][0]["program"] = {"schema_version": 1, "duration": 10, **prog, "events": events}
        return {x["path"]: x for x in by(v(d, level="refs"))}

    def test_studio_events_checked_against_scene(self):
        got = self.doc([{"id": "g", "at": 1, "type": "gesture", "actor": "cyy", "gesture": "shurg"},
                        {"id": "c", "at": 2, "type": "camera", "camera": "cu_singel"}])
        base = "/tracks/replay/0/program/events"
        self.assertEqual(got[f"{base}/0/actor"]["fix"][0]["value"], "cy")
        self.assertEqual(got[f"{base}/0/gesture"]["fix"][0]["value"], "shrug")
        self.assertIn(f"{base}/1/camera", got)

    def test_field_pointers_and_fixes(self):
        got = self.doc([{"id": "p", "at": 1, "type": "speed", "speed": 3},
                        {"id": "e", "at": 2, "type": "erase", "target": "zz"}])
        base = "/tracks/replay/0/program/events"
        self.assertEqual(got[f"{base}/0/speed"]["fix"][0]["value"], 2.0)
        self.assertIn(f"{base}/1/target", got)
        d = scene()
        d["tracks"]["replay"][0]["program"] = {"schema_version": 1}
        e = by(v(d, level="refs"), "/tracks/replay/0/program/events")[0]
        self.assertEqual(e["code"], "E_REPLAY_EVENT")


# 14 ----------------------------------------------------------------------------------------------
class T14GazeTargetError(unittest.TestCase):
    def test_typo_is_an_error_with_fix(self):
        doc = scene()
        doc["tracks"]["gaze"].append({"actor": "ada", "at": "L2.start", "target": "bor"})
        iss = by(v(doc), "/tracks/gaze/2/target")
        self.assertEqual([d["code"] for d in iss], ["E_UNKNOWN_TARGET"])
        self.assertEqual(iss[0]["fix"][0]["value"], "bo")
        self.assertEqual(iss[0]["severity"], "error")


# 16 ----------------------------------------------------------------------------------------------
class T16OnlySchemaTimeFields(unittest.TestCase):
    def test_free_form_bags_and_odd_marker_names(self):
        doc = scene()
        doc["markers"]["to"] = {"at": "L1.end"}
        doc["markers"]["program"] = {"at": "L1.ending"}
        doc["tracks"]["graphics"][0]["params"] = {"name": "x", "role": "y"}
        doc["tracks"]["events"] = [{"at": "L1.start", "type": "zoom", "params": {"at": "max", "to": "wide"}}]
        doc["cast"][0]["voice"] = {"prompt": "v", "tts": {"from": "hf"}}
        doc["props"][0]["transform"] = {"at": "desk"}
        doc["audio"]["music"] = [{"from": "intro", "to": "outro", "path": "m.wav"}]
        paths = {d["path"] for d in by(spec.check(doc)) + by(v(doc, level="refs"), code="E_TIME_REF")}
        self.assertEqual({p for p in paths if p.endswith(("/to", "/at", "/from"))}, {"/markers/program/at"})


# 17 ----------------------------------------------------------------------------------------------
class T17PilotPlanLevel(unittest.TestCase):
    def test_pilot_valid_with_show_vocab(self):
        doc = im.from_v3_script(PILOT, show="demo_show")
        errs = errors(v(doc, caps=_Caps.with_fixture_vocab()))
        self.assertEqual([e for e in errs if e["code"] == "E_UNKNOWN_GESTURE"], [])

    def test_missing_show_vocab_is_named(self):
        doc = im.from_v3_script(PILOT, show="demo_sports")      # this show has no vocab.json
        e = [d for d in errors(v(doc, caps=describe(show="demo_sports"))) if d["code"] == "E_UNKNOWN_GESTURE"]
        self.assertTrue(e and all("vocab.json" in d["message"] for d in e))

    def test_the_shows_own_vocabulary_leaves_no_errors(self):
        doc = im.from_v3_script(PILOT, show="demo_show")
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        del os.environ["STARFORGE_SHOW_VOCAB"]          # read shows/demo_show/vocab.json
        self.assertEqual(errors(validate_scene(doc, level="plan")), [])


# 18 + 23 + 24 ------------------------------------------------------------------------------------
class T18WriteSafety(unittest.TestCase):
    def test_patch_scene_refuses_non_scene_even_forced(self):
        p = fresh("registry_copy", (ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))
        before = p.read_bytes()
        r = api.patch_scene(rel(p), [{"op": "remove", "path": "/shows"}], if_rev=0, force=True)
        self.assertEqual(r["code"], "E_NOT_A_SCENE")
        self.assertEqual(p.read_bytes(), before)
        r = api.patch_scene(rel(fresh("s", SCENE_MIN.read_text(encoding="utf-8"))),
                            [{"op": "remove", "path": "/schema"}], if_rev=0, force=True)
        self.assertEqual(r["code"], "E_NOT_A_SCENE")

    def test_cli_validate_write(self):
        p = fresh("cli_registry", (ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))
        before = p.read_bytes()
        rc = run_cli("validate", rel(p), "--fix", "--write", "--json")
        self.assertEqual(p.read_bytes(), before, "a non-scene is never rewritten")
        self.assertNotEqual(rc.returncode, 0)
        b = fresh("cli_broken", BROKEN.read_text(encoding="utf-8"))
        out = json.loads(run_cli("validate", rel(b), "--fix", "--write", "--json").stdout)
        self.assertFalse(out["write"]["written"])
        self.assertEqual(load(b)["rev"], load(BROKEN).get("rev", 0))
        doc = scene()
        doc["tracks"]["gestures"][1]["gesture"] = "nodd"
        g = fresh("cli_fixable", json.dumps(doc))
        out = json.loads(run_cli("validate", rel(g), "--fix", "--write", "--agent-id", "test:review", "--json").stdout)
        self.assertTrue(out["write"]["ok"], out.get("write"))
        self.assertFalse(out["write"]["forced"])
        self.assertEqual((load(g)["rev"], load(g)["tracks"]["gestures"][1]["gesture"]), (1, "nod"))

    def test_protected_paths(self):
        for path in (".mcp.json", "shows/registry.json", "presenters/x/profile.json",
                     "production/v3/studio_vocab.json", "fixtures/scene_min.json"):
            r = api.patch_scene(path, [], if_rev=999)
            self.assertIn(r["code"], ("E_PATH_PROTECTED", "E_FILE_NOT_FOUND"), path)
        self.assertEqual(api.patch_scene("shows/registry.json", [], if_rev=999)["code"], "E_PATH_PROTECTED")
        r = api.scaffold_scene("demo_show", out="starforge/schemas/scene.schema.json")
        self.assertEqual((r["code"], r["issues"][0]["path"]), ("E_PATH_PROTECTED", "/out"))
        r = api.assemble_episode({"schema_version": 1, "items": []}, out="production/x.mp4")
        self.assertEqual(r["code"], "E_PATH_PROTECTED")
        self.assertIsNone(write_problem(ROOT / "output" / ".starforge" / "x.json", ROOT))
        self.assertIsNotNone(write_problem(ROOT / "README.md", ROOT))


# 19 + 20 -----------------------------------------------------------------------------------------
class T19PhraseResolution(unittest.TestCase):
    TABLE = {"L1": {"start": 1.0, "end": 2.4, "words": [
        {"word": "the", "start": 1.0, "end": 1.2}, {"word": "wall", "start": 1.2, "end": 1.6},
        {"word": "is", "start": 1.6, "end": 1.8}, {"word": "the", "start": 1.8, "end": 2.0},
        {"word": "wall.", "start": 2.0, "end": 2.4}]},
        "L2": {"start": 3.0, "end": 4.0, "words": [{"word": "apple-green", "start": 3.0, "end": 3.5},
                                                   {"word": "paint", "start": 3.5, "end": 4.0}]}}

    def test_nth_occurrence_end(self):
        self.assertEqual(tr.resolve({"cue": "L1", "phrase": "the wall", "occurrence": 2, "edge": "end"}, self.TABLE), 2.4)
        self.assertEqual(tr.resolve({"cue": "L1", "phrase": "the wall", "edge": "end"}, self.TABLE), 1.6)
        self.assertEqual(tr.resolve("L1.word:the wall#2", self.TABLE), 1.8)

    def test_hyphenated_timed_words(self):
        self.assertEqual(tr.resolve("L2.word:apple green", self.TABLE), 3.0)
        green = tr.resolve("L2.word:green", self.TABLE)
        self.assertTrue(3.0 < green < 3.5)
        self.assertEqual(tr.resolve({"cue": "L2", "phrase": "apple-green", "edge": "end"}, self.TABLE), 3.5)
        doc = scene()
        doc["lines"][1].update(text="Apple-green paint", timing={"start": 3.0, "duration": 1.0,
                                                                 "words": self.TABLE["L2"]["words"]})
        doc["tracks"]["gestures"][0]["at"] = "L2.word:green"
        self.assertEqual(by(v(doc, level="refs"), "/tracks/gestures/0/at"), [])
        doc["tracks"]["gestures"][0]["at"] = "L2.word:apple-green"
        self.assertEqual(by(v(doc, level="refs"), "/tracks/gestures/0/at")[0]["fix"][0]["value"], "L2.word:apple green")


# 21 ----------------------------------------------------------------------------------------------
class T21V3RoundTrip(unittest.TestCase):
    CASES = {
        "null cast value": {"schema_version": 3, "episode_id": "e", "title": "t", "cast": {"a": None},
                            "lines": [{"id": "L1", "speaker": "a", "text": "hi"}]},
        "v1 (no schema_version)": {"episode_id": "e", "cast": {"a": "voice"}, "lines": [{"id": "L1", "speaker": "a",
                                                                                        "text": "hi"}]},
        "no episode_id": {"schema_version": 3, "title": "Hello There", "cast": {}, "lines": []},
        "episode_id null": {"schema_version": 3, "episode_id": None, "title": "t", "cast": {}, "lines": []},
        "title null": {"schema_version": 3, "episode_id": "e", "title": None, "cast": {}, "lines": []},
        "bool seg, int pause, odd gain": {"schema_version": 3, "episode_id": "e", "cast": {"a": {}}, "lines": [
            {"id": "L1", "speaker": "a", "text": "hi", "seg": True, "pause_before": 1, "audio_gain": "loud"}]},
    }

    def test_lossless(self):
        for name, src in self.CASES.items():
            d = im.from_v3_script(copy.deepcopy(src))
            stored = json.loads(json.dumps(spec.dump(spec.parse_scene(d))))
            report: list = []
            back = cp.to_v3_script(spec.parse_scene(stored), report=report)
            self.assertEqual(spec.canonical_json(back), spec.canonical_json(src), name)
            self.assertEqual(report, [], name)

    def test_bool_segment_rejected_by_schema(self):
        doc = scene()
        doc["lines"][0]["segment"] = True
        self.assertEqual(by(spec.schema_issues(doc), "/lines/0/segment")[0]["code"], "E_SCHEMA_TYPE")


# 22 ----------------------------------------------------------------------------------------------
class T22FileSuggestions(unittest.TestCase):
    def test_misspelt_file_gets_candidates(self):
        doc = scene()
        doc["tracks"]["broll"] = [{"from": "L1.start", "to": "L1.end", "path": "fixtures/scene_mni.json",
                                   "licence": "CC0"}]
        e = by(v(doc, level="refs"), "/tracks/broll/0/path")[0]
        self.assertEqual(e["code"], "E_FILE_MISSING")
        self.assertIn("fixtures/scene_min.json", e["did_you_mean"])


# 25 ----------------------------------------------------------------------------------------------
class T25NoNetworkPaths(unittest.TestCase):
    UNC = ("//nohost.invalid/share/x.wav", "\\\\nohost.invalid\\share\\x.wav", "\\\\?\\C:\\x.wav", "\\\\.\\pipe\\x")

    def test_unc_refused_before_any_resolve(self):
        calls = []
        real = pathlib.Path.resolve

        def spy(self, *a, **k):
            if str(self).replace("/", "\\").startswith("\\\\"):
                calls.append(str(self))
            return real(self, *a, **k)

        with mock.patch.object(pathlib.Path, "resolve", spy):
            for u in self.UNC:
                self.assertEqual(api.lipsync(u)["code"], "E_PATH_OUTSIDE_STUDIO", u)
                self.assertEqual(api.validate_scene(path=u)["code"], "E_PATH_OUTSIDE_STUDIO", u)
                doc = scene()
                doc["tracks"]["broll"] = [{"from": "L1.start", "to": "L1.end", "path": u, "licence": "CC0"}]
                self.assertEqual(by(v(doc, level="refs"), "/tracks/broll/0/path")[0]["code"], "E_PATH_OUTSIDE_STUDIO")
        self.assertEqual(calls, [])
        for u in self.UNC + ("../x.json", "output/../../x.json"):
            self.assertIsNone(lexical(u, ROOT), u)
        self.assertIsNotNone(lexical("output/x.json", ROOT))


# 26 ----------------------------------------------------------------------------------------------
class T26CliJsonArgumentErrors(unittest.TestCase):
    def test_parse_errors_are_json(self):
        r = run_cli("validate", "--json")
        out = json.loads(r.stdout)
        self.assertEqual((r.returncode, out["code"], out["issues"][0]["path"]), (2, "E_BAD_ARGUMENT", "/scene"))
        r = run_cli("validat", "x.json", "--json")
        out = json.loads(r.stdout)
        self.assertEqual(out["issues"][0]["did_you_mean"][0], "validate")
        r = run_cli("list", "--json")
        self.assertEqual(json.loads(r.stdout)["issues"][0]["path"], "/kind")
        self.assertEqual(cli.main(["validate", "--json", "--levle", "plan", "x"]), 2)


# 27 ----------------------------------------------------------------------------------------------
class T27RundownMediaInsideStudio(unittest.TestCase):
    def test_outside_media_refused(self):
        for bad in ("../outside.mp4", "C:/Windows/win.ini", "//nohost.invalid/share/x.mp4", "output/../../x.mp4"):
            r = api.assemble_episode({"schema_version": 1, "items": [{"id": "a", "type": "media", "path": bad}],
                                      "transitions": []}, validate_only=True)
            self.assertEqual((r["code"], r["issues"][0]["path"]), ("E_PATH_OUTSIDE_STUDIO", "/items/0/path"), bad)
        r = api.assemble_episode({"schema_version": 1, "items": [
            {"id": "a", "type": "still", "path": "x.png", "duration": 1, "audio": "../a.wav"}]}, validate_only=True)
        self.assertEqual(r["issues"][0]["path"], "/items/0/audio")


# 28 ----------------------------------------------------------------------------------------------
class T28FetchManifest(unittest.TestCase):
    def test_doctor_checks_manifest(self):
        fm = api.doctor()["fetch_manifest"]
        self.assertTrue(fm["present"])
        rh = next(e for e in fm["entries"] if e["id"] == "rhubarb")
        self.assertTrue(rh["pinned"])
        if rh["local_present"]:
            self.assertTrue(rh["sha256_ok"])
        self.assertIn("W_FETCH_UNPINNED", {i["code"] for i in fm["issues"]})


if __name__ == "__main__":
    unittest.main()
