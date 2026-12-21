"""Capability registry: describe() / list_assets() (starforge.capabilities/1). Offline, no GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

import jsonschema  # noqa: E402

import hermetic  # noqa: E402

import starforge  # noqa: E402
from starforge.registry import RegistryError, describe, list_assets  # noqa: E402
from starforge.registry import avatars as reg_avatars  # noqa: E402

FIX = ROOT / "fixtures" / "registry"
STUDIO_VOCAB = FIX / "studio_vocab.json"
SHOW_VOCAB = FIX / "show_vocab_demo_show.json"
CACHE = ROOT / "output" / ".starforge" / "test_registry" / "avatars"  # fixed path: overwritten, never piles up
SCHEMA = json.loads((ENGINE / "schemas" / "capabilities.schema.json").read_text(encoding="utf-8"))
HEAVY = ("warp", "torch", "bpy", "newton")


# Hermetic presenters (env STARFORGE_PRESENTERS_DIR, see hermetic.py): avatar variants are approved in the
# live profiles after QA, so this module reads fixture profiles with one approved v1 per presenter plus the
# candidate variant hermetic.CANDIDATE_ID. Started per module so the pin never leaks into other modules.
_PIN = hermetic.pin(presenters="with_candidate")


def setUpModule():
    _PIN.start()


def tearDownModule():
    _PIN.stop()


def _validate(doc):
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    errors = sorted(jsonschema.Draft202012Validator(SCHEMA).iter_errors(doc), key=lambda e: list(e.path))
    return [f"{'/'.join(map(str, e.path))}: {e.message}" for e in errors]


class TestDescribe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = describe(cache_dir=CACHE)
        cls.registry = json.loads((ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))

    def test_validates_against_schema(self):
        self.assertEqual(_validate(self.doc), [])
        self.assertEqual(self.doc["schema"], "starforge.capabilities/1")
        self.assertEqual(self.doc["issues"], [], self.doc["issues"])

    def test_with_fixture_vocab_validates(self):
        doc = describe(cache_dir=CACHE, studio_vocab=STUDIO_VOCAB, show_vocab={"demo_show": SHOW_VOCAB})
        self.assertEqual(_validate(doc), [])

    def test_three_presenters_and_voices(self):
        ids = [p["id"] for p in self.doc["presenters"]]
        self.assertEqual(ids, self.registry["presenters"])
        self.assertEqual(len(ids), 3)
        self.assertEqual([v["id"] for v in self.doc["voices"]], ids)
        for p in self.doc["presenters"]:
            self.assertEqual(p["avatar"], f"{p['id']}@v1")
            self.assertEqual(p["voice"], p["id"])
        self.assertTrue(all(v["engine"] for v in self.doc["voices"]))

    def test_shows_and_layouts(self):
        self.assertEqual([s["id"] for s in self.doc["shows"]], list(self.registry["shows"]))
        for s in self.doc["shows"]:
            self.assertEqual({lay["orientation"] for lay in s["layouts"]}, {"landscape", "portrait"})
        self.assertEqual(len(self.doc["layouts"]), sum(len(s["layouts"]) for s in self.doc["shows"]))

    def test_four_v1_avatars_with_real_expressions(self):
        v1 = [a for a in self.doc["avatars"] if a["path"].startswith("shared_assets/avatars/vrm/")]
        self.assertEqual(len(v1), 4)
        self.assertEqual(sorted(a["file_id"] for a in v1), ["ada_body", "bo_body", "cy_body", "spare_body"])
        for a in v1:
            self.assertTrue(a["exists"])
            self.assertEqual(a["vrm_version"], "0.x")
            self.assertTrue(a["fingers"], a["id"])  # v1 avatars do have finger bones
            self.assertEqual(a["finger_chains"]["leftIndex"],
                             ["leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal"])
            self.assertTrue(a["has"]["upperChest"])
            self.assertTrue({"aa", "ih", "ou", "ee", "oh", "blink"} <= set(a["expressions"]), a["expressions"])
            self.assertEqual(a["canonical_map"]["a"], "aa")
            self.assertTrue(a["licence"]["commercial_ok"])
            # The conformance tooling writes starforge.avatar/1 sidecars beside the v1 VRMs; status follows the sidecar (unverified without one), and publishing
            # needs it approved AND an approved presenter-profile variant AND the commercial flag.
            sc = json.loads((ROOT / a["status_source"]).read_text(encoding="utf-8"))                 if a["status_source"] != "default" else None
            self.assertEqual(a["status"], sc["status"] if sc else "unverified")
            self.assertEqual(a["publish_ok"], a["status"] == "approved" and a["profile_status"] == "approved"
                             and a["licence"]["commercial_ok"])
            self.assertEqual(len(a["sha256"]), 64)
            self.assertTrue(a["validation"]["ok"], a["validation"])
        rich = next(a for a in v1 if a["file_id"] == "cy_body")
        self.assertEqual(rich["canonical_map"]["joy"], "happy")
        self.assertEqual(rich["canonical_map"]["fun"], "relaxed")
        self.assertEqual(rich["canonical_map"]["sorrow"], "sad")
        self.assertEqual(rich["canonical_map"]["blink_l"], "blinkLeft")
        self.assertTrue({"happy", "angry", "sad", "relaxed", "blinkLeft", "blinkRight"} <= set(rich["expressions"]))
        self.assertIn("surprised", rich["missing_expressions"])
        self.assertIn("joy", [e["name"] for e in rich["native_expressions"]])
        self.assertEqual(rich["spring_group_count"], 1)
        self.assertEqual(rich["look_at"]["type"], "bone")
        thin = next(a for a in v1 if a["file_id"] == "bo_body")
        self.assertNotIn("happy", thin["expressions"])
        self.assertIn("happy", thin["missing_expressions"])
        # profile-referenced avatars are registered under <presenter>@v1; the spare one is not
        spare = next(a for a in v1 if a["file_id"] == "spare_body")
        self.assertFalse(spare["registered"])
        self.assertIsNone(spare["presenter"])
        self.assertTrue(all(a["registered"] for a in v1 if a is not spare))

    def test_avatar_cache_written_only_under_output(self):
        before = sorted(p.name for p in (ROOT / "shared_assets" / "avatars").rglob("*.capabilities.json"))
        describe(cache_dir=CACHE, section="avatars")
        after = sorted(p.name for p in (ROOT / "shared_assets" / "avatars").rglob("*.capabilities.json"))
        self.assertEqual(before, after)
        cached = list(CACHE.glob("*.capabilities.json"))
        self.assertGreaterEqual(len(cached), 4)
        again = describe(cache_dir=CACHE, section="avatars")["avatars"]
        self.assertTrue(all(a["cache"] == "hit" for a in again if a["exists"]))
        fresh = describe(cache_dir=None, section="avatars")["avatars"]
        self.assertEqual([a["sha256"] for a in again], [a["sha256"] for a in fresh])

    def test_gestures_generic_and_show_agnostic(self):
        ids = {g["id"] for g in self.doc["gestures"]}
        for want in ("point", "lean_in", "idle", "nod", "shrug", "open_palm", "wave", "hands_on_desk",
                     "cross_arms", "head_tilt", "look"):
            self.assertIn(want, ids)
        self.assertNotIn("grab_dial", ids)  # a show extra; lives in shows/<id>/vocab.json
        self.assertTrue(all(g["source"] == "engine" for g in self.doc["gestures"]))

    def test_registry_files_name_no_show_or_presenter(self):
        banned = set(self.registry["shows"]) | set(self.registry["presenters"])
        for sid in self.registry["shows"]:
            banned.add(json.loads((ROOT / self.registry["shows"][sid]["config"]).read_text(encoding="utf-8"))["name"])
        files = [*(ENGINE / "registry").rglob("*.py"), *(ENGINE / "registry").rglob("*.json"),
                 ENGINE / "schemas" / "capabilities.schema.json"]
        for f in files:
            text = f.read_text(encoding="utf-8").lower()
            for name in banned:
                self.assertNotRegex(text, rf"(?<![a-z]){name.lower()}(?![a-z])", f"{f} mentions {name!r}")

    def test_show_vocab_and_renderer_vocab_merge(self):
        doc = describe(show="demo_show", cache_dir=CACHE, studio_vocab=STUDIO_VOCAB,
                       show_vocab={"demo_show": SHOW_VOCAB})
        g = {x["id"]: x for x in doc["gestures"]}
        self.assertEqual(g["grab_dial"]["source"], "show:demo_show")
        self.assertEqual(g["grab_dial"]["shows"], ["demo_show"])
        self.assertEqual(g["grab_dial"]["backends"]["studio_blender"], "implemented")  # renderer truth wins
        self.assertEqual(g["nod"]["backends"]["studio_blender"], "unimplemented")
        self.assertIn("agree", g["nod"]["aliases"])
        self.assertEqual(g["nod"]["source"], "engine")
        self.assertEqual([s["id"] for s in doc["sets"]], ["panel_desk"])
        self.assertIn("seat_left", doc["sets"][0]["marks"])
        self.assertIn("seat_right", {m["id"] for m in doc["marks"]})
        cams = {c["id"]: c for c in doc["cameras"]}
        self.assertEqual(cams["wide"]["shot_types"], ["ext_wide"])
        self.assertEqual({p["id"] for p in doc["props"]}, {"fan"})
        self.assertEqual({s["id"] for s in doc["sfx"]}, {"drumroll", "fan_whir"})
        st = {s["id"]: s for s in doc["camera_shot_types"]}
        self.assertEqual(st["cu_single"]["maps_to"], "cu_{actor}")
        expr = {e["id"]: e for e in doc["expressions"]}
        self.assertIsNone(expr["surprised"]["renderer_map"])
        # another show does not see this show's extras
        other = next(s for s in self.registry["shows"] if s != "demo_show")
        doc2 = describe(show=other, cache_dir=CACHE, studio_vocab=STUDIO_VOCAB,
                        show_vocab={"demo_show": SHOW_VOCAB})
        self.assertNotIn("grab_dial", {x["id"] for x in doc2["gestures"]})
        self.assertEqual(doc2["sets"], [])
        self.assertEqual(doc2["props"], [])

    def test_no_studio_vocab_means_empty_sets_with_note(self):
        missing = ROOT / "output" / ".starforge" / "test_registry" / "does_not_exist.json"
        doc = describe(cache_dir=CACHE, studio_vocab=missing, section="sets")
        self.assertEqual(doc["sets"], [])
        self.assertTrue(any("Renderer vocabulary not exported" in n for n in doc["notes"]))

    def test_lighting_replay_graphics_transitions(self):
        L = starforge.component("studio_lighting")
        self.assertEqual([p["id"] for p in self.doc["lighting_presets"]], list(L.STUDIO_LIGHTING_PRESETS))
        self.assertTrue(all(p["lights"] and p["desc"] for p in self.doc["lighting_presets"]))
        from starforge.replay import timeline as T
        self.assertEqual(set(self.doc["replay"]["event_types"]), T.ALL_TYPES)
        self.assertEqual(self.doc["replay"]["speeds"], [0.25, 0.5, 1.0, 2.0])
        self.assertEqual({g["id"] for g in self.doc["graphics"]}, T.GRAPHIC)
        import ast
        src = (ENGINE / "edit" / "assemble.py").read_text(encoding="utf-8")
        live = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "TRANSITION_TYPES" for t in n.targets))
        self.assertEqual({t["id"] for t in self.doc["transitions"]}, set(live))

    def test_qa_gate_loudness_matches_assembler(self):
        gate = next(g for g in self.doc["qa_gates"] if g["id"] == "audio.loudness")
        import ast
        src = (ENGINE / "edit" / "assemble.py").read_text(encoding="utf-8")
        audio = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign)
                     and any(getattr(t, "id", None) == "AUDIO_DEFAULTS" for t in n.targets))
        self.assertEqual(gate["threshold"]["target_lufs"], audio["target_lufs"])
        self.assertIn("licence.assets", {g["id"] for g in self.doc["qa_gates"]})

    def test_components_cover_registry_with_metadata(self):
        comps = {c["name"]: c for c in self.doc["components"]}
        for name, (kind, _target) in starforge.COMPONENTS.items():
            self.assertIn(name, comps)
            c = comps[name]
            self.assertTrue(c["registered"])
            self.assertEqual(c["kind"], kind)
            self.assertNotEqual(c["status"], "unknown", name)
            self.assertIn(c["runtime"], ("base", "venv-newton", "blender", "embedded-3.13", "venv-hymotion"))
            self.assertIn("required", c["network"])
            self.assertTrue(c["licence"])
        self.assertEqual(comps["props_trellis"]["status"], "blocked")
        self.assertFalse(comps["props_trellis"]["registered"])
        self.assertFalse(comps["props_trellis"]["commercial_ok"])
        self.assertIn("LICENSE_RECORD.json", comps["props_trellis"]["reason"])
        self.assertTrue(comps["ingest"]["network"]["required"])

    def test_tools_listed_with_status(self):
        tools = {t["name"]: t for t in self.doc["tools"]}
        for name in ("describe", "list_assets", "get_schema", "validate_scene", "patch_scene", "scaffold_scene",
                     "lipsync", "render_preview", "render_final", "assemble_episode"):
            self.assertIn(name, tools)
            self.assertIn(tools[name]["status"], ("implemented", "planned"))
        self.assertEqual(tools["describe"]["status"], "implemented")
        self.assertEqual(tools["list_assets"]["status"], "implemented")


class TestArgumentErrors(unittest.TestCase):
    def test_unknown_show(self):
        with self.assertRaises(RegistryError) as cm:
            describe(show="demo_shw", cache_dir=None)
        (iss,) = cm.exception.issues
        self.assertEqual(iss["code"], "E_UNKNOWN_SHOW")
        self.assertEqual(iss["path"], "/show")
        self.assertEqual(iss["severity"], "error")
        self.assertEqual(iss["did_you_mean"][0], "demo_show")
        self.assertEqual(iss["fix"], [{"op": "replace", "path": "/show", "value": "demo_show"}])

    def test_unknown_kind_and_section(self):
        with self.assertRaises(RegistryError) as cm:
            list_assets("gestrue")
        (iss,) = cm.exception.issues
        self.assertEqual((iss["code"], iss["path"]), ("E_UNKNOWN_KIND", "/kind"))
        self.assertIn("gesture", iss["did_you_mean"])
        self.assertEqual(iss["fix"][0]["path"], "/kind")
        with self.assertRaises(RegistryError) as cm:
            describe(section="avatar", cache_dir=None)
        self.assertEqual(cm.exception.issues[0]["did_you_mean"][0], "avatars")


class TestListAssets(unittest.TestCase):
    def test_kinds_and_query(self):
        self.assertEqual([g["id"] for g in list_assets("gesture", query="lean")], ["lean_in"])
        self.assertEqual(list_assets("gestures", query="lean"), list_assets("gesture", query="lean"))
        avatars = list_assets("avatar", query="cy_body", cache_dir=CACHE)
        # The fixture profile registers the VRM 1.0 roundtrip of the same model as a 'candidate' variant: it is
        # listed, but can never be published; only the human-approved v1 can.
        self.assertEqual([a["id"] for a in avatars if a["registered"]], [hermetic.APPROVED_ID, hermetic.CANDIDATE_ID])
        self.assertEqual([a["id"] for a in avatars if a["publish_ok"]], [hermetic.APPROVED_ID])
        by_id = {a["id"]: a for a in avatars}
        self.assertEqual(by_id[hermetic.APPROVED_ID]["profile_status"], "approved")
        cand = by_id[hermetic.CANDIDATE_ID]
        self.assertEqual((cand["path"], cand["profile_status"], cand["publish_ok"]),
                         (hermetic.CANDIDATE_VRM, "candidate", False))
        self.assertTrue(any("E_AVATAR_CANDIDATE_FINAL" in b for b in cand["publish_blockers"]), cand)
        for a in avatars:
            if not a["registered"]:
                self.assertFalse(a["publish_ok"], a)
        self.assertEqual({e["id"] for e in list_assets("replay_event") if e["group"] == "drawing"},
                         {"circle", "arrow", "trajectory", "freehand", "cross", "highlight", "label"})
        self.assertEqual([e["id"] for e in list_assets("replay_event", query="ellipse")], ["circle"])
        blocked = [c["id"] for c in list_assets("component") if c["status"] == "blocked"]
        self.assertEqual(blocked, ["props_trellis"])
        self.assertEqual(len(list_assets("presenter", show="demo_show")), 3)
        lay = list_assets("layout", show="demo_show")
        self.assertEqual({x["id"] for x in lay}, {"episode", "short"})

    def test_show_filtered_presenters_have_roles(self):
        other = [s for s in json.loads((ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))["shows"]]
        for sid in other:
            pres = list_assets("presenter", show=sid)
            self.assertTrue(all(p.get("role") for p in pres))


class TestSidecarStatus(unittest.TestCase):
    def test_sidecar_rules(self):
        sha = "ab" * 32
        sc = {"schema": "starforge.avatar/1", "vrm_sha256": sha, "vrm_version": "0.x", "status": "approved",
              "provenance": {"note": "test"}}
        self.assertEqual(reg_avatars.status_from_sidecar(sc, sha), ("approved", []))
        self.assertEqual(reg_avatars.status_from_sidecar(None, sha), ("unverified", []))
        status, issues = reg_avatars.status_from_sidecar(sc, "0" * 64, pointer="/avatars/3")
        self.assertEqual(status, "unverified")
        self.assertEqual(issues[0]["code"], "W_SIDECAR_STALE")
        self.assertEqual(issues[0]["path"], "/avatars/3/sha256")
        status, issues = reg_avatars.status_from_sidecar({**sc, "status": "great"}, sha)
        self.assertEqual((status, issues[0]["code"]), ("unverified", "W_SIDECAR_INVALID"))


class TestIsolation(unittest.TestCase):
    def test_no_heavy_imports_and_fast(self):
        code = (
            "import json, sys, time\n"
            "t = time.perf_counter()\n"
            "from starforge.registry import describe\n"
            f"d = describe(cache_dir={str(CACHE)!r})\n"
            "dt = time.perf_counter() - t\n"
            f"print(json.dumps({{'heavy': [m for m in {HEAVY!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)], 'dt': dt, 'n': len(d['avatars'])}}))\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(res["heavy"], [])
        self.assertLess(res["dt"], 3.0)
        self.assertGreaterEqual(res["n"], 4)

    def test_import_alone_loads_no_component(self):
        code = ("import sys\nimport starforge.registry\n"
                "print([m for m in sys.modules if m.startswith('starforge._legacy_') or m == 'numpy'])")
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_cli(self):
        out = subprocess.run([sys.executable, "-m", "starforge.registry", "list", "gestrue", "--compact"], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 2)
        self.assertEqual(json.loads(out.stdout)["issues"][0]["code"], "E_UNKNOWN_KIND")
        out = subprocess.run([sys.executable, "-m", "starforge.registry", "describe", "--section", "tools", "--compact"],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout)["schema"], "starforge.capabilities/1")

    def test_loose_avatar_scan_pin(self):
        """Env STARFORGE_AVATAR_SCAN (hermetic.py) pins which studio dir is scanned for loose, unregistered VRMs:
        work-in-progress VRMs dropped elsewhere under shared_assets/avatars/ never reach the registry, and
        profile-registered VRMs are listed whatever the scan."""
        self.assertEqual(os.environ.get(hermetic.AVATAR_SCAN_ENV), hermetic.FROZEN_LOOSE_AVATARS, "module pin")
        frozen = describe(section="avatars", cache_dir=CACHE)["avatars"]
        loose = [a for a in frozen if not a["registered"]]
        self.assertTrue(loose)
        self.assertTrue(all(a["path"].startswith(hermetic.FROZEN_LOOSE_AVATARS + "/") for a in loose), loose)
        self.assertFalse([a for a in loose if a["publish_ok"]], "an unregistered VRM is never publishable")
        registered = sorted(a["id"] for a in frozen if a["registered"])
        self.assertIn(hermetic.CANDIDATE_ID, registered)          # vrm_v2/, outside the scan, still listed
        with hermetic.pin(loose_avatars="none"):
            only_reg = describe(section="avatars", cache_dir=CACHE)["avatars"]
        self.assertTrue(all(a["registered"] for a in only_reg), only_reg)
        self.assertEqual(sorted(a["id"] for a in only_reg), registered)
        with hermetic.pin(loose_avatars=hermetic.LIVE), mock.patch.dict(os.environ):
            os.environ.pop(hermetic.AVATAR_SCAN_ENV, None)   # unpinned: the engine default scans all of avatars/
            live = describe(section="avatars", cache_dir=CACHE)["avatars"]
        self.assertLessEqual({a["path"] for a in frozen}, {a["path"] for a in live})
        with self.assertRaises(ValueError):
            hermetic.pin(loose_avatars="shared_assets/no_such_dir")


if __name__ == "__main__":
    unittest.main()
