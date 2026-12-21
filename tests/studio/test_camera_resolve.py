"""Camera locks: to_render_doc keeps subject/until and resolves generic shot types via shot_type_map.

Hermetic: the renderer vocabulary is the committed fixture (fixtures/registry/
studio_vocab.json) passed explicitly; the env pin keeps every default lookup off the live export.
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from starforge.project import ENGINE, ROOT

from starforge import spec  # noqa: E402
from starforge.registry import cameras as C  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402

FIX = ROOT / "fixtures"
SCENE_MIN = FIX / "scene_min.json"
VOCAB_PATH = FIX / "registry" / "studio_vocab.json"
VOCAB = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
# fixture: cameras wide, two_cy_bo, cu_ada, insert_fan;
# shot_type_map ext_wide->wide, cu_single->cu_{actor}, insert_prop->insert_{prop}, two_shot->two_{a}_{b}
WORDS = [{"word": w, "start": 2.0 + 0.3 * i, "end": 2.25 + 0.3 * i}
         for i, w in enumerate(["Nobody", "trusts", "the", "almanac"])]
RESOLVED = {"lines": {"L1": {"start": 0.3, "duration": 1.5}, "L2": {"start": 2.0, "duration": 1.4, "words": WORDS},
                      "L3": {"start": 3.2, "duration": 1.0}}}
LOCK = "/tracks/camera/locks/0"


def scene(*locks):
    doc = json.loads(SCENE_MIN.read_text(encoding="utf-8"))
    doc["tracks"]["camera"]["locks"] = [dict(lk) for lk in locks]
    return doc


def render(*locks, vocab=VOCAB, report=None):
    doc = cp.to_render_doc(scene(*locks), RESOLVED, vocab=vocab, report=report)
    return [e for e in doc["events"] if e["type"] == "camera"]


def failure(*locks, vocab=VOCAB):
    """Issues of the SpecError that compiling these locks raises, by (code, path)."""
    try:
        render(*locks, vocab=vocab)
    except spec.SpecError as e:
        return {(i["code"], i["path"]): i for i in e.issues}
    raise AssertionError(f"no SpecError for {locks}")


class TestRenderDocCameraLocks(unittest.TestCase):
    def test_generic_shot_resolves_and_keeps_subject(self):
        ev = render({"at": "L2.start", "shot": "cu_single", "subject": "ada"})
        self.assertEqual(ev, [{"type": "camera", "shot": "cu_single", "camera": "cu_ada", "subject": "ada",
                               "time": 2.0}])

    def test_named_camera_lock_preserves_subject_until_and_min_hold(self):
        # to_render_doc compiles for a render backend (default: the
        # one whose renderer id the vocabulary names, here the legacy studio_blender, which ignores camera
        # until/min_hold and so omits them with W_BACKEND_UNSUPPORTED). The stage backend plays them.
        lock = {"at": "L2.start", "to": "L3.end", "camera": "wide", "shot": "ext_wide", "subject": "bo",
                "min_hold": 1.0}
        ev = [e for e in cp.to_render_doc(scene(lock), RESOLVED, vocab=VOCAB, backend="stage")["events"]
              if e["type"] == "camera"][0]
        self.assertEqual((ev["camera"], ev["shot"], ev["subject"], ev["until"], ev["min_hold"]),
                         ("wide", "ext_wide", "bo", 4.2, 1.0))

    def test_legacy_named_shot_unchanged(self):
        # a lock written the v3 way (named camera as 'shot', no subject) emits exactly the old event shape
        self.assertEqual(render({"at": "L2.start", "shot": "cu_ada"}),
                         [{"type": "camera", "shot": "cu_ada", "time": 2.0}])

    def test_pair_resolves_in_either_order(self):
        for pair in (["cy", "bo"], ["bo", "cy"]):
            ev = render({"at": "L2.start", "shot": "two_shot", "subject": pair})[0]
            self.assertEqual(ev["camera"], "two_cy_bo")
            self.assertEqual(ev["subject"], pair)

    def test_prop_insert_and_subjectless_type(self):
        self.assertEqual(render({"at": "L2.start", "shot": "insert_prop", "subject": "fan"})[0]["camera"],
                         "insert_fan")
        self.assertEqual(render({"at": "L2.start", "shot": "ext_wide"})[0]["camera"], "wide")

    def test_missing_subject_frames_current_speaker(self):
        ev = render({"at": "L2.start", "shot": "cu_single"})[0]
        self.assertEqual((ev["camera"], ev["subject"], ev["subject_auto"]), ("cu_ada", "ada", True))
        # a cut on a punch line's end (marker:punch = L3.end) stays on that line's speaker
        templated = {"cameras": {"cu_{actor}": {}}, "shot_type_map": {"cu_single": "cu_{actor}"}}
        ev = render({"at": "marker:punch", "shot": "cu_single"}, vocab=templated)[0]
        self.assertEqual((ev["camera"], ev["subject"], ev["time"]), ("cu_bo", "bo", 4.2))

    def test_mapped_template_without_camera_errors_with_did_you_mean(self):
        got = failure({"at": "L2.start", "shot": "cu_single", "subject": "bo"})
        iss = got[("E_UNKNOWN_CAMERA", LOCK + "/shot")]
        self.assertEqual(iss["severity"], "error")
        self.assertEqual(iss["got"], "cu_bo")
        self.assertEqual(iss["did_you_mean"][0], "cu_ada")

    def test_unmapped_shot_type_errors(self):
        got = failure({"at": "L2.start", "shot": "ecu_reaction", "subject": "ada"})
        iss = got[("E_UNKNOWN_CAMERA", LOCK + "/shot")]
        self.assertEqual(iss["got"], "ecu_reaction")
        self.assertTrue(iss["did_you_mean"])
        self.assertIn("maps no camera", iss["message"])

    def test_subject_shape_errors(self):
        got = failure({"at": "L2.start", "shot": "two_shot", "subject": "bo"})
        self.assertIn(("E_CAMERA_SUBJECT", LOCK + "/subject"), got)
        got = failure({"at": "L2.start", "shot": "cu_single", "subject": "nobody"})
        self.assertIn(("E_CAMERA_SUBJECT", LOCK + "/subject"), got)

    def test_vocab_path_and_env_default(self):
        ev = render({"at": "L2.start", "shot": "cu_single", "subject": "ada"}, vocab=VOCAB_PATH)
        self.assertEqual(ev[0]["camera"], "cu_ada")

    def test_no_renderer_vocab_keeps_generic_with_warning(self):
        report: list = []
        ev = render({"at": "L2.start", "shot": "cu_single", "subject": "bo"}, vocab={}, report=report)
        self.assertEqual(ev, [{"type": "camera", "shot": "cu_single", "subject": "bo", "time": 2.0}])
        codes = [(i["code"], i["path"], i["severity"]) for i in report]
        self.assertIn(("W_UNVERIFIED_REF", LOCK + "/shot", "warning"), codes)
        # default (env pinned to none) behaves the same, and never raises
        ev = cp.to_render_doc(scene({"at": "L2.start", "shot": "cu_single", "subject": "bo"}), RESOLVED)
        self.assertNotIn("camera", [e for e in ev["events"] if e["type"] == "camera"][0])

    def test_issues_match_issue_schema(self):
        import jsonschema
        schema = json.loads((ENGINE / "schemas" / "issue.schema.json").read_text(encoding="utf-8"))
        cat = json.loads((ENGINE / "schemas" / "issue_codes.json").read_text(encoding="utf-8"))
        cat = cat.get("codes", cat)
        issues = list(failure({"at": "L2.start", "shot": "cu_single", "subject": "bo"}).values())
        issues += list(failure({"at": "L2.start", "shot": "two_shot", "subject": "bo"}).values())
        report: list = []
        render({"at": "L2.start", "shot": "cu_single", "subject": "bo"}, vocab={}, report=report)
        for i in issues + report:
            jsonschema.validate(i, schema)
            self.assertEqual(cat[i["code"]]["severity"], i["severity"], i["code"])


class TestRendererConsumerContract(unittest.TestCase):
    """The render doc's camera events must name a camera the renderer's preflight accepts."""

    def test_resolved_name_passes_renderer_camera_check(self):
        # production/v3/studio_scene.py reads event.camera or event.shot and preflights it with
        # studio_vocab.validate_render_vocab (pure Python, read-only import here)
        prod = ROOT / "production" / "v3" / "studio_vocab.json"
        mod_path = ROOT / "production" / "v3" / "studio_vocab.py"
        if not (prod.is_file() and mod_path.is_file()):
            self.skipTest("no renderer export")
        import importlib.util
        spec_ = importlib.util.spec_from_file_location("_sf_renderer_vocab", mod_path)
        renderer = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(renderer)
        vocab = json.loads(prod.read_text(encoding="utf-8"))
        names = set(C.camera_names(C.tables_from_vocab(vocab), ["ada", "bo", "cy"]))
        self.assertEqual(names, renderer.camera_names(["ada", "bo", "cy"]))
        for lock in ({"shot": "cu_single", "subject": "cy"}, {"shot": "med_single", "subject": "bo"},
                     {"shot": "ecu_reaction", "subject": "ada"}, {"shot": "two_shot", "subject": ["ada", "cy"]},
                     {"shot": "ext_wide"}, {"shot": "med_wide"}):
            ev = cp.to_render_doc(scene({"at": "L2.start", **lock}), RESOLVED, vocab=vocab)
            cam = [e for e in ev["events"] if e["type"] == "camera"][0]
            self.assertIn(cam.get("camera") or cam.get("shot"), names, lock)
            bad = [i for i in renderer.validate_render_vocab(ev, {"ada", "bo", "cy"})
                   if i["code"] == "E_UNKNOWN_CAMERA"]
            self.assertEqual(bad, [], lock)
        generic = {"type": "camera", "shot": "cu_single", "time": 0.0}   # unresolved generic: renderer rejects it
        self.assertEqual([i["code"] for i in renderer.validate_render_vocab({"events": [generic]}, {"bo"})
                          if i["code"] == "E_UNKNOWN_CAMERA"], ["E_UNKNOWN_CAMERA"])
        no_fan = {**vocab, "cameras": {k: v for k, v in vocab["cameras"].items() if k != "insert_fan"}}
        got = failure({"at": "L2.start", "shot": "insert_prop", "subject": "fan"}, vocab=no_fan)
        self.assertIn(("E_UNKNOWN_CAMERA", LOCK + "/shot"), got)


class TestSceneLockIssues(unittest.TestCase):
    """Plan-level check over a capabilities doc (what validate_scene's registry carries)."""

    @classmethod
    def setUpClass(cls):
        from starforge.registry import describe
        cls.caps = {k: describe(section=k, studio_vocab=VOCAB_PATH, cache_dir=None, validate_avatars=False)[k]
                    for k in ("cameras", "camera_shot_types")}

    def codes(self, *locks, caps=None):
        return {(i["code"], i["path"]): i for i in C.scene_lock_issues(scene(*locks), self.caps if caps is None else caps)}

    def test_caps_tables_match_vocab_tables(self):
        a, b = C.tables_from_caps(self.caps), C.tables_from_vocab(VOCAB)
        self.assertEqual((a.cameras, a.shot_type_map), (b.cameras, b.shot_type_map))

    def test_unmappable_generic_shots_flagged(self):
        got = self.codes({"at": "L1.start", "shot": "cu_single", "subject": "bo"},
                         {"at": "L2.start", "shot": "ecu_reaction", "subject": "ada"},
                         {"at": "L3.start", "shot": "cu_single", "subject": "ada"},
                         {"at": "L3.end", "shot": "cu_ada"})
        self.assertEqual(sorted(got), [("E_UNKNOWN_CAMERA", "/tracks/camera/locks/0/shot"),
                                       ("E_UNKNOWN_CAMERA", "/tracks/camera/locks/1/shot")])
        self.assertEqual(got[("E_UNKNOWN_CAMERA", "/tracks/camera/locks/0/shot")]["did_you_mean"][0], "cu_ada")

    def test_no_renderer_export_is_silent(self):
        self.assertEqual(self.codes({"at": "L1.start", "shot": "ecu_reaction", "subject": "ada"},
                                    caps={"cameras": [], "camera_shot_types": []}), {})

    def test_malformed_input_never_raises(self):
        self.assertEqual(C.scene_lock_issues({"tracks": {"camera": {"locks": [None, 3, {"shot": 5}, {"shot": []}]}}},
                                             self.caps), [])
        self.assertEqual(C.scene_lock_issues({"tracks": {"camera": []}, "cast": "x"}, self.caps), [])
        self.assertEqual(C.scene_lock_issues("not a scene", self.caps), [])


if __name__ == "__main__":
    unittest.main()
