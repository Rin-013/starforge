"""Backend-aware planning.

* ``starforge/render/backend_caps.json`` (``starforge.render.capabilities``) agrees with each backend's own
  preflight: everything the table omits for ``legacy`` is refused by ``production/v3/studio_vocab.py``
  ``validate_render_vocab`` in strict mode, and everything it omits for ``stage`` by
  ``stage_blender.preflight``; with the omissions applied only authored actions (gesture names, event
  types) are left for the strict preflight to refuse;
* ``spec.compile.to_render_doc(backend=...)`` omits per backend with ``W_BACKEND_UNSUPPORTED`` warnings that
  point into the scene, and keeps expressions / gaze / lighting presets and moods for the stage backend;
* ``api.plan_shots(backend=...)`` compiles and preflights for that backend, and rendering a plan with another
  backend warns ``W_PLAN_BACKEND_MISMATCH``;
* ``render.manifest_summary`` resolves manifest-relative file fields against the render folder (absolute
  paths stay compatible);
* a candidate avatar (the VRM 1.0 roundtrip as a 'candidate' variant of the fixture presenter profiles,
  ``hermetic.py``) is listed but never final-renderable, while the approved variant is;
* the motion core's pose catalogue is read from ``starforge/core/poses.json``.

Engine state goes to a fresh ``output/.starforge/tests/stage_backend_caps/<run>/`` (env STARFORGE_STATE_DIR).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ROOT

from starforge import api, render  # noqa: E402
from starforge.render import capabilities as caps  # noqa: E402
from starforge.render import stage_blender as SB  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.validate.jsonpatch import resolve_pointer  # noqa: E402

import hermetic  # noqa: E402

FIX = ROOT / "fixtures"
SCENE_MIN = FIX / "scene_min.json"
PROD_VOCAB = ROOT / "production" / "v3" / "studio_vocab.json"
CANDIDATE_VRM = hermetic.CANDIDATE_VRM
STATE_REL = "output/.starforge/tests/stage_backend_caps/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
WORDS = [{"word": w, "start": 2.0 + 0.3 * i, "end": 2.25 + 0.3 * i}
         for i, w in enumerate(["Nobody", "trusts", "the", "almanac"])]
MIN_RESOLVED = {"lines": {"L1": {"start": 0.3, "duration": 1.5},
                          "L2": {"start": 2.0, "duration": 1.4, "words": WORDS},
                          "L3": {"start": 3.2, "duration": 1.0}}}
_saved: dict = {}


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "STARFORGE_RENDERER"):
        _saved[k] = os.environ.get(k)
        os.environ.pop(k, None)
    os.environ["STARFORGE_STATE_DIR"] = STATE_REL
    (ROOT / STATE_REL).mkdir(parents=True, exist_ok=False)


def tearDownModule():
    for k, v in _saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def legacy_vocab_module():
    spec = importlib.util.spec_from_file_location("_t_caps_vocab", ROOT / "production" / "v3" / "studio_vocab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scene_min() -> dict:
    return json.loads(SCENE_MIN.read_text(encoding="utf-8"))


def compiled(backend: str | None, report: list | None = None, vocab=PROD_VOCAB) -> dict:
    return cp.to_render_doc(scene_min(), MIN_RESOLVED, vocab=vocab, report=report, backend=backend)


def ids(doc: dict) -> set:
    return {c["id"] for c in doc["stage"]["cast"]}


class CapsTableTests(unittest.TestCase):
    def test_every_backend_has_an_entry(self):
        self.assertEqual(sorted(caps.backends()), sorted(render.BACKENDS))
        self.assertEqual(caps.backend_for_renderer("studio_blender"), "legacy")
        self.assertEqual(caps.backend_for_renderer(json.loads(PROD_VOCAB.read_text(encoding="utf-8"))["renderer"]),
                         "legacy")
        self.assertIsNone(caps.backend_for_renderer(None))

    def test_legacy_omissions_are_renderer_truth(self):
        """Each field the table omits for legacy is one validate_render_vocab refuses in strict mode."""
        sv = legacy_vocab_module()
        raw = compiled(backend=None, vocab={})          # generic doc: every track kept
        refused = {i["path"] for i in sv.validate_render_vocab(raw, ids(raw), strict=True)
                   if i["severity"] == "error"}
        entry = caps.backend_caps("legacy")
        for field in entry["omit_doc_fields"]:
            if caps.doc_field(raw, field):
                self.assertIn("/" + field.replace(".", "/"), refused, field)
        self.assertIn("/performance/0/target", refused)               # omit_entry_fields.performance
        cam = next(k for k, e in enumerate(raw["events"]) if e["type"] == "camera" and e.get("min_hold"))
        self.assertIn(f"/events/{cam}/min_hold", refused)             # omit_entry_fields.camera
        sfx = next(k for k, e in enumerate(raw["events"]) if e["type"] == "sfx")
        self.assertIn(f"/events/{sfx}/type", refused)                 # omit_events.sfx

    def test_stage_omissions_are_renderer_truth(self):
        raw = compiled(backend=None, vocab={})
        refused = {i["path"] for i in SB.preflight(raw, ids(raw), strict=True, props={"fan"})
                   if i["severity"] == "error"}
        self.assertIn("/motion_cues", refused)
        sfx = next(k for k, e in enumerate(raw["events"]) if e["type"] == "sfx")
        self.assertIn(f"/events/{sfx}/type", refused)
        # what the stage plays is not omitted for it
        kept = caps.backend_caps("stage")["omit_doc_fields"]
        for field in ("expressions", "gaze", "lighting.preset", "lighting.moods", "stage.props"):
            self.assertNotIn(field, kept)


class CompileForBackendTests(unittest.TestCase):
    def test_legacy_doc_leaves_only_authored_actions_to_refuse(self):
        sv = legacy_vocab_module()
        report: list = []
        doc = compiled("legacy", report)
        errs = sorted((i["code"], i["got"]) for i in sv.validate_render_vocab(doc, ids(doc), strict=True)
                      if i["severity"] == "error")
        self.assertEqual(errs, [("E_BACKEND_UNSUPPORTED", "point"), ("E_BACKEND_UNSUPPORTED", "prop_state")])
        self.assertEqual(sv.validate_render_vocab(doc, ids(doc), strict=False) and
                         [i for i in sv.validate_render_vocab(doc, ids(doc), strict=False)
                          if i["severity"] == "error"], [])
        self.assertEqual((doc["expressions"], doc["gaze"], doc["motion_cues"], doc["stage"]["props"]), ([], [], [], []))
        self.assertEqual((doc["lighting"]["preset"], doc["lighting"]["moods"]), (None, []))
        self.assertFalse([e for e in doc["events"] if e["type"] == "sfx"])
        self.assertFalse(any(k.startswith("\x00") for e in doc["events"] for k in e))   # private tag removed

    def test_default_follows_the_vocabulary(self):
        self.assertEqual(compiled(None), compiled("legacy"))
        generic = compiled(None, vocab={})
        self.assertTrue(generic["expressions"] and generic["gaze"] and generic["lighting"]["preset"])

    def test_omissions_are_warnings_that_point_into_the_scene(self):
        report: list = []
        compiled("legacy", report)
        scene = scene_min()
        warn = [i for i in report if i["code"] == "W_BACKEND_UNSUPPORTED"]
        paths = {i["path"] for i in warn}
        for want in ("/tracks/expressions", "/tracks/gaze", "/tracks/motion", "/lighting/preset", "/lighting/moods",
                     "/props", "/tracks/gestures/0/target", "/tracks/sfx/0"):
            self.assertIn(want, paths)
        for i in warn:
            self.assertEqual(i["severity"], "warning")
            self.assertEqual(i["backend"], "legacy")
            resolve_pointer(scene, i["path"])            # raises if the pointer is not in the scene
        self.assertTrue(any(p.startswith("/tracks/camera/locks/") and p.endswith("/min_hold") for p in paths))

    def test_stage_keeps_expressions_gaze_and_lighting(self):
        report: list = []
        doc = compiled("stage", report)
        raw = compiled(None, vocab={})
        for field in ("expressions", "gaze"):
            self.assertEqual(doc[field], raw[field])
        self.assertEqual(doc["lighting"]["preset"], "broadcast_neutral")
        self.assertEqual(doc["lighting"]["moods"], raw["lighting"]["moods"])
        self.assertEqual(doc["stage"]["props"], raw["stage"]["props"])
        self.assertEqual(doc["motion_cues"], [])
        # the replay program (no exported frame bundle) cannot reach a set screen: warned. The
        # broadcast graphics stay in the doc and are composited over the render (starforge.broadcast.composite),
        # so they are not warned
        self.assertEqual({i["path"] for i in report if i["code"] == "W_BACKEND_UNSUPPORTED"},
                         {"/tracks/motion", "/tracks/sfx/0", "/tracks/replay/0"})
        self.assertEqual(doc["overlays"]["graphics"], raw["overlays"]["graphics"])
        stage_errs = [i for i in SB.preflight(doc, ids(doc), strict=True, props={"fan"}) if i["severity"] == "error"]
        self.assertFalse([i for i in stage_errs if i["path"] in ("/motion_cues", "/lighting/preset")], stage_errs)

    def test_unknown_backend_is_refused(self):
        with self.assertRaises(KeyError):
            compiled("cycles")


class PlanForBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_plan_jobs as tp
        cls.tp = tp
        sc = api.scaffold_scene("demo_show", scene_id="backend-caps-unit")
        assert sc["ok"], sc
        d = sc["scene"]
        d["lines"] = [{"id": "L1", "speaker": "cy", "text": "Capabilities decide what the doc keeps."},
                      {"id": "L2", "speaker": "ada", "text": "Nobody trusts the capability table."}]
        d["tracks"]["expressions"] = [{"actor": "cy", "expression": "happy", "from": "L1.start", "to": "L1.end"}]
        cls.scene = d

    def test_legacy_plan_is_strict_ready_and_says_what_it_omitted(self):
        with self.tp.Fakes():
            r = api.plan_shots(copy.deepcopy(self.scene), backend="legacy", detail="full")
        self.assertTrue(r["ok"], r.get("message"))
        self.assertTrue(r["render_ready"])
        self.assertEqual(r["backend"], "legacy")
        warn = {i["path"] for i in r["issues"] if i["code"] == "W_BACKEND_UNSUPPORTED"}
        self.assertIn("/tracks/expressions", warn)
        self.assertIn("/lighting/preset", warn)
        rd = r["documents"]["render_doc"]
        self.assertEqual((rd["expressions"], rd["lighting"]["preset"]), ([], None))

    def test_stage_plan_keeps_tracks_and_uses_the_stage_preflight(self):
        with self.tp.Fakes():
            r = api.plan_shots(copy.deepcopy(self.scene), backend="stage", detail="full")
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(r["backend"], "stage")
        rd = r["documents"]["render_doc"]
        self.assertEqual([e["expression"] for e in rd["expressions"]], ["happy"])
        self.assertEqual(rd["lighting"]["preset"], "broadcast_neutral")
        self.assertFalse([i for i in r["issues"] if i.get("source") == "production.v3.studio_vocab"])
        job = api.job_status(r["job_id"])["job"]
        self.assertEqual(job["params"]["backend"], "stage")

    def test_bad_backend_plans_nothing(self):
        r = api.plan_shots(copy.deepcopy(self.scene), backend="stgae")
        self.assertEqual((r["code"], r["issues"][0]["path"]), ("E_BAD_ARGUMENT", "/backend"))
        self.assertEqual(api.check_arguments("plan_shots", {"scene": {}, "backend": "cycles"})[0]["path"],
                         "/backend")

    def test_rendering_a_plan_with_another_backend_warns(self):
        import test_stage_backend as tsb
        with self.tp.Fakes():
            p = api.plan_shots(copy.deepcopy(self.scene), backend="legacy")
        self.assertTrue(p["ok"], p.get("message"))
        with self.tp.Fakes(), tsb.FakeBlender() as fb:
            r = api.render_preview(job_id=p["job_id"], stills=[0.5], backend="stage")
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(fb.renderers, [render.STAGE_RENDERER])
        self.assertIn("W_PLAN_BACKEND_MISMATCH", [i["code"] for i in r["issues"]])
        with self.tp.Fakes(), tsb.FakeBlender():
            same = api.render_preview(job_id=p["job_id"], stills=[0.5], backend="legacy")
        self.assertTrue(same["ok"], same.get("message"))
        self.assertNotIn("W_PLAN_BACKEND_MISMATCH", [i["code"] for i in same["issues"]])


class ManifestPathTests(unittest.TestCase):
    def test_manifest_relative_and_absolute_fields(self):
        out = ROOT / STATE_REL / "manifest-paths"
        (out / "frames").mkdir(parents=True)
        for name in ("cameras.json", "expression_trace.json", "performance_trace.json"):
            (out / name).write_text("[]", encoding="utf-8")
        rel_out = f"{STATE_REL}/manifest-paths"
        m = {"ok": True, "cameras": "cameras.json", "expression_trace": str(out / "expression_trace.json"),
             "blend": None, "performance_trace": "performance_trace.json"}
        s = render.manifest_summary(m, out)
        self.assertEqual(s["cameras"], f"{rel_out}/cameras.json")                # manifest-relative
        self.assertEqual(s["expression_trace"], f"{rel_out}/expression_trace.json")   # absolute (older manifests)
        self.assertEqual(s["performance_trace"], f"{rel_out}/performance_trace.json")
        self.assertIsNone(s["blend"])
        # a project-relative out_dir, and a project-relative field that only exists from the studio root
        s2 = render.manifest_summary({"ok": True, "cameras": f"{rel_out}/cameras.json", "blend": "studio.blend"},
                                     Path(rel_out))
        self.assertEqual(s2["cameras"], f"{rel_out}/cameras.json")
        self.assertEqual(s2["blend"], f"{rel_out}/studio.blend")
        self.assertNotIn("performance_trace", s2)


class CandidateAvatarTests(unittest.TestCase):
    """Hermetic: fixture presenter profiles (``with_candidate``) instead of the live ones, where
    variants are approved after QA. The fixture registers the VRM 1.0 roundtrip as variant ``v1_vrm1`` with profile
    status 'candidate'."""

    @classmethod
    def setUpClass(cls):
        cls.pin = hermetic.pin(presenters="with_candidate")
        cls.pin.start()

    @classmethod
    def tearDownClass(cls):
        cls.pin.stop()

    def final_and_preview(self, ref):
        from starforge.validate import validate_scene
        doc = scene_min()
        doc["cast"][2]["avatar"] = ref                     # cy's seat
        final = {(i.code, i.severity) for i in validate_scene(doc, level="final") if i.path == "/cast/2/avatar"}
        preview = {(i.code, i.severity) for i in validate_scene(doc, level="preview") if i.path == "/cast/2/avatar"}
        return final, preview

    def test_candidate_is_listed_but_never_final(self):
        from starforge.registry import describe
        sidecar = (ROOT / CANDIDATE_VRM).with_name("cy_body_vrm1_roundtrip.capabilities.json")
        before = sidecar.read_bytes() if sidecar.is_file() else None
        avs = describe(section="avatars", cache_dir=None)["avatars"]
        cand = next(a for a in avs if a["path"] == CANDIDATE_VRM)
        self.assertEqual(cand["id"], hermetic.CANDIDATE_ID)
        self.assertEqual(cand["profile_status"], "candidate")
        self.assertTrue(cand["registered"])
        self.assertFalse(cand["publish_ok"])
        self.assertTrue(any("E_AVATAR_CANDIDATE_FINAL" in b for b in cand["publish_blockers"]), cand)
        for ref in (CANDIDATE_VRM, cand["id"]):
            final, preview = self.final_and_preview(ref)
            self.assertIn(("E_AVATAR_CANDIDATE_FINAL", "error"), final, (ref, final))
            self.assertFalse([c for c, sev in preview if sev == "error"], (ref, preview))
            self.assertIn(("W_AVATAR_CANDIDATE", "warning"), preview, (ref, preview))
        after = sidecar.read_bytes() if sidecar.is_file() else None
        self.assertEqual(before, after)                 # listing / validating never writes (approves) a sidecar

    def test_approved_variant_is_final_renderable(self):
        from starforge.registry import describe
        avs = {a["id"]: a for a in describe(section="avatars", cache_dir=None)["avatars"]}
        ok = avs[hermetic.APPROVED_ID]
        self.assertEqual((ok["profile_status"], ok["publish_ok"], ok["publish_blockers"]), ("approved", True, []))
        final, _ = self.final_and_preview(hermetic.APPROVED_ID)
        self.assertFalse([c for c, sev in final if sev == "error"], final)


class PoseCatalogueTests(unittest.TestCase):
    def test_poses_come_from_the_core_catalogue(self):
        from starforge.validate import scene as vs
        names = vs._pose_names()
        data = json.loads(vs.POSE_DATA.read_text(encoding="utf-8"))
        self.assertEqual(sorted(names), sorted(data["poses"]))
        self.assertIn("arms_up", names)


if __name__ == "__main__":
    unittest.main()
