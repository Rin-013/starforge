"""End-to-end contract: starforge.spec.compile.to_render_doc -> a project's own legacy renderer.

The producer (the compiler) and the consumer (the project's Blender renderer) meet at the ``starforge.render/1``
document. These tests compile whole scenes and check the result with the code the renderer runs before Blender:

* ``production/v3/studio_vocab.py``  ``validate_render_vocab`` (the renderer's preflight, including
  ``--strict``), ``camera_names`` and ``vocabulary()`` (renderer truth for the vocab export);
* ``starforge.stage.inputs``  ``load_cast`` (cast/avatar resolution the renderer runs first).

Plus the structural reads the renderer makes before rendering (line speaker/timing/audio,
event type/time, performance cues), which have no separate validator.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import unittest
from unittest import mock

from starforge.project import ROOT

from starforge import spec  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.spec import importers  # noqa: E402
from starforge.stage import inputs  # noqa: E402

FIX = ROOT / "fixtures"
SCENE_MIN = FIX / "scene_min.json"
PILOT_TIMELINE = FIX / "timeline_v3.json"
V3 = ROOT / "production" / "v3"
PROD_VOCAB = V3 / "studio_vocab.json"

WORDS = [{"word": w, "start": 2.0 + 0.3 * i, "end": 2.25 + 0.3 * i}
         for i, w in enumerate(["Nobody", "trusts", "the", "almanac"])]
MIN_RESOLVED = {"lines": {"L1": {"start": 0.3, "duration": 1.5},
                          "L2": {"start": 2.0, "duration": 1.4, "words": WORDS},
                          "L3": {"start": 3.2, "duration": 1.0}}}

# Pilot slice: three consecutive lines of the committed timeline (cy, bo, ada).
SLICE_LINES = ("s1c1", "s1b1", "s1a1")
# A generic-shot lock added to the slice; the still time must land on its resolved camera.
SLICE_LOCK = {"at": "s1a1.start+0.5", "shot": "cu_single", "subject": "ada"}
STILL_TIME = 22.0
STILL_CAMERA = "cu_ada"
FAN_SETTINGS = {"off", "0", "1", "2", "3"}
LOOK_TARGETS = {"fan", "camera"}


def renderer():
    """(the project's renderer vocabulary module, loaded by path; starforge.stage.inputs)."""
    mod_spec = importlib.util.spec_from_file_location("_sf_contract_studio_vocab", V3 / "studio_vocab.py")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return module, inputs


def pointer_get(doc, pointer: str):
    cur = doc
    for part in pointer.lstrip("/").split("/"):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def pilot_slice_timeline() -> dict:
    """The committed pilot timeline cut to SLICE_LINES; events kept only inside that window."""
    tl = json.loads(PILOT_TIMELINE.read_text(encoding="utf-8"))
    lines = [ln for ln in tl["lines"] if ln["id"] in SLICE_LINES]
    lo = min(ln["start"] for ln in lines) - 0.1
    hi = round(max(ln["start"] + ln["duration"] for ln in lines), 3)
    out = {k: v for k, v in tl.items() if k not in ("lines", "events", "mix", "credits_start")}
    out.update(lines=lines, duration=hi, events=[e for e in tl.get("events", []) if lo <= e["time"] < hi])
    return out


def pilot_slice_scene(*, renderable: bool) -> dict:
    """Imported slice + a generic camera lock. ``renderable`` drops gestures the renderer does not
    fully implement (the pilot uses nod/facepalm, which --strict rejects by design)."""
    scene = importers.from_v3_timeline(pilot_slice_timeline())
    scene["tracks"].setdefault("camera", {}).setdefault("locks", []).append(dict(SLICE_LOCK))
    if renderable:
        sv, _ = renderer()
        scene["tracks"]["gestures"] = [g for g in scene["tracks"].get("gestures", [])
                                       if sv.GESTURES.get(g["gesture"], {}).get("status") == "implemented"]
    return scene


def compile_slice(*, renderable: bool) -> dict:
    return cp.to_render_doc(pilot_slice_scene(renderable=renderable), cp.resolved_from_timeline(pilot_slice_timeline()),
                            width=1280, height=720, vocab=PROD_VOCAB)


class ConsumerChecks:
    """Structural reads the renderer makes before rendering, plus its own preflight."""

    doc: dict

    @classmethod
    def setUpClass(cls):
        cls.sv, cls.sd = renderer()
        marks = mock.patch.dict(os.environ, {"STARFORGE_STUDIO_VOCAB": str(PROD_VOCAB)})   # load_cast reads the marks there
        marks.start()
        cls.addClassCleanup(marks.stop)

    def actor_ids(self):
        cast = self.sd.load_cast(ROOT, self.doc["stage"]["cast"])
        return {a["id"].lower() for a in cast}

    def test_header(self):
        d = self.doc
        self.assertEqual(d["schema"], "starforge.render/1")
        self.assertIn(d["fps"], (24, 30))
        for k in ("width", "height"):
            self.assertIs(type(d[k]), int)
            self.assertGreater(d[k], 0)
        self.assertTrue(finite(d["duration"]) and d["duration"] > 0, d["duration"])
        st = d["stage"].get("set")
        self.assertTrue(st is None or st in self.sv.VOCAB["sets"], st)

    def test_cast_resolves_through_renderer_loader(self):
        try:
            ids = self.actor_ids()
        except self.sd.StudioInputError as exc:
            self.fail(f"renderer load_cast rejected stage.cast: {getattr(exc, 'issues', None) or exc.issue}")
        self.assertEqual(ids, {c["id"].lower() for c in self.doc["stage"]["cast"]})

    def test_lines_consumable(self):
        ids = self.actor_ids()
        for i, ln in enumerate(self.doc["lines"]):
            with self.subTest(line=i):
                self.assertIn(str(ln["speaker"]).lower(), ids)
                self.assertTrue(finite(ln["start"]) and ln["start"] >= 0)
                self.assertTrue(finite(ln["duration"]) and 0 < ln["duration"] <= 600)
                if ln.get("expression") is not None:
                    self.assertIn(str(ln["expression"]).lower(), self.sv.VOCAB["expression_map"])
                if ln.get("look_at") is not None:
                    self.assertIn(str(ln["look_at"]).lower(), ids | LOOK_TARGETS)

    def test_events_and_cues_consumable(self):
        ids = self.actor_ids()
        names = self.sv.camera_names(ids)
        for i, e in enumerate(self.doc["events"]):
            with self.subTest(event=i):
                self.assertIsInstance(e["type"], str)
                self.assertTrue(finite(e["time"]))
                if e["type"] == "camera":
                    self.assertIn(e.get("camera") or e.get("shot"), names)
                if e["type"] == "fan":
                    self.assertIn(str(e["setting"]).lower(), FAN_SETTINGS)
        times = [e["time"] for e in self.doc["events"]]
        self.assertEqual(times, sorted(times))
        for i, c in enumerate(self.doc["performance"]):
            with self.subTest(cue=i):
                self.assertIn(c["actor"].lower(), ids)
                self.assertTrue(finite(c["time"]))
                self.assertTrue(finite(c.get("hold", .6)))

    def test_line_gesture_not_repeated_as_cue(self):
        # the renderer lets a cue override the line's gesture for its hold (default 0.6 s) with its own
        # fade, so a cue duplicating the line gesture at the line start drops the arm and snaps it back.
        starts = {(str(ln["speaker"]).lower(), ln["start"], ln["gesture"]) for ln in self.doc["lines"]
                  if ln.get("gesture")}
        dup = [c for c in self.doc["performance"]
               if (c["actor"].lower(), c["time"], c["gesture"]) in starts and "hold" not in c]
        self.assertEqual(dup, [])

    def test_nonstrict_preflight_has_no_errors(self):
        issues = self.sv.validate_render_vocab(self.doc, self.actor_ids(), strict=False)
        self.assertEqual([i for i in issues if i["severity"] == "error"], [])

    def test_issue_paths_point_into_the_doc(self):
        for strict in (False, True):
            for iss in self.sv.validate_render_vocab(self.doc, self.actor_ids(), strict=strict):
                with self.subTest(strict=strict, issue=iss["path"]):
                    self.assertEqual(pointer_get(self.doc, iss["path"]), iss["got"])


class TestSceneMinContract(ConsumerChecks, unittest.TestCase):
    """The committed scene fixture, compiled against the project's renderer vocab."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.report = []
        cls.doc = cp.to_render_doc(json.loads(SCENE_MIN.read_text(encoding="utf-8")), MIN_RESOLVED,
                                   vocab=PROD_VOCAB, report=cls.report)

    def test_vocab_export_is_renderer_truth(self):
        # starforge.registry reads the JSON export; the renderer validates with the module.
        self.assertEqual(json.loads(PROD_VOCAB.read_text(encoding="utf-8")), self.sv.vocabulary())

    def test_strict_rejects_exactly_the_unsupported_ops(self):
        # scene_min uses a partial gesture (point) and an unimplemented event (prop_state): the
        # compiler must carry both through (no silent drop) and --strict must refuse exactly those.
        issues = self.sv.validate_render_vocab(self.doc, self.actor_ids(), strict=True)
        self.assertEqual(sorted((i["code"], i["got"]) for i in issues if i["severity"] == "error"),
                         [("E_BACKEND_UNSUPPORTED", "point"), ("E_BACKEND_UNSUPPORTED", "prop_state")])

    def test_generic_shots_compile_to_renderer_cameras(self):
        base = json.loads(SCENE_MIN.read_text(encoding="utf-8"))
        locks = [{"at": "L1.start", "shot": "ext_wide"},
                 {"at": "L2.start", "shot": "two_shot", "subject": ["bo", "ada"]},
                 {"at": "L3.start", "shot": "cu_single"},  # auto subject: the speaker (bo)
                 {"at": "L3.end", "shot": "insert_prop", "subject": "fan"}]
        base["tracks"]["camera"]["locks"] = locks
        doc = cp.to_render_doc(base, MIN_RESOLVED, vocab=PROD_VOCAB)
        cams = [e.get("camera", e["shot"]) for e in doc["events"] if e["type"] == "camera"]
        self.assertEqual(cams, ["ext_wide", "two_bo_ada", "cu_bo", "insert_fan"])
        issues = self.sv.validate_render_vocab(doc, self.actor_ids(), strict=True)
        self.assertEqual([i for i in issues if i["code"] == "E_UNKNOWN_CAMERA"], [])

    def test_unmappable_generic_shot_fails_at_compile_not_render(self):
        base = json.loads(SCENE_MIN.read_text(encoding="utf-8"))
        base["tracks"]["camera"]["locks"] = [{"at": "L2.start", "shot": "cu_single", "subject": "fan"}]
        with self.assertRaises(spec.SpecError) as ctx:
            cp.to_render_doc(base, MIN_RESOLVED, vocab=PROD_VOCAB)
        self.assertTrue(any(i["code"].startswith("E_CAMERA") or i["code"] == "E_UNKNOWN_CAMERA"
                            for i in ctx.exception.issues), ctx.exception.issues)


class TestPilotSliceContract(ConsumerChecks, unittest.TestCase):
    """Three pilot lines (with audio) imported from the timeline, made strict-renderable."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.doc = compile_slice(renderable=True)

    def test_slice_shape(self):
        self.assertEqual([ln["id"] for ln in self.doc["lines"]], list(SLICE_LINES))
        self.assertEqual((self.doc["width"], self.doc["height"]), (1280, 720))
        lock = [e for e in self.doc["events"] if e["type"] == "camera" and e.get("subject") == "ada"]
        self.assertEqual(len(lock), 1)
        self.assertEqual(lock[0]["camera"], STILL_CAMERA)
        active = [e for e in self.doc["events"] if e["type"] == "camera" and e["time"] <= STILL_TIME][-1]
        self.assertEqual(active.get("camera") or active.get("shot"), STILL_CAMERA)

    def test_line_audio_is_project_local(self):
        for ln in self.doc["lines"]:
            p = (ROOT / ln["audio_path"]).resolve()
            self.assertTrue(p.is_relative_to(ROOT), p)
            self.assertTrue(p.is_file(), p)

    def test_strict_preflight_clean(self):
        issues = self.sv.validate_render_vocab(self.doc, self.actor_ids(), strict=True)
        self.assertEqual([i for i in issues if i["severity"] == "error"], [])

    def test_raw_pilot_gestures_refused_by_strict(self):
        raw = compile_slice(renderable=False)
        errs = self.sv.validate_render_vocab(raw, self.actor_ids(), strict=True)
        self.assertEqual(sorted(i["got"] for i in errs if i["severity"] == "error"), ["facepalm", "nod"])


if __name__ == "__main__":
    unittest.main()
