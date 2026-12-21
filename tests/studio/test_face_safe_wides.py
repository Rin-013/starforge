"""Face-safe graphics and more / moving wides.

* ``starforge.broadcast.face_safe``: per-frame head boxes (camera projection of the posed landmarks; the stage
  renderer writes them as ``cameras.json`` ``subjects_2d``; older renders are rebuilt from the rest pose) and
  anchor choice.
* ``starforge.broadcast.composite``: lower thirds / title cards take a face-free anchor, keep it across chunk
  seams (``graphics_layout.json``), and report ``W_GRAPHIC_OVER_FACE`` when no allowed anchor is clear;
  full-frame cards are exempt.
* ``starforge.plan.shots``: ``wide_rhythm`` (a wide every ``max_gap_s`` and after ``max_singles`` singles),
  ``reaction.wide_every``, ``graphic_safe`` (+ :func:`graphic_delays`) and ``wide_moves``; all off by default,
  on for a show through its config's ``plan.shot_rules``.
* ``starforge.stage.moves``: ``pan_wide`` / ``arc_wide`` with grammar defaults, peak speed caps, camera zone,
  180 rule and faces in frame (:func:`fit_moves`).
"""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from starforge.project import ENGINE, ROOT

from starforge.broadcast import face_safe as fs  # noqa: E402
from starforge.plan import shots  # noqa: E402
from starforge.stage import framing as fr  # noqa: E402
from starforge.stage import moves as mv  # noqa: E402

FONT = {"font": "tools/fonts/demo.ttf"}


def cam_entry(pos=(0.0, -5.0, 1.5), lens=50.0, res=(1920, 1080), frame=0, camera_id="cam", boxes=None):
    """A cameras.json entry of a Blender camera at ``pos`` looking along +Y (up +Z), vertical sensor fit."""
    x, y, z = pos
    mw = [1, 0, 0, x, 0, 0, -1, y, 0, 1, 0, z, 0, 0, 0, 1]
    aspect = res[0] / res[1]
    f = lens / 12.0
    n, fa = 0.1, 100.0
    proj = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, -(fa + n) / (fa - n), -2 * fa * n / (fa - n), 0, 0, -1, 0]
    e = {"frame": frame, "camera_id": camera_id, "shot": "cu_single", "matrix_world": mw,
         "projection_matrix": proj, "resolution": list(res)}
    if boxes is not None:
        e["subjects_2d"] = boxes
    return e


HEAD = {"eye": [0.0, 0.0, 1.5], "head_top": [0.0, -0.05, 1.68], "chin": [0.0, 0.02, 1.36]}


# --------------------------------------------------------------------------------------------- face_safe
class FaceSafeGeometry(unittest.TestCase):
    def test_project_centre_and_up(self):
        c = cam_entry()
        x, y, d = fs.project([0.0, 0.0, 1.5], c)
        self.assertAlmostEqual(x, 0.5, places=6)
        self.assertAlmostEqual(y, 0.5, places=6)
        self.assertAlmostEqual(d, 5.0, places=6)
        self.assertLess(fs.project([0.0, 0.0, 1.8], c)[1], 0.5)      # higher = nearer the top
        self.assertGreater(fs.project([0.5, 0.0, 1.5], c)[0], 0.5)   # +X = right of frame
        # agrees with the framing solver's projection for the same camera
        spec = {"position": [0.0, -5.0, 1.5], "target": [0.0, 0.0, 1.5], "lens_mm": 50.0}
        fx, fy = fr.frame_fraction(spec, [0.3, 0.0, 1.7], 1920 / 1080)
        gx, gy, _ = fs.project([0.3, 0.0, 1.7], c)
        self.assertAlmostEqual(fx, gx, places=5)
        self.assertAlmostEqual(fy, gy, places=5)

    def test_head_box_holds_the_face_and_scales_with_distance(self):
        near = fs.head_box(HEAD, cam_entry(pos=(0, -2.0, 1.5)))
        far = fs.head_box(HEAD, cam_entry(pos=(0, -8.0, 1.5)))
        for b in (near, far):
            x0, y0, x1, y1 = b["box"]
            ex, ey = b["eye"]
            self.assertTrue(x0 < ex < x1 and y0 < ey < y1, b)
            top_y = fs.project(HEAD["head_top"], cam_entry(pos=(0, -2.0, 1.5)))[1] if b is near else None
            if top_y is not None:
                self.assertLess(y0, top_y)
        self.assertGreater(near["box"][3] - near["box"][1], 2 * (far["box"][3] - far["box"][1]))
        self.assertIsNone(fs.head_box(HEAD, cam_entry(pos=(0, 3.0, 1.5))))        # behind the camera
        self.assertIsNone(fs.head_box({"eye": [9, 0, 1.5], "head_top": [9, 0, 1.7], "chin": [9, 0, 1.35]},
                                      cam_entry()))                                # outside the frame
        self.assertIsNone(fs.head_box({"eye": [0, 0, 1]}, cam_entry()))           # incomplete landmarks
        rows = fs.subjects_2d(cam_entry(), {"b": HEAD, "a": HEAD})
        self.assertEqual([r["id"] for r in rows], ["a", "b"])

    def test_choose_anchor(self):
        W, H = 1920, 1080
        rects = {"upper_left": (96, 144, 1000, 314), "upper_right": (920, 144, 1824, 314),
                 "lower_left": (96, 700, 1000, 870)}
        head_ul = [{"boxes": [{"id": "h", "box": [0.1, 0.05, 0.35, 0.5]}]}]
        self.assertEqual(fs.choose_anchor(rects, ["upper_left", "upper_right", "lower_left"], head_ul, (W, H))[0],
                         "upper_right")
        # a head across the whole frame: the least-covering anchor, with its share
        big = [{"boxes": [{"id": "h", "box": [0.0, 0.0, 1.0, 0.75]}]}]
        an, share, who = fs.choose_anchor(rects, ["upper_left", "upper_right", "lower_left"], big, (W, H))
        self.assertEqual(an, "lower_left")
        self.assertGreater(share, 0)
        self.assertEqual(who[0][0], "h")
        # the margin counts: a rectangle just short of a head is not clear
        tight = [{"boxes": [{"id": "h", "box": [0.0, 0.0, 1.0, 314 / H - 0.005]}]}]
        self.assertGreater(fs.face_overlap(rects["upper_left"], tight, (W, H))[0], 0.0)
        self.assertEqual(fs.face_overlap(rects["lower_left"], tight, (W, H))[0], 0.0)

    def test_rest_fallback_from_report(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cams = [cam_entry(frame=f, camera_id="cu_a") for f in range(3)]
            cams[0]["cut"] = True
            (d / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
            ex, ey, _ = fs.project(HEAD["eye"], cams[0])
            (d / "report.json").write_text(json.dumps({
                "measure": {"a": {**HEAD, "hip": [0, 0, 1.0], "shoulder_width": 0.4}},
                # the framing solver saw the animated eye 0.04 of the frame further right
                "framing": {"0": {"subjects": {"a": {"eye_x": ex + 0.04, "eye": ey}}}}}), encoding="utf-8")
            tr = fs.face_trace(d)
            self.assertEqual(sorted(tr), [0, 1, 2])
            b = tr[2]["boxes"][0]
            self.assertEqual((b["id"], b["source"]), ("a", "rest"))
            plain = fs.head_box(HEAD, cams[2], pad=fs.REST_PAD)["box"]
            self.assertAlmostEqual(b["box"][0] - plain[0], 0.02, places=3)      # half the eye's sideways offset
            # a renderer trace wins over the rebuild
            cams[1]["subjects_2d"] = [{"id": "a", "box": [0.1, 0.1, 0.2, 0.2]}]
            (d / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
            self.assertEqual(fs.face_trace(d)[1]["boxes"][0]["box"], [0.1, 0.1, 0.2, 0.2])

    def test_prior_layouts_only_for_earlier_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for name, anchor in (("chunk-000-00000-00009", "lower_right"), ("chunk-002-00020-00029", "lower_left")):
                (base / name).mkdir()
                (base / name / "graphics_layout.json").write_text(json.dumps({"graphics": {"0": {"anchor": anchor}}}),
                                                                  encoding="utf-8")
            (base / "chunk-001-00010-00019").mkdir()
            got = fs.prior_layouts(base / "chunk-001-00010-00019")
            self.assertEqual([g["graphics"]["0"]["anchor"] for g in got], ["lower_right"])
            self.assertEqual(fs.prior_layouts(base), [])                      # not a chunk folder

    def test_pure_import_needs_no_pil(self):
        import subprocess
        code = ("import sys, starforge.broadcast.face_safe; "
                "print(any(m in sys.modules for m in ('PIL', 'bpy')))")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False")


# --------------------------------------------------------------------------------------------- compositing
class FaceSafeCompositing(unittest.TestCase):
    DOC = {"fps": 10, "stage": {"cast": [{"id": "a"}]},
           "overlays": {"graphics": [
               {"type": "lower_third", "time": 0.0, "duration": 2.0, "presenter": "a", "params": {"tag": ""}},
               {"type": "title_card", "time": 2.0, "duration": 1.0, "params": {"title": "Calculated?"}},
               {"type": "score_card", "time": 3.0, "duration": 1.0, "params": {"data": {
                   "title": "Score", "dimensions": [["X", 3]], "total": 3, "total_max": 10}}}]}}
    PRES = {"a": {"name": "Ann", "role": "Host"}}

    def comp(self, faces=None, prior=None):
        from starforge.broadcast import composite as C
        return C.Compositor(self.DOC, theme=FONT, presenters=self.PRES, faces=faces, fps=10, prior=prior)

    @staticmethod
    def drawn(f, base):
        ys, xs = np.nonzero(np.abs(f.astype(int) - base).sum(axis=2) > 0)
        return xs, ys

    def faces(self, box, frames=range(0, 40), cam="cu_a"):
        return {f: {"camera_id": cam, "boxes": [{"id": "a", "box": box}]} for f in frames}

    def test_no_faces_keeps_the_classic_spots(self):
        base = np.full((360, 640, 3), 200, np.uint8)
        f = base.copy()
        self.comp().frame(f, 1.0)
        xs, ys = self.drawn(f, base)
        self.assertLess(xs.min(), 640 * 0.2)
        self.assertGreater(ys.min(), 360 * 0.6)

    def test_lower_third_moves_off_a_face(self):
        base = np.full((360, 640, 3), 200, np.uint8)
        c = self.comp(self.faces([0.0, 0.45, 0.45, 1.0]))            # a head in the lower left
        f = base.copy()
        c.frame(f, 1.0)
        xs, ys = self.drawn(f, base)
        self.assertGreater(xs.min(), 640 * 0.45)                     # lower right
        self.assertGreater(xs.max(), 640 * 0.9)
        self.assertEqual(c.layout["0"]["anchor"], "lower_right")
        self.assertEqual(c.issues, [])

    def test_title_card_takes_the_first_clear_corner(self):
        base = np.full((360, 640, 3), 200, np.uint8)
        c = self.comp(self.faces([0.0, 0.0, 0.45, 0.5]))             # a head in the upper left
        f = base.copy()
        c.frame(f, 2.5)
        xs, ys = self.drawn(f, base)
        self.assertGreater(xs.min(), 640 * 0.45)
        self.assertLess(ys.max(), 360 * 0.5)
        self.assertEqual(c.layout["1"]["anchor"], "upper_right")

    def test_per_shot_anchor_and_issue_when_nothing_is_clear(self):
        faces = self.faces([0.0, 0.45, 0.45, 1.0], frames=range(0, 10), cam="cu_a")
        faces.update(self.faces([0.55, 0.45, 1.0, 1.0], frames=range(10, 20), cam="cu_b"))
        c = self.comp(faces)
        f = np.full((360, 640, 3), 200, np.uint8)
        self.assertEqual(c.anchor_at(c.events[0], 0.5, 640, 360), "lower_right")
        self.assertEqual(c.anchor_at(c.events[0], 1.5, 640, 360), "lower_left")
        self.assertIsNone(c.layout["0"]["anchor"])
        self.assertEqual(c.issues, [])
        # a head over the whole lower frame: the least-covering anchor plus W_GRAPHIC_OVER_FACE
        c2 = self.comp(self.faces([0.0, 0.5, 1.0, 1.0]))
        c2.frame(f, 1.0)
        self.assertEqual([i["code"] for i in c2.issues], ["W_GRAPHIC_OVER_FACE"])
        self.assertEqual(c2.issues[0]["path"], "/overlays/graphics/0")
        self.assertEqual(c2.issues[0]["got"]["heads"], ["a"])

    def test_full_frame_cards_are_exempt(self):
        base = np.full((360, 640, 3), 200, np.uint8)
        c = self.comp(self.faces([0.0, 0.0, 1.0, 1.0]))
        f = base.copy()
        self.assertTrue(c.frame(f, 3.5))
        self.assertEqual(c.issues, [])
        self.assertNotIn("2", c.layout)

    def test_prior_chunk_anchor_is_kept_when_still_clear(self):
        c = self.comp(self.faces([0.9, 0.0, 1.0, 0.1]), prior=[{"graphics": {"0": {"anchor": "lower_right"}}}])
        self.assertEqual(c.anchor_at(c.events[0], 1.0, 640, 360), "lower_right")
        c = self.comp(self.faces([0.5, 0.5, 1.0, 1.0]), prior=[{"graphics": {"0": {"anchor": "lower_right"}}}])
        self.assertEqual(c.anchor_at(c.events[0], 1.0, 640, 360), "lower_left")

    def test_theme_can_restrict_anchors(self):
        from starforge.broadcast import composite as C
        c = C.Compositor(self.DOC, theme={**FONT, "graphics_anchors": {"lower_third": ["lower_right"]}},
                         presenters=self.PRES, faces=self.faces([0.9, 0.0, 1.0, 0.1]), fps=10)
        self.assertEqual(c.anchor_at(c.events[0], 1.0, 640, 360), "lower_right")

    def test_composite_dir_layout_issues_and_chunk_seams(self):
        from PIL import Image
        from starforge.broadcast import composite as C
        doc = {"fps": 10, "stage": {"cast": [{"id": "a"}]}, "overlays": {"graphics": [
            {"type": "lower_third", "time": 0.0, "duration": 2.0, "presenter": "a", "params": {"tag": ""}}]}}
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            spans = (("chunk-000-00000-00009", range(0, 10), [0.0, 0.45, 0.45, 1.0]),
                     ("chunk-001-00010-00019", range(10, 20), [0.9, 0.0, 1.0, 0.1]))
            for name, frames, box in spans:
                d = base / name
                (d / "frames").mkdir(parents=True)
                cams = []
                for n in frames:
                    Image.new("RGB", (64, 36), (120, 120, 120)).save(d / "frames" / f"{n:05d}.png")
                    cams.append({"frame": n, "camera_id": "cu_a", "resolution": [64, 36],
                                 "subjects_2d": [{"id": "a", "box": box}]})
                (d / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
            with mock.patch.object(C, "presenters_for", lambda show, ids: dict(self.PRES)):
                r0 = C.composite_dir(base / spans[0][0], doc, theme=FONT)
                r1 = C.composite_dir(base / spans[1][0], doc, theme=FONT)
            self.assertTrue(r0["face_safe"])
            self.assertEqual(r0["layout"]["0"]["anchor"], "lower_right")
            # the second chunk alone would pick lower_left; it continues the first chunk's choice
            self.assertEqual(r1["layout"]["0"]["anchor"], "lower_right")
            lay = json.loads((base / spans[1][0] / C.LAYOUT_FILE).read_text(encoding="utf-8"))
            self.assertEqual(lay["schema"], "starforge.graphics_layout/1")
            self.assertEqual(r0["issues"], [])

    def test_check_faces_default_vs_safe(self):
        from starforge.broadcast import composite as C
        doc = {"fps": 10, "stage": {"cast": [{"id": "a"}]}, "overlays": {"graphics": [
            {"type": "title_card", "time": 0.0, "duration": 1.0, "params": {"title": "A long segment title"}}]}}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cams = [{"frame": n, "camera_id": "cu_a", "resolution": [1920, 1080],
                     "subjects_2d": [{"id": "a", "box": [0.0, 0.0, 0.45, 0.45]}]} for n in range(10)]
            (d / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
            with mock.patch.object(C, "presenters_for", lambda show, ids: {}):
                self.assertEqual([i["code"] for i in C.check_faces(d, doc, theme=FONT, anchors="default")],
                                 ["W_GRAPHIC_OVER_FACE"])
                self.assertEqual(C.check_faces(d, doc, theme=FONT), [])

    def test_issue_codes_registered(self):
        cat = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
        for code in ("W_GRAPHIC_OVER_FACE", "W_STAGE_SUBJECTS_2D"):
            self.assertEqual(cat[code]["severity"], "warning")
        self.assertEqual(list(cat), sorted(cat))


class StageRendererTrace(unittest.TestCase):
    def test_frame_subjects_2d(self):
        from starforge.render import stage_blender as sb
        fake_bpy = types.SimpleNamespace(context=types.SimpleNamespace(view_layer=types.SimpleNamespace(
            update=lambda: None)))
        st = types.SimpleNamespace(actors=[types.SimpleNamespace(id="a")], warnings=[])
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy}), \
                mock.patch.object(sb, "_posed_landmarks", lambda _st, _a: dict(HEAD)):
            rows = sb._frame_subjects_2d(st, cam_entry())
        self.assertEqual([r["id"] for r in rows], ["a"])
        self.assertEqual(st.warnings, [])

        def broken(_st, _a):
            raise RuntimeError("no pose")
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy}), mock.patch.object(sb, "_posed_landmarks", broken):
            self.assertEqual(sb._frame_subjects_2d(st, cam_entry()), [])
            self.assertEqual(sb._frame_subjects_2d(st, cam_entry()), [])
        self.assertEqual([w["code"] for w in st.warnings], ["W_STAGE_SUBJECTS_2D"])

    def test_pass_render_records_subjects_2d(self):
        import inspect
        from starforge.render import stage_blender as sb
        self.assertIn('["subjects_2d"] = _frame_subjects_2d(', inspect.getsource(sb.pass_render))

    # -- face probe: a still / chunk sees a graphic's whole time on screen (traced, not rendered)
    DOC = {"fps": 10, "overlays": {"graphics": [
        {"type": "lower_third", "time": 1.0, "duration": 1.0, "presenter": "a"},
        {"type": "title_card", "time": 5.0, "duration": 0.5, "params": {"title": "T"}},
        {"type": "score_card", "time": 0.0, "duration": 9.0, "params": {"data": {}}},
        {"type": "title_card", "time": 8.5, "duration": 4.0, "params": {"title": "late"}}]}}

    def test_face_probe_frames(self):
        from starforge.render import stage_blender as sb
        # a still inside the lower third: the rest of its window (frames 10-19); the score card is exempt and
        # the title card at 5 s has no rendered frame
        self.assertEqual(sb.face_probe_frames(self.DOC, 10, [12], 100), [10, 11] + list(range(13, 20)))
        # a range covering a whole graphic needs nothing; the window is clipped to the program
        self.assertEqual(sb.face_probe_frames(self.DOC, 10, range(10, 20), 100), [])
        self.assertEqual(sb.face_probe_frames(self.DOC, 10, [90], 92), [85, 86, 87, 88, 89, 91])
        self.assertEqual(sb.face_probe_frames(self.DOC, 10, [30], 100), [])

    def _stage(self, ctrl=True):
        cam = types.SimpleNamespace(name="cam")
        scene = types.SimpleNamespace(camera=cam, set_to=[])
        scene.frame_set = lambda f: scene.set_to.append(f)
        applied = []
        actor = types.SimpleNamespace(id="a", apply=lambda p: applied.append(p))
        track = [{"camera_id": "cu_a", "shot": "cu_single", "subjects": ["a"], "cut": f == 0, "spec": {"f": f}}
                 for f in range(100)]
        st = types.SimpleNamespace(doc=self.DOC, fps=10, frames=[12], nframes=100, scene=scene, actors=[actor],
                                   track=track, warnings=[],
                                   ctrl=types.SimpleNamespace(evaluate=lambda t: {"a": {"t": t}}) if ctrl else None)
        return st, applied

    def test_face_probe_traces_pose_and_camera_without_rendering(self):
        from starforge.render import stage_blender as sb
        st, applied = self._stage()
        fake_bpy = types.SimpleNamespace(context=types.SimpleNamespace(view_layer=types.SimpleNamespace(
            update=lambda: None)))
        cams_set = []
        fake_cam = types.SimpleNamespace(apply_camera=lambda obj, spec: cams_set.append(spec["f"]))
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "starforge.stage.bpy_camera": fake_cam}),                 mock.patch.object(sb, "_camera_record", lambda _st, f, e: {"frame": f, "camera_id": e["camera_id"]}),                 mock.patch.object(sb, "_frame_subjects_2d", lambda _st, rec: [{"id": "a", "box": [0, 0, .1, .1]}]):
            rows = sb.face_probe(st)
        self.assertEqual([r["frame"] for r in rows], [10, 11] + list(range(13, 20)))
        self.assertTrue(all(r["probe"] and r["subjects_2d"] for r in rows))
        self.assertEqual(cams_set, [r["frame"] for r in rows])                 # the planned track's camera
        self.assertEqual([p["t"] for p in applied], [r["frame"] / 10 for r in rows])   # the controller's pose
        self.assertEqual(st.scene.set_to[-1], 12)                              # back on the rendered frame
        self.assertEqual(st.warnings, [])
        # a failure is a warning and no probe, never a failed render
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "starforge.stage.bpy_camera": fake_cam}),                 mock.patch.object(sb, "_camera_record", mock.Mock(side_effect=RuntimeError("boom"))):
            self.assertEqual(sb.face_probe(st), [])
        self.assertEqual([w["code"] for w in st.warnings], ["W_STAGE_SUBJECTS_2D"])
        st2, _ = self._stage(ctrl=False)
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "starforge.stage.bpy_camera": fake_cam}):
            self.assertEqual(sb.face_probe(st2), [])

    def test_render_writes_the_probe(self):
        import inspect
        from starforge.render import stage_blender as sb
        self.assertIn("st.face_probe = face_probe(st)", inspect.getsource(sb.pass_render))
        self.assertIn("PROBE_FILE", inspect.getsource(sb.write_outputs))

    def test_still_places_a_graphic_like_the_full_render(self):
        """A still renders one frame of a title card; the probe holds the rest. The face on a later shot
        (upper left) moves the card for the whole graphic, in the still and in the full render alike."""
        from starforge.broadcast import composite as C
        doc = {"fps": 10, "stage": {"cast": [{"id": "a"}]}, "overlays": {"graphics": [
            {"type": "title_card", "time": 0.0, "duration": 2.0, "params": {"title": "A title"}}]}}

        def entry(n):
            box = [0.9, 0.0, 1.0, 0.1] if n < 10 else [0.0, 0.0, 0.45, 0.5]
            return {"frame": n, "camera_id": "wide" if n < 10 else "med", "resolution": [640, 360],
                    "subjects_2d": [{"id": "a", "box": box}]}
        with tempfile.TemporaryDirectory() as td:
            full, still = Path(td) / "full", Path(td) / "still"
            for d in (full, still):
                d.mkdir()
            (full / "cameras.json").write_text(json.dumps([entry(n) for n in range(20)]), encoding="utf-8")
            (still / "cameras.json").write_text(json.dumps([entry(3)]), encoding="utf-8")
            with mock.patch.object(C, "presenters_for", lambda show, ids: {}):
                alone = C.Compositor(doc, theme=FONT, faces=fs.face_trace(still), fps=10)
                self.assertEqual(alone.anchor_at(alone.events[0], 0.3, 640, 360), "upper_left")
                (still / fs.PROBE_FILE).write_text(json.dumps(
                    [dict(entry(n), probe=True) for n in range(20) if n != 3]
                    + [dict(entry(3), subjects_2d=[], probe=True)]), encoding="utf-8")
                tr = fs.face_trace(still)
                self.assertEqual(len(tr), 20)
                self.assertNotIn("probe", tr[3])                  # the rendered frame wins over a probe
                self.assertTrue(tr[12]["probe"])
                probed = C.Compositor(doc, theme=FONT, faces=tr, fps=10)
                whole = C.Compositor(doc, theme=FONT, faces=fs.face_trace(full), fps=10)
                a1 = probed.anchor_at(probed.events[0], 0.3, 640, 360)
                self.assertEqual(a1, whole.anchor_at(whole.events[0], 0.3, 640, 360))
                self.assertNotEqual(a1, "upper_left")


# --------------------------------------------------------------------------------------------- shot policy
def mono(n=1, length=40.0):
    return [{"id": f"L{i}", "speaker": "a", "start": i * length, "end": (i + 1) * length - 0.2} for i in range(n)]


def chat(n=10, each=4.0, speakers=("a", "b", "c")):
    return [{"id": f"L{i}", "speaker": speakers[i % len(speakers)], "start": i * each, "end": (i + 1) * each - 0.2}
            for i in range(n)]


def on_screen(locks, authored=(), duration=None):
    rows = sorted([(float(a["at"]), a.get("shot"), a.get("subject")) for a in authored]
                  + [(float(e["at"]), e["shot"], e.get("subject")) for e in locks])
    end = duration if duration is not None else rows[-1][0] + 5
    return [(t, rows[i + 1][0] if i + 1 < len(rows) else end, s, subj) for i, (t, s, subj) in enumerate(rows)]


class ShotPolicyRules(unittest.TestCase):
    def test_defaults_are_off_and_unchanged(self):
        r = shots.load_rules()
        self.assertIsNone(r["wide_rhythm"]["max_gap_s"])
        self.assertIsNone(r["wide_rhythm"]["max_singles"])
        self.assertIsNone(r["reaction"]["wide_every"])
        self.assertEqual(r["graphic_safe"]["graphics"], [])
        self.assertEqual(r["wide_moves"]["share"], 0.0)
        lines = chat(12)
        base = json.loads((ENGINE / "plan/shot_rules.json").read_text(encoding="utf-8"))
        for k in ("wide_rhythm", "graphic_safe", "wide_moves"):
            base.pop(k)
        base["reaction"].pop("wide_every"), base["reaction"].pop("wide_shot")
        gr = [{"type": "title_card", "start": 5.0, "end": 9.0}]
        self.assertEqual(shots.policy_locks(lines, r, duration=48.0, graphics=gr),
                         shots.policy_locks(lines, base, duration=48.0))

    def test_new_rules_validate(self):
        r = shots.load_rules({"wide_rhythm": {"max_gap_s": 12, "max_singles": 3},
                              "wide_moves": {"share": 0.5, "moves": [{"type": "pan_wide", "distance_m": 0.4}]},
                              "graphic_safe": {"graphics": ["title_card"], "widen_for": {"title_card": {
                                  "med_single": "med_wide"}}}, "reaction": {"wide_every": 2}})
        self.assertEqual(r["wide_rhythm"]["max_singles"], 3)
        for bad in ({"wide_rhythm": {"max_gap": 3}}, {"wide_moves": {"share": 2}},
                    {"wide_moves": {"moves": [{"type": "whip_pan"}]}}, {"graphic_safe": {"widen": {"cu_single": 1}}}):
            with self.assertRaises(shots.ShotRulesError) as cm:
                shots.load_rules(bad)
            self.assertEqual(cm.exception.issues[0]["code"], "E_SHOT_RULES_INVALID")

    def test_merge_rules_layers(self):
        m = shots.merge_rules({"reaction": {"wide_every": 2}, "overlap": {"pair_shot": "two_shot"}},
                              None, {"reaction": {"max_hold_s": 8}, "overlap": {"pair_shot": None}})
        self.assertEqual(m["reaction"], {"wide_every": 2, "max_hold_s": 8})
        self.assertIsNone(m["overlap"]["pair_shot"])
        self.assertIsNone(shots.merge_rules(None, {}))

    def test_wide_every_max_gap_inside_a_long_single(self):
        rules = shots.load_rules({"wide_rhythm": {"max_gap_s": 12.0, "hold_s": 3.0}})
        locks = shots.policy_locks(mono(1, 60.0), rules, duration=60.0)
        rows = on_screen(locks, duration=60.0)
        wides = [(a, b) for a, b, s, _ in rows if s in ("ext_wide", "med_wide")]
        self.assertGreaterEqual(len(wides), 4)
        last = 0.0
        for a, b, s, _subj in rows:
            if s in ("ext_wide", "med_wide"):
                self.assertLessEqual(a - last, 12.0 + 1e-6)
                last = b
        self.assertLessEqual(60.0 - last, 12.0 + 1.0 + 3.0)
        # each inserted wide holds hold_s, then back to the speaker
        for a, b, s, _subj in rows[1:-1]:
            if s == "med_wide" or (s == "ext_wide" and a > 0):
                self.assertAlmostEqual(b - a, 3.0, places=3)
        self.assertTrue({s for _a, _b, s, subj in rows if subj} <= {"cu_single", "med_single"})
        self.assertEqual({r["shot"] for r in locks if r["x_legacy"]["reason"].startswith("wide")},
                         {"med_wide", "ext_wide"})     # rotation through shots

    def test_wide_after_max_singles(self):
        rules = shots.load_rules({"wide_rhythm": {"max_singles": 3, "hold_s": 2.0}, "open": {"shot": None}})
        locks = shots.policy_locks(chat(12, each=4.0), rules, duration=48.0)
        run = 0
        for e in locks:
            if e["shot"] in ("cu_single", "med_single"):
                run += 1
                self.assertLessEqual(run, 3, locks)
            else:
                run = 0
        self.assertTrue(any(e["shot"] in ("med_wide", "ext_wide") for e in locks))

    def test_rhythm_respects_authored_locks_inserts_and_lower_thirds(self):
        rules = shots.load_rules({"wide_rhythm": {"max_gap_s": 10.0, "hold_s": 3.0},
                                  "open": {"shot": None}})
        lines = mono(1, 50.0)
        authored = [{"at": 0.0, "shot": "med_single", "subject": "a"}]
        windows = [(0.0, 15.0)]
        gr = [{"type": "lower_third", "start": 15.0, "end": 19.0}]
        locks = shots.policy_locks(lines, rules, windows=windows, duration=50.0, authored=authored, graphics=gr)
        self.assertFalse([e for e in locks if e["at"] < 15.0])
        first = min(e["at"] for e in locks if e["shot"] in ("med_wide", "ext_wide"))
        self.assertGreaterEqual(first, 19.0)              # not over the lower third, slid past it
        self.assertTrue(all(e["at"] >= 15.0 for e in locks))
        back = [e for e in locks if e.get("subject") == "a"]
        self.assertTrue(back and back[0]["shot"] == "med_single", locks)   # back to the authored shot
        # replay inserts are never covered
        ins = shots.load_rules({"wide_rhythm": {"max_gap_s": 6.0}, "replay_insert": {"shot": "insert_screen"},
                                "open": {"shot": None}})
        ev = [{"t": 7.0, "type": "pause", "span": 0.0, "id": "p"}]
        locks = shots.policy_locks(mono(1, 20.0), ins, duration=20.0, replay_events=ev)
        w = shots.replay_windows(ev, ins, duration=20.0)[0]
        for e in locks:
            if e["shot"] in ("med_wide", "ext_wide"):
                self.assertFalse(w[0] - 1e-6 <= e["at"] < w[1], locks)

    def test_min_cut_holds_everywhere(self):
        rules = shots.load_rules({"wide_rhythm": {"max_gap_s": 8.0, "max_singles": 2},
                                  "reaction": {"max_hold_s": 6.0, "every_s": 4.0, "wide_every": 2},
                                  "graphic_safe": {"graphics": ["lower_third", "title_card"]},
                                  "overlap": {"pair_shot": "two_shot"}, "wide_moves": {"share": 1.0}})
        lines = chat(6, each=7.0) + mono(1, 30.0)
        lines[-1].update(start=45.0, end=74.0, id="LX")
        gr = [{"type": "title_card", "start": 46.0, "end": 51.0}, {"type": "lower_third", "start": 8.0, "end": 12.0}]
        locks = shots.policy_locks(lines, rules, duration=75.0, graphics=gr)
        ats = [e["at"] for e in locks]
        self.assertEqual(ats, sorted(ats))
        self.assertGreaterEqual(min(b - a for a, b in zip(ats, ats[1:])), rules["min_cut_s"] - 1e-6)
        for x, y in zip(locks, locks[1:]):
            self.assertNotEqual((x["shot"], x.get("subject")), (y["shot"], y.get("subject")))

    def test_reaction_wide_every(self):
        rules = shots.load_rules({"reaction": {"max_hold_s": 6.0, "every_s": 5.0, "wide_every": 2},
                                  "open": {"shot": None}})
        lines = [{"id": "L0", "speaker": "b", "start": 0.0, "end": 3.0}, {"id": "L1", "speaker": "a", "start": 3.2,
                                                                         "end": 40.0}]
        locks = shots.policy_locks(lines, rules, duration=40.0)
        react = [e for e in locks if "reaction" in e["x_legacy"]["reason"]]
        self.assertGreaterEqual(len(react), 4)
        self.assertEqual([e["shot"] for e in react][:4], ["cu_single", "med_wide", "cu_single", "med_wide"])
        self.assertNotIn("subject", react[1])

    def test_graphic_safe_widens_close_ups(self):
        rules = shots.load_rules({"graphic_safe": {"graphics": ["title_card", "lower_third"]},
                                  "open": {"shot": None}, "speaker": {"alternate_every": 0}})
        lines = mono(1, 30.0)
        gr = [{"type": "title_card", "start": 10.0, "end": 15.0}]
        locks = shots.policy_locks(lines, rules, duration=30.0, graphics=gr)
        rows = on_screen(locks, duration=30.0)
        self.assertEqual([(a, s) for a, _b, s, _ in rows], [(0.0, "cu_single"), (10.0, "med_single"),
                                                            (15.0, "cu_single")])
        self.assertEqual(rows[1][3], "a")
        # per graphic type: a title card may need a group shot (the subject is dropped)
        r2 = shots.load_rules({"graphic_safe": {"graphics": ["title_card"], "widen_for": {
            "title_card": {"cu_single": "med_wide"}}}, "open": {"shot": None}, "speaker": {"alternate_every": 0}})
        rows = on_screen(shots.policy_locks(lines, r2, duration=30.0, graphics=gr), duration=30.0)
        self.assertEqual(rows[1][2:], ("med_wide", None))
        # a close-up that starts just before the graphic is widened whole; one shorter than min_back_s after it
        # stays wide to its end; a mere fade overlap is left to the compositor
        gr2 = [{"type": "title_card", "start": 1.0, "end": 29.0}]
        rows = on_screen(shots.policy_locks(lines, rules, duration=30.0, graphics=gr2), duration=30.0)
        self.assertEqual([(a, s) for a, _b, s, _ in rows], [(0.0, "med_single")])
        gr3 = [{"type": "title_card", "start": 29.5, "end": 33.0}]
        rows = on_screen(shots.policy_locks(lines, rules, duration=30.0, graphics=gr3), duration=30.0)
        self.assertEqual([s for _a, _b, s, _ in rows], ["cu_single"])
        # authored locks are never changed
        locks = shots.policy_locks(lines, rules, duration=30.0, graphics=gr, windows=[(0.0, 30.0)],
                                   authored=[{"at": 0.0, "shot": "cu_single", "subject": "a"}])
        self.assertEqual(locks, [])

    def test_graphic_delays(self):
        rules = shots.load_rules({"graphic_safe": {"graphics": ["title_card"], "max_delay_s": 2.0}})
        entries = [{"at": 0.0, "shot": "ext_wide"}, {"at": 5.0, "shot": "cu_single"}, {"at": 7.5, "shot": "med_single"}]
        g = [{"index": 3, "type": "title_card", "start": 6.0, "end": 11.0},
             {"index": 4, "type": "title_card", "start": 5.0, "end": 9.0},
             {"index": 5, "type": "title_card", "start": 1.0, "end": 4.0},
             {"index": 6, "type": "score_card", "start": 6.0, "end": 9.0}]
        d = shots.graphic_delays(entries, g, rules, duration=20.0)
        self.assertEqual([(x["index"], x["from"], x["to"]) for x in d], [(3, 6.0, 7.5)])
        self.assertEqual(shots.graphic_delays(entries, g, shots.load_rules(), duration=20.0), [])

    def test_wide_moves_seeded_share(self):
        lines = mono(1, 120.0)
        on = shots.load_rules({"wide_rhythm": {"max_gap_s": 10.0, "hold_s": 4.0}, "wide_moves": {"share": 1.0}})
        locks = shots.policy_locks(lines, on, duration=120.0)
        held = {a: b - a for a, b, _s, _subj in on_screen(locks, duration=120.0)}
        wides = [e for e in locks if e["shot"] in ("ext_wide", "med_wide") and held[e["at"]] >= 3.0]
        self.assertTrue(wides and all("move" in e["x_legacy"] for e in wides))
        self.assertFalse([e for e in locks if held[e["at"]] < 3.0 and "move" in e["x_legacy"]])   # the 2.5 s open
        for e in wides:
            m = e["x_legacy"]["move"]
            self.assertIn(m["type"], ("pan_wide", "arc_wide"))
            self.assertIn(m["direction"], ("left", "right"))
            self.assertNotIn("weight", m)
        self.assertEqual(len({e["x_legacy"]["move"]["type"] for e in wides}), 2)
        dirs = [e["x_legacy"]["move"]["direction"] for e in sorted(wides, key=lambda e: e["at"])]
        self.assertTrue(all(a != b for a, b in zip(dirs, dirs[1:])), dirs)          # each travels the other way
        # straight after a cut from a moving wide the movement is matched, not reversed
        two = [{"at": 0.0, "shot": "ext_wide", "x_legacy": {"auto": True, "source": shots.SOURCE}},
               {"at": 5.0, "shot": "med_wide", "x_legacy": {"auto": True, "source": shots.SOURCE}},
               {"at": 10.0, "shot": "cu_single", "subject": "a", "x_legacy": {"auto": True, "source": shots.SOURCE}},
               {"at": 15.0, "shot": "med_wide", "x_legacy": {"auto": True, "source": shots.SOURCE}}]
        got = shots._wide_moves(two, {"share": 1.0, "shots": ["ext_wide", "med_wide"], "seed": 4,
                                      "moves": [{"type": "pan_wide"}]}, authored=[], end_all=20.0)
        d = [e["x_legacy"]["move"]["direction"] for e in got if "move" in e["x_legacy"]]
        self.assertEqual(len(d), 3)
        self.assertEqual(d[0], d[1])
        self.assertNotEqual(d[1], d[2])
        pinned = shots.load_rules({"wide_rhythm": {"max_gap_s": 10.0, "hold_s": 4.0}, "wide_moves": {
            "share": 1.0, "moves": [{"type": "pan_wide", "direction": "left"}]}})
        self.assertEqual({e["x_legacy"]["move"]["direction"] for e in shots.policy_locks(lines, pinned, duration=120.0)
                          if "move" in e["x_legacy"]}, {"left"})                    # an authored direction wins
        self.assertEqual(locks, shots.policy_locks(lines, on, duration=120.0))          # deterministic
        half = shots.load_rules({"wide_rhythm": {"max_gap_s": 10.0, "hold_s": 4.0}, "wide_moves": {"share": 0.5}})
        n = sum("move" in e["x_legacy"] for e in shots.policy_locks(lines, half, duration=120.0))
        self.assertTrue(0 < n < len(wides), n)
        short = shots.load_rules({"wide_rhythm": {"max_gap_s": 10.0, "hold_s": 2.0}, "wide_moves": {"share": 1.0}})
        self.assertFalse([e for e in shots.policy_locks(lines, short, duration=120.0)
                          if "move" in e["x_legacy"] and e["x_legacy"]["reason"].startswith("wide")])
        self.assertFalse([e for e in shots.policy_locks(lines, shots.load_rules({"wide_rhythm": {
            "max_gap_s": 10.0}}), duration=120.0) if "move" in e["x_legacy"]])

    def test_shot_list_carries_the_move(self):
        doc = {"duration": 10.0, "events": [{"type": "camera", "time": 0.0, "shot": "ext_wide", "source": shots.SOURCE,
                                             "move": {"type": "pan_wide"}}]}
        self.assertEqual(shots.shot_list(doc)[0]["move"], {"type": "pan_wide"})


class ShowConfigRules(unittest.TestCase):
    def test_show_level_rules_merge_with_a_scenes_own(self):
        from starforge.plan import pipeline
        cfg = json.loads((ROOT / "shows/demo_sports/show.json").read_text(encoding="utf-8"))
        show = pipeline._show_shot_rules("demo_sports")
        self.assertEqual(show, cfg["plan"]["shot_rules"])
        self.assertTrue(show["wide_rhythm"]["max_gap_s"] and show["wide_rhythm"]["max_singles"])
        self.assertGreater(show["wide_moves"]["share"], 0)
        self.assertIn("title_card", show["graphic_safe"]["graphics"])
        own = {"replay_insert": {"shot": "insert_screen", "screen": "replay", "merge_gap_s": 2.5},
               "reaction": {"max_hold_s": 8.0, "every_s": 6.0, "hold_s": 1.8, "shot": "cu_single"}}
        r = shots.load_rules(shots.merge_rules(show, own))
        # the scene's own settings win (replay inserts, reaction timing); what it leaves out comes from the show
        self.assertEqual(r["replay_insert"]["shot"], "insert_screen")
        self.assertEqual((r["reaction"]["max_hold_s"], r["reaction"]["hold_s"]), (8.0, 1.8))
        self.assertEqual(r["reaction"]["wide_every"], show["reaction"]["wide_every"])
        self.assertIsNone(pipeline._show_shot_rules("demo_show"))
        self.assertIsNone(pipeline._show_shot_rules(None))


# --------------------------------------------------------------------------------------------- camera moves
SUBJECTS = [{"id": "a", "eye": [-1.6, -0.8, 1.58]}, {"id": "b", "eye": [0.0, -1.08, 1.59]},
            {"id": "c", "eye": [1.56, -0.63, 1.57]}]


def speeds(move, base, duration, fps=30, seed=0):
    """(peak camera speed m/s, peak view turn deg/s) of a move sampled per frame."""
    n = int(duration * fps)
    specs = [mv.evaluate_move(move, base, k / n, duration_s=duration, seed=seed) for k in range(n + 1)]
    v = max(math.dist(a["position"], b["position"]) * fps for a, b in zip(specs, specs[1:]))
    w = max(mv._view_angle_deg(a, b) * fps for a, b in zip(specs, specs[1:]))
    return v, w, specs


class WideMoves(unittest.TestCase):
    def setUp(self):
        self.base = fr.frame_shot("ext_wide", SUBJECTS, aspect=16 / 9)
        self.g = fr.load_grammar()

    def test_pan_wide_trucks_with_partial_aim_follow(self):
        b = self.base
        r = mv.evaluate_move({"type": "pan_wide", "distance_m": 0.5, "direction": "right", "aim_follow": 0.5},
                             b, 1.0, duration_s=5)
        _f, right, _u = mv._basis(b)
        d = [r["position"][i] - b["position"][i] for i in range(3)]
        self.assertAlmostEqual(math.hypot(d[0], d[1]), 0.5, places=4)
        self.assertGreater(d[0] * right[0] + d[1] * right[1], 0.49)
        t = [r["target"][i] - b["target"][i] for i in range(3)]
        self.assertAlmostEqual(math.hypot(t[0], t[1]), 0.25, places=4)
        left = mv.evaluate_move({"type": "pan_wide", "distance_m": 0.5, "direction": "left"}, b, 1.0, duration_s=5)
        self.assertLess((left["position"][0] - b["position"][0]) * right[0], 0)
        # ease in / out: no velocity at either end
        e0 = mv.evaluate_move({"type": "pan_wide", "direction": "right"}, b, 0.01, duration_s=5)
        self.assertLess(math.dist(e0["position"], b["position"]), 1e-4)
        auto = [mv.evaluate_move({"type": "pan_wide", "seed": s}, b, 1.0, duration_s=5)["position"][0]
                for s in range(12)]
        self.assertTrue(any(x > b["position"][0] for x in auto) and any(x < b["position"][0] for x in auto))
        with self.assertRaises(mv.MoveError):
            mv.evaluate_move({"type": "pan_wide", "direction": "up"}, b, 0.5, duration_s=5)

    def test_arc_wide_orbits_the_aim_point(self):
        b = self.base
        r = mv.evaluate_move({"type": "arc_wide", "angle_deg": 8, "direction": "right", "rise_m": 0.0}, b, 1.0,
                             duration_s=5)
        d0 = math.hypot(b["position"][0] - b["target"][0], b["position"][1] - b["target"][1])
        d1 = math.hypot(r["position"][0] - b["target"][0], r["position"][1] - b["target"][1])
        self.assertAlmostEqual(d0, d1, places=4)
        self.assertEqual(r["target"], b["target"])
        _f, right, _u = mv._basis(b)
        self.assertGreater((r["position"][0] - b["position"][0]) * right[0]
                           + (r["position"][1] - b["position"][1]) * right[1], 0)

    def test_fit_moves_caps_speed_and_windows(self):
        cap = self.g["track"]["moves"]
        for typ in ("pan_wide", "arc_wide"):
            for dur in (3.0, 4.5, 6.0, 10.0):
                m = mv.fit_moves({"type": typ}, self.base, duration_s=dur, seed=3, subjects=SUBJECTS)
                self.assertEqual(m[0]["type"], typ)
                self.assertEqual(m[-1]["type"], "broadcast_float")
                self.assertAlmostEqual(m[0]["end"] * dur, min(dur, cap[typ]["max_s"]), places=4)
                v, w, _ = speeds(m[:1], self.base, dur)
                self.assertLessEqual(v, cap[typ]["max_speed_mps"] * 1.02, (typ, dur, m))
                self.assertLessEqual(w, cap[typ]["max_turn_deg_s"] * 1.02, (typ, dur, m))
                self.assertGreater(v, 0.02)                    # it does move: deliberate, not frozen
                # the caps hold for the move as filmed: float layer included, with the track's seed
                for seed in (3, 11, 40):
                    mm = mv.fit_moves({"type": typ}, self.base, duration_s=dur, seed=seed, subjects=SUBJECTS)
                    v, w, _ = speeds(mm, self.base, dur, seed=seed)
                    self.assertLessEqual(v, cap[typ]["max_speed_mps"] * 1.005, (typ, dur, seed, mm))
                    self.assertLessEqual(w, cap[typ]["max_turn_deg_s"] * 1.005, (typ, dur, seed, mm))
                    self.assertGreater(v, 0.5 * cap[typ]["max_speed_mps"] if typ == "pan_wide" else 0.02)
            short = mv.fit_moves({"type": typ}, self.base, duration_s=2.0, subjects=SUBJECTS)
            self.assertEqual([x["type"] for x in short], ["broadcast_float"])
        self.assertEqual(mv.fit_moves([{"type": "push_in"}], self.base, duration_s=5), [{"type": "push_in"}])
        self.assertEqual(mv.fit_moves({"type": "pan_wide"}, self.base, duration_s=5, seed=9, subjects=SUBJECTS),
                         mv.fit_moves({"type": "pan_wide"}, self.base, duration_s=5, seed=9, subjects=SUBJECTS))

    def test_fit_moves_keeps_zone_line_and_faces(self):
        p = self.base["position"]
        # a zone that ends just right of the camera: a pan to the right flips to the left
        _f, right, _u = mv._basis(self.base)
        zone = {"min": [p[0] - 2, p[1] - 2, 0], "max": [p[0] + 0.02, p[1] + 2, 4]} if right[0] > 0 else \
            {"min": [p[0] - 0.02, p[1] - 2, 0], "max": [p[0] + 2, p[1] + 2, 4]}
        m = mv.fit_moves({"type": "pan_wide", "direction": "right"}, self.base, duration_s=5, subjects=SUBJECTS,
                         camera_zone=zone)
        self.assertEqual(m[0]["direction"], "left")
        # boxed in on both sides: shortened, else dropped
        box = {"min": [p[0] - 0.05, p[1] - 0.05, 0], "max": [p[0] + 0.05, p[1] + 0.05, 4]}
        m = mv.fit_moves({"type": "pan_wide"}, self.base, duration_s=5, subjects=SUBJECTS, camera_zone=box)
        self.assertEqual([x["type"] for x in m], ["broadcast_float"])
        # the 180 rule: an arc never takes the camera nearer the line than min_line_offset_m
        m = mv.fit_moves({"type": "arc_wide", "angle_deg": 170, "max_turn_deg_s": 1000, "max_speed_mps": 100},
                         self.base, duration_s=6, subjects=SUBJECTS)
        origin, _d, normal = fr._line(None, [fr.normalize_subject(s) for s in SUBJECTS])
        for k in range(11):
            sp = mv.evaluate_move(m, self.base, k / 10, duration_s=6)
            off = (sp["position"][0] - origin[0]) * normal[0] + (sp["position"][1] - origin[1]) * normal[1]
            self.assertGreaterEqual(off, 0.4 - 1e-6)
            for s in SUBJECTS:
                x, y, z = fr.project(sp, s["eye"], 16 / 9)
                self.assertTrue(z > 0 and abs(x) <= 0.96 and abs(y) <= 0.96)

    def test_camera_track_runs_the_move_inside_the_zone(self):
        zone = {"min": [-3.0, 1.0, 0.5], "max": [3.0, 9.0, 3.0]}
        ev = [{"type": "camera", "time": 0.0, "shot": "ext_wide", "move": {"type": "pan_wide", "direction": "left"}},
              {"type": "camera", "time": 5.0, "shot": "ext_wide", "move": {"type": "arc_wide", "direction": "right"}},
              {"type": "camera", "time": 10.0, "shot": "ext_wide"}]
        subs = {s["id"]: s for s in SUBJECTS}
        tr = mv.plan_camera_track(ev, subs, fps=10, duration=12.0, aspect=16 / 9, camera_zone=zone)
        self.assertEqual(tr[0]["move"], ["pan_wide", "broadcast_float"])
        self.assertEqual(tr[50]["move"], ["arc_wide", "broadcast_float"])
        self.assertNotIn("move", tr[1])
        self.assertGreater(math.dist(tr[0]["spec"]["position"], tr[49]["spec"]["position"]), 0.2)
        for e in tr:
            p = e["spec"]["position"]
            self.assertTrue(all(zone["min"][i] - 1e-6 <= p[i] <= zone["max"][i] + 1e-6 for i in range(3)), e["frame"])
        steps = [math.dist(a["spec"]["position"], b["spec"]["position"]) * 10 for a, b in zip(tr, tr[1:])
                 if not b["cut"]]
        self.assertLess(max(steps), 0.3)                    # never a whip

    def test_grammar_and_rules_carry_no_show_names(self):
        words = ("ada", "bo reed", "cy marsh", "demo_show", "demo_sports")
        for rel in ("starforge/broadcast/face_safe.py", "starforge/broadcast/composite.py",
                    "starforge/broadcast/graphics.py", "starforge/plan/shots.py", "starforge/plan/shot_rules.json",
                    "starforge/schemas/shot_rules.schema.json", "starforge/stage/moves.py",
                    "starforge/stage/data/shot_grammar.json"):
            text = (ENGINE.parent / rel).read_text(encoding="utf-8").lower()
            for w in words:
                self.assertIsNone(re.search(rf"\b{w}\b", text), f"{w!r} in {rel}")


if __name__ == "__main__":
    unittest.main()
