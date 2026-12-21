"""Starforge Storyboard (starforge/storyboard/, starforge/render/stage_storyboard.py, api.storyboard).

* pure parts in full: the shot table on a synthetic render doc (cuts, moves read from the planner, dialogue,
  gestures, measured graphics rectangles, replay inserts, panels) validated against the published schema;
  move classification; page / PDF / schematic composition; notes; the panel cache (only changed panels
  re-render); the animatic when an ffmpeg binary exists;
* the Blender entry script's pure half (arguments, panels file, exact frame times, failure manifest without bpy);
* api.storyboard / CLI / MCP with ``fixtures/fake_blender_storyboard.py`` standing in for Blender (the script's
  real argument list is kept), including the notes loop through patch_scene (if_rev).

All engine state goes to a fresh ``output/.starforge/tests/storyboard/<run>/`` (env STARFORGE_STATE_DIR).
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

from PIL import Image  # noqa: E402

from starforge import api, render  # noqa: E402
from starforge.render import stage_storyboard as SS  # noqa: E402
from starforge.storyboard import animatic, camera, compose, notes, run, table  # noqa: E402
from starforge.storyboard.graphics_plan import graphic_rects  # noqa: E402

FIX = ROOT / "fixtures"
FAKE = FIX / "fake_blender_storyboard.py"
STATE_REL = "output/.starforge/tests/storyboard/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
EXAMPLE_SET = "stage/example_talk_show.json"   # the engine's example set, copied into the sample project
_saved: dict = {}


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "STARFORGE_RENDERER", "FAKE_BLENDER_FAIL"):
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


def tmp(name: str) -> Path:
    return ROOT / STATE_REL / name


def doc(**over) -> dict:
    """A render doc on the example set: two hosts, a wide, a single with a truck, an insert of the monitor."""
    d = {"schema": "starforge.render/1", "fps": 24, "width": 1920, "height": 1080, "duration": 12.0,
         "scene_id": "sb-unit", "scene_rev": 2, "title": "Unit storyboard",
         "stage": {"set": EXAMPLE_SET, "cast": [{"id": "host_a", "mark": "seat_left"},
                                                {"id": "host_b", "mark": "seat_right"}], "props": []},
         "lines": [{"id": "L1", "speaker": "host_a", "text": "All four benches are numbered from the door, and "
                    "the chairs stay under the shelf until somebody needs one.", "start": 0.5,
                    "duration": 4.0, "gesture": "open_palm"},
                   {"id": "L2", "speaker": "host_b", "text": "The chairs are fine.", "start": 4.8, "duration": 2.0}],
         "events": [{"type": "camera", "shot": "ext_wide", "time": 0.0, "move": "static"},
                    {"type": "camera", "shot": "med_single", "subject": "host_a", "time": 3.0,
                     "move": {"type": "dolly_right", "distance_m": 0.4}},
                    {"type": "camera", "shot": "insert", "subject": "monitor", "time": 7.0,
                     "reason": "replay insert (r1)", "auto": True, "source": "shot_policy"}],
         "performance": [{"actor": "host_b", "gesture": "nod", "time": 5.0}],
         "overlays": {"graphics": [{"type": "lower_third", "time": 3.5, "duration": 3.0,
                                    "params": {"name": "Host A", "role": "Anchor", "tag": ""}}],
                      "replay": [{"time": 7.2, "program": "replays/p.json", "layout": "monitor"}], "broll": []}}
    d.update(over)
    return d


def scene_lock_scene() -> dict:
    return {"tracks": {"camera": {"locks": [
        {"at": 3.0, "shot": "med_single", "subject": "host_a"},
        {"at": 0.0, "shot": "ext_wide"}]}}}


# ------------------------------------------------------------------------------------------ table
class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = doc()
        cls.track = camera.planned_track(cls.doc)
        cls.t = table.build_table(cls.doc, track=cls.track, scene=scene_lock_scene(), render_doc="x/render.json")

    def test_track_comes_from_the_stage_planner(self):
        self.assertTrue(self.track["ok"], self.track.get("error"))
        self.assertEqual(self.track["set"], EXAMPLE_SET)
        self.assertEqual([c["shot"] for c in self.track["cuts"]], ["ext_wide", "med_single", "insert"])
        self.assertEqual(self.track["cuts"][1]["move"], ["dolly_right"])

    def test_shots_and_timing(self):
        s = self.t["shots"]
        self.assertEqual([x["id"] for x in s], ["S01", "S02", "S03"])
        self.assertEqual([x["shot_type"] for x in s], ["ext_wide", "med_single", "insert"])
        self.assertEqual(s[1]["subjects"], ["host_a"])
        self.assertEqual((s[0]["start"], s[0]["end"], s[1]["start"], s[2]["end"]), (0.0, 3.0, 3.0, 12.0))
        self.assertEqual((s[0]["start_frame"], s[0]["end_frame"], s[1]["start_frame"]), (0, 71, 72))
        self.assertEqual(s[1]["tc_in"], "00:00:03:00")
        self.assertEqual(table.timecode(61.5, 24), "00:01:01:12")

    def test_moves_are_read_from_the_plan(self):
        s = self.t["shots"]
        self.assertEqual(s[0]["move"]["kind"], "static")
        self.assertFalse(s[0]["move"]["moving"])
        self.assertEqual(s[1]["move"]["planned"], ["dolly_right"])
        self.assertEqual(s[1]["move"]["kind"], "truck_right")
        self.assertTrue(s[1]["move"]["moving"])
        self.assertAlmostEqual(s[1]["move"]["magnitude"]["side_m"], 0.4, places=2)
        self.assertEqual(s[1]["move"]["arrow"], {"style": "straight", "dx": 1, "dy": 0})

    def test_panels(self):
        s = self.t["shots"]
        self.assertEqual([p["role"] for p in s[0]["panels"]], ["key"])
        self.assertEqual([(p["id"], p["role"], p["frame"]) for p in s[1]["panels"]],
                         [("S02a", "start", 72), ("S02b", "end", 167)])
        for x in s:
            for p in x["panels"]:
                self.assertTrue(x["start_frame"] <= p["frame"] <= x["end_frame"])
                self.assertEqual(round(p["time"] * 24), p["frame"])
                self.assertIn("camera", p)

    def test_dialogue_gestures_graphics_replay(self):
        s = self.t["shots"]
        self.assertEqual([ln["id"] for ln in s[0]["lines"]], ["L1"])
        self.assertTrue(s[0]["lines"][0]["continues"])
        self.assertTrue(s[1]["lines"][0]["continued"])
        self.assertTrue(s[0]["lines"][0]["excerpt"].endswith("…"))
        self.assertLessEqual(len(s[0]["lines"][0]["excerpt"]), table.EXCERPT_CHARS)
        self.assertEqual(s[1]["speakers"], ["host_a", "host_b"])
        self.assertEqual([(g["gesture"], g["source"]) for g in s[0]["gestures"]], [("open_palm", "line")])
        self.assertEqual([g["gesture"] for g in s[1]["gestures"]], ["nod"])
        self.assertEqual([g["type"] for g in s[1]["graphics"]], ["lower_third"])
        self.assertEqual(s[0]["graphics"], [])
        g = s[1]["graphics"][0]
        self.assertTrue(g["measured"])
        x, y, w, h = g["rect"]
        self.assertTrue(0 <= x < 0.2 and y > 0.6 and 0 < w < 0.6 and 0 < h < 0.3, g["rect"])
        kinds = [r["kind"] for r in s[2]["replay"]]
        self.assertEqual(kinds, ["insert", "program"])
        self.assertEqual(self.t["counts"]["replay_inserts"], 1)

    def test_scene_lock_pointers(self):
        s = self.t["shots"]
        self.assertEqual([x["scene_lock"] for x in s], [1, 0, None])
        self.assertEqual([x["source"] for x in s], ["lock", "lock", "policy"])

    def test_schema(self):
        import jsonschema
        sch = json.loads((ENGINE / "schemas/storyboard.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(sch)
        errs = list(jsonschema.Draft202012Validator(sch).iter_errors(json.loads(json.dumps(self.t))))
        self.assertEqual(errs, [])
        nsch = json.loads((ENGINE / "schemas/storyboard_notes.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(nsch)
        self.assertIn("storyboard", api.schema_names())
        self.assertTrue(api.get_schema("storyboard_notes")["ok"])

    def test_no_set_degrades_to_a_table(self):
        d = doc()
        d["stage"] = {"set": "nowhere/set.json", "cast": d["stage"]["cast"]}
        t = table.build_table(d)
        self.assertEqual(t["camera_source"], "none")
        self.assertEqual(len(t["shots"]), 3)
        self.assertEqual(t["shots"][1]["move"]["kind"], "dolly_right")      # the plan's name, unmeasured
        self.assertIn("W_STORYBOARD_CAMERA", [i["code"] for i in t["issues"]])

    def test_grammar_default_move_when_the_event_has_none(self):
        d = doc()
        d["events"][1] = {k: v for k, v in d["events"][1].items() if k != "move"}
        t = table.build_table(d, track=camera.planned_track(d))
        from starforge.stage import framing
        g = framing.load_grammar()["track"]
        want = (g["default_move"] if 4.0 < g.get("long_shot_s", 4.0) else g.get("long_move", {})).get("med_single")
        self.assertEqual(t["shots"][1]["move"]["planned"], [m["type"] if isinstance(m, dict) else m for m in want])

    def test_inputs_not_mutated(self):
        d = doc()
        before = copy.deepcopy(d)
        table.build_table(d)
        self.assertEqual(d, before)

    def test_apply_render_cameras_and_find_shot(self):
        t = copy.deepcopy(self.t)
        cams = {"S02a": {"position": [0, 5, 1.6], "target": [0, 0, 1.6], "lens_mm": 35},
                "S02b": {"position": [0, 4.5, 1.6], "target": [0, 0, 1.6], "lens_mm": 35}}
        table.apply_render_cameras(t, cams)
        self.assertEqual(t["camera_source"], "render")
        self.assertEqual((t["shots"][1]["move"]["kind"], t["shots"][1]["move"]["source"]), ("push_in", "render"))
        self.assertEqual(table.find_shot(t, 2)["id"], "S02")
        self.assertEqual(table.find_shot(t, "s03")["id"], "S03")
        self.assertEqual(table.find_shot(t, "S02b")["id"], "S02")
        self.assertIsNone(table.find_shot(t, 9))


class MoveTests(unittest.TestCase):
    A = {"position": [0.0, 5.0, 1.6], "target": [0.0, 0.0, 1.6], "lens_mm": 35.0}

    def kind(self, **b):
        return camera.classify_move(self.A, {**self.A, **b}, ["x"])["kind"]

    def test_kinds(self):
        self.assertEqual(self.kind(position=[0, 4.5, 1.6]), "push_in")
        self.assertEqual(self.kind(position=[0, 5.5, 1.6]), "pull_out")
        # camera looks -Y: its right is -X
        self.assertEqual(self.kind(position=[-0.3, 5, 1.6], target=[-0.3, 0, 1.6]), "truck_right")
        self.assertEqual(self.kind(position=[0.3, 5, 1.6], target=[0.3, 0, 1.6]), "truck_left")
        self.assertEqual(self.kind(position=[0, 5, 1.9], target=[0, 0, 1.9]), "crane_up")
        self.assertEqual(self.kind(target=[-0.5, 0, 1.6]), "pan_right")
        self.assertEqual(self.kind(target=[0.5, 0, 1.6]), "pan_left")
        self.assertEqual(self.kind(target=[0, 0, 2.0]), "tilt_up")
        self.assertEqual(self.kind(lens_mm=50.0), "zoom_in")
        self.assertEqual(self.kind(position=[-1.0, 4.9, 1.6]), "arc_right")
        self.assertEqual(camera.classify_move(self.A, dict(self.A), [])["kind"], "static")
        self.assertEqual(camera.classify_move(self.A, {**self.A, "position": [0.001, 5, 1.6]},
                                              ["broadcast_float"])["kind"], "float")

    def test_planned_names_without_specs(self):
        m = camera.classify_move(None, None, ["push_in", "broadcast_float"])
        self.assertEqual((m["kind"], m["moving"], m["arrow"]["style"], m["measured"]), ("push_in", True, "push", False))
        self.assertEqual(camera.classify_move(None, None, ["broadcast_float"])["kind"], "float")

    def test_spec_from_matrix(self):
        # identity: camera at origin looking down -Z
        s = camera.spec_from_matrix([1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1], 35, 24)
        self.assertEqual(s["position"], [1, 2, 3])
        self.assertEqual(s["target"], [1, 2, 0])


# ------------------------------------------------------------------------------------------ pages
class ComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = doc()
        cls.track = camera.planned_track(cls.doc)
        cls.t = table.build_table(cls.doc, track=cls.track)

    def test_schematic_and_overlay(self):
        s = self.t["shots"][1]
        p = s["panels"][0]
        im = compose.schematic_panel((640, 360), p["camera"], self.track["subjects"], self.track["anchors"],
                                     highlight=["host_a"])
        self.assertEqual(im.size, (640, 360))
        self.assertGreater(len(im.getcolors(1 << 16) or []), 4)      # something was drawn
        ov = compose.overlay_panel(im, s, dict(p, time=4.0))
        self.assertEqual(ov.size, im.size)
        # the lower third box is drawn in graphic blue inside its measured rectangle
        x, y, w, h = s["graphics"][0]["rect"]
        px = [ov.getpixel((int((x + w * k / 10) * 640), int(y * 360) + 1)) for k in range(10)]
        self.assertTrue(any(c[2] > 150 and c[0] < 100 for c in px), px)
        notag = compose.overlay_panel(im, s, dict(p, time=0.0), tag=False, safe=False)
        self.assertNotEqual(ov.crop((0, 0, 200, 40)).tobytes(), notag.crop((0, 0, 200, 40)).tobytes())

    def test_pages_and_pdf(self):
        imgs = {p["id"]: Image.new("RGB", (768, 432), (200, 200, 200)) for s in self.t["shots"] for p in s["panels"]}
        pages = compose.compose_pages(self.t, imgs)
        self.assertEqual(len(pages), 2)              # shot list + first panel row, then one page (1 panel)
        self.assertTrue(all(p.size == (1920, 1080) for p in pages))
        out = tmp("pages_unit")
        out.mkdir()
        pdf = compose.write_pdf(pages, out / "sb.pdf", title="t")
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
        many = copy.deepcopy(self.t)
        many["shots"] = many["shots"] * 9
        # 27 shots fit one list page (rows shrink to 32 px), 36 panels -> 6 pages
        self.assertEqual(len(compose.compose_pages(many, imgs)), 1 + 6)
        many["shots"] = many["shots"] * 2                          # 54 shots -> 2 balanced list pages (27 + 27)
        self.assertEqual(len(compose.shotlist_pages(many)), 2)
        one = copy.deepcopy(self.t)
        one["shots"] = one["shots"][:1]                            # a short scene: its panels share the list page
        self.assertEqual(len(compose.compose_pages(one, imgs)), 1)


# ------------------------------------------------------------------------------------------ face-safe graphics
class FaceSafeTests(unittest.TestCase):
    """Graphics placed at the compositor's face-safe anchor; panels checked against head boxes."""

    @classmethod
    def setUpClass(cls):
        cls.doc = doc()
        cls.track = camera.planned_track(cls.doc)

    def test_cam_entry_matches_the_planner_projection(self):
        from starforge.broadcast import face_safe as fs
        spec = self.track["cuts"][1]["start_spec"]
        ce = camera.cam_entry(spec, (1920, 1080))
        for pt in ([0.0, 0.0, 1.2], [0.5, -0.3, 1.6], [-0.8, 0.2, 0.9]):
            a = camera.to_frame(spec, pt, 16 / 9)
            b = fs.project(pt, ce)
            self.assertAlmostEqual(a[0], b[0], places=6)
            self.assertAlmostEqual(a[1], b[1], places=6)
            self.assertAlmostEqual(a[2], b[2], places=6)

    def test_track_has_per_frame_specs(self):
        fr = self.track["frames"]
        self.assertEqual(len(fr), int(round(self.doc["duration"] * self.doc["fps"])))
        self.assertTrue(all("spec" in e and "camera_id" in e for e in fr))

    def test_anchor_moves_off_a_face(self):
        from starforge.broadcast.composite import graphic_events
        ev = graphic_events(self.doc)[0]
        frames = range(int(ev["at"] * 24), int((ev["at"] + ev["duration"]) * 24) + 1)
        # a head filling the lower-left corner for the whole lower third: the compositor takes lower_right
        faces = {f: {"camera_id": "med_host_a", "shot": "med_single", "resolution": [1920, 1080],
                     "boxes": [{"id": "host_a", "box": [0.0, 0.55, 0.45, 1.0]}]} for f in frames}
        plain = graphic_rects(self.doc)[0]
        safe = graphic_rects(self.doc, faces=faces)[0]
        self.assertEqual(safe["anchor"], "lower_right")
        self.assertTrue(safe["face_safe"])
        self.assertGreater(safe["rect"][0], 0.5)
        self.assertLess(plain["rect"][0], 0.2)
        self.assertNotIn("face_issues", safe)
        # a trace on the planned camera builds boxes for the presenters in frame
        heads = {k: v for k, v in self.track["subjects"].items() if "eye" in v}
        tr = run._graphics_faces(self.doc, self.track)
        self.assertTrue(tr and all(set(v) >= {"camera_id", "boxes"} for v in tr.values()))
        self.assertTrue(any(v["boxes"] for v in tr.values()))
        self.assertTrue(heads)

    def test_check_faces(self):
        t = table.build_table(self.doc, track=self.track)
        s = t["shots"][1]
        g = s["graphics"][0]
        p = next(p for p in s["panels"] if g["start"] <= p["time"] < g["end"]) if any(
            g["start"] <= p["time"] < g["end"] for p in s["panels"]) else None
        if p is None:                       # put a panel inside the graphic
            p = s["panels"][0]
            p["time"] = g["start"] + 0.5
        x, y, w, h = g["rect"]
        p["heads"] = [{"id": "host_a", "box": [x + w / 4, y + h / 4, x + w / 2, y + h / 2]}]
        bad = run.check_faces(t, self.track, (768, 432))
        self.assertEqual(bad, [p["id"]])
        self.assertEqual(t["counts"]["graphics_over_faces"], 1)
        self.assertEqual(p["graphics_over_face"][0]["heads"], ["host_a"])
        ov = compose.overlay_panel(Image.new("RGB", (768, 432), (200, 200, 200)), s, p)
        self.assertEqual(ov.size, (768, 432))
        p["heads"] = [{"id": "host_a", "box": [0.8, 0.05, 0.9, 0.3]}]
        self.assertEqual(run.check_faces(t, self.track, (768, 432)), [])
        self.assertEqual(t["counts"]["graphics_over_faces"], 0)

    def test_replay_words_and_excerpts(self):
        self.assertEqual(table.program_label({"clip": {"id": "clip-7"}, "events": []}), "clip-7")
        self.assertEqual(table.program_label("replays/p.json"), "p")
        self.assertEqual(compose.replay_text({"kind": "program", "layout": "monitor", "program": "p"}),
                         "WALL REPLAY p")
        self.assertEqual(compose.replay_text({"kind": "program", "layout": "fullscreen"}, short=True),
                         "fullscreen replay")
        wall = {"kind": "program", "layout": "monitor"}
        self.assertEqual(compose.replay_badge({"shot_type": "ext_wide", "replay": [wall]}), "REPLAY ON WALL")
        self.assertIsNone(compose.replay_badge({"shot_type": "cu_single", "replay": [wall]}))
        self.assertEqual(compose.replay_badge({"shot_type": "insert", "replay": [{"kind": "insert"}, wall]}),
                         "REPLAY INSERT")
        ex = table.excerpt("Good evening, and welcome to the show. I'm the host. And this is a much longer line.", 41)
        self.assertTrue(ex.endswith("…") and not ex.endswith(".…"), ex)


# ------------------------------------------------------------------------------------------ notes
class NotesTests(unittest.TestCase):
    def test_load_and_resolve(self):
        t = table.build_table(doc(), track={})
        nd, problems = notes.load_notes({"schema": notes.SCHEMA, "if_rev": 2, "notes": [
            {"shot": 2, "note": "tighter", "patch": [{"op": "replace", "path": "/tracks/camera/locks/0/shot",
                                                      "value": "cu_single"}]},
            {"shot": "S03b", "note": "ok", "status": "approve"},
            {"shot": "S01", "note": "second op", "patch": [{"op": "remove", "path": "/x"}]}]}, root=ROOT)
        self.assertEqual(problems, [])
        bound, problems = notes.resolve(nd, t)
        self.assertEqual(problems, [])
        self.assertEqual([b["shot_id"] for b in bound], ["S02", "S03", "S01"])
        self.assertEqual([o["op"] for o in notes.combined_patch(bound)], ["replace", "remove"])
        log = notes.review_log(nd, bound, applied={"ok": True, "rev": 3}, previous=None, current=t)
        self.assertEqual(log["approved"], ["S03"])
        self.assertEqual([n["applied"] for n in log["notes"]], [True, False, True])

    def test_errors(self):
        cases = [({"notes": []}, "/notes"),
                 ({"notes": [{"shot": 1, "note": "x", "patch": [{"op": "replace", "path": "/a"}]}], "if_rev": 1},
                  "/notes/0/patch/0/value"),
                 ({"notes": [{"shot": 1, "note": "x", "patch": [{"op": "remove", "path": "/a"}]}]}, "/if_rev"),
                 ({"notes": [{"shot": True, "note": "x"}]}, "/notes/0/shot"),
                 ({"notes": [{"shot": 1, "note": "", "status": "maybe"}]}, "/notes/0/note"),
                 ({"notes": [{"shot": 1, "note": "x"}], "extra": 1}, "/extra")]
        for d, ptr in cases:
            _nd, problems = notes.load_notes(d, root=ROOT)
            self.assertIn(ptr, [p["path"] for p in problems], (d, problems))
        _nd, problems = notes.load_notes("output/none/notes.json", root=ROOT)
        self.assertEqual(problems[0]["code"], "E_FILE_NOT_FOUND")
        nd, _ = notes.load_notes([{"shot": 7, "note": "x"}], root=ROOT)
        _b, problems = notes.resolve(nd, table.build_table(doc(), track={}))
        self.assertEqual(problems[0]["code"], "E_STORYBOARD_NOTE_SHOT")


# ------------------------------------------------------------------------------------------ run + cache
def fake_render_fn(calls: list):
    def fn(req: Path, rdir: Path):
        calls.append(json.loads(req.read_text(encoding="utf-8"))["panels"])
        cmd = SS.command(sys.executable, render_doc=fn.doc_rel, panels=req.relative_to(ROOT).as_posix(),
                         out=rdir.relative_to(ROOT).as_posix())
        r = subprocess.run([sys.executable, str(FAKE)] + cmd[cmd.index("--"):], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        return json.loads((rdir / "storyboard_render.json").read_text(encoding="utf-8"))
    return fn


class RunTests(unittest.TestCase):
    def write_doc(self, d, name):
        p = tmp(name)
        p.write_text(json.dumps(d), encoding="utf-8")
        return p.relative_to(ROOT).as_posix()

    def test_schematic_storyboard(self):
        d = doc()
        res = run.make_storyboard(d, tmp("run_schematic"), panels="schematic", animatic=False)
        t = res["table"]
        self.assertEqual(t["panel_source"], "schematic")
        self.assertEqual(t["counts"]["schematic_panels"], 4)
        out = tmp("run_schematic")
        for name in ("storyboard.json", "storyboard.pdf", "pages/page_01.png", "panels/S02b.png",
                     "panels/S02b_overlay.png"):
            self.assertTrue((out / name).is_file(), name)
        with self.assertRaises(FileExistsError):
            run.make_storyboard(d, out, panels="schematic", animatic=False, pages=False)

    def test_cache_renders_only_changed_panels(self):
        d = doc()
        calls: list = []
        fn = fake_render_fn(calls)
        fn.doc_rel = self.write_doc(d, "cache_doc.json")
        r1 = run.make_storyboard(d, tmp("cache_1"), render_fn=fn, pages=False, animatic=False)
        self.assertEqual(len(calls[0]), 4)
        self.assertEqual(r1["table"]["camera_source"], "render")
        self.assertEqual(r1["table"]["counts"]["rendered_panels"], 4)
        # the fake camera trucks right as frames advance: re-measured on the render's cameras
        self.assertEqual(r1["table"]["shots"][1]["move"]["kind"], "truck_left")   # +X is camera-left here
        r2 = run.make_storyboard(d, tmp("cache_2"), render_fn=fn, pages=False, animatic=False)
        self.assertEqual(len(calls), 1)                          # all four panels came from the cache
        self.assertEqual(r2["table"]["counts"]["cached_panels"], 4)
        self.assertEqual(r2["table"]["shots"][1]["move"]["kind"], "truck_left")   # cached cameras kept
        # a gesture inside shot 3 changes only shot 3's panel
        d3 = doc()
        d3["performance"].append({"actor": "host_a", "gesture": "point", "time": 9.0})
        fn.doc_rel = self.write_doc(d3, "cache_doc3.json")
        r3 = run.make_storyboard(d3, tmp("cache_3"), render_fn=fn, pages=False, animatic=False, previous=r2["table"])
        self.assertEqual([p["id"] for p in calls[1]], ["S03a"])
        self.assertEqual(r3["table"]["changed_panels"], ["S03a"])
        # graphics never invalidate a render (composited by the page composer)
        d4 = doc()
        d4["overlays"]["graphics"][0]["time"] = 4.0
        r4 = run.make_storyboard(d4, tmp("cache_4"), render_fn=fn, pages=False, animatic=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(r4["table"]["counts"]["cached_panels"], 4)

    def test_failed_render_falls_back_to_schematic(self):
        d = doc(scene_id="sb-fail")
        d["performance"].append({"actor": "host_b", "gesture": "shrug", "time": 1.0})     # new keys
        calls: list = []
        fn = fake_render_fn(calls)
        fn.doc_rel = self.write_doc(d, "fail_doc.json")
        with mock.patch.dict(os.environ, {"FAKE_BLENDER_FAIL": "1"}):
            r = run.make_storyboard(d, tmp("fail_run"), render_fn=fn, pages=False, animatic=False)
        self.assertIn("W_STORYBOARD_RENDER", [i["code"] for i in r["issues"]])
        self.assertGreater(r["table"]["counts"]["schematic_panels"], 0)
        self.assertIn(r["table"]["panel_source"], ("schematic", "mixed"))

    @unittest.skipUnless(animatic.find_ffmpeg(), "no ffmpeg binary")
    def test_animatic(self):
        d = doc(duration=3.0, events=[{"type": "camera", "shot": "ext_wide", "time": 0.0},
                                      {"type": "camera", "shot": "med_single", "subject": "host_b", "time": 1.5,
                                       "move": "push_in"}], lines=[])
        t = table.build_table(d)
        imgs = {p["id"]: Image.new("RGB", (768, 432), (k * 60, 100, 100)) for k, (s, p) in
                enumerate((s, p) for s in t["shots"] for p in s["panels"])}
        wav = tmp("tone.wav")
        import wave
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 24000 * 3)
        res = animatic.write_animatic(t, imgs, tmp("a.mp4"), audio=wav, size=(320, 180))
        self.assertEqual((res["frames"], res["audio"]), (72, True))
        self.assertGreater(tmp("a.mp4").stat().st_size, 1000)
        with self.assertRaises(FileExistsError):
            animatic.write_animatic(t, imgs, tmp("a.mp4"))


# ------------------------------------------------------------------------------------------ Blender script
class ScriptTests(unittest.TestCase):
    def test_args_and_command(self):
        cmd = SS.command("blender.exe", render_doc="d.json", panels="p.json", out="output/x", look="texture",
                         size=(640, 360), seed=3)
        self.assertEqual(cmd[:6], ["blender.exe", "--factory-startup", "--background", "--disable-autoexec",
                                   "--python", str(SS.SCRIPT)])
        a = SS.parse_args(cmd)
        self.assertEqual((a.render_doc, a.panels, a.out, a.look, a.size, a.seed), ("d.json", "p.json", "output/x",
                                                                                   "texture", "640x360", 3))
        self.assertEqual(SS.parse_size("768x432"), (768, 432))
        for bad in ("big", "10x10", "4000x100"):
            with self.assertRaises(SS.StoryboardInputError):
                SS.parse_size(bad)

    def test_panels_file(self):
        p = tmp("req.json")
        p.write_text(json.dumps({"panels": [{"id": "S02b", "frame": 167}, {"id": "S01a", "frame": 35}]}))
        got = SS.load_panels(p)
        self.assertEqual([x["id"] for x in got], ["S01a", "S02b"])
        for bad in ([], [{"id": "a", "frame": -1}], [{"id": "a", "frame": 1}, {"id": "a", "frame": 2}],
                    [{"id": "../x", "frame": 1}], [{"id": "a", "frame": 1.5}]):
            p.write_text(json.dumps({"panels": bad}))
            with self.assertRaises(SS.StoryboardInputError, msg=bad):
                SS.load_panels(p)

    def test_stills_land_on_the_frames(self):
        panels = [{"id": f"P{f}", "frame": f} for f in (0, 1, 7, 239, 240, 1619, 99999)]
        for fps in (24, 30):
            times = [float(x) for x in SS.stills_arg(panels, fps).split(",")]
            self.assertEqual([round(t * fps) for t in times], sorted(p["frame"] for p in panels))

    def test_out_must_be_new_and_under_output(self):
        (ROOT / STATE_REL / "exists").mkdir()
        with self.assertRaises(SS.StoryboardInputError):
            SS.resolve_out(f"{STATE_REL}/exists")
        with self.assertRaises(SS.StoryboardInputError):
            SS.resolve_out("starforge/nope")
        self.assertTrue(SS.resolve_out(None).relative_to(ROOT).as_posix().startswith(SS.DEFAULT_OUT_ROOT))

    def test_failure_manifest_without_bpy(self):
        req = tmp("req_fail.json")
        req.write_text(json.dumps({"panels": [{"id": "S01a", "frame": 0}]}))
        d = tmp("doc_fail.json")
        d.write_text(json.dumps(doc()))
        out = f"{STATE_REL}/script_fail"
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            code = SS.main(["--", "--render-doc", d.relative_to(ROOT).as_posix(), "--panels",
                            req.relative_to(ROOT).as_posix(), "--out", out])
        self.assertEqual(code, 2)
        m = json.loads((ROOT / out / "storyboard_render.json").read_text(encoding="utf-8"))
        self.assertEqual((m["schema"], m["ok"], m["status"]), (SS.MANIFEST_SCHEMA, False, "failed"))
        self.assertTrue(m["errors"][0]["code"])

    def test_pure_import_has_no_bpy(self):
        code = ("import sys, starforge.render.stage_storyboard, starforge.storyboard.run, starforge.storyboard.compose;"
                "print(any(m in sys.modules for m in ('bpy', 'mathutils', 'bmesh')))")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "False"), r.stderr)


class GuardTests(unittest.TestCase):
    FORBIDDEN = ("ada", "bo reed", "cy marsh", "demo_show", "demo_sports")

    def test_no_show_or_presenter_names(self):
        files = sorted((ENGINE / "storyboard").glob("*.py")) + [
            ENGINE / "render/stage_storyboard.py", ENGINE / "schemas/storyboard.schema.json",
            ENGINE / "schemas/storyboard_notes.schema.json"]
        for p in files:
            text = p.read_text(encoding="utf-8").lower()
            for word in self.FORBIDDEN:
                self.assertIsNone(re.search(rf"\b{word}\b", text), f"{word!r} in {p.relative_to(ENGINE)}")


# ------------------------------------------------------------------------------------------ api / CLI / MCP
class FakeStoryboardBlender:
    def __init__(self):
        self.cmds: list = []

    def __enter__(self):
        orig = SS.command

        def cmd(blender, **kw):
            real = orig(blender, **kw)
            self.cmds.append(real)
            return [sys.executable, str(FAKE)] + real[real.index("--"):]
        self.patches = [mock.patch.object(render, "find_blender", lambda: Path(sys.executable)),
                        mock.patch.object(SS, "command", cmd)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_plan_jobs as tp
        cls.tp = tp
        sc = api.scaffold_scene("demo_show", scene_id="storyboard-unit")
        assert sc["ok"], sc
        d = sc["scene"]
        d["lines"] = [{"id": "L1", "speaker": "cy", "text": "The storyboard comes before the shot list."},
                      {"id": "L2", "speaker": "ada", "text": "Then we approve every shot, one by one."}]
        p = ROOT / STATE_REL / "scenes" / "storyboard.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
        cls.path = p.relative_to(ROOT).as_posix()

    def test_tool_registered_everywhere(self):
        self.assertIn("storyboard", api.TOOLS)
        self.assertGreater(len(api.TOOLS["storyboard"]["description"]), 80)
        self.assertEqual(api.check_arguments("storyboard", {"path": "x", "panels": "render"}), [])
        self.assertEqual(api.check_arguments("storyboard", {"path": "x", "panels": "cycles"})[0]["path"], "/panels")
        from starforge import mcp_server
        self.assertIn("storyboard", {t["name"] for t in mcp_server.tool_list()})
        self.assertIn("storyboard", mcp_server.THREADED_TOOLS)
        tools = {t["name"]: t for t in api.describe(section="tools")["capabilities"]["tools"]}
        self.assertEqual(tools["storyboard"]["status"], "implemented")
        self.assertIn("storyboard", api.TOOLS["list_jobs"]["input_schema"]["properties"]["kind"]["enum"])

    def test_bad_arguments(self):
        self.assertEqual(api.storyboard(self.path, panels="paint")["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.storyboard(self.path, look="noir")["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.storyboard(self.path, out="starforge/x")["code"], "E_PATH_PROTECTED")
        (ROOT / STATE_REL / "taken").mkdir(exist_ok=True)
        self.assertEqual(api.storyboard(self.path, out=f"{STATE_REL}/taken")["code"], "E_OUTPUT_EXISTS")
        r = api.call_tool("storyboard", {"path": self.path, "notes": {"notes": [{"shot": 1, "note": "x", "patch": [
            {"op": "remove", "path": "/lines/0"}]}]}})
        self.assertEqual((r["ok"], r["issues"][0]["path"]), (False, "/if_rev"))

    def test_storyboard_job_and_notes_loop(self):
        with self.tp.Fakes(), FakeStoryboardBlender() as fb:
            r = api.storyboard(self.path, out=f"{STATE_REL}/api_sb1")
            self.assertTrue(r["ok"], r.get("message"))
            self.assertEqual(r["kind"], "storyboard")
            self.assertEqual(len(fb.cmds), 1)
            self.assertIn("--panels", fb.cmds[0])
            for k in ("storyboard", "pdf", "pages"):
                self.assertTrue(r.get(k), k)
            self.assertTrue((ROOT / r["storyboard"]).is_file())
            self.assertEqual(r["panel_source"], "render")
            self.assertGreaterEqual(len(r["shots"]), 1)
            self.assertEqual(r["shot_counts"]["rendered_panels"], r["shot_counts"]["panels"])
            job = api.job_status(r["job_id"])
            self.assertEqual((job["status"], job["job"]["kind"]), ("done", "storyboard"))
            self.assertEqual(api.list_jobs(kind="storyboard")["count"], 1)
            # second run, nothing changed: every panel from the cache, Blender not launched
            r2 = api.storyboard(path=self.path, out=f"{STATE_REL}/api_sb2", animatic=False, pages=False)
            self.assertTrue(r2["ok"], r2.get("message"))
            self.assertEqual(len(fb.cmds), 1)
            self.assertEqual(r2["shot_counts"]["cached_panels"], r2["shot_counts"]["panels"])
            # a stale if_rev is refused by patch_scene, nothing written
            stale = {"schema": notes.SCHEMA, "if_rev": 7, "notes": [{"shot": 1, "note": "wider", "patch": [
                {"op": "add", "path": "/title", "value": "Storyboarded"}]}]}
            r3 = api.storyboard(path=self.path, notes=stale, out=f"{STATE_REL}/api_sb3")
            self.assertEqual(r3["code"], "E_REV_CONFLICT")
            self.assertFalse((ROOT / STATE_REL / "api_sb3").exists())
            # the real loop: patch applied with if_rev, review log written
            rev = api.get_scene(self.path)["rev"]
            good = {"schema": notes.SCHEMA, "if_rev": rev, "agent_id": "unit", "storyboard": r["storyboard"],
                    "notes": [{"shot": 1, "note": "retitle", "patch": [
                        {"op": "add", "path": "/title", "value": "Storyboarded"}]},
                        {"shot": 1, "note": "good", "status": "approve"}]}
            r4 = api.storyboard(path=self.path, notes=good, out=f"{STATE_REL}/api_sb4", animatic=False)
            self.assertTrue(r4["ok"], r4.get("message"))
            self.assertEqual(api.get_scene(self.path)["rev"], rev + 1)
            log = json.loads((ROOT / r4["review"]).read_text(encoding="utf-8"))
            self.assertEqual((log["approved"], log["patch"]["ok"]), (["S01"], True))
            self.assertEqual(log["changed_shots"], [])              # a title does not change a panel
            self.assertEqual(r4["changed_panels"], [])

    def test_cli(self):
        r = subprocess.run([sys.executable, "-m", "starforge", "storyboard", self.path, "--panels", "paint",
                            "--json"], cwd=ROOT, capture_output=True, text=True, timeout=120,
                           env={**os.environ, "STARFORGE_STATE_DIR": STATE_REL})
        self.assertEqual(r.returncode, 2)
        self.assertEqual(json.loads(r.stdout)["code"], "E_BAD_ARGUMENT")


if __name__ == "__main__":
    unittest.main()
