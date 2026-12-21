"""Stage v2: replay frame feeds on set screens (A3), newsroom gestures (A6) and the look fixes (pure, no bpy).

* ``starforge.stage.replay_feed``: overlay validation (Issue-shaped errors), frame selection
  (``floor((t - start) * fps)``, end exclusive, last frame held), optional hash check, the screen's light;
* the backend preflight (``stage_blender.preflight_doc``) refusing a bad overlay, accepting the real bundle;
* gestures ``point_screen`` / ``desk_tap`` / ``card_reveal`` in the stage library and registry vocabulary,
  the point aimed at the screen from every mark (arm on the screen's side, hand toward it);
* look fixes: highlight-aware key gain, insert occluders behind the focus plane, forearm occluder boxes,
  the fan + dial insert assembly, wide camera shading.

Synthetic bundles are written to a fresh ``output/.starforge/tests/stage_replay/<run>/`` directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from starforge.project import ENGINE, ROOT

from starforge.render import stage_blender as SB  # noqa: E402
from starforge.stage import framing, light_rig, replay_feed as RF, set_spec  # noqa: E402
from starforge.stage.controller import PerformanceController, implemented_gestures, load_gesture_library  # noqa: E402

from test_stage_controller import QUIET, fk, tpose_skeleton  # noqa: E402

RUN_REL = "output/.starforge/tests/stage_replay/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
SPORTS_SET = "shows/demo_sports/stage/set.json"
CATALOGUE = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
_n = [0]


def make_bundle(n=6, fps=10, *, size=(8, 4)) -> tuple[str, dict]:
    """A tiny valid starforge.replay_frames/1 bundle; returns (bundle rel dir, overlay entry)."""
    from PIL import Image
    _n[0] += 1
    rel = f"{RUN_REL}/b{_n[0]}"
    out = ROOT / rel
    (out / "frames").mkdir(parents=True)
    frames = []
    for k in range(n):
        p = out / "frames" / f"{k:06d}.png"
        Image.new("RGB", size, (20 * k % 255, 100, 200)).save(p)
        frames.append({"frame": k, "time": k / fps, "file": f"frames/{k:06d}.png",
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "source_frame": k,
                       "source_time": k / fps, "status": "live", "speed": 1.0, "drawings": []})
    idx = {"schema": RF.SCHEMA, "ok": True, "timebase": "program_seconds", "fps": fps, "frame_count": n,
           "duration": n / fps, "width": size[0], "height": size[1], "frames_dir": "frames", "first_index": 0,
           "frame_pattern": "%06d.png", "screen": "replay", "frames": frames}
    (out / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    entry = {"start": 10.0, "end": 10.0 + n / fps, "frames_dir": f"{rel}/frames", "fps": fps, "screen": "replay",
             "index": f"{rel}/index.json"}
    return rel, entry


def feeds(*entries, screens=("replay", "backdrop")):
    return RF.load_feeds({"overlays": {"replay": list(entries)}}, root=ROOT, screens=screens)


def codes(issues):
    return {i["code"] for i in issues}


def setUpModule():
    (ROOT / RUN_REL).mkdir(parents=True, exist_ok=False)


# ------------------------------------------------------------------------------------------------ A3
class ReplayFeedTests(unittest.TestCase):
    def test_frame_selection_floor_clamp_end_exclusive(self):
        _, e = make_bundle(n=6, fps=10)
        (f,), issues = feeds(e)
        self.assertEqual(issues, [])
        self.assertEqual((f["start"], f["end"], f["frame_count"]), (10.0, 10.6, 6))
        self.assertIsNone(RF.frame_at(f, 9.999))
        self.assertEqual(RF.frame_at(f, 10.0), 0)
        self.assertEqual(RF.frame_at(f, 10.0999), 0)
        self.assertEqual(RF.frame_at(f, 10.1), 1)              # floor((t - start) * fps), float-safe
        self.assertEqual(RF.frame_at(f, 10.0 + 5 / 10), 5)
        self.assertIsNone(RF.frame_at(f, 10.6))               # end is exclusive
        # a window longer than the bundle holds the last frame (and says so)
        (g,), issues = feeds(dict(e, end=12.0))
        self.assertEqual(RF.frame_at(g, 11.9), 5)
        self.assertEqual(codes(issues), {"W_REPLAY_TIMING"})
        # stage 24 fps program frames across a 10 fps bundle
        self.assertEqual([RF.frame_at(f, (240 + i) / 24) for i in range(0, 15, 3)], [0, 1, 2, 3, 5])

    def test_active_frame_per_screen_and_overlap(self):
        _, a = make_bundle()
        _, b = make_bundle()
        fs, issues = feeds(a, dict(b, start=10.3, end=10.9), dict(b, screen="backdrop", start=0.0, end=0.6))
        self.assertIn("W_REPLAY_OVERLAP", codes(issues))
        self.assertEqual(RF.active_frame(fs, "replay", 10.2)[1], 2)
        hit = RF.active_frame(fs, "replay", 10.35)
        self.assertEqual((hit[0]["start"], hit[1]), (10.3, 0))          # the later-starting feed wins
        self.assertEqual(RF.active_frame(fs, "backdrop", 0.25)[1], 2)
        self.assertIsNone(RF.active_frame(fs, "replay", 11.0))
        shown = RF.shown_frames(fs, [("replay", 10.05), ("replay", 10.35), ("backdrop", 0.0)])
        self.assertEqual({k: sorted(v) for k, v in shown.items()}, {0: [0], 1: [0], 2: [0]})

    def test_bad_entries_are_issue_shaped_errors(self):
        import jsonschema
        rel, e = make_bundle()
        cases = {
            "E_REPLAY_OVERLAY": [dict(e, start=-1), dict(e, end=e["start"]), dict(e, fps=29.97), dict(e, brightness=-1)],
            "E_REPLAY_SCREEN": [dict(e, screen="jumbotron")],
            "E_REPLAY_INDEX": [dict(e, index=f"{rel}/nope.json"), dict(e, index="../outside/index.json"),
                               dict(e, index="C:/abs/index.json")],
            "E_REPLAY_SCHEMA": [dict(e, fps=12), dict(e, frames_dir=f"{rel}")],
        }
        schema = json.loads((ENGINE / "schemas/issue.schema.json").read_text(encoding="utf-8"))
        for code, entries in cases.items():
            for ent in entries:
                fs, issues = feeds(ent)
                self.assertEqual(fs, [], ent)
                self.assertIn(code, codes(issues), ent)
                for i in issues:
                    jsonschema.validate({k: v for k, v in i.items() if k != "source"} | {"source": i["source"]}, schema)
                    self.assertEqual(CATALOGUE[i["code"]]["severity"], i["severity"])
        # not a frame feed (an image cutaway): left to the screen-media path
        self.assertEqual(feeds({"start": 1, "end": 2, "path": "shows/x.png"}), ([], []))

    def test_bundle_schema_missing_frames_and_hash(self):
        rel, e = make_bundle(n=4)
        idx_path = ROOT / rel / "index.json"
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        (f,), _ = feeds(e)
        self.assertEqual(RF.verify_frames(f, range(4)), [])
        # a frame rewritten after export: a warning naming the frame (rendering goes on)
        from PIL import Image
        Image.new("RGB", (8, 4), (1, 2, 3)).save(ROOT / rel / "frames" / "000002.png")
        w = RF.verify_frames(f, [1, 2])
        self.assertEqual([(i["code"], i["got"]["frame"]) for i in w], [("W_REPLAY_FRAME_HASH", 2)])
        # a missing frame is an error
        (ROOT / rel / "frames" / "000003.png").unlink()
        fs, issues = feeds(e)
        self.assertEqual((fs, codes(issues)), ([], {"E_REPLAY_FRAMES_MISSING"}))
        # schema / timebase / naming problems
        for bad in (dict(idx, schema="starforge.replay_frames/0"), dict(idx, timebase="source_seconds"),
                    dict(idx, frame_count=3), dict(idx, frame_pattern="%05d.png"),
                    dict(idx, frames=[dict(idx["frames"][1], frame=0)] + idx["frames"][1:])):
            idx_path.write_text(json.dumps(bad), encoding="utf-8")
            self.assertIn("E_REPLAY_SCHEMA", codes(feeds(e)[1]))

    def test_real_exported_bundle(self):
        from starforge.replay.export import export_program_frames
        program = {"schema_version": 1, "show": "demo_sports", "duration": 12.5, "start_source": 1.0, "autoplay": True,
                   "clip": {"id": "c", "path": "shows/demo_sports/clips/incoming/demo/clip.mp4"}, "events": []}
        ov = export_program_frames(program, ROOT / RUN_REL / "real", theme={"font": "tools/fonts/demo.ttf"}, size=(64, 36),
                                   fps=30, overlay_start=75)["overlay"]
        (f,), issues = feeds(ov)
        self.assertEqual(issues, [])
        self.assertEqual((f["start"], f["end"], f["fps"], f["frame_count"]), (75.0, 87.5, 30, 375))
        self.assertEqual([RF.frame_at(f, t) for t in (75.0, 1801 / 24, 80.0, 87.49)], [0, 1, 150, 374])
        self.assertEqual(RF.verify_frames(f, [0, 150, 374]), [])
        # the backend's pure preflight accepts it on the newsroom set and refuses a screen the set lacks
        doc = {"schema": "starforge.render/1", "duration": 90, "stage": {"set": SPORTS_SET, "cast": []},
               "overlays": {"replay": [ov]}}
        self.assertFalse([i for i in SB.preflight_doc(doc, strict=True, show="demo_sports") if i["code"].startswith(("E_REPLAY", "W_REPLAY"))])
        doc["overlays"]["replay"] = [dict(ov, screen="jumbotron")]
        self.assertIn("E_REPLAY_SCREEN", codes(SB.preflight_doc(doc, strict=True, show="demo_sports")))

    def test_screen_light_and_emission(self):
        _, e = make_bundle()
        (f,), _ = feeds(e)
        self.assertEqual(RF.screen_emission(f, 0.77), RF.REPLAY_LOOK["emission"])
        self.assertEqual(RF.screen_emission(dict(f, brightness=1.5), 0.77), 1.5)
        dark = RF.feed_light([0.01, 0.01, 0.01], f)
        mid = RF.feed_light([0.12, 0.12, 0.12], f)
        warm = RF.feed_light([0.3, 0.1, 0.02], f)
        lo, hi = RF.REPLAY_LOOK["bounce_range"]
        self.assertAlmostEqual(dark["gain"], RF.REPLAY_LOOK["bounce_gain"] * lo, places=4)
        self.assertAlmostEqual(mid["gain"], RF.REPLAY_LOOK["bounce_gain"], places=4)
        self.assertLessEqual(RF.feed_light([5, 5, 5], f)["gain"], RF.REPLAY_LOOK["bounce_gain"] * hi + 1e-9)
        self.assertEqual(max(warm["color"]), 1.0)
        self.assertGreater(warm["color"][0], warm["color"][2])          # a warm picture spills warm light
        self.assertGreater(min(warm["color"]), 0.3)                     # partly desaturated
        self.assertEqual(RF.feed_light([.1, .1, .1], dict(f, bounce=2.0))["gain"], round(2.0 * .1 / .12, 4))
        m = RF.smooth_means({0: [0, 0, 0], 1: [3, 3, 3], 2: [6, 6, 6]}, 1, 1)
        self.assertEqual(m, [3.0, 3.0, 3.0])
        px = np.full((4, 4, 3), 0.5, dtype=np.float32)
        self.assertAlmostEqual(RF.mean_linear_rgb(px, stride=1)[0], RF.srgb_to_linear(0.5), places=5)

    def test_codes_catalogued(self):
        import re
        text = (ENGINE / "stage/replay_feed.py").read_text(encoding="utf-8")
        found = set(re.findall(r'"([EW]_REPLAY_[A-Z_]+)"', text))
        self.assertGreaterEqual(len(found), 8)
        self.assertEqual(sorted(found - set(CATALOGUE)), [])


# ------------------------------------------------------------------------------------------------ A6
class NewsroomGestureTests(unittest.TestCase):
    def setUp(self):
        spec = set_spec.load_set(str(ROOT / SPORTS_SET))
        self.anchors = set_spec.set_anchors(spec)

    def controller(self, mark_name, doc, targets=None):
        m = self.anchors["marks"][mark_name]
        x0, y0, _ = m["position"]
        sk = tpose_skeleton(0.0)
        fa = math.radians(m["facing_deg"])
        c, s = math.cos(fa), math.sin(fa)
        for b in sk.values():          # rotate the rest skeleton onto the mark (facing_deg CCW from above)
            for k in ("head", "tail"):
                x, y, z = b[k]
                b[k] = [x0 + c * x - s * y, y0 + s * x + c * y, z]
        actor = {"id": "a0", "mark": {"position": m["position"], "facing_deg": m["facing_deg"], "seat": "stand"},
                 "skeleton": sk}
        tg = dict(self.anchors["look_targets"]) if targets is None else targets
        tg.setdefault("camera", [0, 7.2, 1.7])
        return PerformanceController([actor], doc, targets=tg, rules=QUIET, seed=1)

    def test_names_in_library_and_registry(self):
        lib = load_gesture_library()
        impl = implemented_gestures(lib)
        for g in ("point_screen", "point_replay", "desk_tap", "card_reveal"):
            self.assertIn(g, impl)
        vocab = json.loads((ENGINE / "registry/vocab/gestures.json").read_text(encoding="utf-8"))["gestures"]
        for g in ("point_screen", "desk_tap", "card_reveal"):
            self.assertIn(g, vocab)
        self.assertEqual(lib["gestures"]["card_reveal"]["prop"]["kind"], "card")
        self.assertFalse(SB.preflight({"performance": [{"actor": "a", "gesture": g} for g in
                                                       ("point_screen", "desk_tap", "card_reveal", "point_replay")]},
                                      {"a"}, strict=True))

    def test_point_screen_aims_at_the_replay_screen_from_every_mark(self):
        screen = np.array(self.anchors["screens"]["replay"]["center"])
        doc = {"duration": 6, "performance": [{"actor": "a0", "gesture": "point_screen", "time": 1.0, "hold": 2.0}]}
        for mark in ("seat_left", "seat_center", "seat_right"):
            c = self.controller(mark, doc)
            cue = c.cues["a0"][0]
            self.assertEqual((cue.target, cue.side), ("replay", "left"), mark)   # screen at -X: actor's left
            r, p, (Q, pos) = fk(c, "a0", 2.0)
            sh, hand = pos["leftUpperArm"], pos["leftHand"]
            arm = r.to_world(hand) - r.to_world(sh)
            want = screen - r.to_world(sh)
            cosang = float(np.dot(arm, want) / (np.linalg.norm(arm) * np.linalg.norm(want)))
            self.assertGreater(cosang, math.cos(math.radians(35)), mark)       # the hand points at the screen
            self.assertLess(arm[0], 0.0, mark)                                 # toward frame right from +Y
            self.assertGreater(p["root"]["yaw_deg"], 0.0, mark)                # turned toward the screen
        # a set without a 'replay' screen: the gesture falls back to the 'monitor' look target
        c = self.controller("seat_center", doc, targets={"monitor": [4.0, -1.0, 2.0]})
        self.assertEqual((c.cues["a0"][0].target, c.cues["a0"][0].side), ("monitor", "right"))

    def test_desk_tap_taps_and_card_reveal_raises(self):
        doc = {"duration": 6, "performance": [{"actor": "a0", "gesture": "desk_tap", "time": 1.0, "hold": 1.2}]}
        c = self.controller("seat_center", doc)
        zs = [fk(c, "a0", 1.25 + i * 0.03)[2][1]["rightHand"][2] for i in range(25)]
        lifts = np.diff(np.sign(np.diff(zs)))
        self.assertGreaterEqual(int(np.sum(lifts < 0)), 2)                     # two lifts (default count)
        self.assertGreater(max(zs) - min(zs), 0.02)
        doc = {"duration": 6, "performance": [{"actor": "a0", "gesture": "card_reveal", "time": 1.0, "hold": 2.0,
                                               "card": {"text": "7"}}]}
        c = self.controller("seat_center", doc)
        _, _, (Q, pos) = fk(c, "a0", 2.0)
        self.assertGreater(pos["rightHand"][2], pos["rightUpperArm"][2])     # hand held above the shoulder
        _, _, (Q, pos0) = fk(c, "a0", 0.2)
        self.assertLess(pos0["rightHand"][2], pos0["rightUpperArm"][2])


# ------------------------------------------------------------------------------------------------ looks
class LookFixTests(unittest.TestCase):
    def test_highlight_cap_on_bright_paint_keeps_fill(self):
        K = light_rig.get_preset("newsroom_cool")["key"]
        self.assertAlmostEqual(light_rig.albedo_gain(K, 0.6), (0.35 / 0.6) ** 0.6, places=6)
        self.assertAlmostEqual(light_rig.albedo_gain(K, 0.6, 1.0), K["albedo_highlight_max"], places=6)
        self.assertAlmostEqual(light_rig.albedo_gain(K, 0.24, 0.47), light_rig.albedo_gain(K, 0.24), places=6)
        self.assertIsNone(light_rig.get_preset("late_night_warm")["key"].get("albedo_highlight_max"))
        subj = {"id": "a", "head": [0, 0, 1.6], "face_albedo": 0.6}
        p0 = light_rig.plan_lights("newsroom_cool", subjects=[subj], camera=[0, 6, 1.7])
        p1 = light_rig.plan_lights("newsroom_cool", subjects=[dict(subj, face_albedo_hi=1.0)], camera=[0, 6, 1.7])
        e = lambda p, role: next(L["energy_w"] for L in p["lights"] if L["role"] == role)  # noqa: E731
        self.assertLess(e(p1, "key"), e(p0, "key"))
        self.assertAlmostEqual(e(p1, "fill"), e(p0, "fill"), places=6)
        self.assertEqual(p1["inputs"]["subjects"][0]["face_albedo_hi"], 1.0)

    def test_insert_background_occluders_cost_less(self):
        spec = framing.frame_shot("insert", [{"id": "fan", "center": [0, 0, 1.2], "size": [0.4, 0.4],
                                              "normal": [0, 1, 0]}], aspect=16 / 9)
        fwd = np.asarray(spec["target"]) - np.asarray(spec["position"])
        fwd /= np.linalg.norm(fwd)
        x_edge = framing.project(spec, [0, 0, 1.2], 16 / 9)

        def box_at_edge(depth_shift):
            # a box straddling the right frame edge, in front of or behind the subject
            c = np.array([0, 0, 1.2]) + fwd * depth_shift
            for x in np.linspace(0, 2, 400):
                if framing.project(spec, c + [x, 0, 0], 16 / 9)[0] >= 1.0:
                    return {"id": "arm", "center": list(c + [x, 0, 0]), "size": [0.2, 0.2], "depth": 0.1}
        front, back = box_at_edge(-0.5), box_at_edge(0.8)
        sh = framing._avoid_shapes([front, back])
        self.assertAlmostEqual(framing._frame_overlap(spec, sh[:1], 16 / 9, behind_weight=0.3),
                               framing._frame_overlap(spec, sh[:1], 16 / 9), places=9)
        self.assertAlmostEqual(framing._frame_overlap(spec, sh[1:], 16 / 9, behind_weight=0.3),
                               0.3 * framing._frame_overlap(spec, sh[1:], 16 / 9), places=9)
        self.assertEqual(framing.load_grammar()["shots"]["insert"]["background_occluder_weight"], 0.3)
        self.assertTrue(x_edge)

    def test_occluder_boxes_and_assembly(self):
        b = SB.occluder_box([[0, 0, 1], [0.3, 0.1, 1.2], None], pad=0.1)
        self.assertEqual(b, {"center": [0.15, 0.05, 1.1], "size": [0.4, 0.3], "depth": 0.2})
        self.assertIsNone(SB.occluder_box([]))
        u = SB.union_box([{"center": [0, 0, 1], "size": [0.4, 0.6]}, {"center": [0.3, 0.2, 0.8], "size": [0.2, 0.2],
                                                                       "depth": 0.1}])
        self.assertEqual(u["size"], [0.6, 0.6])
        self.assertAlmostEqual(u["center"][2], 1.0)

    def test_wide_camera_shading_in_grammar(self):
        g = framing.load_grammar()["shots"]
        self.assertGreater(g["ext_wide"].get("exposure_stops", 0.0), 0.0)
        self.assertFalse(any(g[s].get("exposure_stops") for s in ("cu_single", "med_single", "insert")))


if __name__ == "__main__":
    unittest.main()
