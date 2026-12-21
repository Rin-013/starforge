"""Stage look-dev round 1: prop glances, key placement on the face, soft-spot keys, framing that clears
props, the dial placement and the clay key/fill metric (pure, no bpy)."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from starforge.stage import framing, light_rig
from starforge.stage.controller import PerformanceController

from test_stage_controller import tpose_skeleton

import starforge.render.stage_blender as SB

from starforge.project import ENGINE, ROOT


def controller(doc, targets=None):
    actors = [{"id": f"a{i}", "mark": {"position": [1.6 * i, 0, 0], "facing_deg": 0, "seat": "stand"},
               "skeleton": tpose_skeleton(1.6 * i)} for i in range(2)]
    tg = {"camera": [0, 6, 1.6], "fan": [0.8, 0.7, 1.15]}
    tg.update(targets or {})
    return PerformanceController(actors, doc, targets=tg, seed=0)


class PropGlanceTests(unittest.TestCase):
    def test_speaker_glances_at_a_prop_then_returns_to_the_lens(self):
        doc = {"duration": 12, "lines": [{"id": "L1", "speaker": "a0", "start": 0.3, "duration": 7.2,
                                          "look_at": "fan"}]}
        c = controller(doc)
        tgt = c.gaze["a0"]["target_at"]
        hold = c.rules["gaze"]["prop_glance"]["hold_s"]
        away = c.rules["gaze"]["prop_glance"]["away_s"]
        self.assertEqual(tgt(0.5), "fan")                         # the line opens on the prop
        self.assertEqual(tgt(0.3 + hold + 0.2), "camera")         # then back to the lens
        self.assertEqual(tgt(0.3 + hold + away + 0.2), "fan")     # and a second glance
        # the face is on the lens for most of the line
        ts = np.arange(0.3, 7.5, 0.05)
        on_lens = np.mean([tgt(t) == "camera" for t in ts])
        self.assertGreater(on_lens, 0.5)

    def test_people_and_the_lens_are_not_turned_into_glances(self):
        doc = {"duration": 10, "lines": [{"id": "L1", "speaker": "a0", "start": 0.0, "duration": 8.0,
                                          "look_at": "a1"}]}
        c = controller(doc)
        tgt = c.gaze["a0"]["target_at"]
        self.assertTrue(all(tgt(t) == "a1" for t in np.arange(0.1, 7.9, 0.25)))

    def test_glances_can_be_disabled(self):
        doc = {"duration": 10, "lines": [{"id": "L1", "speaker": "a0", "start": 0.0, "duration": 8.0,
                                          "look_at": "fan"}]}
        actors = [{"id": "a0", "mark": {"position": [0, 0, 0], "facing_deg": 0, "seat": "stand"},
                   "skeleton": tpose_skeleton(0.0)}]
        c = PerformanceController(actors, doc, targets={"camera": [0, 6, 1.6], "fan": [0.8, 0.7, 1.15]},
                                  rules={"gaze": {"prop_glance": {"hold_s": 0}}})
        tgt = c.gaze["a0"]["target_at"]
        self.assertTrue(all(tgt(t) == "fan" for t in np.arange(0.1, 7.9, 0.25)))


class KeyPlacementTests(unittest.TestCase):
    def test_key_stays_off_the_face_normal_when_the_cameras_sit_to_one_side(self):
        head = [0.0, 0.0, 1.6]
        # every camera that frames the subject sits 30 deg off its facing (a two-shot from one side)
        cam = [6 * math.sin(math.radians(-30)), 6 * math.cos(math.radians(-30)), 1.6]
        def key_angles(preset):
            plan = light_rig.plan_lights(preset, subjects=[{"id": "s", "head": head, "facing_deg": 0}],
                                         camera=[0, 6, 1.6], camera_track=[{"position": cam, "subjects": ["s"]}] * 4)
            key = next(l for l in plan["lights"] if l["role"] == "key")
            return (light_rig.light_angles(key["location"], head, cam)["azimuth_deg"],
                    light_rig.light_angles(key["location"], head, [0, 6, 1.6])["azimuth_deg"])

        to_cam, to_face = key_angles("broadcast_neutral")
        self.assertTrue(30 - 1e-3 <= abs(to_cam) <= 45 + 1e-3, to_cam)     # the contract's camera window
        _, to_face_plain = key_angles({"extends": "broadcast_neutral", "key": {"min_face_deg": 0}})
        self.assertGreater(abs(to_face), abs(to_face_plain) + 5.0)          # pushed off the face normal
        self.assertGreaterEqual(abs(to_face), 14.9)

    def test_keys_and_fills_are_soft_spots_with_a_cone(self):
        plan = light_rig.plan_lights("broadcast_neutral", subjects=[{"id": "s", "head": [0, 0, 1.6]}],
                                     camera=[0, 6, 1.6])
        P = light_rig.get_preset("broadcast_neutral")
        cal = json.loads((ENGINE / "stage/data/light_presets.json").read_text(encoding="utf-8"))["calibration"]
        for role in ("key", "fill"):
            l = next(x for x in plan["lights"] if x["role"] == role)
            self.assertEqual(l["type"], "SPOT")
            self.assertGreaterEqual(l["spot_size_deg"], P[role]["spot_size_deg"])
            self.assertLess(l["spot_size_deg"], 90.0)        # a cone that stops short of the neighbours
            d = math.dist(l["location"], l["target"])
            level = P["key"]["level"] * (1.0 if role == "key" else 2.0 ** -P["fill"]["stops"])
            self.assertAlmostEqual(l["energy_w"], level * cal["spot_w_per_level_m2"] * d * d, delta=0.05 * l["energy_w"])

    def test_area_keys_still_work(self):
        plan = light_rig.plan_lights({"extends": "broadcast_neutral", "key": {"type": "AREA"}, "fill": {"type": "AREA"}},
                                     subjects=[{"id": "s", "head": [0, 0, 1.6]}], camera=[0, 6, 1.6])
        key = next(x for x in plan["lights"] if x["role"] == "key")
        self.assertEqual(key["type"], "AREA")
        self.assertNotIn("spot_size_deg", {k for k, v in key.items() if v})


class FramingAvoidTests(unittest.TestCase):
    CY = {"id": "v", "eye": [1.5987, 0.0943, 1.629], "head_top": [1.6521, -0.2086, 1.9704],
              "chin": [1.5924, 0.13, 1.3834], "hip": [1.6409, -0.1444, 1.01], "shoulder_width": 0.414,
              "facing_deg": 10}

    def test_close_up_clears_a_prop_in_its_lower_corner_or_leaves_the_shot_alone(self):
        dial = {"id": "dial", "center": [1.07, 0.48, 1.255], "size": [0.36, 0.2]}
        sp = framing.frame_shot("cu_single", [self.CY], aspect=16 / 9, avoid=[dial])
        av = sp["framing"]["avoid"]
        self.assertGreater(av["base_overlap"], 0.05)
        # either the cut is (nearly) cleared, or the solver did not move the camera for a small gain
        self.assertTrue(av["overlap"] <= 0.5 * av["base_overlap"] or av["variant"] is None, av)

    def test_no_prop_in_view_keeps_the_grammar_shot(self):
        far = {"id": "x", "center": [-6.0, 0.0, 1.0], "size": [0.3, 0.3]}
        a = framing.frame_shot("cu_single", [self.CY], aspect=16 / 9)
        b = framing.frame_shot("cu_single", [self.CY], aspect=16 / 9, avoid=[far])
        self.assertEqual(a["position"], b["position"])
        self.assertIsNone(b["framing"]["avoid"]["variant"])

    def test_close_up_keeps_a_normal_head_in_frame_and_puts_the_eyes_high(self):
        s = {"id": "a", "eye": [0, 0, 1.7], "head_top": [0, 0, 1.85], "chin": [0, 0, 1.58], "hip": [0, 0, 1.0],
             "shoulder_width": 0.45, "facing_deg": 0}
        m = framing.frame_shot("cu_single", [s], aspect=16 / 9)["framing"]["subjects"]["a"]
        self.assertGreater(m["head_top"], 0.0)
        self.assertLess(m["eye"], 0.4)


class PropPlacementTests(unittest.TestCase):
    def test_dial_sits_in_front_of_the_fan_not_out_toward_a_presenter(self):
        doc = {"stage": {"props": [{"id": "fan"}]}}
        for show in ("demo_show", "demo_sports"):
            spec, placed = SB._spec_with_props(ROOT / f"shows/{show}/stage/set.json", doc)
            fan, dial = placed["fan"]["center"], placed["dial"]["center"]
            self.assertLessEqual(abs(dial[0] - fan[0]), 0.2, show)
            self.assertGreater(dial[1], fan[1] + 0.1, show)           # toward the camera
            marks_x = [m["position"][0] for m in spec["marks"].values()] if isinstance(spec.get("marks"), dict) \
                else []
            for mx in marks_x:
                self.assertGreater(abs(dial[0] - mx), 0.35, show)

    def test_fan_box_covers_the_cage_top(self):
        doc = {"stage": {"props": [{"id": "fan", "size": 0.55}]}}
        _, placed = SB._spec_with_props(ROOT / "shows/demo_show/stage/set.json", doc)
        c, size = placed["fan"]["center"], placed["fan"]["size"]
        base_z = c[2] - 0.48 * 0.55
        self.assertGreaterEqual(c[2] + size[1] / 2, base_z + 0.95 * 0.55 - 1e-6)


class ClayKeyFillTests(unittest.TestCase):
    def head(self, left, right):
        H, W = 60, 100
        px = np.zeros((H, W, 4), dtype=np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        mask = ((xx - 50) / 20.0) ** 2 + ((yy - 30) / 25.0) ** 2 <= 1.0
        px[..., :3] = np.where((xx < 50)[..., None], left, right)
        px[..., 3] = mask
        px[~mask, :3] = 0.9                         # bright background must not count
        return px

    def test_key_side_is_brighter_inside_the_silhouette(self):
        px = self.head(0.8, 0.3)
        r = SB._silhouette_key_fill(px, 10, 50, 0, 100, 50.0, key_right=False)
        self.assertAlmostEqual(r["key"], 0.8, places=4)
        self.assertAlmostEqual(r["fill"], 0.3, places=4)
        r2 = SB._silhouette_key_fill(px, 10, 50, 0, 100, 50.0, key_right=True)
        self.assertAlmostEqual(r2["key"], 0.3, places=4)

    def test_empty_window_is_zero_not_an_error(self):
        px = self.head(0.5, 0.5)
        r = SB._silhouette_key_fill(px, 0, 5, 90, 100, 95.0, key_right=False)
        self.assertEqual((r["key"], r["fill"]), (0.0, 0.0))

    def test_threshold_is_on_the_clay_metric(self):
        self.assertGreaterEqual(SB.LIGHT_QA_THRESHOLDS["key_fill_ratio_min"], 1.2)
        self.assertGreaterEqual(SB.LIGHT_QA_THRESHOLDS["on_off_ratio_min"], 1.5)


if __name__ == "__main__":
    unittest.main()
