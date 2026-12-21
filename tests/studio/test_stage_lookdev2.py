"""Stage look-dev round 2 (pure, no bpy): eased prop glances that turn the torso and keep the head off
the collar, subtle glances at props a single does not show, listeners cheating out, albedo-scaled keys,
cones that leave the desk to the downlight, the downlight geometry, screen-coloured bounce, a dramatic
mood that moves the face contrast, framing (inside fraction, desk mediums, arm-aware group fit, pans,
close-up angle) and the backend's layout helpers."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starforge.stage import framing, light_rig, set_spec
from starforge.stage.controller import PerformanceController, load_rules

from test_stage_controller import tpose_skeleton

import starforge.render.stage_blender as SB

from starforge.project import ROOT
FPS = 24.0


def glance_controller(hints=None, rules=None, fan=(1.0, 0.55, 1.1)):
    actors = [{"id": "a0", "mark": {"position": [0, 0, 0], "facing_deg": 0, "seat": "stand"},
               "skeleton": tpose_skeleton(0.0)},
              {"id": "a1", "mark": {"position": [1.6, 0, 0], "facing_deg": 0, "seat": "stand"},
               "skeleton": tpose_skeleton(1.6)}]
    doc = {"duration": 12, "lines": [{"id": "L1", "speaker": "a0", "start": 0.3, "duration": 9.0, "look_at": "fan"}]}
    return PerformanceController(actors, doc, targets={"camera": [0, 6, 1.6], "fan": list(fan)}, seed=0,
                                 rules=rules, glance_hints=hints)


def face(c, t, aid="a0"):
    pose = c.evaluate(t)[aid]
    d = c.head_direction(aid, pose)
    return math.degrees(math.atan2(-d[0], d[1])), c.head_pitch_deg(aid, pose), c.head_roll_deg(aid, pose)


class PropGlanceTests(unittest.TestCase):
    def glance_start(self, c):
        """Time the second glance at the prop starts (the first one opens the line)."""
        seq = c.gaze["a0"]["seq"]
        return [s[0] for s in seq if s[3] == "fan"][1]

    def test_glance_eases_in_over_at_least_ten_frames(self):
        c = glance_controller()
        t0 = self.glance_start(c)
        y0 = face(c, t0)[0]
        y_end = face(c, t0 + 1.4)[0]
        total = abs(y_end - y0)
        self.assertGreater(total, 20.0)
        # no frame-to-frame snap: the biggest one-frame step is a small part of the move
        steps = [abs(face(c, t0 + (k + 1) / FPS)[0] - face(c, t0 + k / FPS)[0]) for k in range(36)]
        self.assertLess(max(steps), 0.16 * total)
        # and it takes at least ~10 frames (0.42 s) to get 80 % of the way
        reach = next(k for k in range(60) if abs(face(c, t0 + k / FPS)[0] - y0) >= 0.8 * total)
        self.assertGreaterEqual(reach, 10)

    def test_glance_turns_the_chest_and_spine(self):
        pg = load_rules()["gaze"]["prop_glance"]
        self.assertGreaterEqual(pg["pitch_shares"]["chest"] + pg["pitch_shares"]["spine"], 0.35)
        self.assertGreaterEqual(pg["yaw_shares"]["chest"] + pg["yaw_shares"]["spine"], 0.40)
        c = glance_controller()
        t = self.glance_start(c) + 1.2
        pose = c.evaluate(t)["a0"]
        r = c.by_id["a0"]
        q = {b: np.asarray(v) for b, v in pose["bones"].items()}
        Q, _ = r.fk(q, pose["root"]["offset"], pose["root"]["yaw_deg"])
        def yaw_of(qq):
            d = __import__("starforge.stage.ik", fromlist=["qrot"]).qrot(qq, np.array([0.0, 1.0, 0.0]))
            return math.degrees(math.atan2(-d[0], d[1]))
        head, chest = yaw_of(Q["head"]), yaw_of(Q["upperChest"] if "upperChest" in Q else Q["chest"])
        self.assertGreater(abs(chest), 0.35 * abs(head))       # the torso turns with the head

    def test_glance_keeps_the_head_up_and_level(self):
        c = glance_controller(fan=(0.7, 0.35, 0.9))           # close and low: the old broken-neck case
        pg = c.rules["gaze"]["prop_glance"]
        t0 = self.glance_start(c)
        for k in range(0, 48):
            _, pitch, roll = face(c, t0 + k / FPS)
            self.assertGreater(pitch, -(pg["max_face_pitch_deg"] + 0.5))
            self.assertLess(abs(roll), pg["head_roll_max_deg"] + 0.5)

    def test_offscreen_prop_gets_a_subtle_glance(self):
        full = glance_controller()
        subtle = glance_controller(hints={"a0": [{"t0": 0.0, "t1": 12.0, "shot": "med_single", "visible": []}]})
        self.assertIn("subtle", subtle.gaze["a0"]["modes"])
        self.assertNotIn("subtle", full.gaze["a0"]["modes"])
        t = self.glance_start(full) + 1.2
        y_full, _, _ = face(full, t)
        y_sub, p_sub, _ = face(subtle, t)
        y_lens, p_lens, _ = face(subtle, t - 1.5)
        self.assertGreater(abs(y_full - y_lens), 25.0)
        self.assertLess(abs(y_sub - y_lens), 10.0)           # the head barely turns...
        self.assertLess(p_sub, p_lens - 2.0)                 # ...but it nods toward the prop

    def test_visible_prop_keeps_the_full_glance(self):
        c = glance_controller(hints={"a0": [{"t0": 0.0, "t1": 12.0, "shot": "med_single", "visible": ["fan"]}]})
        self.assertNotIn("subtle", c.gaze["a0"]["modes"])

    def test_listener_cheats_out_toward_the_lens(self):
        actors = [{"id": f"a{i}", "mark": {"position": [1.6 * i, 0, 0], "facing_deg": 0, "seat": "stand"},
                   "skeleton": tpose_skeleton(1.6 * i)} for i in range(2)]
        doc = {"duration": 8, "lines": [{"id": "L", "speaker": "a1", "start": 0.5, "duration": 6.0}]}
        c = PerformanceController(actors, doc, targets={"camera": [0, 6, 1.6]})
        lim = c.rules["gaze"]["person_yaw_limit"]
        self.assertLessEqual(abs(c._gaze_angles(c.by_id["a0"], "a1")[0]), lim + 1e-6)

    def test_delay_falls_only_shifts_falling_edges(self):
        ks = [(-1e9, 0.0), (1.0, 0.0), (1.5, 1.0), (3.0, 1.0), (3.5, 0.0)]
        out = PerformanceController._delay_falls(ks, 0.6)
        self.assertIn((1.5, 1.0), out)
        self.assertIn((3.6, 1.0), out)
        self.assertIn((4.1, 0.0), out)


class LightingTests(unittest.TestCase):
    HEAD = [0.0, 0.0, 1.65]

    def plan(self, preset="late_night_warm", **subj):
        return light_rig.plan_lights(preset, subjects=[{"id": "s", "head": self.HEAD, "facing_deg": 0, **subj}],
                                     camera=[0, 6, 1.6])

    def by(self, plan, name):
        return next(l for l in plan["lights"] if l["name"] == name)

    def test_white_face_gets_a_softer_key_and_the_ratio_stays(self):
        mid, white = self.plan(face_albedo=0.35), self.plan(face_albedo=0.72)
        g = white["albedo_gain"]["s"]
        self.assertLess(g, 0.8)
        self.assertGreaterEqual(g, 0.45)
        for role in ("key", "fill"):
            self.assertAlmostEqual(self.by(white, f"s.{role}")["energy_w"], g * self.by(mid, f"s.{role}")["energy_w"],
                                   delta=1e-3 * self.by(mid, f"s.{role}")["energy_w"])
        self.assertEqual(self.plan()["albedo_gain"]["s"], 1.0)            # unknown albedo: unchanged

    def test_key_and_fill_cones_stop_at_the_chest(self):
        for preset in light_rig.list_presets():
            p = light_rig.plan_lights(preset, subjects=[{"id": "s", "head_track": [[0, 0, 1.6], [0.4, 0.1, 1.5]]}],
                                      camera=[0, 6, 1.6])
            for role in ("key", "fill"):
                l = self.by(p, f"s.{role}")
                self.assertLessEqual(l["spot_size_deg"], 34.0, (preset, role))
                self.assertLessEqual(l["spot_blend"], 0.4, (preset, role))

    def test_downlight_is_high_just_upstage_of_the_head_and_small(self):
        top = self.by(self.plan(), "s.top")
        a = light_rig.light_angles(top["location"], self.HEAD, [0, 6, 1.6])
        self.assertTrue(55.0 <= a["elevation_deg"] <= 65.0, a)
        upstage = self.HEAD[1] - top["location"][1]
        self.assertTrue(0.3 <= upstage <= 0.5, upstage)
        self.assertLessEqual(top["shadow_soft_size"], 0.1)
        self.assertTrue(top["use_shadow"])

    def test_rim_and_kicker_cast_shadows(self):
        p = self.plan()
        for name in ("s.rim", "s.kicker"):
            self.assertTrue(self.by(p, name)["use_shadow"], name)

    def test_procedural_led_wall_bounces_its_own_colour(self):
        lights = light_rig.set_lights_for(ROOT / "shows/demo_show/stage/set.json")
        wall = next(e for e in lights if e.get("kind") == "screen" and e["name"] == "backdrop")
        r, g, b = wall["color"]
        self.assertGreater(min(g, b), 3 * r)             # teal

    def test_dramatic_verdict_takes_the_fill_four_stops_down(self):
        P = light_rig.get_preset("dramatic_verdict")
        self.assertGreaterEqual(P["fill"]["stops"] + P["fill"].get("nd_stops", 0.0), 4.0)
        self.assertLessEqual(P["screens"]["level"], 0.25 + 1e-9)    # LED walls two stops down
        base = light_rig.plan_lights("late_night_warm", subjects=[{"id": "s", "head": self.HEAD}], camera=[0, 6, 1.6])
        after = light_rig.mood_at(base, [{"time": 0.0, "preset": "dramatic_verdict", "blend_s": 0.5}], 2.0)
        f0, f1 = self.by(base, "s.fill"), self.by(after, "s.fill")
        k0, k1 = self.by(base, "s.key"), self.by(after, "s.key")
        lum = lambda l: l["energy_w"] * sum(l["color"]) / 3    # noqa: E731
        change = math.log2(lum(k1) / lum(f1)) - math.log2(lum(k0) / lum(f0))
        self.assertGreater(change, 1.5)

    def test_light_parameter_dicts_with_kelvin_blend_key_by_key(self):
        out = light_rig.blend_presets("late_night_warm", "dramatic_verdict", 0.5)
        self.assertIsInstance(out["kicker"], dict)
        self.assertIsInstance(out["top"], dict)


class FramingTests(unittest.TestCase):
    S = {"id": "a", "eye": [0, 0, 1.7], "head_top": [0, 0, 1.85], "chin": [0, 0, 1.58], "hip": [0, 0, 1.0],
         "shoulder_width": 0.45, "facing_deg": 0}

    def test_inside_fraction(self):
        sp = framing.frame_shot("med_single", [self.S], aspect=16 / 9)
        self.assertGreater(framing.inside_fraction(sp, {"center": [0, 0, 1.4], "size": [0.2, 0.2]}, 16 / 9), 0.99)
        self.assertEqual(framing.inside_fraction(sp, {"center": [8, 0, 1.4], "size": [0.2, 0.2]}, 16 / 9), 0.0)

    def test_bottom_z_override_cuts_under_the_hands(self):
        sp = framing.frame_shot("med_single", [self.S], aspect=16 / 9, overrides={"bottom_z": 0.9, "bottom_frac": 1.0})
        self.assertLess(sp["framing"]["subjects"]["a"]["bottom_cut_z"], 0.95)

    def test_two_shot_fits_the_elbows(self):
        a = dict(self.S, id="a")
        b = dict(self.S, id="b", eye=[1.6, 0, 1.7], head_top=[1.6, 0, 1.85], chin=[1.6, 0, 1.58], hip=[1.6, 0, 1.0])
        plain = framing.frame_shot("two_shot", [a, b], aspect=16 / 9)
        wide = framing.frame_shot("two_shot", [dict(a, arm_half_width=0.5), dict(b, arm_half_width=0.5)], aspect=16 / 9)
        dist = lambda sp: math.dist(sp["position"], [0.8, 0, 1.7]) / sp["lens_mm"]     # noqa: E731
        self.assertGreater(dist(wide), dist(plain))
        for x in (-0.5, 2.1):                                   # outer elbows inside the frame
            fx, _ = framing.frame_fraction(wide, [x, 0, 1.3], 16 / 9)
            self.assertTrue(0.0 < fx < 1.0, fx)

    def test_single_can_pan_a_prop_out_of_frame(self):
        prop = {"id": "p", "center": [0.62, 0.3, 1.3], "size": [0.4, 0.5]}
        sp = framing.frame_shot("med_single", [self.S], aspect=16 / 9, avoid=[prop])
        av = sp["framing"]["avoid"]
        self.assertLessEqual(av["overlap"], max(1e-3, 0.5 * av["base_overlap"]), av)

    def test_close_up_stays_within_35_degrees_of_the_face(self):
        s = dict(self.S, gaze=[-3.0, 1.0, 1.7])                 # looking hard screen-right
        sp = framing.frame_shot("cu_single", [s], aspect=16 / 9)
        cam = np.array(sp["position"][:2]) - np.array([0.0, 0.0])
        g = np.array([-3.0, 1.0]) / np.linalg.norm([-3.0, 1.0])
        ang = math.degrees(math.acos(float(cam @ g / np.linalg.norm(cam))))
        self.assertLessEqual(ang, 35.5)
        fx, _ = framing.frame_fraction(sp, s["eye"], 16 / 9)
        # look room: the face sits on the side away from where it looks
        right = framing.look_basis(sp["position"], sp["target"])[1]
        looks_right = float(np.dot(right[:2], g)) > 0
        self.assertTrue(fx < 0.5 if looks_right else fx > 0.5, (fx, looks_right))


class BackendHelperTests(unittest.TestCase):
    def test_level_lifts_raise_only_the_sunken_presenter(self):
        lifts = SB.level_lifts({"a": 1.91, "b": 1.76, "c": 1.97}, 0.05, 0.12)
        self.assertEqual(set(lifts), {"b"})
        self.assertAlmostEqual(lifts["b"], 0.10, places=3)
        self.assertEqual(SB.level_lifts({"a": 1.9, "b": 1.5}, 0.05, 0.12), {"b": 0.12})
        self.assertEqual(SB.level_lifts({"a": 1.9}, 0.05, 0.12), {})

    def test_cast_landmarks_are_read_next_to_the_set(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "set.json"
            p.write_text("{}", encoding="utf-8")
            self.assertEqual(SB.cast_landmarks(p), {})
            (Path(d) / "cast_landmarks.json").write_text(json.dumps({"actors": {"Bob": {"eye_dz_m": -0.02}}}),
                                                         encoding="utf-8")
            self.assertEqual(SB.cast_landmarks(p), {"bob": {"eye_dz_m": -0.02}})

    def test_shipped_cast_landmark_files_are_not_sets(self):
        for p in sorted((ROOT / "shows").glob("*/stage/cast_landmarks.json")):
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.assertNotIn("id", doc)
            self.assertIn("actors", doc)

    def test_screen_image_offset_is_a_set_parameter(self):
        spec = set_spec.load_set(ROOT / "shows/demo_sports/stage/set.json")
        wall = next(m for m in spec["modules"] if m["id"] == "backdrop")
        self.assertGreater(wall["params"]["image_offset"][1], 0.0)

    def test_light_qa_has_beauty_desk_and_mood_gates(self):
        th = SB.LIGHT_QA_THRESHOLDS
        self.assertGreaterEqual(th["beauty_key_fill_ratio_min"], 1.4)
        self.assertGreaterEqual(th["desk_shadow_min"], 0.15)
        self.assertGreaterEqual(th["mood_face_stops_min"], 0.5)

    def test_head_qa_limits(self):
        q = load_rules()["qa"]
        self.assertLessEqual(q["head_pitch_down_max_deg"], 25)
        self.assertIn("head_roll_max_deg", q)
        self.assertGreater(q["collar_clearance_min_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
