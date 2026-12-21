"""Stage v2 cameras: framing solver, camera moves and camera tracks (pure, no Blender)."""
from __future__ import annotations

import math
import unittest
from pathlib import Path


from starforge.stage import framing as fr  # noqa: E402
from starforge.stage import moves as mv  # noqa: E402

ASPECT = 16 / 9


def subject(sid, x, *, y=0.0, head_top=1.80, eye=1.66, chin=1.54, hip=0.95, facing=0.0, sw=0.44):
    return {"id": sid, "eye": [x, y + 0.08, eye], "head_top": [x, y, head_top], "chin": [x, y + 0.05, chin],
            "hip": [x, y, hip], "shoulder_width": sw, "facing_deg": facing}


HUMAN = subject("human", 0.0)                                                 # realistic proportions
BIGHEAD = subject("bighead", 0.0, head_top=1.85, eye=1.57, chin=1.32, hip=0.89)  # stylized, huge head
COLLAR = subject("collar", 0.0, head_top=1.85, eye=1.61, chin=1.45, hip=0.95)    # tall hair + collar
SHORTLEG = subject("shortleg", 0.0, head_top=1.85, eye=1.72, chin=1.59, hip=1.27, sw=0.6)
ALL = [HUMAN, BIGHEAD, COLLAR, SHORTLEG]


def fracs(spec, s):
    n = fr.normalize_subject(s)
    out = {k: fr.frame_fraction(spec, n[k], ASPECT) for k in ("head_top", "eye", "chin")}
    return {k: v[1] for k, v in out.items()}, out["eye"][0]


class FramingTests(unittest.TestCase):
    def test_grammar_has_every_contract_shot(self):
        g = fr.load_grammar()
        for st in ("ext_wide", "med_wide", "two_shot", "three_shot", "med_single", "mcu_single", "cu_single",
                   "ecu_reaction", "ots", "insert"):
            self.assertIn(st, g["shots"])
            r = fr.shot_rules(st)
            for key in ("lens_mm", "fstop", "look_room"):
                self.assertIn(key, r)
        self.assertEqual(fr.canonical_shot("cu"), "cu_single")
        self.assertIsNone(fr.canonical_shot("nope"))
        with self.assertRaises(fr.FramingError):
            fr.frame_shot("nope", [HUMAN], aspect=ASPECT)

    def test_projection_center_and_vertical_fit(self):
        spec = {"position": [0, 5, 1.6], "target": [0, 0, 1.6], "lens_mm": 50, "sensor_height_mm": 24}
        x, y, z = fr.project(spec, [0, 0, 1.6], ASPECT)
        self.assertAlmostEqual(x, 0, places=9)
        self.assertAlmostEqual(y, 0, places=9)
        self.assertAlmostEqual(z, 5, places=9)
        # vertical fit: half height at 5 m = 5 * 12 / 50 = 1.2 m -> y = 1 exactly; +Y camera sees -X on screen right
        self.assertAlmostEqual(fr.project(spec, [0, 0, 2.8], ASPECT)[1], 1.0, places=9)
        self.assertAlmostEqual(fr.project(spec, [-1.2 * ASPECT, 0, 1.6], ASPECT)[0], 1.0, places=9)
        rolled = dict(spec, roll_deg=90)
        x, y, _ = fr.project(rolled, [0, 0, 2.2], ASPECT)
        self.assertAlmostEqual(abs(x) * ASPECT, 0.5, places=6)

    def test_close_up_keeps_the_whole_head_with_headroom(self):
        r = fr.shot_rules("cu_single")
        for s in ALL:
            spec = fr.frame_shot("cu_single", [s], aspect=ASPECT)
            f, _ = fracs(spec, s)
            self.assertGreaterEqual(f["head_top"], r["headroom_min"] - 1e-3, s["id"])
            self.assertLess(f["head_top"], 0.14, s["id"])
            self.assertTrue(0.28 <= f["eye"] <= 0.45, (s["id"], f["eye"]))
            self.assertLess(f["chin"], 0.85, s["id"])
            self.assertEqual(spec["sensor_fit"], "VERTICAL")
            self.assertEqual(spec["sensor_height_mm"], 24.0)

    def test_head_top_comes_from_the_measurement(self):
        a = fr.frame_shot("cu_single", [HUMAN], aspect=ASPECT)
        tall = dict(HUMAN, head_top=[0, 0, 1.95])  # tall hair: the frame must open up, not crop it
        b = fr.frame_shot("cu_single", [tall], aspect=ASPECT)
        self.assertGreaterEqual(fracs(b, tall)[0]["head_top"], fr.shot_rules("cu_single")["headroom_min"] - 1e-3)
        self.assertGreater(b["position"][1], a["position"][1])

    def test_eye_line_near_upper_third_for_human_proportions(self):
        for st in ("med_single", "mcu_single", "cu_single"):
            spec = fr.frame_shot(st, [HUMAN], aspect=ASPECT)
            f, _ = fracs(spec, HUMAN)
            self.assertLess(abs(f["eye"] - 1 / 3), 0.07, (st, f))
            self.assertGreater(f["head_top"], 0.03, st)

    def test_bottom_cut_lands_on_the_landmark_not_a_joint(self):
        for st, lm in (("med_single", "waist"), ("mcu_single", "chest"), ("cu_single", "upper_chest")):
            for s in ALL:
                spec = fr.frame_shot(st, [s], aspect=ASPECT)
                m = spec["framing"]["subjects"][s["id"]]
                heights = fr.landmark_heights(fr.normalize_subject(s))
                torso = heights["chin"] - heights["joint_hip"]
                self.assertLess(abs(m["bottom_cut_z"] - heights[lm]), 0.3 * torso, (st, s["id"]))
                frame_h = (heights["head_top"] - m["bottom_cut_z"]) / (1 - m["head_top"])
                tol = fr.shot_rules(st)["joint_tolerance"] * frame_h
                for j in fr.JOINTS:
                    self.assertGreater(abs(m["bottom_cut_z"] - heights[j]), tol * 0.99, (st, s["id"], j))

    def test_ecu_crops_forehead_and_keeps_eyes_high(self):
        spec = fr.frame_shot("ecu_reaction", [HUMAN], aspect=ASPECT)
        f, _ = fracs(spec, HUMAN)
        self.assertLess(f["head_top"], 0.0)
        self.assertLess(abs(f["eye"] - 0.4), 0.05)
        self.assertLess(f["chin"], 1.0)

    def test_look_room_toward_the_gaze(self):
        left = fr.frame_shot("cu_single", [dict(HUMAN, facing_deg=40)], aspect=ASPECT)   # looks toward -X = screen right
        right = fr.frame_shot("cu_single", [dict(HUMAN, facing_deg=-40)], aspect=ASPECT)
        front = fr.frame_shot("cu_single", [HUMAN], aspect=ASPECT)
        self.assertLess(fracs(left, HUMAN)[1], 0.47)
        self.assertGreater(fracs(right, HUMAN)[1], 0.53)
        self.assertAlmostEqual(fracs(front, HUMAN)[1], 0.5, places=3)
        gaze = fr.frame_shot("mcu_single", [dict(HUMAN, gaze=[3.0, 1.0, 1.6])], aspect=ASPECT)  # looks screen left
        self.assertGreater(fracs(gaze, HUMAN)[1], 0.5)

    def test_group_shots_fit_everyone(self):
        trio = [subject("a", -1.2), subject("b", 0.0, head_top=1.86, eye=1.72, chin=1.59, hip=1.27),
                subject("c", 1.2, head_top=1.85, eye=1.57, chin=1.32, hip=0.89)]
        for st, subs in (("two_shot", trio[:2]), ("three_shot", trio), ("med_wide", trio), ("ext_wide", trio)):
            spec = fr.frame_shot(st, subs, aspect=ASPECT)
            m = spec["framing"]
            for s in subs:
                sm = m["subjects"][s["id"]]
                self.assertGreater(sm["head_top"], 0.03, (st, s["id"]))
                for x in sm["shoulders_x"]:
                    self.assertTrue(0.0 < x < 1.0, (st, s["id"], sm["shoulders_x"]))
                self.assertGreater(spec["position"][1], s["eye"][1] + 0.4)
            self.assertEqual(spec["focus_subject"] in [s["id"] for s in subs], True)
        wide = fr.frame_shot("ext_wide", trio, aspect=ASPECT)
        for s in trio:
            self.assertLess(wide["framing"]["subjects"][s["id"]]["bottom_cut_z"], 0.0)  # feet + floor in frame

    def test_camera_side_and_reverse(self):
        s = dict(HUMAN, facing_deg=170)  # turned away: the camera still stays on +Y
        spec = fr.frame_shot("mcu_single", [s], aspect=ASPECT)
        self.assertGreater(spec["position"][1], 0.3)
        rev = fr.frame_shot("mcu_single", [HUMAN], aspect=ASPECT, side="reverse")
        self.assertLess(rev["position"][1], -0.3)
        left = fr.frame_shot("mcu_single", [HUMAN], aspect=ASPECT, side="left")
        right = fr.frame_shot("mcu_single", [HUMAN], aspect=ASPECT, side="right")
        self.assertGreater(left["position"][0], 0.2)
        self.assertLess(right["position"][0], -0.2)
        diag = fr.frame_shot("mcu_single", [HUMAN], aspect=ASPECT, line_of_action=[[0, 0, 0], [1, 1, 0]])
        self.assertGreater(diag["position"][1] - diag["position"][0], 0.3)

    def test_camera_zone_clamps_and_resolves_the_lens(self):
        zone = {"min": [-3, 1.0, 0.5], "max": [3, 1.6, 2.5]}
        free = fr.frame_shot("med_single", [HUMAN], aspect=ASPECT)
        self.assertGreater(free["position"][1], 1.6)
        spec = fr.frame_shot("med_single", [HUMAN], aspect=ASPECT, camera_zone=zone)
        for k in range(3):
            self.assertTrue(zone["min"][k] - 1e-6 <= spec["position"][k] <= zone["max"][k] + 1e-6)
        self.assertLess(spec["lens_mm"], free["lens_mm"])
        f, _ = fracs(spec, HUMAN)
        self.assertGreater(f["head_top"], 0.04)
        self.assertLess(abs(f["eye"] - fracs(free, HUMAN)[0]["eye"]), 0.03)

    def test_dof_focuses_on_the_nearest_eyes(self):
        near = subject("near", 0.5, y=0.6)
        far = subject("far", -0.5, y=-0.4)
        spec = fr.frame_shot("two_shot", [far, near], aspect=ASPECT)
        self.assertEqual(spec["focus_subject"], "near")
        _, _, depth = fr.project(spec, near["eye"], ASPECT)
        self.assertAlmostEqual(spec["focus_distance"], depth, places=4)
        self.assertGreater(fr.frame_shot("ext_wide", [far, near], aspect=ASPECT)["fstop"],
                           fr.frame_shot("cu_single", [near], aspect=ASPECT)["fstop"] - 1e-9)

    def test_ots_and_insert(self):
        a = subject("a", 0.0, facing=-50)
        b = subject("b", 1.2, facing=50)
        spec = fr.frame_shot("ots", [a, b], aspect=ASPECT)
        f, ex = fracs(spec, a)
        self.assertGreater(f["head_top"], 0.03)
        self.assertGreater(abs(ex - 0.5), 0.08)  # subject off-centre, the shoulder takes the other side
        _, _, d_fg = fr.project(spec, b["eye"], ASPECT)
        _, _, d_a = fr.project(spec, a["eye"], ASPECT)
        self.assertTrue(0 < d_fg < d_a)
        self.assertEqual(spec["focus_subject"], "a")
        ins = fr.frame_shot("insert", [{"id": "mug", "center": [0.5, 1.0, 1.0], "size": 0.3}], aspect=ASPECT)
        x, y, _ = fr.project(ins, [0.5, 1.0, 1.15], ASPECT)
        self.assertAlmostEqual(y, fr.shot_rules("insert")["fill"], delta=0.03)
        self.assertGreater(ins["position"][2], 1.0)

    def test_bad_subjects_raise(self):
        with self.assertRaises(fr.FramingError):
            fr.frame_shot("cu_single", [], aspect=ASPECT)
        with self.assertRaises(fr.FramingError):
            fr.frame_shot("cu_single", [dict(HUMAN, head_top=[0, 0, 1.0])], aspect=ASPECT)
        with self.assertRaises(fr.FramingError):
            fr.frame_shot("ots", [HUMAN], aspect=ASPECT)

    def test_deterministic(self):
        self.assertEqual(fr.frame_shot("three_shot", [subject("a", -1), HUMAN, subject("c", 1)], aspect=ASPECT),
                         fr.frame_shot("three_shot", [subject("a", -1), HUMAN, subject("c", 1)], aspect=ASPECT))


class MoveTests(unittest.TestCase):
    BASE = fr.frame_shot("cu_single", [HUMAN], aspect=ASPECT)

    def frames(self, move, n=121, dur=5.0, seed=0):
        return [mv.evaluate_move(move, self.BASE, i / (n - 1), duration_s=dur, seed=seed) for i in range(n)]

    def test_easing(self):
        for e in mv.EASINGS:
            self.assertAlmostEqual(mv.ease(e, 0), 0.0, places=9)
            self.assertAlmostEqual(mv.ease(e, 1), 1.0, places=9)
            vals = [mv.ease(e, i / 50) for i in range(51)]
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), e)
        self.assertAlmostEqual(mv.ease("ease_in_out", 0.5), 0.5)
        with self.assertRaises(mv.MoveError):
            mv.ease("bouncy", 0.5)

    def test_every_move_is_continuous_and_deterministic(self):
        moves = ["static", "push_in", "pull_out", "dolly_left", "dolly_right", "arc", "crane_up", "crane_down",
                 {"type": "pan_follow", "offset": [0.3, 0, 0]}, "broadcast_float", "handheld",
                 {"type": "rack_focus", "to": 4.0}, {"type": "zoom", "factor": 1.3}]
        for m in moves:
            fs = self.frames(m)
            for a, b in zip(fs, fs[1:]):
                self.assertLess(math.dist(a["position"], b["position"]), 0.02, m)
                self.assertLess(math.dist(a["target"], b["target"]), 0.02, m)
                self.assertLess(abs(a["lens_mm"] - b["lens_mm"]), 1.0, m)
                self.assertLess(abs(a["focus_distance"] - b["focus_distance"]), 0.1, m)
            self.assertEqual(fs, self.frames(m), m)
        self.assertEqual(self.frames("static")[-1], self.BASE)

    def test_move_semantics(self):
        b = self.BASE
        d0 = math.dist(b["position"], b["target"])
        end = lambda m: mv.evaluate_move(m, b, 1.0, duration_s=4)
        self.assertLess(math.dist(end("push_in")["position"], b["target"]), d0)
        self.assertGreater(math.dist(end("pull_out")["position"], b["target"]), d0)
        self.assertAlmostEqual(math.dist(end({"type": "arc", "angle_deg": 30})["position"][:2], b["target"][:2]),
                               math.dist(b["position"][:2], b["target"][:2]), places=5)
        self.assertGreater(end("crane_up")["position"][2], b["position"][2] + 0.3)
        self.assertLess(end("crane_down")["position"][2], b["position"][2] - 0.3)
        # camera looks -Y: its right is -X, so dolly_left moves toward +X
        self.assertGreater(end("dolly_left")["position"][0], b["position"][0] + 0.3)
        self.assertLess(end("dolly_right")["position"][0], b["position"][0] - 0.3)
        self.assertAlmostEqual(end({"type": "zoom", "to_lens_mm": 100})["lens_mm"], 100, places=3)
        self.assertAlmostEqual(end({"type": "rack_focus", "to": 3.0})["focus_distance"], 3.0, places=6)
        self.assertEqual(mv.evaluate_move("push_in", b, 0.0, duration_s=4)["position"], b["position"])
        # translating moves keep focus on the same world point
        p = end("push_in")
        self.assertAlmostEqual(p["focus_distance"], b["focus_distance"] - (d0 - math.dist(p["position"], b["target"])),
                               places=4)
        with self.assertRaises(mv.MoveError):
            end("teleport")
        with self.assertRaises(mv.MoveError):
            end({"type": "rack_focus"})

    def test_moves_compose_in_order(self):
        b = self.BASE
        both = mv.evaluate_move(["push_in", {"type": "crane_up", "distance_m": 0.2}], b, 0.7, duration_s=3)
        step = mv.evaluate_move({"type": "crane_up", "distance_m": 0.2},
                                mv.evaluate_move("push_in", b, 0.7, duration_s=3), 0.7, duration_s=3)
        for k in ("position", "target"):
            for x, y in zip(both[k], step[k]):
                self.assertAlmostEqual(x, y, places=5)
        win = mv.evaluate_move({"type": "push_in", "start": 0.5, "end": 1.0}, b, 0.4, duration_s=3)
        self.assertEqual(win["position"], b["position"])

    def test_broadcast_float_is_subtle_and_slow(self):
        fs = [mv.evaluate_move("broadcast_float", self.BASE, i / 400, duration_s=20.0, seed=5) for i in range(401)]
        dev = max(math.dist(f["position"], self.BASE["position"]) for f in fs)
        self.assertLess(dev, 0.02)
        self.assertGreater(dev, 0.003)
        steps = [math.dist(a["position"], b["position"]) for a, b in zip(fs, fs[1:])]  # 0.05 s apart
        self.assertLess(max(steps), 0.0015)
        other = mv.evaluate_move("broadcast_float", self.BASE, 0.3, duration_s=20.0, seed=6)
        self.assertNotEqual(other["position"], fs[120]["position"])

    def test_handheld_is_seeded(self):
        a = mv.evaluate_move("handheld", self.BASE, 0.4, duration_s=6, seed=1)
        b = mv.evaluate_move("handheld", self.BASE, 0.4, duration_s=6, seed=1)
        c = mv.evaluate_move("handheld", self.BASE, 0.4, duration_s=6, seed=2)
        self.assertEqual(a, b)
        self.assertNotEqual(a["position"], c["position"])
        self.assertNotEqual(a["roll_deg"], 0.0)


class TrackTests(unittest.TestCase):
    SUBJECTS = {"lead_host": subject("lead_host", -1.2), "b": subject("b", 0.0), "c": subject("c", 1.2, facing=30),
                "dial": {"center": [0.5, 1.1, 1.0], "size": 0.3}}

    def track(self, events, duration=10.0, fps=24, grammar=None):
        return mv.plan_camera_track(events, self.SUBJECTS, fps=fps, duration=duration, aspect=ASPECT, grammar=grammar)

    def test_legacy_names_resolve(self):
        cases = {"med_lead_host": ("med_single", ["lead_host"]), "cu_b": ("cu_single", ["b"]),
                 "ecu_c": ("ecu_reaction", ["c"]), "two_lead_host_b": ("two_shot", ["lead_host", "b"]),
                 "ext_wide": ("ext_wide", ["lead_host", "b", "c"]), "med_wide": ("med_wide", ["lead_host", "b", "c"]),
                 "insert_dial": ("insert", ["dial"]), "mcu_c": ("mcu_single", ["c"])}
        for name, (st, subs) in cases.items():
            r = mv.resolve_shot({"shot": name}, self.SUBJECTS)
            self.assertEqual((r["shot_type"], r["subjects"]), (st, subs), name)
            self.assertTrue(r["resolved"], name)
        r = mv.resolve_shot({"shot": "cu_single", "camera": "cu_b", "subject": "b"}, self.SUBJECTS)
        self.assertEqual((r["shot_type"], r["subjects"], r["camera_id"]), ("cu_single", ["b"], "cu_b"))
        r = mv.resolve_shot({"shot": "two_shot", "subject": ["c", "b"]}, self.SUBJECTS)
        self.assertEqual(r["subjects"], ["c", "b"])
        bad = mv.resolve_shot({"shot": "cu_nobody"}, self.SUBJECTS)
        self.assertFalse(bad["resolved"])
        self.assertEqual(bad["shot_type"], "ext_wide")

    def test_hard_cuts_at_event_times(self):
        ev = [{"type": "camera", "shot": "ext_wide", "time": 0.0}, {"type": "camera", "shot": "cu_b", "time": 2.5},
              {"type": "camera", "shot": "med_lead_host", "time": 5.02}, {"type": "sfx", "time": 6.0}]
        tr = self.track(ev)
        self.assertEqual(len(tr), 240)
        cuts = [e["frame"] for e in tr if e["cut"]]
        self.assertEqual(cuts, [0, 60, math.ceil(5.02 * 24)])
        self.assertEqual(tr[59]["camera_id"], "ext_wide")
        self.assertEqual(tr[60]["camera_id"], "cu_b")
        for a, b in zip(tr, tr[1:]):
            if not b["cut"]:
                self.assertLess(math.dist(a["spec"]["position"], b["spec"]["position"]), 0.02)
        self.assertEqual(tr, self.track(ev))

    def test_minimum_shot_length(self):
        ev = [{"type": "camera", "shot": "ext_wide", "time": 0.0}, {"type": "camera", "shot": "cu_b", "time": 3.0},
              {"type": "camera", "shot": "cu_c", "time": 3.3}, {"type": "camera", "shot": "med_wide", "time": 3.6},
              {"type": "camera", "shot": "cu_lead_host", "time": 7.0}]
        cuts = mv.plan_cuts(ev, duration=10.0)
        times = [c["time"] for c in cuts]
        self.assertEqual(times[:2], [0.0, 3.0])
        self.assertTrue(all(b - a >= 1.0 - 1e-9 for a, b in zip(times, times[1:])), times)
        self.assertIn(4.0, times)  # med_wide delayed to 3.0 + min_shot_s, cu_c superseded
        self.assertNotIn("cu_c", [c["event"]["shot"] for c in cuts])
        forced = [dict(e) for e in ev]
        forced[2]["explicit"] = True
        self.assertIn(3.3, [c["time"] for c in mv.plan_cuts(forced, duration=10.0)])
        # an event before min_shot_s opens the show instead of flashing the default shot
        early = mv.plan_cuts([{"type": "camera", "shot": "insert_dial", "time": 0.25}], duration=5.0)
        self.assertEqual([(c["time"], c["event"]["shot"]) for c in early], [(0.0, "insert_dial")])
        late = mv.plan_cuts([{"type": "camera", "shot": "cu_b", "time": 2.0}], duration=5.0)
        self.assertEqual([c["event"]["shot"] for c in late], ["ext_wide", "cu_b"])

    def test_default_moves_by_shot_type_and_length(self):
        ev = [{"type": "camera", "shot": "insert_dial", "time": 0.0}, {"type": "camera", "shot": "cu_b", "time": 2.0},
              {"type": "camera", "shot": "cu_c", "time": 8.0}, {"type": "camera", "shot": "cu_lead_host", "time": 9.0,
                                                                  "move": "static"}]
        tr = self.track(ev, duration=11.0)
        insert = [e["spec"] for e in tr if e["shot_index"] == 0]
        self.assertTrue(all(s == insert[0] for s in insert))
        long_cu = [e for e in tr if e["shot_index"] == 1]
        d = [math.dist(e["spec"]["position"], e["spec"]["target"]) for e in long_cu]
        self.assertLess(d[-1], d[0] - 0.03)  # slow push-in on a long close-up
        static = [e["spec"] for e in tr if e["shot_index"] == 3]
        self.assertTrue(all(s == static[0] for s in static))
        # the push never crops the head
        for e in long_cu:
            f, _ = fracs(e["spec"], self.SUBJECTS["b"])
            self.assertGreater(f["head_top"], 0.0)

    def test_unknown_subject_falls_back(self):
        tr = self.track([{"type": "camera", "shot": "cu_single", "subject": "ghost", "time": 0.0}], duration=1.0)
        self.assertFalse(tr[0]["resolved"])
        self.assertEqual(tr[0]["shot"], "ext_wide")


if __name__ == "__main__":
    unittest.main()
