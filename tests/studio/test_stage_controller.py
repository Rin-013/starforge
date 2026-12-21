"""Stage performance: quaternion math, two-bone IK, the layered controller (pure, no bpy)."""

import json
import math
import random
import re
import unittest
from pathlib import Path

import numpy as np

from starforge.stage import ik
from starforge.stage.controller import (PerformanceController, implemented_gestures, load_gesture_library,
                                        load_rules)

from starforge.project import ENGINE


def tpose_skeleton(x0=0.0, *, arm_y=0.0, scale=1.0):
    """A synthetic VRM-like T-pose skeleton (world rest, mark at (x0, 0, 0) facing +Y)."""
    J = {"hips": (0, 0, 1.0), "spine": (0, 0, 1.1), "chest": (0, 0, 1.25), "upperChest": (0, 0, 1.38),
         "neck": (0, 0, 1.5), "head": (0, 0, 1.58),
         "leftUpperLeg": (-.09, 0, .95), "leftLowerLeg": (-.09, 0, .5), "leftFoot": (-.09, 0, .08),
         "rightUpperLeg": (.09, 0, .95), "rightLowerLeg": (.09, 0, .5), "rightFoot": (.09, 0, .08)}
    for s, sg in (("left", -1), ("right", 1)):
        J[s + "Shoulder"] = (sg * .03, arm_y, 1.45)
        J[s + "UpperArm"] = (sg * .18, arm_y, 1.45)
        J[s + "LowerArm"] = (sg * .47, arm_y, 1.45)
        J[s + "Hand"] = (sg * .72, arm_y, 1.45)
        for f, y in (("Index", .03), ("Middle", .01), ("Ring", -.01), ("Little", -.03)):
            J[s + f + "Proximal"] = (sg * .80, arm_y + y, 1.45)
            J[s + f + "Intermediate"] = (sg * .84, arm_y + y, 1.45)
            J[s + f + "Distal"] = (sg * .87, arm_y + y, 1.45)
        J[s + "ThumbProximal"] = (sg * .75, arm_y + .04, 1.44)
        J[s + "ThumbIntermediate"] = (sg * .78, arm_y + .07, 1.44)
        J[s + "ThumbDistal"] = (sg * .80, arm_y + .09, 1.44)
    out = {}
    for b, p in J.items():
        h = [p[0] * scale + x0, p[1] * scale, p[2] * scale]
        out[b] = {"head": h, "tail": [h[0], h[1], h[2] + .05], "length": .05}
    return out


def make_controller(doc=None, *, seed=0, rules=None, n=2, seat="stand", targets=None):
    actors = [{"id": f"a{i}", "mark": {"position": [1.6 * i, 0, 0], "facing_deg": 0, "seat": seat},
               "skeleton": tpose_skeleton(1.6 * i)} for i in range(n)]
    tg = {"camera": [0, 6, 1.6], "monitor": [-3, -2.3, 1.9], "desk": [0.8, 0.6, 0.95]}
    tg.update(targets or {})
    return PerformanceController(actors, doc or {"duration": 20}, targets=tg, seed=seed, rules=rules)


def fk(ctrl, actor_id, t):
    r = ctrl.by_id[actor_id]
    p = ctrl.evaluate(t)[actor_id]
    q = {b: np.array(v) for b, v in p["bones"].items()}
    return r, p, r.fk(q, p["root"]["offset"], p["root"]["yaw_deg"])


QUIET = {"idle": {"breath_chest_deg": 0, "breath_upper_chest_deg": 0, "breath_spine_deg": 0,
                  "breath_shoulder_deg": 0, "sway_hip_offset_m": 0, "sway_hip_roll_deg": 0,
                  "sway_spine_counter_deg": 0, "sway_chest_counter_deg": 0, "sway_head_counter_deg": 0,
                  "sway_yaw_deg": 0, "head_micro_deg": {"pitch": 0, "yaw": 0, "roll": 0}, "arm_drift_deg": 0},
         "gaze": {"micro_saccade": {"interval_s": [0.5, 1.0], "yaw_deg": 0, "pitch_deg": 0}}}


class QuaternionMathTests(unittest.TestCase):
    def test_rotation_matches_matrix_and_inverse(self):
        rng = random.Random(1)
        for _ in range(50):
            q = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            v = np.array([rng.uniform(-1, 1) for _ in range(3)])
            np.testing.assert_allclose(ik.qrot(q, v), ik.quat_to_matrix(q) @ v, atol=1e-12)
            np.testing.assert_allclose(ik.qrot(ik.qconj(q), ik.qrot(q, v)), v, atol=1e-12)
            np.testing.assert_allclose(ik.qcanon(ik.quat_from_matrix(ik.quat_to_matrix(q))), ik.qcanon(q), atol=1e-9)

    def test_composition_order(self):
        a = ik.quat_axis_angle((0, 0, 1), 0.7)
        b = ik.quat_axis_angle((1, 0, 0), -0.4)
        v = np.array([0.2, 0.5, -0.3])
        np.testing.assert_allclose(ik.qrot(ik.qmul(a, b), v), ik.qrot(a, ik.qrot(b, v)), atol=1e-12)

    def test_between_rotvec_slerp_swing_twist(self):
        rng = random.Random(2)
        for _ in range(30):
            a = ik.normalize(np.array([rng.uniform(-1, 1) for _ in range(3)]))
            b = ik.normalize(np.array([rng.uniform(-1, 1) for _ in range(3)]))
            np.testing.assert_allclose(ik.qrot(ik.quat_between(a, b), a), b, atol=1e-9)
            q = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            np.testing.assert_allclose(ik.qcanon(ik.quat_from_rotvec(ik.quat_to_rotvec(q))), ik.qcanon(q), atol=1e-9)
            np.testing.assert_allclose(ik.qcanon(ik.qslerp(ik.qidentity(), q, 1.0)), ik.qcanon(q), atol=1e-9)
            np.testing.assert_allclose(ik.qcanon(ik.qslerp(ik.qidentity(), q, 0.0)), ik.qidentity(), atol=1e-9)
            swing, twist = ik.swing_twist(q, a)
            np.testing.assert_allclose(ik.qcanon(ik.qmul(swing, twist)), ik.qcanon(q), atol=1e-9)
            self.assertAlmostEqual(abs(float(np.dot(ik.qrot(twist, a), a))), 1.0, places=9)
        self.assertAlmostEqual(ik.quat_angle(ik.qslerp(ik.qidentity(), ik.quat_axis_angle((0, 0, 1), 0.5), 0.5)), 0.25, places=9)

    def test_actor_frame_euler_conventions(self):
        up, fwd = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
        self.assertGreater(ik.qrot(ik.euler_deg_to_quat(pitch=20), up)[1], 0.3)   # forward lean
        self.assertLess(ik.qrot(ik.euler_deg_to_quat(pitch=20), fwd)[2], -0.3)    # look down
        self.assertLess(ik.qrot(ik.euler_deg_to_quat(yaw=30), fwd)[0], -0.4)      # turn to actor's left (-X)
        self.assertGreater(ik.qrot(ik.euler_deg_to_quat(roll=30), up)[0], 0.4)    # tilt to the right (+X)

    def test_normalized_to_basis_is_independent_of_bone_roll(self):
        """Simulate Blender's pose composition for a 2-bone chain with arbitrary rest rolls: the
        world delta of the child must equal Q_parent * q_child whatever the rest orientations."""
        rng = random.Random(3)
        for _ in range(25):
            K = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            rest_p = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            rest_c = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            q_p = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            q_c = ik.qnormalize([rng.uniform(-1, 1) for _ in range(4)])
            B_p = ik.normalized_to_basis(q_p, K, rest_p)
            B_c = ik.normalized_to_basis(q_c, K, rest_c)
            W_p = ik.qmul(rest_p, B_p)                                   # root bone: W = Rest B
            W_c = ik.qmul(ik.qmul(W_p, ik.qconj(rest_p)), ik.qmul(rest_c, B_c))
            delta_arm = ik.qmul(W_c, ik.qconj(rest_c))                  # armature-space delta
            delta_actor = ik.qmul(ik.qmul(ik.qconj(K), delta_arm), K)
            np.testing.assert_allclose(ik.qcanon(delta_actor), ik.qcanon(ik.qmul(q_p, q_c)), atol=1e-9)


class TwoBoneIKTests(unittest.TestCase):
    def test_reachable_targets_within_1mm(self):
        rng = random.Random(4)
        for _ in range(200):
            root = np.array([rng.uniform(-1, 1) for _ in range(3)])
            l1, l2 = rng.uniform(0.2, 0.4), rng.uniform(0.2, 0.4)
            d = ik.normalize(np.array([rng.uniform(-1, 1) for _ in range(3)]))
            dist = rng.uniform(abs(l1 - l2) + 0.02, (l1 + l2) * 0.98)
            target = root + d * dist
            pole = root + np.array([rng.uniform(-1, 1) for _ in range(3)])
            mid, end, reached = ik.solve_two_bone(root, l1, l2, target, pole)
            self.assertTrue(reached)
            self.assertLess(np.linalg.norm(end - target), 1e-3)
            self.assertAlmostEqual(np.linalg.norm(mid - root), l1, places=9)
            self.assertAlmostEqual(np.linalg.norm(end - mid), l2, places=9)
            # mid joint bends toward the pole side
            u = ik.normalize(target - root)
            pv = ik.project_perp(pole - root, u)
            if np.linalg.norm(pv) > 1e-3:
                self.assertGreaterEqual(float(np.dot(mid - root, pv)), -1e-9)

    def test_unreachable_targets_clamp(self):
        root, l1, l2 = np.zeros(3), 0.3, 0.25
        target = np.array([0, 2.0, 0.5])
        mid, end, reached = ik.solve_two_bone(root, l1, l2, target, (0, 0, -1))
        self.assertFalse(reached)
        self.assertLessEqual(np.linalg.norm(end - root), l1 + l2 + 1e-9)
        np.testing.assert_allclose(ik.normalize(end - root), ik.normalize(target), atol=1e-9)
        # too close: clamps to |l1-l2|
        mid, end, reached = ik.solve_two_bone(root, l1, l2, np.array([0, 0.01, 0]), (0, 0, -1))
        self.assertFalse(reached)
        self.assertGreaterEqual(np.linalg.norm(end - root), abs(l1 - l2) - 1e-6)

    def test_rotation_form_reaches_target(self):
        rng = random.Random(5)
        for _ in range(100):
            root = np.zeros(3)
            mid = np.array([0.3, 0, 0])
            end = mid + 0.28 * ik.normalize(np.array([1, rng.uniform(0, .5), 0]))
            l1, l2 = 0.3, np.linalg.norm(end - mid)
            d = ik.normalize(np.array([rng.uniform(-1, 1) for _ in range(3)]))
            target = root + d * rng.uniform(abs(l1 - l2) + 0.05, (l1 + l2) * 0.97)
            qu, ql = ik.two_bone_ik(root, mid, end, target, root + np.array([0, -1, -1]))
            new_mid = root + ik.qrot(qu, mid - root)
            new_end = new_mid + ik.qrot(qu, ik.qrot(ql, end - mid))
            self.assertLess(np.linalg.norm(new_end - target), 1e-3)


class SpringTests(unittest.TestCase):
    def test_spring_starts_at_rest_converges_and_overshoots(self):
        knots = [(0.0, 0.0), (0.2, 1.0)]
        w = 2 * math.pi * 2.0
        self.assertAlmostEqual(ik.spring_filter_pwl(knots, 0.0, w, 0.5), 0.0, places=9)
        self.assertAlmostEqual(ik.spring_filter_pwl(knots, 10.0, w, 0.5), 1.0, places=6)
        peak = max(ik.spring_filter_pwl(knots, t / 100, w, 0.5) for t in range(0, 200))
        self.assertGreater(peak, 1.01)
        peak_crit = max(ik.spring_filter_pwl(knots, t / 100, w, 0.98) for t in range(0, 300))
        self.assertLess(peak_crit, 1.01)


class ControllerTests(unittest.TestCase):
    def test_every_registry_gesture_is_implemented(self):
        vocab = json.loads((ENGINE / "registry/vocab/gestures.json").read_text(encoding="utf-8"))
        impl = implemented_gestures()
        for name, g in vocab["gestures"].items():
            self.assertIn(name, impl, name)
            for alias in g.get("aliases", []):
                self.assertIn(alias, impl, alias)
        required = ["lean_in", "point", "point_monitor", "shrug", "arms_up", "facepalm", "slam_desk",
                    "hand_on_desk", "grab_dial", "grab_prop", "count_fingers", "steeple", "cross_arms",
                    "hands_on_hips", "open_palms", "nod", "head_shake", "recoil", "laugh"]
        for name in required:
            self.assertIn(name, impl, name)

    def test_each_gesture_evaluates_on_both_sides(self):
        lib = load_gesture_library()
        perf = []
        t = 1.0
        for name in sorted(lib["gestures"]):
            for side in ("right", "left"):
                perf.append({"actor": "a0", "gesture": name, "time": t, "hold": 0.6, "intensity": 0.8, "side": side})
                t += 2.5
        c = make_controller({"duration": t + 2, "performance": perf}, n=1)
        self.assertEqual([w for w in c.warnings if w["code"] == "W_STAGE_UNKNOWN_GESTURE"], [])
        for cue in c.cues["a0"]:
            out = c.evaluate(cue.t_peak + 0.1)["a0"]
            for q in out["bones"].values():
                self.assertTrue(np.all(np.isfinite(q)))
                self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=6)

    def test_evaluate_is_deterministic_and_order_independent(self):
        doc = {"duration": 12, "lines": [{"speaker": "a0", "start": 0.5, "duration": 4.0, "look_at": "camera"},
                                         {"speaker": "a1", "start": 5.0, "duration": 3.0, "look_at": "a0"}],
               "performance": [{"actor": "a0", "gesture": "point", "time": 1.0, "hold": 0.8, "target": "monitor"},
                               {"actor": "a1", "gesture": "shrug", "time": 6.0, "hold": 0.6, "intensity": 1.0}]}
        times = [0.0, 0.7, 1.2, 3.3, 5.5, 6.25, 9.9]
        c1 = make_controller(doc, seed=11)
        fwd = [c1.evaluate(t) for t in times]
        rev = [c1.evaluate(t) for t in reversed(times)][::-1]
        self.assertEqual(fwd, rev)
        c2 = make_controller(doc, seed=11)
        self.assertEqual(fwd, [c2.evaluate(t) for t in times])
        c3 = make_controller(doc, seed=12)
        self.assertNotEqual(fwd[3], c3.evaluate(times[3]))

    def test_layer_weights_in_unit_range(self):
        doc = {"duration": 10, "lines": [{"speaker": "a0", "start": 0.2, "duration": 3.0}],
               "performance": [{"actor": "a0", "gesture": "slam_desk", "time": 1.0, "hold": 0.4, "intensity": 1.0},
                               {"actor": "a1", "gesture": "wave", "time": 2.0, "hold": 1.0, "intensity": 0.3}]}
        c = make_controller(doc)
        for k in range(0, 200):
            t = k * 0.05
            for aid in ("a0", "a1"):
                for name, w in c.layer_weights(aid, t).items():
                    self.assertGreaterEqual(w, 0.0, name)
                    self.assertLessEqual(w, 1.0, name)
                out = c.evaluate(t)[aid]
                self.assertGreaterEqual(out["blink"], 0.0)
                self.assertLessEqual(out["blink"], 1.0)
                for v in out["expressions"].values():
                    self.assertTrue(0.0 <= v <= 1.0)

    def test_blink_timing_is_seeded_and_spaced(self):
        b = load_rules()["blink"]
        c1, c2, c3 = make_controller(seed=5), make_controller(seed=5), make_controller(seed=6)
        self.assertEqual(c1.blinks, c2.blinks)
        self.assertNotEqual(c1.blinks["a0"], c3.blinks["a0"])
        self.assertNotEqual(c1.blinks["a0"], c1.blinks["a1"])  # per-actor seeds
        times = c1.blinks["a0"]
        self.assertGreater(len(times), 3)
        gaps = np.diff(times)
        self.assertTrue(np.all(gaps >= b["min_gap_s"] - 1e-9))
        self.assertLessEqual(max(gaps), b["interval_s"][1] + 1e-9)
        t0 = times[0]
        self.assertAlmostEqual(c1.blink_weight("a0", t0 + b["close_s"] + 0.01), 1.0)
        self.assertEqual(c1.blink_weight("a0", t0 - 0.05), 0.0)

    def test_large_gaze_shift_triggers_blink(self):
        doc = {"duration": 10, "gaze": [{"actor": "a0", "target": "camera", "time": 0.0},
                                        {"actor": "a0", "target": "monitor", "time": 4.0}]}
        c = make_controller(doc, seed=1)
        self.assertTrue(any(abs(t - 4.02) < 1e-6 for t in c.blinks["a0"]))

    def test_gaze_turns_head_toward_target_and_respects_limits(self):
        g = load_rules()["gaze"]
        for tgt, sign in (("left", 1), ("right", -1)):
            doc = {"duration": 10, "gaze": [{"actor": "a0", "target": tgt, "time": 0.0}]}
            c = make_controller(doc, n=1, rules=QUIET, targets={"left": [-6, 2, 1.6], "right": [6, 2, 1.6]})
            r, p, (Q, pos) = fk(c, "a0", 3.0)
            head_fwd = ik.qrot(Q["head"], [0, 1, 0])
            yaw = math.degrees(math.atan2(-head_fwd[0], head_fwd[1]))
            self.assertGreater(sign * yaw, 30)
            self.assertLessEqual(abs(math.degrees(p["eyes"]["yaw"])), g["eye_yaw_limit"] + 1e-6)
        # a target straight behind: every link stays within its limit
        doc = {"duration": 10, "gaze": [{"actor": "a0", "target": "behind", "time": 0.0}]}
        c = make_controller(doc, n=1, rules=QUIET, targets={"behind": [0.3, -6, 5.0]})
        for t in (0.1, 0.5, 1.0, 3.0):
            out = c.evaluate(t)["a0"]
            self.assertLessEqual(abs(math.degrees(out["eyes"]["yaw"])), g["eye_yaw_limit"] + 1e-6)
            self.assertLessEqual(abs(math.degrees(out["eyes"]["pitch"])), g["eye_pitch_limit"] + 1e-6)
            for link in ("neck", "head"):
                ang = math.degrees(ik.quat_angle(out["bones"][link]))
                lim = math.hypot(g["yaw_limits"][link], g["pitch_limits"][link]) * (1 + load_rules()["max_overshoot"])
                self.assertLess(ang, lim + 6.0, link)  # + base stance / idle / talking margin

    def test_rest_stance_is_relaxed_symmetric_and_elbows_bend_correctly(self):
        c = make_controller(n=1, rules=QUIET)
        r, p, (Q, pos) = fk(c, "a0", 0.0)
        for s in ("left", "right"):
            hand, elbow, sh = pos[s + "Hand"], pos[s + "LowerArm"], pos[s + "UpperArm"]
            self.assertLess(hand[2], r.J["hips"][2] + 0.05)          # hands down near the thighs
            self.assertGreater(hand[2], r.J["hips"][2] - 0.35)
            self.assertLess(abs(hand[0]), 0.45)                      # not T-pose
            self.assertGreater(abs(hand[0]), abs(r.J[s + "UpperLeg"][0]))  # outside the thigh
            # elbow bends: wrist forward of the shoulder-elbow line, elbow behind the shoulder-wrist line
            self.assertGreater(hand[1] - elbow[1], 0.0)
            u = ik.normalize(hand - sh)
            self.assertLess(ik.project_perp(elbow - sh, u)[1], 0.0)
        np.testing.assert_allclose(pos["leftHand"] * [-1, 1, 1], pos["rightHand"], atol=2e-3)
        np.testing.assert_allclose(pos["leftLowerArm"] * [-1, 1, 1], pos["rightLowerArm"], atol=2e-3)

    def test_point_monitor_reaches_toward_target(self):
        mon = np.array([-3.0, -2.3, 1.9])
        doc = {"duration": 6, "performance": [{"actor": "a0", "gesture": "point_monitor", "time": 1.0, "hold": 1.5}]}
        c = make_controller(doc, n=1, rules=QUIET)
        r, p, (Q, pos) = fk(c, "a0", 1.8)
        sh, hand = pos["leftUpperArm"], pos["leftHand"]          # auto side: monitor is on the left
        to_t = ik.normalize(r.to_actor(mon) - sh)
        arm = ik.normalize(hand - sh)
        self.assertGreater(float(np.dot(arm, to_t)), 0.6)
        ext = np.linalg.norm(hand - sh) / (r.arm["left"]["l1"] + r.arm["left"]["l2"])
        self.assertGreater(ext, 0.85)                            # extended, slight bend
        self.assertLess(pos["rightHand"][2], r.J["hips"][2] + 0.1)  # other arm stays relaxed

    def test_contact_ik_hits_desk(self):
        doc = {"duration": 6, "performance": [{"actor": "a0", "gesture": "hands_on_desk", "time": 1.0, "hold": 2.0}]}
        actors = [{"id": "a0", "mark": {"position": [0, 0, 0], "facing_deg": 0, "seat": "stand"},
                   "skeleton": tpose_skeleton(), "desk": {"top_z": 0.95, "near_dist": 0.2}}]
        c = PerformanceController(actors, doc, targets={"camera": [0, 6, 1.6]}, rules=QUIET)
        r = c.rigs[0]
        out = c.evaluate(2.5)["a0"]
        Q, pos = r.fk({b: np.array(v) for b, v in out["bones"].items()}, out["root"]["offset"], out["root"]["yaw_deg"])
        for s in ("left", "right"):
            palm_dir = ik.qrot(Q[s + "Hand"], r.arm[s]["n0"])
            self.assertLess(palm_dir[2], -0.8)                    # palm faces the desk
            self.assertLess(abs(pos[s + "Hand"][2] - 0.95), 0.06)  # wrist just above the top
            self.assertGreater(pos[s + "Hand"][1], 0.2)            # on the desk, not in front of it

    def test_facing_rotates_with_mark(self):
        """An actor at facing 90 gives the same local rotations as at facing 0."""
        doc = {"duration": 5, "performance": [{"actor": "a0", "gesture": "shrug", "time": 1.0}]}
        sk0 = tpose_skeleton()
        f = math.radians(90)
        R = np.array([[math.cos(f), -math.sin(f), 0], [math.sin(f), math.cos(f), 0], [0, 0, 1]])
        sk90 = {b: {"head": list(R @ np.array(d["head"])), "tail": list(R @ np.array(d["tail"])), "length": .05}
                for b, d in sk0.items()}
        mk = lambda sk, fd: PerformanceController(
            [{"id": "a0", "mark": {"position": [0, 0, 0], "facing_deg": fd}, "skeleton": sk}], doc,
            targets={"camera": list(R @ np.array([0, 6, 1.6])) if fd else [0, 6, 1.6]}, rules=QUIET)
        a, b = mk(sk0, 0).evaluate(1.5)["a0"], mk(sk90, 90).evaluate(1.5)["a0"]
        for bone in ("rightUpperArm", "leftLowerArm", "head", "chest"):
            np.testing.assert_allclose(a["bones"][bone], b["bones"][bone], atol=1e-6)

    def test_unknown_gesture_warns_and_is_skipped(self):
        doc = {"duration": 5, "performance": [{"actor": "a0", "gesture": "moonwalk", "time": 1.0}]}
        c = make_controller(doc)
        self.assertEqual(c.warnings[0]["code"], "W_STAGE_UNKNOWN_GESTURE")
        self.assertEqual(c.cues["a0"], [])

    def test_speaker_beats_and_listener_reactions(self):
        doc = {"duration": 8, "lines": [{"speaker": "a0", "start": 0.5, "duration": 5.0, "look_at": "camera"}]}
        c = make_controller(doc, seed=2)
        self.assertGreaterEqual(len(c.beats["a0"]), 3)
        self.assertEqual(c.beats["a1"], [])
        self.assertEqual(len(c.reactions["a1"]), 1)
        # listener looks at the speaker
        self.assertEqual(c.gaze["a1"]["target_at"](2.0), "a0")

    def test_no_show_names_in_stage_data(self):
        banned = ("ada", "bo reed", "cy marsh", "demo_show", "demo_sports")
        for p in (ENGINE / "stage").glob("**/*"):
            if p.suffix in (".py", ".json") and p.name in ("controller.py", "performer_rig.py", "performer_plan.py",
                                                            "performer_limbs.py", "ik.py", "bpy_actor.py",
                                                            "gestures.json", "performance_rules.json"):
                text = p.read_text(encoding="utf-8").lower()
                for word in banned:
                    self.assertIsNone(re.search(rf"{word}", text), f"{p.name}: {word!r}")


if __name__ == "__main__":
    unittest.main()
