"""Stage v2 review fixes (pure, no bpy): arm hinge continuity, forearm blending, self-aimed cues, finger
counting, desk reach on a riser."""

import math
import unittest

import numpy as np

from starforge.stage import ik
from starforge.stage.controller import PerformanceController

from test_stage_controller import make_controller, tpose_skeleton


def _angle_deg(q0, q1) -> float:
    return 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q0, q1))))))


class ArmHingeContinuityTests(unittest.TestCase):
    def test_backward_bend_never_flips_the_upper_arm(self):
        """A forearm bending against the preferred elbow direction used to keep the preferred hinge below
        hinge_blend_deg and jump to the bend's own hinge above it: a 180-degree upper-arm (and palm) flip
        between two frames. The hinge now turns continuously with the bend."""
        c = make_controller()
        a = c.by_id["a0"].arm["right"]
        hb = c.rules["arm"]["hinge_blend_deg"]
        d1 = np.array([0.0, 0.0, -1.0])
        # sweep a backward bend (forearm toward -Y, behind the body) through the blend threshold
        prev, worst = None, 0.0
        for k in range(0, 121):
            bend = math.radians(hb * 2.0 * k / 120)
            d2 = np.array([0.0, -math.sin(bend), -math.cos(bend)])
            Qu, _ = c._upper_lower(a, d1, d2)
            if prev is not None:
                worst = max(worst, _angle_deg(prev, Qu))
            prev = Qu
        # 120 steps over 2 * hinge_blend_deg of bend: a continuous turn moves a few degrees per step
        self.assertLess(worst, 20.0)

    def test_hand_to_face_does_not_swing_the_forearm_through_the_body(self):
        c = make_controller({"duration": 6.0, "lines": [{"id": "L1", "speaker": "a0", "start": 1.0,
                                                          "duration": 3.0, "gesture": "facepalm"}]}, n=1)
        prev, worst = None, 0.0
        for f in range(0, 6 * 24):
            p = c.evaluate(f / 24)["a0"]["bones"]
            if prev is not None:
                for b in ("rightUpperArm", "rightLowerArm"):
                    worst = max(worst, _angle_deg(prev[b], p[b]))
            prev = p
        self.assertLess(worst, 45.0)


class CueTargetTests(unittest.TestCase):
    def test_a_cue_aimed_at_its_own_actor_uses_the_default_target(self):
        doc = {"duration": 6.0, "lines": [{"id": "L1", "speaker": "a0", "start": 1.0, "duration": 2.0,
                                           "gesture": "point", "look_at": "a0"}]}
        c = make_controller(doc)
        cue = next(cu for cu in c.cues["a0"] if cu.name == "point")
        self.assertNotEqual(str(cue.target).lower(), "a0")
        # pointing at another presenter still works
        doc["lines"][0]["look_at"] = "a1"
        c = make_controller(doc)
        self.assertEqual(next(cu for cu in c.cues["a0"] if cu.name == "point").target, "a1")


class FingerCountTests(unittest.TestCase):
    def test_counting_flicks_rather_than_snaps(self):
        doc = {"duration": 6.0, "performance": [{"actor": "a0", "gesture": "count_fingers", "time": 1.0,
                                                 "hold": 2.5, "count": 3}]}
        c = make_controller(doc, n=1)
        prev, worst = None, 0.0
        for f in range(0, 6 * 24):
            p = c.evaluate(f / 24)["a0"]["bones"]
            if prev is not None:
                for b, q in p.items():
                    if b.endswith(("Proximal", "Intermediate", "Distal")) and b in prev:
                        worst = max(worst, _angle_deg(prev[b], q))
            prev = p
        self.assertLess(worst, 75.0)


class DeskOnRiserTests(unittest.TestCase):
    def test_desk_height_is_judged_in_the_actor_frame(self):
        """A presenter on a 0.4 m riser at a 1.05 m desk has the desk top 0.65 m above their feet: usable
        (the height used to be measured from the riser twice)."""
        z = 0.4
        sk = tpose_skeleton(0.0)
        for d in sk.values():
            d["head"][2] += z
            d["tail"][2] += z
        actor = {"id": "a0", "mark": {"position": [0.0, 0.0, z], "facing_deg": 0.0, "seat": "desk"},
                 "skeleton": sk, "desk": {"top_z": 1.05, "near_dist": 0.3}}
        c = PerformanceController([actor], {"duration": 4.0}, targets={"camera": [0, 6, 1.6]})
        r = c.by_id["a0"]
        self.assertAlmostEqual(r.desk["top_z"], 0.65, places=6)
        self.assertTrue(r.desk["usable"])


if __name__ == "__main__":
    unittest.main()
