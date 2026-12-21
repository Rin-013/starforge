# SPDX-License-Identifier: Apache-2.0
"""Hermetic unit tests for the continuity and flicker gates."""
from __future__ import annotations

import math
import unittest

import numpy as np

from starforge.stage.continuity_qa import analyze_pose_frames, analyze_segment_seam, quat_swing_twist_deg
from starforge.stage.flicker_qa import analyze_luma_frames_gated, build_static_mask


def _q_axis(axis: tuple[float, float, float], deg: float) -> list[float]:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    r = math.radians(deg) * 0.5
    s = math.sin(r)
    return [math.cos(r), float(ax[0] * s), float(ax[1] * s), float(ax[2] * s)]


class TestContinuityQAGate(unittest.TestCase):
    def test_swing_twist_separates_upper_arm_twist_from_swing(self) -> None:
        q0 = [1.0, 0.0, 0.0, 0.0]
        # Pure 30-deg twist around rightUpperArm longitudinal axis (+X)
        q_tw = _q_axis((1.0, 0.0, 0.0), 30.0)
        tot, sw, tw, flipped = quat_swing_twist_deg(q0, q_tw, axis=(1.0, 0.0, 0.0))
        self.assertFalse(flipped)
        self.assertAlmostEqual(tot, 30.0, delta=0.1)
        self.assertAlmostEqual(tw, 30.0, delta=0.1)
        self.assertAlmostEqual(sw, 0.0, delta=0.1)

        # Pure 20-deg swing around +Z (perpendicular to +X)
        q_sw = _q_axis((0.0, 0.0, 1.0), 20.0)
        tot2, sw2, tw2, _ = quat_swing_twist_deg(q0, q_sw, axis=(1.0, 0.0, 0.0))
        self.assertAlmostEqual(tot2, 20.0, delta=0.1)
        self.assertAlmostEqual(sw2, 20.0, delta=0.1)
        self.assertAlmostEqual(tw2, 0.0, delta=0.1)

    def test_flags_upper_arm_twist_above_15_deg_and_treats_sign_flip_as_info(self) -> None:
        q0 = [1.0, 0.0, 0.0, 0.0]
        q_tw = _q_axis((1.0, 0.0, 0.0), 24.0)  # 24 deg/frame twist (> 15 deg limit)
        q_flip = [-v for v in q_tw]
        frames = [
            {"ada": {"root": {"offset": [0.0, 0.0, 0.0]}, "bones": {"rightUpperArm": q0}}},
            {"ada": {"root": {"offset": [0.0, 0.0, 0.0]}, "bones": {"rightUpperArm": q_tw}}},
            {"ada": {"root": {"offset": [0.0, 0.0, 0.0]}, "bones": {"rightUpperArm": q_flip}}},
        ]
        res = analyze_pose_frames(frames, fps=30.0, max_upper_arm_twist_deg=15.0)
        self.assertEqual(res["upper_arm_twist_pop_count"], 1)
        self.assertAlmostEqual(res["max_upper_arm_twist_deg"], 24.0, delta=0.1)
        self.assertEqual(res["quat_sign_flips_info"], 1)

    def test_segment_seam_tags_transition_and_shots(self) -> None:
        end_p = {"cy": {"root": {"offset": [0.0, 0.0, 0.0]}, "bones": {"head": _q_axis((0, 0, 1), 18.0)}}}
        start_p = {"cy": {"root": {"offset": [0.0, 0.0, 0.0]}, "bones": {"head": _q_axis((0, 0, 1), 0.0)}}}
        seam = analyze_segment_seam(end_p, start_p, from_shot="cu_cy", to_shot="ext_wide", transition="segment_cut")
        self.assertEqual(seam["from_shot"], "cu_cy")
        self.assertEqual(seam["to_shot"], "ext_wide")
        self.assertEqual(seam["transition"], "segment_cut")
        self.assertAlmostEqual(seam["max_seam_deg"], 18.0, delta=0.1)


class TestFlickerQAGate(unittest.TestCase):
    def test_mixed_cut_frame_caught_and_clean_cut_passes(self) -> None:
        # Clean cut at frame 3: f0..2 = 30, f3..5 = 110 -> cut_to_next_luma = 0.0
        clean = {i: np.full((32, 32), 30.0 if i < 3 else 110.0, dtype=np.float32) for i in range(6)}
        r_clean = analyze_luma_frames_gated(clean, cut_frames={3}, max_cut_next_diff=3.0)
        self.assertEqual(r_clean["mixed_cut_count"], 0)
        self.assertTrue(r_clean["gate"]["pass"])

        # Motion-blurred mixed cut at frame 3: f3 = 0.5*(30+110) = 70 -> cut_to_next_luma = 40.0 > 3.0
        mixed = dict(clean)
        mixed[3] = np.full((32, 32), 70.0, dtype=np.float32)
        r_mixed = analyze_luma_frames_gated(mixed, cut_frames={3}, max_cut_next_diff=3.0)
        self.assertEqual(r_mixed["mixed_cut_count"], 1)
        self.assertFalse(r_mixed["gate"]["pass"])
        self.assertAlmostEqual(r_mixed["mixed_cut_frames"][0]["cut_to_next_luma"], 40.0, delta=0.1)

    def test_subjects_2d_mask_excludes_presenter_motion_from_static_set_flicker(self) -> None:
        # Static background is constant (40.0), while presenter head/hands box oscillates wildly (+80/-80)
        frames = {}
        subj_map = {}
        for i in range(8):
            arr = np.full((64, 64), 40.0, dtype=np.float32)
            # Presenter occupies center box [0.35..0.65, 0.2..0.7]
            arr[12:48, 22:42] = 120.0 if (i % 2 == 0) else 20.0
            frames[i] = arr
            subj_map[i] = [{"id": "ada", "box": [0.35, 0.20, 0.65, 0.55]}]

        # Verify mask clears presenter region
        m = build_static_mask(64, 64, subj_map[0])
        self.assertFalse(bool(m[30, 32]))
        self.assertTrue(bool(m[2, 2]))

        res = analyze_luma_frames_gated(frames, subjects_by_frame=subj_map, max_static_p95_norm=0.06)
        self.assertAlmostEqual(res["static_p95_luma"], 0.0, places=3)
        self.assertTrue(res["gate"]["pass"])


if __name__ == "__main__":
    unittest.main()
