"""Cost-based lane split (``starforge.jobs.split``): a pure plan, heaviest segments first, slowest lane minimal.

The default rates are measured render costs (lane 0 1.142 s/frame, lane 1 2.134 s/frame). Nothing is
launched; CPU only.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from starforge.jobs import split as S  # noqa: E402

# studio frames per segment (prep.json studio_frames)
SEGMENTS = {"seg1_open": 271, "seg3_desk": 862, "seg4_clip": 370, "seg5_replay": 2058,
       "seg6_panel": 1719, "seg7_score": 720, "seg8_rankings": 664}


class SplitLanes(unittest.TestCase):
    def test_a_long_episode_is_balanced_near_the_ideal(self):
        plan = S.split_lanes(SEGMENTS)
        self.assertEqual(plan["method"], "exact")
        self.assertEqual(sorted(plan["assignment"]), sorted(SEGMENTS))
        total = sum(SEGMENTS.values())
        ideal = total / (1 / 1.142 + 1 / 2.134)            # perfectly divisible work
        self.assertLess(plan["makespan_s"], ideal + 0.5 * 271 * 2.134)
        self.assertLessEqual(plan["makespan_s"], plan["greedy_makespan_s"])
        for ln, v in plan["lanes"].items():
            fr = [SEGMENTS[n] for n in v["segments"]]
            self.assertEqual(fr, sorted(fr, reverse=True))   # heaviest first within a lane
            self.assertAlmostEqual(v["seconds"], sum(SEGMENTS[n] * plan["rates"][ln] for n in v["segments"]), delta=0.2)
        self.assertEqual(plan["makespan_s"], max(v["seconds"] for v in plan["lanes"].values()))

    def test_exact_beats_or_ties_greedy_and_greedy_is_heaviest_first(self):
        plan = S.split_lanes({"a": 10, "b": 10, "c": 10}, {"0": 1.0, "1": 1.0})
        self.assertEqual(plan["makespan_s"], 20.0)
        big = {f"s{i:02d}": 100 + i for i in range(30)}                       # too many for the exhaustive search
        g = S.split_lanes(big, exact_limit=1000)
        self.assertEqual(g["method"], "greedy")
        self.assertEqual(g["makespan_s"], g["greedy_makespan_s"])
        self.assertEqual(len(g["assignment"]), 30)

    def test_pin_overhead_and_single_segment(self):
        plan = S.split_lanes(SEGMENTS, pin={"seg5_replay": "1"}, overhead_s=30)
        self.assertEqual(plan["assignment"]["seg5_replay"], "1")
        self.assertTrue(next(r for r in plan["segments"] if r["segment"] == "seg5_replay")["pinned"])
        self.assertAlmostEqual(next(r for r in plan["segments"] if r["segment"] == "seg5_replay")["seconds"],
                               2058 * 2.134 + 30, delta=0.1)
        one = S.split_lanes({"seg4_clip": 370})
        self.assertEqual(one["assignment"], {"seg4_clip": "0"})              # the fast lane
        self.assertEqual(one["lanes"]["1"]["segments"], [])

    def test_bad_input(self):
        for bad in ({"a": -1}, {"a": 1.5}, {"": 3}, [("a", 1), ("a", 2)]):
            with self.assertRaises(ValueError):
                S.split_lanes(bad)
        with self.assertRaises(ValueError):
            S.split_lanes({"a": 1}, {"0": 0.0})
        with self.assertRaises(ValueError):
            S.split_lanes({"a": 1}, pin={"a": "7"})
        with self.assertRaises(ValueError):
            S.split_lanes({"a": 1}, pin={"b": "0"})

    def test_studio_frames_and_run_folder(self):
        self.assertEqual(S.studio_frames({"studio_frames": 370, "duration": 61.664, "fps": 30}), 370)
        prep = {"duration": 61.664, "fps": 30, "fullscreen_windows": [[5.798, 55.106]]}
        self.assertEqual(S.studio_frames(prep), 370)                        
        with tempfile.TemporaryDirectory() as td:
            for seg, p in (("seg4_clip", prep), ("seg1_open", {"duration": 9.0, "fps": 30})):
                (Path(td) / "lane0" / seg).mkdir(parents=True)
                (Path(td) / "lane0" / seg / "prep.json").write_text(json.dumps(p), encoding="utf-8")
            self.assertEqual(S.segments_from_run(td), {"seg1_open": 270, "seg4_clip": 370})
            self.assertEqual(S.segments_from_run(td, only=["seg4_clip"]), {"seg4_clip": 370})

    def test_cli_prints_a_plan_and_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(S.main(["a=100", "b=50", "--rate", "0=1", "--rate", "1=2"]), 0)
        self.assertIn("nothing launched", out.getvalue())
        self.assertIn("--segments a", out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.main(["a=100", "b=50", "--json"])
        self.assertEqual(json.loads(out.getvalue())["schema"], S.SCHEMA)
        with self.assertRaises(SystemExit):
            S.main(["a=x"])

    def test_cli_one_rate_keeps_the_other_lane(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.main(["a=100", "b=50", "--rate", "1=2.5", "--json"])
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["rates"], {"0": S.DEFAULT_RATES["0"], "1": 2.5})
        self.assertEqual(sorted(plan["lanes"]), ["0", "1"])


if __name__ == "__main__":
    unittest.main()
