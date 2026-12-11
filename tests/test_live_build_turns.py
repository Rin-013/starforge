# SPDX-License-Identifier: Apache-2.0
"""tools/build_turns.py: a turn on the spot is measured over the frames the walker plays, and refused where it acts."""
import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from test_live_clipwalk import clips  # noqa: F401  (a fixture)

from starforge_core.schema import quat_mul

spec = importlib.util.spec_from_file_location("build_turns", Path(__file__).resolve().parents[1] / "tools" / "build_turns.py")
build_turns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_turns)


def test_a_turn_is_measured_as_played_and_refused_where_her_trunk_bows(her_rig, clips):
    turn = clips["turn_left"]  # the coded gait's quarter turn to her left, stepping round on both feet
    numbers = build_turns.measured(turn, her_rig)
    assert abs(numbers["turn"] - 90.0) < 6.0 and numbers["both_lift"] and numbers["arms_calm"], numbers
    assert "trunk" not in build_turns.refused(numbers), numbers
    spine = turn.bones.index("spine")
    bow = np.array([math.sin(math.radians(20.0)), 0.0, 0.0, math.cos(math.radians(20.0))], dtype=turn.quats.dtype)
    quats = turn.quats.copy()
    quats[:, spine] = quat_mul(bow, quats[:, spine])  # her trunk bowed 40 degrees forward all through
    assert "trunk" in build_turns.refused(build_turns.measured(replace(turn, quats=quats), her_rig))


def test_a_turn_with_both_feet_off_the_floor_is_refused_as_a_hop(her_rig, clips):
    turn = clips["turn_left"]
    assert "hops" not in build_turns.refused(build_turns.measured(turn, her_rig))
    planted = turn.planted.copy()
    lifts = np.flatnonzero(~planted[:, 0])
    planted[lifts[len(lifts) // 2]] = False  # one frame halfway through her first swing with the other foot up too
    assert "hops" in build_turns.refused(build_turns.measured(replace(turn, planted=planted), her_rig))
