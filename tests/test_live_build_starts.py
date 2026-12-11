# SPDX-License-Identifier: Apache-2.0
"""tools/build_starts.py: a start's arms are taken from the walk set's takes, where their legs move alike."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
from test_live_clipwalk import clips  # noqa: F401  (a fixture)

from starforge_core.schema import quat_mul

spec = importlib.util.spec_from_file_location("build_starts", Path(__file__).resolve().parents[1] / "tools" / "build_starts.py")
build_starts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_starts)


def test_a_start_takes_the_arms_of_the_take_whose_legs_move_alike_and_keeps_all_else(her_rig, clips):
    walk, idle = clips["walk"], clips["idle_1"]
    arms = [walk.bones.index(b) for b in build_starts.ARMS]
    stiff = walk.quats.copy()  # its arms held out: each arm bone turned 40 degrees about its own front
    stiff[:, arms] = quat_mul(np.array([0.0, np.sin(np.radians(20.0)), 0.0, np.cos(np.radians(20.0))], dtype=stiff.dtype),
                              stiff[:, arms])
    out = build_starts.calm_arms(replace(walk, quats=stiff), [idle, walk], her_rig)
    rest = [i for i in range(len(walk.bones)) if i not in arms]
    assert np.array_equal(out.quats[:, rest], stiff[:, rest]) and np.array_equal(out.root, walk.root)
    # the walk's own arms come back (smoothed over a few frames), not the standing take's
    dot = np.abs(np.sum(out.quats[:, arms] * walk.quats[:, arms], axis=-1))
    angle = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
    assert np.percentile(angle, 95) < 3.0, np.percentile(angle, 95)
