"""The stage renderer's speed work must not change what it computes. Pure Python: no Blender needed."""
import importlib
import sys
from unittest import mock

import numpy as np

from starforge.stage import ik


def test_a_font_does_not_outlive_the_file_reset_between_two_jobs(monkeypatch):
    with mock.patch.dict(sys.modules, {n: mock.MagicMock() for n in ("bpy", "bmesh", "mathutils")}):
        bpy_set = importlib.import_module("starforge.stage.bpy_set")
        monkeypatch.setattr(bpy_set, "_font_candidates", lambda: {"sans": [bpy_set.Path(__file__)]})
        first_file, second_file = object(), object()      # what Blender holds before and after the file reset
        bpy_set.bpy.data.fonts.load.side_effect = [first_file, second_file]
        assert bpy_set.load_font("sans") is first_file
        assert bpy_set.load_font("sans") is second_file


def test_the_written_out_cross_and_rotation_match_numpy_to_the_last_bit():
    rng = np.random.default_rng(1)
    for i in range(4000):
        a, b, q = rng.normal(size=3) * 10.0 ** rng.integers(-9, 9), rng.normal(size=3), rng.normal(size=4)
        if i % 5 == 0:
            a[i % 3], b[(i + 1) % 3] = 0.0, -0.0
        t = 2.0 * np.cross(q[1:], a)
        assert ik.cross(a, b).tobytes() == np.cross(a, b).tobytes()
        assert ik.qrot(q, a).tobytes() == (a + q[0] * t + np.cross(q[1:], t)).tobytes()
