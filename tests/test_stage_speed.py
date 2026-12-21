"""The stage renderer's speed work must not change what it computes. Pure Python: no Blender needed."""
import importlib
import sys
from unittest import mock


def test_a_font_does_not_outlive_the_file_reset_between_two_jobs(monkeypatch):
    with mock.patch.dict(sys.modules, {n: mock.MagicMock() for n in ("bpy", "bmesh", "mathutils")}):
        bpy_set = importlib.import_module("starforge.stage.bpy_set")
        monkeypatch.setattr(bpy_set, "_font_candidates", lambda: {"sans": [bpy_set.Path(__file__)]})
        first_file, second_file = object(), object()      # what Blender holds before and after the file reset
        bpy_set.bpy.data.fonts.load.side_effect = [first_file, second_file]
        assert bpy_set.load_font("sans") is first_file
        assert bpy_set.load_font("sans") is second_file
