"""Contract tests use synthesized in-memory motion caches; no private assets."""
import copy
from pathlib import Path

import numpy as np
import pytest

from starforge_core import authoring, cache_validation as cache, schema

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def valid(tmp_path):
    clip = authoring.author_motion_clip(
        cues=[authoring.BeatCue(time=0.5, pose="lean_in")],
        duration=2.0,
        fps=24.0,
    )
    schema.save_motion_cache(clip, tmp_path)
    return cache.load_motion_cache(tmp_path, project_root=tmp_path)


def test_existing_proof_is_valid(valid):
    manifest, arrays = valid
    assert manifest["num_frames"] == len(arrays["times"])
    cache.validate_motion_cache(manifest, arrays)


@pytest.mark.parametrize("field,value", [
    ("fps", 0), ("fps", float("nan")), ("num_frames", 2),
    ("quat_order", "wxyz"), ("rotation_semantics", "world"),
    ("duration_seconds", 200), ("schema_version", "9"),
    ("units", {"time": "seconds", "length": "centimeters"}),
    ("joint_names", ["hips", "hips"]),
])
def test_rejects_manifest_mismatch(valid, field, value):
    manifest, arrays = valid
    changed = copy.deepcopy(manifest)
    changed[field] = value
    with pytest.raises(ValueError):
        cache.validate_motion_cache(changed, arrays)


@pytest.mark.parametrize("case", ["zero_quat", "nan_root", "cyclic_parent", "hierarchy_mismatch",
                                  "missing_array", "bad_time", "bad_expression", "bad_rest"])
def test_rejects_corrupt_arrays(valid, case):
    manifest, original = valid
    arrays = {k: v.copy() for k, v in original.items()}
    if case == "zero_quat":
        arrays["joint_local_quat"][0, 0] = 0
    elif case == "nan_root":
        arrays["root_position"][0, 0] = np.nan
    elif case == "cyclic_parent":
        arrays["parent_indices"][1] = 1
    elif case == "hierarchy_mismatch":
        arrays["parent_indices"][2] = 0
    elif case == "missing_array":
        arrays.pop("rest_positions")
    elif case == "bad_time":
        arrays["times"][2] = arrays["times"][1]
    elif case == "bad_expression":
        arrays["expressions"][0, 0] = 2
    elif case == "bad_rest":
        arrays["rest_quats"][0] = 0
    with pytest.raises(ValueError):
        cache.validate_motion_cache(manifest, arrays)


def test_refuses_outside_directory_before_reading():
    with pytest.raises(ValueError, match="outside project"):
        cache.load_motion_cache(ROOT.parent / "unauthorized", project_root=ROOT)


def test_refuses_relative_traversal_before_reading():
    with pytest.raises(ValueError, match="traversal"):
        cache.load_motion_cache(ROOT / "output" / ".." / "unauthorized", project_root=ROOT)
