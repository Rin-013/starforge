# SPDX-License-Identifier: Apache-2.0
"""Tests for SF-ENGINE-V2-AUTHORING (poses.json, author_from_spec, Issue errors)."""

from __future__ import annotations

import numpy as np
import pytest

import starforge_core
from starforge_core.authoring import (
    POSE_LIBRARY,
    StarforgeSpecError,
    author_from_spec,
    get_pose_catalog,
    list_poses,
)
from starforge_core.cache_validation import load_motion_cache
from starforge_core.schema import JOINT_INDEX, save_motion_cache


def test_pose_library_has_at_least_15_poses_and_mirror() -> None:
    poses = list_poses()
    assert len(poses) >= 15
    required = {"nod", "head_tilt", "facepalm", "lean_back", "cross_arms", "point_left", "point_right"}
    assert required.issubset(set(poses))
    assert "count_fingers" not in poses

    # point_left must be a valid mirror of point_right
    pr = POSE_LIBRARY["point_right"]
    pl = POSE_LIBRARY["point_left"]
    assert pl["left_upper_arm"][0] == pytest.approx(pr["right_upper_arm"][0])
    assert pl["left_upper_arm"][1] == pytest.approx(-pr["right_upper_arm"][1])
    assert pl["left_upper_arm"][2] == pytest.approx(-pr["right_upper_arm"][2])

    catalog = get_pose_catalog()
    assert catalog["nod"]["layer"] == "head"
    assert catalog["point_left"]["mirror_of"] == "point_right"


def test_unknown_pose_raises_issue_shaped_spec_error() -> None:
    spec = {"duration": 2.0, "cues": [{"time": 0.5, "pose": "faceplam"}]}
    with pytest.raises(StarforgeSpecError) as exc_info:
        author_from_spec(spec, fps=24.0, seed=1)

    err = exc_info.value
    issue = err.to_issue()
    assert issue["code"] == "E_UNKNOWN_GESTURE"
    assert issue["severity"] == "error"
    assert issue["path"] == "/cues/0/pose"
    assert "facepalm" in issue["did_you_mean"]
    assert issue["auto_fixable"] is True
    assert issue["fix"] == [{"op": "replace", "path": "/cues/0/pose", "value": "facepalm"}]


def test_author_from_spec_layers_gaze_target_pos_and_determinism(tmp_path) -> None:
    spec = {
        "duration": 3.0,
        "actor_pos": [0.0, 0.0, 0.0],
        "cues": [
            {"time": 0.5, "pose": "point_left", "hold_sec": 0.6, "target_pos": [-1.5, 2.0, 1.55]},
            {"time": 1.4, "pose": "nod", "hold_sec": 0.4, "anticipation_sec": 0.1, "settle_sec": 0.3},
            {"time": 2.1, "pose": "cross_arms", "hold_sec": 0.5, "desk_contact": 0.8},
        ],
    }
    clip_a = author_from_spec(spec, fps=24.0, seed=7)
    clip_b = author_from_spec(spec, fps=24.0, seed=7)

    assert np.array_equal(clip_a.joint_local_quat, clip_b.joint_local_quat)
    assert np.array_equal(clip_a.expressions, clip_b.expressions)

    # All quaternions must be unit-length
    norms = np.linalg.norm(clip_a.joint_local_quat, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Head and eye joints moved toward target_pos
    head_q = clip_a.joint_local_quat[:, JOINT_INDEX["head"], :]
    assert float(np.max(np.abs(head_q[:, :3]))) > 0.1

    # Round-trips cleanly through strict cache validator
    save_motion_cache(clip_a, tmp_path)
    manifest, arrays = load_motion_cache(tmp_path, project_root=tmp_path)
    assert manifest["num_frames"] == len(arrays["times"])
    assert starforge_core.list_poses() == list_poses()
