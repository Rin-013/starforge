# SPDX-License-Identifier: Apache-2.0
"""The agent's motion tools, called as an agent calls them."""
import numpy as np
import pytest
from conftest import glb_bytes, vrm_doc

pytest.importorskip("pydantic", reason="the agent tools need the studio extra")
from starforge import api, motion_tools
from starforge.live.retarget import Clip
from starforge.stage import motion as stage_motion


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(motion_tools, "ROOT", tmp_path)
    monkeypatch.setattr(stage_motion.clip_path, "__defaults__", (tmp_path,))
    from starforge.core import cache_validation
    monkeypatch.setattr(cache_validation.load_motion_cache, "__kwdefaults__", {"project_root": tmp_path})
    (tmp_path / "ada.vrm").write_bytes(glb_bytes(vrm_doc(0)))
    (tmp_path / "output").mkdir()
    return tmp_path


def still(rig, seconds=2.0, fps=30.0):
    n, body = int(seconds * fps) + 1, tuple(b for b in rig.names if "Eye" not in b)
    q = np.zeros((n, len(body), 4))
    q[..., 3] = 1.0
    return Clip(body, fps, np.tile(rig.rest_world[0], (n, 1)).astype(float), q, np.ones((n, 2), bool))


def test_key_poses_become_a_clip_that_checks_clean(project):
    made = api.call_tool("make_motion", {"out": "output/hello", "spec": {
        "duration": 2, "cues": [{"time": 0.4, "pose": "arms_up", "hold_sec": 0.5}]}})
    assert made["ok"], made
    seen = api.call_tool("check_motion", {"clip": made["clip"], "avatar": "ada.vrm", "out": "output/hello.png"})
    assert seen["ok"] and seen["issues"] == [] and seen["seconds"] == 2.0 and seen["path_length_m"] == 0.0
    from PIL import Image
    assert Image.open(project / seen["sheet"]).size[0] == 1800
    again = api.call_tool("make_motion", {"out": "output/hello", "spec": {"duration": 2, "cues": []}})
    assert again["code"] == "E_OUTPUT_EXISTS"


def test_a_sliding_foot_and_a_glitch_are_reported_with_their_times(project, her_rig):
    clip = still(her_rig)
    clip.root[30:46, 0] += np.linspace(0.0, 0.2, 16)  # the hips move and the feet ride along
    clip.root[46:, 0] += 0.2
    arm = clip.bones.index("leftUpperArm")
    clip.quats[20, arm] = [0.0, np.sin(0.4), 0.0, np.cos(0.4)]
    clip.save(project / "output" / "bad.npz")
    seen = api.call_tool("check_motion", {"clip": "output/bad.npz", "avatar": "ada.vrm"})
    found = {i["code"]: i for i in seen["issues"]}
    assert set(found) == {"W_MOTION_FOOT_SLIDE", "W_MOTION_GLITCH"}
    assert found["W_MOTION_GLITCH"]["got"] == round(20 / 30, 3) and seen["glitches"][0]["bones"] == ["leftUpperArm"]
    assert "sheet" not in seen


def test_refusals_name_the_argument(project):
    call = api.call_tool
    assert call("make_motion", {"out": "output/a"})["issues"][0]["path"] == "/spec"
    assert call("make_motion", {"out": "shows/a", "spec": {"duration": 1, "cues": []}})["code"] == "E_PATH_PROTECTED"
    pose = call("make_motion", {"out": "output/a", "spec": {"duration": 1, "cues": [{"time": 0, "pose": "arm_up"}]}})
    assert pose["issues"][0]["path"] == "/spec/cues/0/pose" and pose["issues"][0]["did_you_mean"] == ["arms_up"]
    assert call("make_motion", {"out": "output/a.npz", "source": "x.bvh", "skeleton": "accad"})["code"] == "E_FILE_NOT_FOUND"
    assert call("check_motion", {"clip": "output/none.npz", "avatar": "ada.vrm"})["code"] == "E_FILE_NOT_FOUND"
    assert call("check_motion", {"clip": "output", "avatar": "ada.vrm"})["code"] == "E_MOTION_UNREADABLE"


def test_poses_are_listed():
    from starforge.core.authoring import POSE_LIBRARY
    assert {p["id"] for p in api.list_assets("pose")["items"]} == set(POSE_LIBRARY)
