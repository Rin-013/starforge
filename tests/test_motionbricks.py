# SPDX-License-Identifier: Apache-2.0
"""make_walk without the weights or a graphics card: tests/walk_stand_in.py stands in for the model."""
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import glb_bytes, vrm_doc

pytest.importorskip("pydantic", reason="the agent tools need the studio extra")
from starforge import api, cache, motion_tools, motionbricks
from starforge.live.retarget import Clip
from starforge.stage import motion as stage_motion

RUN = f"""
import sys; sys.path[:0] = [{str(Path(__file__).parent)!r}, sys.argv[1]]
from starforge.live import walker; import walk_stand_in; walker.load = walk_stand_in.load; walker.main(*sys.argv[2:])
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in (api, cache, motion_tools):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.delenv("STARFORGE_STATE_DIR", raising=False)
    monkeypatch.setattr(stage_motion.clip_path, "__defaults__", (tmp_path,))
    monkeypatch.setattr(motionbricks, "ROOT", tmp_path)
    monkeypatch.setattr(motionbricks, "PYTHON", sys.executable)
    monkeypatch.setattr(motionbricks, "NEEDS", ())
    monkeypatch.setattr(motionbricks, "RUN", RUN)
    (tmp_path / "ada.vrm").write_bytes(glb_bytes(vrm_doc(0)))
    (tmp_path / "output").mkdir()
    return tmp_path


def walk(goals, **more):
    return api.call_tool("make_walk", {"goals": goals, "avatar": "ada.vrm", "out": "output/w.npz", **more})


def test_a_walk_lands_on_its_goals_on_this_avatar(project):
    r = walk([{"at": [0, 1]}, {"at": [1.2, 1.5], "facing_deg": -90, "stand": "right"}])
    assert r["ok"], r
    assert (project / r["clip"]).is_file() and (project / r["sheet"]).is_file()
    assert r["goals"][0]["off_by_m"] < 0.15 and r["goals"][1]["off_by_m"] < 0.05  # she cuts the corner she walks through
    assert r["goals"][0]["time"] < r["goals"][1]["time"]
    assert r["turned_left_deg"] == pytest.approx(-90, abs=3)
    assert r["ends_at_m"]["right"] == pytest.approx(1.2, abs=0.05) and r["ends_at_m"]["forward"] == pytest.approx(1.5, abs=0.05)
    assert api.call_tool("job_status", {"job_id": r["job_id"]})["status"] == "done"
    assert walk([{"at": [0, 1]}])["code"] == "E_OUTPUT_EXISTS"


def test_she_stands_on_and_lives_at_a_last_stop(project):
    r = walk([{"at": [0, 0.6]}], hold=3)
    assert r["ok"], r
    clip = Clip.load(project / "output" / "w.npz")
    assert clip.finished and len(clip.root) / clip.fps - r["goals"][0]["time"] > 3.0
    assert np.ptp(clip.quats[-60:], axis=0).max() > 1e-3  # not a held pose
    r = api.call_tool("make_walk", {"goals": [{"at": [0, 1], "stop": False}], "avatar": "ada.vrm", "out": "output/x.npz", "hold": 1})
    assert (r["code"], r["issues"][0]["path"]) == ("E_BAD_ARGUMENT", "/hold")


def test_a_failure_says_where_the_log_is(project, monkeypatch):
    monkeypatch.setattr(motionbricks, "RUN", "import sys; sys.exit(3)")
    r = walk([{"at": [0, 1]}])
    assert r["code"] == "E_WALK_FAILED" and "exited 3" in r["message"] and "motionbricks" in r["message"]
    assert not (project / "output" / "w.npz").exists()


def test_bad_goals_and_missing_pieces_are_named_before_anything_runs(project, monkeypatch):
    path = lambda r: (r["code"], r["issues"][0]["path"])  # noqa: E731
    assert path(walk([{"at": [0]}])) == ("E_BAD_ARGUMENT", "/goals/0/at")
    assert path(walk([{"at": [0, 1]}, {"at": [0, 2], "stand": "both"}])) == ("E_BAD_ARGUMENT", "/goals/1/stand")
    assert path(walk([{"at": [0, 90]}])) == ("E_BAD_ARGUMENT", "/goals/0/at")
    assert path(walk([{"at": [0, 1]}], start={"at": "here"})) == ("E_BAD_ARGUMENT", "/start/at")
    assert walk([{"at": [0, 1]}], out="shows/w.npz")["code"] == "E_PATH_PROTECTED"
    monkeypatch.setattr(motionbricks, "NEEDS", (project / "weights.safetensors",))
    r = walk([{"at": [0, 1]}])
    assert r["code"] == "E_RUNTIME_MISSING" and "weights.safetensors" in r["message"]
    (project / "weights.safetensors").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    assert walk([{"at": [0, 1]}])["code"] == "E_RUNTIME_MISSING"  # what git leaves in place of a big file is not the file
    assert not list((project / "output").iterdir())


def test_the_statistics_belong_to_a_complete_install():
    assert {"mean.npy", "std.npy", "joints.npy"} <= {Path(p).name for p in motionbricks.NEEDS}


def test_both_feet_moving_at_once_is_reported(project, her_rig):
    from test_motion_tools import still
    clip = still(her_rig)
    clip.root[20:32, 1] += np.linspace(0.0, 0.1, 12)
    clip.root[32:, 1] += 0.1
    clip.planted[20:32] = False
    clip.save(project / "output" / "stutter.npz")
    seen = api.call_tool("check_motion", {"clip": "output/stutter.npz", "avatar": "ada.vrm"})
    assert [(i["code"], i["got"]) for i in seen["issues"]] == [("W_MOTION_BOTH_FEET", round(20 / 30, 3))]


def test_hips_that_whirl_round_are_reported(project, her_rig):
    from test_motion_tools import still

    from starforge.live.footik import quats_from_matrices
    from starforge.live.retarget import matrices
    from starforge.live.walker import _turn
    for name, frames in (("whirl", 15), ("turn", 45)):  # half round in 0.5 s, and in 1.5
        clip = still(her_rig)
        by = _turn("z", np.interp(np.arange(len(clip.root)), [5, 5 + frames], [0.0, 180.0]))
        clip.quats[:, 0] = quats_from_matrices(by @ matrices(clip.quats[:, 0]))
        clip.save(project / "output" / f"{name}.npz")
        seen = api.call_tool("check_motion", {"clip": f"output/{name}.npz", "avatar": "ada.vrm"})
        assert ("W_MOTION_SPIN" in [i["code"] for i in seen["issues"]]) is (name == "whirl"), seen["issues"]
        assert seen["fastest_turn_deg_s"] == pytest.approx(180.0 / (frames / 30.0), rel=0.05)
