# SPDX-License-Identifier: Apache-2.0
"""key_footage without the models or a graphics card: a stand-in for CorridorKey writes the files it would."""
import sys

import numpy as np
import pytest

pytest.importorskip("pydantic", reason="the agent tools need the studio extra")
cv2 = pytest.importorskip("cv2", reason="the agent tools need the studio extra")
from starforge import api, cache, corridorkey

STAND_IN = """
import sys, pathlib, shutil
a = sys.argv; out = pathlib.Path(a[a.index("--output_dir") + 1]); src = a[a.index("--input") + 1]
print("keying"); sys.exit(3) if "bad" in src else None
for part in ("alpha", "fg", "checker_comp"): shutil.copy(src, out / f"plate_{part}.mp4")
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    monkeypatch.delenv("STARFORGE_STATE_DIR", raising=False)
    keyer = tmp_path / "keyer"
    keyer.mkdir()
    (keyer / "infer.py").write_text(STAND_IN, encoding="utf-8")
    monkeypatch.setattr(corridorkey, "ROOT", keyer)
    monkeypatch.setattr(corridorkey, "PYTHON", sys.executable)
    monkeypatch.setattr(corridorkey, "NEEDS", (keyer / "infer.py",))
    monkeypatch.setattr("starforge.storyboard.animatic.find_ffmpeg", lambda: "ffmpeg")
    for name in ("plate.mp4", "bad.mp4"):
        w = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"mp4v"), 24, (64, 36))
        for i in range(12):
            w.write(np.full((36, 64, 3), i * 20, np.uint8))
        w.release()
    (tmp_path / "output").mkdir(exist_ok=True)
    return tmp_path


def test_a_clip_is_keyed_as_a_job_with_a_sheet_to_look_at(project):
    r = api.call_tool("key_footage", {"source": "plate.mp4", "out": "output/k"})
    assert r["ok"], r
    assert r["file_count"] == 3 and api.call_tool("job_status", {"job_id": r["job_id"]})["status"] == "done"
    assert cv2.imread(str(project / r["sheet"])).shape == (360, 1920, 3)
    again = api.call_tool("key_footage", {"source": "plate.mp4", "out": "output/k"})
    assert again["code"] == "E_OUTPUT_EXISTS"


def test_a_failure_says_where_the_log_is(project):
    r = api.call_tool("key_footage", {"source": "bad.mp4", "out": "output/k"})
    assert r["code"] == "E_KEY_FAILED" and "exited 3" in r["message"] and "corridorkey" in r["message"]


def test_missing_pieces_and_bad_paths_are_named_before_anything_runs(project, monkeypatch):
    assert api.call_tool("key_footage", {"source": "none.mp4", "out": "output/k"})["code"] == "E_FILE_NOT_FOUND"
    assert api.call_tool("key_footage", {"source": "plate.mp4", "out": "shows/k"})["code"] == "E_PATH_PROTECTED"
    monkeypatch.setattr(corridorkey, "NEEDS", (project / "weights.bin",))
    r = api.call_tool("key_footage", {"source": "plate.mp4", "out": "output/k"})
    assert r["code"] == "E_RUNTIME_MISSING" and "weights.bin" in r["message"]
    assert not (project / "output" / "k").exists()


def test_the_hints_and_format_reach_the_keyer(tmp_path):
    cmd = corridorkey.command(tmp_path / "a clip.mov", tmp_path / "out", output_format="exr", low_vram=True,
                              hint_first_frame=tmp_path / "m.png")
    assert cmd[cmd.index("--input") + 1] == str(tmp_path / "a clip.mov")
    assert cmd[cmd.index("--output_format") + 1] == "exr" and "--low_vram" in cmd
    assert cmd[cmd.index("--hint_first_frame") + 1] == str(tmp_path / "m.png") and "--hint_video" not in cmd
