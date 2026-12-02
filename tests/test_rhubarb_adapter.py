"""Small semantic tests; synthesized caches, no external executables."""
import pytest

from starforge_core import authoring, rhubarb_adapter as adapter, schema
from starforge_core.cache_validation import load_motion_cache


def document(cues):
    return {"metadata": {"duration": 1.0}, "mouthCues": cues}


def cue(start, end, value):
    return {"start": start, "end": end, "value": value}


def test_bilabial_a_is_closed_and_d_is_open():
    result = adapter.sample_rhubarb(document([cue(0, .5, "A"), cue(.5, 1, "D")]), [0, .5, 1])
    assert result == [(0., 0., 0., 0., 0.), (1., 0., 0., 0., 0.), (0., 0., 0., 0., 0.)]


def test_gaps_are_silent():
    result = adapter.sample_rhubarb(document([cue(.3, .6, "F")]), [0, .3, .6, 1])
    assert result[1][-1] == 1
    assert all(sum(result[i]) == 0 for i in [0, 2, 3])


@pytest.mark.parametrize("cues", [
    [cue(0, .7, "D"), cue(.5, 1, "F")], [cue(0, 1, "Z")],
    [cue(.5, .3, "D")], [cue(0, 2, "D")], [cue(float("nan"), 1, "D")],
])
def test_rejects_invalid_cues(cues):
    with pytest.raises(ValueError):
        adapter.sample_rhubarb(document(cues), [0])


def test_rejects_unsorted_timestamps():
    with pytest.raises(ValueError):
        adapter.sample_rhubarb(document([]), [.5, 0])


def test_cache_integration_preserves_body_and_blinks(tmp_path):
    import numpy as np
    clip = authoring.author_motion_clip(
        cues=[authoring.BeatCue(time=0.5, pose="lean_in")],
        duration=2.0,
        fps=24.0,
    )
    schema.save_motion_cache(clip, tmp_path)
    manifest, arrays = load_motion_cache(tmp_path, project_root=tmp_path)
    out_manifest, out_arrays = adapter.apply_rhubarb_to_cache(manifest, arrays, document([cue(0, 1, "D")]))
    assert np.array_equal(out_arrays["joint_local_quat"], arrays["joint_local_quat"])
    blink = manifest["expression_names"].index("blink")
    assert np.array_equal(out_arrays["expressions"][:, blink], arrays["expressions"][:, blink])
    assert out_arrays["expressions"][0, out_manifest["expression_names"].index("a")] == 1
    assert "mouth_source" not in manifest.get("metadata", {})
