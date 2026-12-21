from copy import deepcopy
import hashlib

import pytest

from starforge.stage.inputs import StudioInputError
from starforge.lipsync.playback import sample_visemes, validate_visemes


def fixture():
    return dict(schema="starforge.visemes/1", timebase="line_relative_seconds", frames_fps=2,
                channels=["aa", "ih", "ou", "ee", "oh"], weights=[[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
                wav_sha256="abc", text_sha256=hashlib.sha256(b"hello").hexdigest(), line_id="L2")


def test_playback_uses_line_start_and_source_fps():
    d = fixture()
    result = sample_visemes(d, 10.25, 10)
    assert result == {"a": .5, "i": .5, "u": 0, "e": 0, "o": 0}
    assert not any(sample_visemes(d, 9.999, 10).values())
    assert not any(sample_visemes(d, 11, 10).values())


def test_all_five_vowels_keep_independent_channels():
    d = fixture()
    d["weights"] = [[0, 0, .8, .2, .6]]
    assert sample_visemes(d, 0, 0) == {"a": 0, "i": 0, "u": .8, "e": .2, "o": .6}


def test_audio_text_and_line_provenance():
    d = fixture()
    assert validate_visemes(d, audio_sha256="abc", text="hello", line_id="L2") is d
    for args in [dict(audio_sha256="bad", text="hello", line_id="L2"),
                 dict(audio_sha256="abc", text="new text", line_id="L2"),
                 dict(audio_sha256="abc", text="hello", line_id="L3")]:
        with pytest.raises(StudioInputError) as exc:
            validate_visemes(d, **args)
        assert exc.value.issue["code"] == "E_QA_VISEMES_STALE"


@pytest.mark.parametrize("key,value", [("frames_fps", 0), ("frames_fps", float("nan")),
                                      ("weights", [[float("nan")]*5]), ("weights", [[-1]*5]),
                                      ("channels", ["a"]), ("timebase", "program_seconds"),
                                      ("frame_count", 9), ("weights", [])])
def test_bad_files_fail_before_render(key, value):
    d = deepcopy(fixture())
    d[key] = value
    with pytest.raises(StudioInputError):
        validate_visemes(d, audio_sha256="abc", text="hello", line_id="L2")
