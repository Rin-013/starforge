"""Boundary and redaction tests for spoken-word caption playback."""
import hashlib
from pathlib import Path

import pytest

from starforge.captions import words as cap


def timeline(text='No spoilers, please.', **extra):
    return {'lines': [dict(id='a', speaker='bo', text=text, start=1., duration=2., **extra)]}


def timings():
    return {'schema_version': 1, 'timebase': 'line_relative_seconds', 'lines': {'a': {'words': [
        {'word': 'No', 'start': .1, 'end': .2},
        {'word': 'spoilers,', 'start': .4, 'end': .8},
        {'word': 'please.', 'start': 1., 'end': 1.5}]}}}


def text_at(cues, t):
    return [c['text'] for c in cap.visible_captions(cues, t)]


def test_word_end_boundary_never_shows_upcoming_word():
    cues = cap.compile_spoken_captions(timeline(), timings())
    assert text_at(cues, 1.199999) == []
    assert text_at(cues, 1.2) == ['No']
    assert text_at(cues, 1.799999) == ['No']
    assert text_at(cues, 1.8) == ['No spoilers,']
    assert text_at(cues, 2.499999) == ['No spoilers,']
    assert text_at(cues, 2.5) == ['No spoilers, please.']


def test_delay_only_moves_reveal_later():
    cues = cap.compile_spoken_captions(timeline(), timings(), delay=.1)
    assert text_at(cues, 1.2) == []
    assert text_at(cues, 1.300001) == ['No']
    with pytest.raises(ValueError):
        cap.compile_spoken_captions(timeline(), timings(), delay=-.1)


def test_paging_waits_for_first_finished_word_of_next_page():
    cues = cap.compile_spoken_captions(timeline(), timings(), max_words=2)
    assert text_at(cues, 2.499) == ['No spoilers,']
    assert text_at(cues, 2.5) == ['please.']


def test_caption_hold_and_clear():
    cues = cap.compile_spoken_captions(timeline(), timings(), hold=.5)
    assert text_at(cues, 3.499) == ['No spoilers, please.']
    assert text_at(cues, 3.5) == []


def test_mask_override_never_exposes_raw_words():
    cues = cap.compile_spoken_captions(timeline('private punchline', caption='[inaudible]'), timings())
    assert text_at(cues, 2.9) == []
    assert text_at(cues, 3) == ['[inaudible]']
    assert all('private' not in str(cue) for cue in cues)


def test_empty_override_stays_hidden():
    assert cap.compile_spoken_captions(timeline(caption=''), timings()) == []


def test_overlap_keeps_independent_speaker_rows():
    plan = timeline()
    plan['lines'].append(dict(id='b', speaker='cy', text='Wait!', start=1.5, duration=1))
    data = timings()
    data['lines']['b'] = {'words': [dict(word='Wait!', start=0, end=.4)]}
    cues = cap.compile_spoken_captions(plan, data)
    assert text_at(cues, 1.9) == ['No spoilers,', 'Wait!']


def test_new_same_speaker_turn_replaces_old_hold():
    plan = timeline()
    plan['lines'].append(dict(id='b', speaker='bo', text='Wait!', start=3., duration=1))
    data = timings()
    data['lines']['b'] = {'words': [dict(word='Wait!', start=0, end=.2)]}
    assert text_at(cap.compile_spoken_captions(plan, data), 3.21) == ['Wait!']


@pytest.mark.parametrize('case', ['missing', 'wrong_word', 'negative', 'overlap', 'outside_take', 'stale_text'])
def test_invalid_alignment_fails_instead_of_guessing(case):
    data = timings()
    entry = data['lines']['a']
    if case == 'missing': data['lines'] = {}
    elif case == 'wrong_word': entry['words'][1]['word'] = 'surprises'
    elif case == 'negative': entry['words'][0]['start'] = -.1
    elif case == 'overlap': entry['words'][1]['start'] = .1
    elif case == 'outside_take': entry['words'][-1]['end'] = 4
    elif case == 'stale_text': entry['text_sha256'] = 'old'
    with pytest.raises(ValueError):
        cap.compile_spoken_captions(timeline(), data)


def test_srt_rounding_does_not_reveal_early():
    assert cap.srt_timestamp(1.23401) == '00:00:01,235'


def test_stable_layout_reserves_but_does_not_reveal_future_line():
    assert cap.revealed_layout(['BO: No spoilers,', 'please.'], 2) == ['BO: No', '']
    assert cap.revealed_layout(['BO: No spoilers,', 'please.'], 4) == ['BO: No spoilers,', 'please.']


def test_credits_suppress_lingering_captions():
    plan = timeline()
    plan['credits_start'] = 3
    assert text_at(cap.compile_spoken_captions(plan, timings()), 3) == []


def test_engine_registry_exposes_caption_api():
    import starforge
    assert starforge.component('captions').compile_spoken_captions is not None


def test_overlay_draws_nothing_before_first_word_and_changes_after_end():
    pytest.importorskip('PIL', reason='Image overlay requires optional Pillow drawing dependency')
    import numpy as np
    from starforge.captions import CaptionOverlay
    cues = cap.compile_spoken_captions(timeline(), timings())
    overlay = CaptionOverlay(cues)
    original = np.full((360, 640, 3), 90, np.uint8)
    before = original.copy()
    overlay.draw_frame(before, 1.199999)
    assert np.array_equal(before, original)
    after = original.copy()
    overlay.draw_frame(after, 1.2)
    assert not np.array_equal(after, original)
    cleared = original.copy()
    overlay.draw_frame(cleared, 4)
    assert np.array_equal(cleared, original)


def test_changed_audio_is_rejected_before_caption_export(monkeypatch):
    plan = timeline()
    plan['lines'][0]['audio_path'] = 'synthetic-test-only.wav'
    data = timings()
    data['lines']['a'].update(audio_sha256=hashlib.sha256(b'old audio').hexdigest(),
        text_sha256=hashlib.sha256(plan['lines'][0]['text'].encode()).hexdigest())
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'changed audio')
    with pytest.raises(ValueError, match='Stale audio'):
        cap.verify_audio_hashes(plan, data)


def test_missing_audio_provenance_is_rejected():
    with pytest.raises(ValueError, match='provenance'):
        cap.verify_audio_hashes(timeline(), timings())


def test_punctuation_stays_with_completed_word():
    assert cap.display_units('Hello — wait!') == ['Hello —', 'wait!']


def test_duplicate_line_ids_are_rejected():
    plan = timeline()
    plan['lines'].append(dict(plan['lines'][0]))
    with pytest.raises(ValueError, match='Duplicate'):
        cap.compile_spoken_captions(plan, timings())
