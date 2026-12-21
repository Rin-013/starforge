"""Explicit timing and replay-clock regression tests; persistent local fixtures."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import uuid
import wave

import numpy as np
import pytest

from starforge.replay.cues import CueError,load_cue_table
from starforge.replay.timeline import Timeline,validate_events
from starforge.telestrator.draw import Viewport,render_drawings
from starforge.telestrator.sync import compile_word_events,word_cue_table

from starforge.project import ROOT


def fixture():
    folder=ROOT/'output/telestrator-sync-tests'/uuid.uuid4().hex;folder.mkdir(parents=True)
    audio=folder/'silence.wav'
    with wave.open(str(audio),'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(8000);wav.writeframes(bytes(3*8000*2))
    line=dict(id='L1',speaker='test_host',start=5,duration=3,text='Circle the ball.',audio_path=audio.relative_to(ROOT).as_posix())
    words=[dict(word='Circle',start=.2,end=.5),dict(word='the',start=.6,end=.9),dict(word='ball.',start=1.1,end=1.5)]
    timings=dict(schema_version=1,timebase='line_relative_seconds',reviewed=False,source='synthetic_fixture',lines={'L1':dict(words=words,audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),text_sha256=hashlib.sha256(line['text'].encode()).hexdigest())})
    return folder,dict(lines=[line]),timings


def test_word_ends_and_draw_finish_resolve_on_dialogue_clock():
    folder,timeline,timings=fixture();table=word_cue_table(timeline,timings)
    events=compile_word_events([dict(id='circle',type='circle',at={'cue':'L1','word':0},draw_until={'cue':'L1','word':2},until={'cue':'L1','edge':'end'},center=[.5,.5],radius=.1)],table)
    assert events[0]['at']==5.5 and events[0]['draw_duration']==1 and events[0]['duration']==2.5
    assert events[0]['cue_spec']['edge']=='end' and table['L1']['timing_reviewed'] is False


def test_freeze_and_rewind_do_not_stop_or_rewind_draw_on():
    folder,timeline,timings=fixture();table=word_cue_table(timeline,timings)
    events=compile_word_events([dict(id='pause',type='freeze',at=5),dict(id='circle',type='circle',at={'cue':'L1','word':0},draw_until={'cue':'L1','word':2},center=[.5,.5],radius=.1),dict(id='back',type='rewind',at=7,source_time=0)],table)
    tl=Timeline(validate_events(events,clip_duration=12),[Fraction(i,10) for i in range(120)],12)
    assert tl.drawings(5.499)==[]
    assert tl.drawings(5.75)[0][1]==.25
    assert tl.playback(5.75).frame_index==tl.playback(6.25).frame_index==50
    assert tl.drawings(6.25)[0][1]==.75
    assert tl.playback(7).frame_index==0 and tl.drawings(7)[0][1]==1


def test_pixels_do_not_appear_before_anchor_and_grow_after_it():
    folder,timeline,timings=fixture();table=word_cue_table(timeline,timings)
    events=compile_word_events([dict(id='arrow',type='arrow',at={'cue':'L1','phrase':'the ball'},draw_until=7.5,**{'from':[.2,.3],'to':[.8,.7]})],table)
    tl=Timeline(validate_events(events,clip_duration=12),[Fraction(i,10) for i in range(120)],12)
    counts=[]
    for time in (6.499,6.5,6.8,7.5):
        frame=np.zeros((180,320,3),dtype=np.uint8);render_drawings(frame,tl.drawings(time),Viewport((0,0,320,180)),scale=.5)
        counts.append(np.count_nonzero(frame))
    assert counts[0]==counts[1]==0 and 0<counts[2]<counts[3]


@pytest.mark.parametrize('mutation',['audio','text','word','missing_hash','order'])
def test_stale_or_guessed_alignment_is_rejected(mutation):
    folder,timeline,timings=fixture()
    if mutation=='audio':timings['lines']['L1']['audio_sha256']='0'*64
    elif mutation=='text':timeline['lines'][0]['text']='Different spoken words.'
    elif mutation=='word':timings['lines']['L1']['words'][1]['word']='a'
    elif mutation=='missing_hash':timings['lines']['L1'].pop('text_sha256')
    else:timings['lines']['L1']['words'][1]['start']=.1
    with pytest.raises((CueError,ValueError)):word_cue_table(timeline,timings)


def test_explicit_sidecar_load_never_calls_asr(monkeypatch):
    folder,timeline,timings=fixture();timeline_path=folder/'timeline.json';words_path=folder/'words.json'
    timeline_path.write_text(json.dumps(timeline));words_path.write_text(json.dumps(timings))
    import starforge.replay.cues as cues
    monkeypatch.setattr(cues,'word_timings',lambda *a,**k:pytest.fail('ASR must not run for explicit words'))
    table=load_cue_table(timeline_path,with_words=True,word_timings_path=words_path,studio_only=True)
    assert table['L1']['words'][0]['end']==5.5


def test_invalid_draw_window_and_unknown_word_fail():
    folder,timeline,timings=fixture();table=word_cue_table(timeline,timings)
    with pytest.raises(CueError):compile_word_events([dict(id='bad',type='circle',at={'cue':'L1','word':4})],table)
    with pytest.raises(CueError):compile_word_events([dict(id='bad',type='circle',at=6,draw_until=5)],table)


def test_legacy_word_start_can_be_requested_explicitly():
    folder,timeline,timings=fixture();table=word_cue_table(timeline,timings)
    event,=compile_word_events([dict(id='p',type='freeze',at={'cue':'L1','word':0})],table,word_edge='start')
    assert event['at']==5.2
