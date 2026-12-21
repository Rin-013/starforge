"""Adversarial audio checks; all generated evidence is retained inside output/."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from starforge.voice.tts import build_data as data
from starforge.voice.tts import build_v3 as build
from starforge.stage.inputs import StudioInputError

from starforge.project import ROOT


def run_dir():
    p=ROOT/'output/starforge-audio-review-tests'/datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    p.mkdir(parents=True);return p


def payload():
    return dict(format=2,text='hello',legacy=False,model={'id':'fixture','version':'1','weights_sha256':'weights'},
                stt=dict(model='base.en',device='cuda',compute_type='float16',beam_size=5),
                take_policy=data.TAKE_POLICY,takes=2,seed=0)


def test_forced_generation_remains_current_despite_reverse_uuid_names(monkeypatch):
    folder=run_dir();names=iter(['zzzz','aaaa'])
    monkeypatch.setattr(data.uuid,'uuid4',lambda:SimpleNamespace(hex=next(names)))
    number=[]
    def generate(path):
        number.append(len(number)+1)
        return 100,np.full(20,number[-1]/10,dtype=np.float32),dict(recall=1,heard='hello')
    first,_=data.cache_line(folder,payload(),generate)
    forced,_=data.cache_line(folder,payload(),generate,force=True)
    current,report=data.cache_line(folder,payload(),generate)
    assert current==forced and current!=first and number==[1,2]
    assert report['cache']=='hit' and first.is_file()


@pytest.mark.parametrize('exception',[ValueError,OSError,RuntimeError])
def test_whisper_constructor_failures_retry_cpu(monkeypatch,exception):
    monkeypatch.setitem(sys.modules,'ctranslate2',SimpleNamespace(get_cuda_device_count=lambda:1))
    calls=[]
    def model(name,**options):
        calls.append(options['device'])
        if options['device']=='cuda':raise exception('backend unavailable')
        return options
    session=data.load_whisper(model)
    assert calls==['cuda','cpu'] and session.identity['device']=='cpu'


def test_lazy_segment_cuda_failure_retries_once_on_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules,'ctranslate2',SimpleNamespace(get_cuda_device_count=lambda:1))
    calls=[]
    class Model:
        def __init__(self,name,**options):self.device=options['device']
        def transcribe(self,*args,**kwargs):
            calls.append(self.device)
            def segments():
                if self.device=='cuda':raise OSError('cuBLAS unavailable')
                yield SimpleNamespace(text='hello')
            return segments(),None
    session=data.load_whisper(Model)
    segments,_=session.transcribe('fixture.wav')
    assert [x.text for x in segments]==['hello']
    assert calls==['cuda','cpu'] and session.identity['compute_type']=='int8' and session.fallbacks==1


def test_cache_records_effective_cpu_identity_and_remembers_fallback():
    folder=run_dir();planned=payload();effective={**planned['stt'],'device':'cpu','compute_type':'int8'}
    path,_=data.cache_line(folder,planned,lambda p:(100,np.full(20,.1,dtype=np.float32),dict(stt_identity=effective)))
    cpu_payload={**planned,'stt':effective}
    assert data.find_cached(folder,planned) is None
    assert data.find_cached(folder,cpu_payload)[0]==path
    assert data.preferred_stt(folder,planned['stt'])==effective


def test_legacy_generations_never_fill_current_model_cache():
    folder=run_dir();source=folder/'reviewed.wav';wavfile.write(source,100,np.full(20,.2,dtype=np.float32))
    called=[]
    def generate(p):
        called.append(True);return 100,np.full(20,.4,dtype=np.float32),dict(recall=1)
    adopted,report=data.cache_line(folder/'cache',payload(),generate,legacy=(source,dict(cache='legacy_adoption')))
    assert report['cache']=='legacy_adoption' and adopted.read_bytes()==source.read_bytes()
    repeated,report=data.cache_line(folder/'cache',payload(),generate,legacy=(source,dict(cache='legacy_adoption')))
    assert repeated==adopted and report['cache']=='legacy_hit'
    normal,report=data.cache_line(folder/'cache',payload(),generate)
    assert normal!=adopted and called==[True] and report['cache']=='miss'
    metadata=json.loads(adopted.with_name('metadata.json').read_text())
    assert metadata['payload']['legacy'] is True and metadata['payload']['model']['version']=='unrecorded'


@pytest.mark.parametrize('arguments',[['--out','../outside','--json'],['--takes','0','--json'],['--takes','invalid','--json']])
def test_json_arguments_do_not_escape_as_tracebacks(arguments,capsys):
    assert build.main(arguments)==2
    result=json.loads(capsys.readouterr().out)
    assert result['ok'] is False and result['issues'][0]['code'] in ('E_BAD_ARGUMENT','E_PATH_OUTSIDE_STUDIO')


def test_missing_line_text_has_exact_pointer(capsys):
    folder=run_dir();source=folder/'script.json'
    source.write_text(json.dumps(dict(lines=[dict(id='L1',speaker='guest')],cast={'guest':{'voice':'fixture'}})))
    assert build.main(['--script',source.relative_to(ROOT).as_posix(),'--out',(folder/'audio').relative_to(ROOT).as_posix(),'--json'])==2
    result=json.loads(capsys.readouterr().out)
    assert result['issues'][0]['code']=='E_BAD_ARGUMENT' and result['issues'][0]['path']=='/lines/0/text'


def test_weights_stt_and_take_policy_invalidate_cache_identity():
    folder=run_dir();line=dict(text='hello');cast={**data.VOICE_DEFAULTS,'voice':'fixture'}
    base=data.line_payload(ROOT,line,cast,model={'id':'fixture','version':'1','weights_sha256':'aaa'},takes=2,seed=1,rendered_text='hello',stt=payload()['stt'])
    changed=data.line_payload(ROOT,line,cast,model={'id':'fixture','version':'1','weights_sha256':'bbb'},takes=2,seed=1,rendered_text='hello',stt=payload()['stt'])
    assert data.payload_key(base)!=data.payload_key(changed)
    assert data.payload_key(base)!=data.payload_key({**base,'stt':{**base['stt'],'compute_type':'int8'}})
    assert data.payload_key(base)!=data.payload_key({**base,'take_policy':{**base['take_policy'],'threshold':.9}})


def test_new_synthesis_reports_missing_local_models_without_network():
    with pytest.raises(StudioInputError) as exc:
        data.require_model_cache(ROOT,dict(voice='fixture'),dict(weights_sha256=None))
    assert exc.value.issue['code']=='E_MODEL_MISSING' and exc.value.issue['path']=='/runtime/tts'


def test_legacy_missing_render_settings_require_explicit_opt_in():
    folder=run_dir();source=folder/'old.wav';wavfile.write(source,100,np.full(20,.1,dtype=np.float32))
    line=dict(id='L1',speaker='guest',text='hello');cast={**data.VOICE_DEFAULTS,'voice':'fixture'}
    timeline=dict(lines=[{**line,'audio_path':source.relative_to(ROOT).as_posix()}],cast={'guest':{'voice':'fixture'}})
    assert data.legacy_line(ROOT,timeline,line,cast) is None
    adopted=data.legacy_line(ROOT,timeline,line,cast,allow_unrecorded_settings=True)
    assert adopted[0]==source and 'frames_after_eos' in adopted[1]['unrecorded_render_settings']
