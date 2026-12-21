"""Audio integration checks use a deterministic fake synthesizer; preserve all fixtures."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np

from starforge.voice.tts import build_v3 as build
from starforge.voice.tts import build_data

from starforge.project import ROOT


def new_run():
    run = ROOT / 'output/starforge-audio-tests' / datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    run.mkdir(parents=True)
    return run


def test_editing_l2_regenerates_only_l2_and_retains_previous_mix(monkeypatch):
    run = new_run()
    script = dict(title='Generic cast test', cast={'host': {'voice': 'fixture'}, 'guest': {'voice': 'fixture2'}},
                  lines=[dict(id=f'L{i}', speaker='guest' if i == 2 else 'host', text=f'Line {i}.') for i in range(1, 4)])
    source = run/'script.json'
    source.write_text(json.dumps(script), encoding='utf-8')
    real_cache = build_data.cache_line
    generated = []
    def fake_cache(cache_root, payload, generate, **kwargs):
        def fake_generation(folder):
            generated.append(payload['text'])
            return 100, np.full(20, .1, dtype=np.float32), dict(recall=1., take=1, heard=payload['text'])
        return real_cache(cache_root, payload, fake_generation, **kwargs)
    monkeypatch.setattr(build, 'cache_line', fake_cache)
    monkeypatch.setattr(build, 'model_identity', lambda: dict(id='fixture', version='1'))
    monkeypatch.setattr(build, 'MIX_SR', 100)
    args = ['--script', source.relative_to(ROOT).as_posix(), '--out', (run/'audio').relative_to(ROOT).as_posix(), '--json', '--takes', '1']
    assert build.main(args) == 0
    original = json.loads((run/'audio/timeline.json').read_text())
    mix = ROOT/original['mix']
    mix_hash = hashlib.sha256(mix.read_bytes()).hexdigest()
    original_paths = {x['id']: x['audio_path'] for x in original['lines']}
    assert build.main(args) == 0
    assert generated == ['Line 1.', 'Line 2.', 'Line 3.']
    script['lines'][1]['text'] = 'Changed second line.'
    changed = run/'changed_script.json'
    changed.write_text(json.dumps(script), encoding='utf-8')
    args[1] = changed.relative_to(ROOT).as_posix()
    assert build.main(args) == 0
    assert generated == ['Line 1.', 'Line 2.', 'Line 3.', 'Changed second line.']
    newest = sorted((run/'audio/builds').glob('*/timeline.json'))[-1]
    updated = json.loads(newest.read_text())
    updated_paths = {x['id']: x['audio_path'] for x in updated['lines']}
    assert updated_paths['L1'] == original_paths['L1']
    assert updated_paths['L3'] == original_paths['L3']
    assert updated_paths['L2'] != original_paths['L2']
    assert all((ROOT/p).is_file() for p in original_paths.values())
    assert hashlib.sha256(mix.read_bytes()).hexdigest() == mix_hash
    assert json.loads(newest.with_name('result.json').read_text())['ok'] is True


def test_mix_can_extend_past_400_seconds(monkeypatch):
    run = new_run()
    source = run/'script.json'
    source.write_text(json.dumps(dict(title='Long programme', cast={'visitor': {'voice': 'fixture'}},
                                     lines=[dict(id='L1', speaker='visitor', text='Hello.', pause_before=401)])))
    real_cache = build_data.cache_line
    monkeypatch.setattr(build, 'cache_line', lambda root, payload, gen, **kw:
                        real_cache(root, payload, lambda folder: (100, np.full(20, .1, dtype=np.float32),
                                                                 dict(recall=1, take=1, heard='Hello.')), **kw))
    monkeypatch.setattr(build, 'MIX_SR', 100)
    assert build.main(['--script', source.relative_to(ROOT).as_posix(), '--out', (run/'audio').relative_to(ROOT).as_posix()]) == 0
    with wave.open(str(run/'audio/mix.wav')) as wav:
        assert wav.getnframes()/wav.getframerate() > 400


def test_whisper_falls_back_after_cuda_initialization_failure(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ctranslate2', SimpleNamespace(get_cuda_device_count=lambda: 1))
    calls = []
    def model(name, **options):
        calls.append(options)
        if options['device'] == 'cuda':
            raise RuntimeError('CUDA unavailable')
        return options
    result = build_data.load_whisper(model)
    assert result['device'] == 'cpu' and result['compute_type'] == 'int8'
    assert result['local_files_only'] is True
    assert Path(result['download_root']).is_relative_to(ROOT)
    assert [x['device'] for x in calls] == ['cuda', 'cpu']


def test_json_failure_is_written_without_loading_models(capsys):
    run=new_run()
    source=run/'bad_script.json'
    source.write_text(json.dumps(dict(title='Bad script',cast={'visitor':{'voice':'fixture'}},
                                     lines=[dict(id='L1',speaker='visitor',text='First.'),
                                            dict(id='L1',speaker='visitor',text='Second.')])))
    assert build.main(['--script',source.relative_to(ROOT).as_posix(),'--out',(run/'audio').relative_to(ROOT).as_posix(),'--json'])==2
    result=json.loads((run/'audio/result.json').read_text())
    assert result['ok'] is False
    assert result['issues'][0]['code']=='E_DUPLICATE_ID'
    assert json.loads(capsys.readouterr().out)==result
