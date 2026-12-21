"""Input guards of the stage: paths, avatar approval, caption frames and mouth tracks."""
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import pytest

from starforge.stage.inputs import StudioInputError, load_cast, output_path, project_path, source_frames
from starforge.lipsync.playback import validate_visemes

from starforge.project import ROOT


def fixture_root():
    root=ROOT/'output/starforge-review-tests'/uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


@pytest.mark.parametrize('value',['//host/share/model.vrm',r'\\host\share\model.vrm',r'\\?\C:\private\model.vrm'])
def test_network_paths_are_rejected_before_resolve(monkeypatch,value):
    with monkeypatch.context() as patch:
        patch.setattr(Path,'resolve',lambda *a,**kw:pytest.fail('Network path reached resolve'))
        with pytest.raises(StudioInputError):project_path(ROOT,value)


def test_output_cannot_write_into_source_tree():
    with pytest.raises(StudioInputError):output_path(ROOT,'production/new_render')
    assert output_path(ROOT,'output/new_render').is_relative_to(ROOT/'output')


@pytest.mark.parametrize('status,sidecar,allowed',[(None,True,False),('candidate',True,False),('approved',False,True)])
def test_real_registry_route_requires_approval_not_self_attested_sidecar(status,sidecar,allowed):
    root=fixture_root()
    model=root/'model.vrm';shutil.copy2(ROOT/'shared_assets/avatars/vrm/bo_body.vrm',model)
    if sidecar:
        model.with_suffix('.capabilities.json').write_text(json.dumps(dict(schema='starforge.avatar/1',status='approved',vrm_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),licence=dict(audited=True,commercial_ok=True),provenance={'fixture':True})))
    if status:
        profile=root/'presenters/guest/profile.json';profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps(dict(id='guest',avatar=dict(default='v1',variants=dict(v1=dict(vrm='model.vrm',status=status))))))
    entries=[dict(id='guest',vrm='model.vrm')]
    if allowed:assert load_cast(root,entries)[0]['metadata']['commercial_allowed']
    else:
        with pytest.raises(StudioInputError) as exc:load_cast(root,entries)
        assert exc.value.issue['code']=='E_AVATAR_LICENCE_UNAUDITED'


def test_caption_source_frame_indices_support_global_and_old_excerpt_names():
    for global_names in (False,True):
        root=fixture_root();frames=root/'frames';frames.mkdir()
        first=1680 if global_names else 0
        for index in range(first,first+2):(frames/f'{index:05}.png').touch()
        if global_names:(root/'render_manifest.json').write_text(json.dumps(dict(frame_range=[1680,1681],start=70)))
        selected=source_frames(frames,start=70,fps=24,count=2)
        assert [p.name for p,t in selected]==[f'{first:05}.png',f'{first+1:05}.png']
        assert [t for p,t in selected]==[70,70+1/24]


def test_audio_only_visemes_accept_null_text_hash_with_warning():
    warnings=[]
    doc=dict(schema='starforge.visemes/1',timebase='line_relative_seconds',frames_fps=24,channels=['aa','ih','ou','ee','oh'],weights=[[0]*5],wav_sha256='audio',text_sha256=None)
    assert validate_visemes(doc,audio_sha256='audio',text='optional text',warnings=warnings) is doc
    assert warnings[0]['code']=='W_VISEMES_TEXT_UNVERIFIED'
    with pytest.raises(StudioInputError):validate_visemes(doc,audio_sha256='different',text='optional text')
