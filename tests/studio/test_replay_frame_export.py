"""Portable frame-bundle contract tests with persistent project-local fixtures."""
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

pytest.importorskip('cv2')
pytest.importorskip('av')
pytest.importorskip('soundfile')
from starforge.replay import export
from starforge.replay.timeline import Timeline

from starforge.project import ROOT


def fixture(monkeypatch):
    folder=ROOT/'output/replay-export-tests'/uuid.uuid4().hex;folder.mkdir(parents=True)
    source=folder/'fixture.mp4';source.write_bytes(b'synthetic mock source; not decoded by these unit tests')
    class Renderer:
        def __init__(self,program,**kwargs):
            self.duration=.125;self.size=kwargs['size'];self.cue_table={}
            self.clip=SimpleNamespace(path=Path(program['clip']['path']),close=lambda:None)
            self.timeline=Timeline([],[Fraction(i,24) for i in range(24)],1)
        def frame_at(self,n):
            frame=np.zeros((self.size[1],self.size[0],3),np.uint8);frame[:,:,0]=n*20
            return frame,self.timeline.playback(Fraction(n,24)),None
    monkeypatch.setattr(export,'ProgramRenderer',Renderer)
    program={'clip':{'path':source.relative_to(ROOT).as_posix()},'duration':.125,'events':[]}
    theme={'font':'tools/fonts/demo.ttf'}
    out=folder/'bundle'
    result=export.export_program_frames(program,out,theme=theme,size=(96,54),fps=24,overlay_start=75)
    return folder,out,program,theme,result


def test_sequence_is_portable_and_stage_overlay_maps_program_clock(monkeypatch):
    folder,out,program,theme,result=fixture(monkeypatch)
    document=export.validate_frame_bundle(out/'index.json')
    assert document['schema']=='starforge.replay_frames/1' and document['frame_count']==3
    assert [f['file'] for f in document['frames']]==['frames/000000.png','frames/000001.png','frames/000002.png']
    assert [f['time'] for f in document['frames']]==[0,1/24,2/24]
    assert result['overlay']==dict(start=75,end=75.125,fps=24,screen='replay',frames_dir=(out/'frames').relative_to(ROOT).as_posix(),index=(out/'index.json').relative_to(ROOT).as_posix())
    assert all(not Path(f['file']).is_absolute() for f in document['frames'])


def test_existing_output_and_source_tree_outputs_are_rejected(monkeypatch):
    folder,out,program,theme,result=fixture(monkeypatch)
    before=(out/'index.json').read_bytes()
    with pytest.raises(ValueError):export.export_program_frames(program,out,theme=theme)
    with pytest.raises(ValueError):export.export_program_frames(program,ROOT/'production/forbidden_bundle',theme=theme)
    assert (out/'index.json').read_bytes()==before


@pytest.mark.parametrize('mutation',['hash','path','timestamp','dimensions','count'])
def test_invalid_index_is_rejected_without_touching_original(monkeypatch,mutation):
    import shutil
    folder,out,program,theme,result=fixture(monkeypatch)
    document=json.loads((out/'index.json').read_text());bad=folder/'invalid_case';shutil.copytree(out/'frames',bad/'frames')
    if mutation=='hash':document['frames'][0]['sha256']='0'*64
    elif mutation=='path':document['frames'][0]['file']='../outside.png'
    elif mutation=='timestamp':document['frames'][1]['time']=.7
    elif mutation=='dimensions':document['width']=100
    else:document['frame_count']=2
    (bad/'index.json').write_text(json.dumps(document))
    with pytest.raises(ValueError):export.validate_frame_bundle(bad/'index.json')
    assert export.validate_frame_bundle(out/'index.json')['ok']
