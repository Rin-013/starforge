"""Export a rendered replay program as a portable screen-texture frame bundle."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import time

from PIL import Image

from .render import ProgramRenderer

from starforge.project import ROOT
SCHEMA='starforge.replay_frames/1'


def _path(value, *, root=ROOT, exists=True):
    if str(value).replace('\\','/').startswith('//'):raise ValueError('Network/device paths are not frame-bundle inputs')
    root=Path(root).resolve();lexical=Path(os.path.abspath(root/value))
    if not lexical.is_relative_to(root):raise ValueError('Frame-bundle path outside its root')
    path=lexical.resolve()
    if not path.is_relative_to(root):raise ValueError('Frame-bundle link outside its root')
    if exists and not path.is_file():raise ValueError(f'Missing frame-bundle file: {path}')
    return path


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_program_frames(program: dict, output_dir, *, theme: dict, size=(1280,720), fps=30,
                          layout='monitor', overlay_start=0., screen='replay', chrome=True) -> dict:
    """Produce frames/000000.png.., index.json and a Stage replay overlay entry.

    PNG/index paths are relative to the bundle. The returned frames_dir/index
    paths are relative to the project for insertion into render-doc overlays.
    A new directory under output/ is mandatory; previous output is never reused.
    """
    out=_path(output_dir,exists=False)
    if not out.is_relative_to(ROOT/'output') or out.exists():raise ValueError('Choose a new output directory under output/')
    if type(fps) is not int or not 1<=fps<=240:raise ValueError('Export fps must be an integer in 1..240')
    if len(size)!=2 or any(type(v) is not int or v<=0 for v in size):raise ValueError('Export dimensions must be positive integers')
    if type(overlay_start) not in (int,float) or not math.isfinite(overlay_start) or overlay_start<0:raise ValueError('Overlay start must be finite and nonnegative')
    if not isinstance(screen,str) or not screen:raise ValueError('Screen must have a name')
    source=copy.deepcopy(program)
    source['clip']['path']=str(_path(source['clip']['path']))
    for section,keys in [('cues',('timeline','word_timings')),('captions',('timeline','word_timings'))]:
        for key in keys:
            if source.get(section,{}).get(key):source[section][key]=str(_path(source[section][key]))
    local_theme=dict(theme)
    if not local_theme.get('font'):raise ValueError('Replay export needs an explicit project-local theme font')
    local_theme['font']=str(_path(local_theme['font']))
    renderer=ProgramRenderer(source,theme=local_theme,layout=layout,size=size,fps=fps,chrome=chrome)
    try:
        duration=renderer.duration
        if not math.isfinite(duration) or duration<=0:raise ValueError('Replay duration must be finite and positive')
        nframes=math.ceil(Fraction(str(duration))*fps)
        (out/'frames').mkdir(parents=True)
        records=[];started=time.monotonic()
        for index in range(nframes):
            frame,pb,_=renderer.frame_at(index)
            filename=f'frames/{index:06}.png';path=out/filename
            Image.fromarray(frame).save(path,compress_level=1)
            records.append(dict(frame=index,time=index/fps,file=filename,sha256=_digest(path),source_frame=pb.frame_index,
                source_time=float(pb.source_time),status=pb.status,speed=float(pb.rate),
                drawings=[dict(id=d['id'],reveal=reveal,opacity=opacity) for d,reveal,opacity in renderer.timeline.drawings(Fraction(index,fps))]))
        cue_provenance={key:{k:v for k,v in cue.items() if k in ('audio_sha256','text_sha256','timing_source','timing_reviewed')} for key,cue in (renderer.cue_table or {}).items()}
        document=dict(schema=SCHEMA,ok=True,timebase='program_seconds',fps=fps,frame_count=nframes,duration=duration,
            width=size[0],height=size[1],frames_dir='frames',first_index=0,frame_pattern='%06d.png',layout=layout,
            screen=screen,source_clip_sha256=_digest(renderer.clip.path),
            program_sha256=hashlib.sha256(json.dumps(program,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
            cue_provenance=cue_provenance,frames=records,render_seconds=time.monotonic()-started)
        (out/'index.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8')
        overlay=dict(start=overlay_start,end=overlay_start+duration,frames_dir=(out/'frames').relative_to(ROOT).as_posix(),
                     fps=fps,screen=screen,index=(out/'index.json').relative_to(ROOT).as_posix())
        result=dict(ok=True,index=(out/'index.json').relative_to(ROOT).as_posix(),frame_count=nframes,overlay=overlay)
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        return result
    finally:renderer.clip.close()


def validate_frame_bundle(index_path) -> dict:
    """Validate schema/times, exact sequence names, dimensions and PNG hashes."""
    index=_path(index_path);root=index.parent
    document=json.loads(index.read_text(encoding='utf-8'))
    if document.get('schema')!=SCHEMA or document.get('ok') is not True:raise ValueError('Expected completed starforge.replay_frames/1')
    fps=document.get('fps');count=document.get('frame_count');frames=document.get('frames')
    if type(fps) is not int or not 1<=fps<=240 or type(count) is not int or count<=0 or not isinstance(frames,list) or len(frames)!=count:raise ValueError('Invalid replay-frame count/fps')
    if document.get('timebase')!='program_seconds' or document.get('frames_dir')!='frames' or document.get('frame_pattern')!='%06d.png' or document.get('first_index')!=0:raise ValueError('Invalid replay-frame timebase/layout')
    duration=document.get('duration')
    if type(duration) not in (int,float) or not math.isfinite(duration) or duration<=0 or math.ceil(Fraction(str(duration))*fps)!=count:raise ValueError('Invalid replay-frame duration')
    if len(list((root/'frames').glob('*.png')))!=count:raise ValueError('Replay frame sequence has missing or extra PNGs')
    for index,record in enumerate(frames):
        if record.get('frame')!=index or record.get('file')!=f'frames/{index:06}.png':raise ValueError('Replay frame names/order do not match index')
        timestamp=record.get('time')
        if type(timestamp) not in (int,float) or not math.isfinite(timestamp) or abs(timestamp-index/fps)>1e-9:raise ValueError('Replay frame timestamp does not match fps')
        path=_path(record['file'],root=root)
        if _digest(path)!=record.get('sha256'):raise ValueError('Replay frame hash mismatch')
        with Image.open(path) as image:
            if image.size!=(document.get('width'),document.get('height')):raise ValueError('Replay frame dimensions mismatch')
            image.verify()
    return document
