"""Compile telestration against explicit, hash-verified dialogue word timings.

The dialogue/program clock never rewinds with footage. This module does not run
ASR, synthesize speech, estimate word durations, or write timing sidecars.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
from pathlib import Path

from starforge.captions import compile_spoken_captions
from starforge.replay.cues import CueError, resolve_time
from starforge.replay.timeline import DRAWING

from starforge.project import ROOT


def _input(root, value):
    if str(value).replace('\\','/').startswith('//'):
        raise CueError('Network/device paths are not dialogue inputs')
    lexical=Path(os.path.abspath(Path(root)/value))
    if not lexical.is_relative_to(Path(root).resolve()):raise CueError('Dialogue input outside project')
    path=lexical.resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():raise CueError('Missing or project-external dialogue input')
    return path


def word_cue_table(timeline: dict, timings: dict, *, root=ROOT) -> dict:
    """Absolute program times from the existing v1 line-relative word format.

    Each line needs matching audio_sha256 and text_sha256. Authored synthetic
    fixture timings stay marked unreviewed; matching hashes are provenance, not
    a claim that the words have been listened to or aligned by ASR.
    """
    lines=[{k:v for k,v in line.items() if k!='caption'} for line in timeline.get('lines',[])]
    # Reuse the caption alignment checks for word order, text, duration and gaps.
    compile_spoken_captions({**timeline,'lines':lines},timings)
    result={}
    for line in lines:
        entry=timings.get('lines',{}).get(line['id'],{})
        if not entry.get('audio_sha256') or not entry.get('text_sha256'):
            raise CueError(f"Missing audio/text provenance for {line['id']}")
        source=_input(root,line.get('audio_path',line.get('audio','')))
        if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['audio_sha256']:
            raise CueError(f"Stale dialogue audio for {line['id']}")
        if hashlib.sha256(line['text'].encode('utf-8')).hexdigest()!=entry['text_sha256']:
            raise CueError(f"Stale dialogue text for {line['id']}")
        start=float(line['start'])
        result[line['id']]=dict(start=start,end=start+float(line['duration']),speaker=line.get('speaker'),text=line['text'],
            words=[{**word,'start':start+word['start'],'end':start+word['end']} for word in entry['words']],
            audio_sha256=entry['audio_sha256'],text_sha256=entry['text_sha256'],
            timing_reviewed=timings.get('reviewed') is True,timing_source=timings.get('source','explicit_word_timings'))
    return result


def compile_word_events(events: list[dict], table: dict, *, word_edge='end') -> list[dict]:
    """Resolve event at/draw_until/until on the program clock, preserving anchors.

    Word/phrase anchors default to their END, so the drawing cannot anticipate
    the referenced word. ``freeze`` aliases pause; ``rewind`` is an explicit
    seek to ``source_time`` (not reverse-rate playback).
    """
    if word_edge not in ('start','end'):raise CueError('word_edge must be start or end')
    result=[]
    for index,event in enumerate(events):
        resolved=copy.deepcopy(event)
        anchor=resolved.get('at')
        if isinstance(anchor,dict):
            anchor=dict(anchor)
            if 'word' in anchor or 'phrase' in anchor:anchor.setdefault('edge',word_edge)
            resolved['cue_spec']=anchor
            resolved['at']=resolve_time(anchor,table)
        if resolved.get('type') in ('freeze','rewind'):
            resolved['transport_command']=resolved['type']
            resolved['type']='pause' if resolved['type']=='freeze' else 'seek'
        for field,target in [('draw_until','draw_duration'),('until','duration')]:
            if field not in resolved:continue
            if resolved.get('type') not in DRAWING:raise CueError(f'event[{index}] {field} is only supported for drawings')
            edge=resolved.pop(field)
            if isinstance(edge,dict):
                edge=dict(edge)
                if 'word' in edge or 'phrase' in edge:edge.setdefault('edge',word_edge)
            end=resolve_time(edge,table)
            start=resolved.get('at')
            if type(start) not in (int,float) or type(end) not in (int,float) or not math.isfinite(start) or not math.isfinite(end) or end<=start:
                raise CueError(f'event[{index}] {field} must resolve after at')
            resolved[field+'_spec']=edge
            resolved[target]=round(end-start,6)
        if 'duration' in resolved and 'draw_duration' in resolved and resolved['duration']<resolved['draw_duration']:
            raise CueError(f'event[{index}] drawing expires before its draw-on finishes')
        result.append(resolved)
    return result
