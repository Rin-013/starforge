"""Generic voice configuration and immutable, content-keyed line audio cache."""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import shutil
import time
import uuid

import numpy as np
from scipy.io import wavfile

from starforge.stage.inputs import StudioInputError, project_path, read_json

VOICE_DEFAULTS = dict(tempo=1.0, frames_after_eos=4, trim_threshold=.01, trim_pad=.03, extra_pause=0)
from starforge.project import ROOT
TAKE_POLICY = dict(id='best-word-recall/2', threshold=.95, tie_break='earliest', retry_rescore='cpu-all-takes')


def file_digest(path):
    path=project_path(ROOT,path,'/runtime/cache')
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def ffmpeg_runtime(root=ROOT):
    """Use a pinned project runtime, never an installed external imageio executable."""
    registry=Path(root)/'tools/starforge-ffmpeg/runtime.json'
    if not registry.is_file():
        raise StudioInputError('E_RUNTIME_MISSING','/runtime/ffmpeg','Provision the pinned project-local ffmpeg runtime.',str(registry))
    rec=read_json(root,registry,'/runtime/ffmpeg')
    executable=project_path(root,rec.get('path',''),'/runtime/ffmpeg')
    if rec.get('sha256')!=file_digest(executable):
        raise StudioInputError('E_RUNTIME_MISSING','/runtime/ffmpeg','Pinned ffmpeg executable hash does not match runtime.json.',rec.get('path'))
    return executable,dict(sha256=rec['sha256'],version=rec.get('version'))


def _snapshot_hash(folder):
    folder=Path(folder)
    files=sorted(p for pattern in ['snapshots/**/*','refs/**/*'] for p in folder.glob(pattern) if p.is_file())
    if not any(p.suffix in ('.safetensors','.bin','.pt','.pth') for p in files):return None
    return hashlib.sha256(json.dumps([(p.relative_to(folder).as_posix(),file_digest(p)) for p in files],separators=(',',':')).encode()).hexdigest()


def _has_weights(folder):
    return any(p.is_file() and p.suffix in ('.safetensors','.bin','.pt','.pth') for p in Path(folder).glob('snapshots/**/*'))


def cached_hf_prompt(root,prompt):
    bits=prompt[5:].split('/',2)
    if (len(bits)!=3 or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',part) for part in bits[:2]) or
            any(part in ('','.', '..') for part in bits[2].split('/')) or '\\' in bits[2] or ':' in bits[2]):
        raise StudioInputError('E_BAD_ARGUMENT','/cast/voice','Malformed hf:// voice prompt.',prompt)
    repo=Path(root)/'local-models/huggingface/hub'/f'models--{bits[0]}--{bits[1]}'
    ref=repo/'refs/main'
    if ref.is_file():
        revision=project_path(root,ref).read_text().strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]+',revision):raise StudioInputError('E_BAD_ARGUMENT','/runtime/voice','Invalid cached HF revision.')
        candidate=project_path(root,repo/'snapshots'/revision/bits[2],must_exist=False)
        return candidate if candidate.is_file() else None
    matches=sorted((repo/'snapshots').glob('*/'+bits[2]))
    return project_path(root,matches[-1]) if matches else None


def words(text):
    numbers = {"1": "one", "2": "two", "3": "three", "0": "zero"}
    return [numbers.get(t, t) for t in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))]


def normalize(audio):
    rms = float(np.sqrt(np.mean(audio**2)))
    if rms < 1e-6:
        return audio
    scaled = audio * (.08 / rms)
    peak = float(np.abs(scaled).max())
    return scaled * (.95/peak) if peak > .95 else scaled


def trim_silence(audio, threshold=.01, pad=.03, sr=24000):
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if not loud.size:
        return audio
    p = int(pad*sr)
    return audio[max(0, loud[0]-p):loud[-1]+p]


def resolve_cast(root, script):
    cast = dict(script.get("cast") or {})
    for line in script["lines"]:
        cast.setdefault(line["speaker"], {})
    resolved = {}
    for actor, raw in cast.items():
        if not isinstance(raw, dict):
            raise StudioInputError("E_BAD_ARGUMENT", "/cast", "Cast entries must be objects.", actor)
        presenter = raw.get("presenter", actor)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", presenter):
            raise StudioInputError("E_BAD_ARGUMENT", "/cast", "Invalid presenter id.", presenter)
        file = Path(root) / "presenters" / presenter / "profile.json"
        profile = read_json(root, file) if file.is_file() else {}
        voice = profile.get("voice", {})
        supplied = raw.get("voice")
        use_profile = supplied in (None, "profile") if not isinstance(supplied, dict) else False
        base = {**VOICE_DEFAULTS, **(voice if use_profile else {}), "voice": voice.get("prompt")}
        if isinstance(supplied, dict):
            base.update(supplied)
            base["voice"] = supplied.get("prompt", base["voice"])
        elif supplied not in (None, "profile"):
            base["voice"] = supplied
        base.update({k: v for k, v in raw.items() if k != "voice"})
        base["name"] = raw.get("name", profile.get("name", actor))
        if not isinstance(base.get("voice"),str) or not base['voice'].strip():
            raise StudioInputError("E_BAD_ARGUMENT", f"/cast/{actor}/voice", "Provide a voice prompt or a presenter profile.")
        for key in VOICE_DEFAULTS:
            value=base[key]
            if type(value) not in (int,float) or not np.isfinite(value) or value<0 or (key=='tempo' and value==0) or (key=='frames_after_eos' and type(value) is not int):
                raise StudioInputError('E_BAD_ARGUMENT',f'/cast/{actor}/{key}','Invalid finite voice setting.',value)
        if not isinstance(base['name'],str):raise StudioInputError('E_BAD_ARGUMENT',f'/cast/{actor}/name','Display name must be a string.')
        resolved[actor] = base
    return resolved


def model_identity():
    try:
        package_version = version("pocket-tts")
    except PackageNotFoundError:
        package_version = "not-installed"
    snapshots=ROOT/'local-models/huggingface/hub/models--kyutai--pocket-tts'
    return {"id": "pocket-tts/default", "version": package_version,"weights_sha256":_snapshot_hash(snapshots)}


def stt_identity(device='auto'):
    if device=='auto':
        try:
            import ctranslate2
            device='cuda' if ctranslate2.get_cuda_device_count()>0 else 'cpu'
        except (ImportError,RuntimeError,ValueError,OSError):device='cpu'
    def package(name):
        try:return version(name)
        except PackageNotFoundError:return 'not-installed'
    return dict(model='base.en',device=device,compute_type='float16' if device=='cuda' else 'int8',beam_size=5,
                implementation_version=package('faster-whisper'),backend_version=package('ctranslate2'),
                weights_sha256=_snapshot_hash(ROOT/'local-models/whisper/models--Systran--faster-whisper-base.en'))


def preferred_stt(cache_root,planned):
    """Reuse a known local CPU fallback for this exact model/backend environment."""
    for path in sorted((Path(cache_root)/'backend_fallbacks').glob('*.json'),reverse=True):
        try:
            record=json.loads(path.read_text())
            if record.get('requested')==planned:return record['effective']
        except (OSError,ValueError,KeyError):continue
    return planned


def require_model_cache(root,cast,model):
    expected=Path(root)/'local-models/huggingface/hub/models--kyutai--pocket-tts'
    if not model.get('weights_sha256') or not _has_weights(expected):
        raise StudioInputError('E_MODEL_MISSING','/runtime/tts','Pinned Pocket TTS weights are missing from the project cache; provision them before synthesis.',str(expected))
    whisper=Path(root)/'local-models/whisper'
    if not _has_weights(whisper/'models--Systran--faster-whisper-base.en'):
        raise StudioInputError('E_MODEL_MISSING','/runtime/stt','Whisper base.en weights are missing from the project cache.',str(whisper))
    prompt=cast['voice']
    if isinstance(prompt,str) and prompt.startswith('hf://'):
        if cached_hf_prompt(root,prompt) is None:
            raise StudioInputError('E_MODEL_MISSING','/runtime/voice','Voice prompt is absent from the project-local HF cache.',prompt)


def line_payload(root, line, cast, *, model, takes, seed, rendered_text, stt=None):
    voice = cast["voice"]
    # A changed local voice recording invalidates the cache even if its filename is unchanged.
    prompt_hash = None
    if isinstance(voice, str) and not voice.startswith(("hf://", "https://", "http://")):
        candidate = project_path(root, voice, must_exist=False)
        if candidate.is_file():
            prompt_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if isinstance(voice,str) and voice.startswith('hf://'):
        prompt=cached_hf_prompt(root,voice)
        if prompt is not None:prompt_hash=file_digest(prompt)
    tempo=cast.get('tempo',1)
    processor=None
    if abs(tempo-1)>=1e-3:_,processor=ffmpeg_runtime(root)
    return {"format": 2, "text": line["text"], "rendered_text": rendered_text,
            "voice": voice, "prompt_sha256": prompt_hash,
            "settings": {k: cast.get(k, v) for k, v in VOICE_DEFAULTS.items() if k != "extra_pause"},
            "model": model, "takes": takes, "seed": seed,"legacy":False,
            "stt":stt or stt_identity(),"take_policy":TAKE_POLICY,"tempo_processor":processor}


def payload_key(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def find_cached(cache_root, payload):
    folder = Path(cache_root) / payload_key(payload)
    records=[]
    for meta_file in folder.glob('*/metadata.json'):
        try:
            meta=json.loads(meta_file.read_text(encoding='utf-8'))
            records.append((meta.get('sequence',0),meta.get('created_ns',meta_file.stat().st_mtime_ns),meta_file,meta))
        except (OSError,ValueError):continue
    for _,_,meta_file,meta in sorted(records,key=lambda r:(r[0],r[1]),reverse=True):
        try:
            wav = meta_file.with_name("audio.wav")
            if meta.get("payload") == payload and meta.get("wav_sha256") == hashlib.sha256(wav.read_bytes()).hexdigest():
                return wav, meta.get("stt", {})
        except (OSError, ValueError):
            continue  # Incomplete or corrupt generations stay preserved, never become hits.
    return None


def cache_line(cache_root, payload, generate, *, force=False, legacy=None):
    legacy=legacy() if callable(legacy) and not force else legacy if not force else None
    if legacy is not None:
        source,legacy_report=legacy
        payload={**payload,'legacy':True,'legacy_source_sha256':file_digest(source),
                 'model':{'id':'legacy','version':'unrecorded'},'takes':None,'seed':None,
                 'stt':{'model':'legacy','device':'unrecorded','compute_type':'unrecorded'}}
    cached = find_cached(cache_root, payload) if not force else None
    if cached:
        return cached[0], {**cached[1], "cache": "legacy_hit" if payload.get('legacy') else "hit"}
    generation = Path(cache_root) / payload_key(payload) / uuid.uuid4().hex
    generation.mkdir(parents=True)
    path = generation / "audio.wav"
    if legacy is not None and not force:
        source, report = legacy
        shutil.copy2(source, path)
    else:
        sr, audio, report = generate(generation)
        wavfile.write(path, sr, audio.astype(np.float32))
    effective=report.get('stt_identity')
    if effective is not None and effective!=payload.get('stt'):
        fallback_folder=Path(cache_root)/'backend_fallbacks';fallback_folder.mkdir(parents=True,exist_ok=True)
        (fallback_folder/f'{time.time_ns():020}-{uuid.uuid4().hex}.json').write_text(json.dumps(dict(requested=payload.get('stt'),effective=effective),indent=2),encoding='utf-8')
        payload={**payload,'stt':effective}
        # Preserve the original generation and take evidence. The reusable copy is
        # indexed only under the effective backend, never mislabelled as CUDA.
        effective_generation=Path(cache_root)/payload_key(payload)/uuid.uuid4().hex
        effective_generation.mkdir(parents=True)
        shutil.copy2(path,effective_generation/'audio.wav')
        path=effective_generation/'audio.wav';generation=effective_generation
    sequence=0
    for existing in generation.parent.glob('*/metadata.json'):
        try:sequence=max(sequence,int(json.loads(existing.read_text()).get('sequence',0)))
        except (OSError,ValueError,TypeError):pass
    meta = {"payload": payload, "wav_sha256": file_digest(path), "stt": report,'created_ns':time.time_ns(),'sequence':sequence+1,
            'origin':'legacy' if payload.get('legacy') else 'synthesized'}
    (generation / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    return path, {**report, "cache": "legacy_adoption" if payload.get('legacy') else "miss"}


def ensure_mix(mix, length):
    if len(mix) >= length:
        return mix
    return np.pad(mix, (0, max(length, len(mix)*2)-len(mix)))


def save_result(requested_out, run_out, result):
    text=json.dumps(result,indent=2)+'\n'
    if run_out!=requested_out and (requested_out/'result.json').exists():
        shutil.copy2(requested_out/'result.json',run_out/'previous_result.json')
    (run_out/'result.json').write_text(text,encoding='utf-8')
    if run_out!=requested_out:
        (requested_out/'result.json').write_text(text,encoding='utf-8')


class WhisperFallback:
    """Eagerly consume lazy segments so CUDA DLL errors trigger the CPU retry."""
    def __init__(self,model_class,model,identity,cache):
        self.model_class=model_class;self.model=model;self.identity=identity;self.cache=cache;self.fallbacks=0
    def __getitem__(self,key):return self.model[key]
    def transcribe(self,*args,**kwargs):
        def consume():
            segments,info=self.model.transcribe(*args,**kwargs)
            return list(segments),info
        try:return consume()
        except (RuntimeError,ValueError,OSError):
            if self.identity['device']!='cuda':raise
            self.model=self.model_class('base.en',device='cpu',compute_type='int8',**self.cache)
            self.identity={**self.identity,'device':'cpu','compute_type':'int8'};self.fallbacks+=1
            return consume()


def load_whisper(model_class,device='auto'):
    """CUDA availability is optional; CPU int8 is a supported production path."""
    identity=stt_identity(device);cuda=identity['device']=='cuda'
    cache = dict(download_root=str(ROOT/'local-models/whisper'), local_files_only=True)
    if cuda:
        try:
            model=model_class("base.en", device="cuda", compute_type="float16", **cache)
            return WhisperFallback(model_class,model,identity,cache)
        except (RuntimeError,ValueError,OSError):
            pass
    model=model_class("base.en", device="cpu", compute_type="int8", **cache)
    return WhisperFallback(model_class,model,{**identity,'device':'cpu','compute_type':'int8'},cache)


def legacy_line(root, timeline_path, line, cast, *, allow_unrecorded_settings=False):
    """Explicit migration only: matching text and render settings, pinned source audio.

    Historical takes have no model-version/seed record. Passing --legacy-timeline
    explicitly adopts those reviewed takes; it never guesses from a bare L2.wav.
    """
    if not timeline_path:
        return None
    timeline = timeline_path if isinstance(timeline_path,dict) else read_json(root, timeline_path)
    source_line = next((x for x in timeline.get('lines', []) if x.get('id') == line['id']), None)
    if not source_line or any(source_line.get(k) != line.get(k) for k in ('speaker', 'text')):
        return None
    source_cast = timeline.get('cast', {}).get(line['speaker'], {})
    fields = ['voice', 'tempo', 'frames_after_eos', 'trim_threshold', 'trim_pad']
    unrecorded=[k for k in fields if k not in source_cast]
    if unrecorded and not allow_unrecorded_settings:return None
    if any(k in source_cast and source_cast[k] != cast.get(k) for k in fields):
        return None
    source_audio=source_line.get('audio_path',source_line.get('audio'))
    if not source_audio:return None
    path = project_path(root, source_audio)
    return path, dict(cache='legacy_adoption', recall=None, take=None, heard=None,
                      source=path.relative_to(Path(root).resolve()).as_posix(),
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      unrecorded_render_settings=unrecorded,
                      historical_model_version_and_seed='unrecorded; explicitly adopted')


def validate_script(script):
    def bad(path,message,got=None):raise StudioInputError('E_BAD_ARGUMENT',path,message,got)
    if not isinstance(script,dict):bad('/script','Script must be an object.')
    lines=script.get('lines')
    if not isinstance(lines,list) or not lines:bad('/lines','Script lines must be a nonempty array.')
    seen=set()
    for i,line in enumerate(lines):
        pointer=f'/lines/{i}'
        if not isinstance(line,dict):bad(pointer,'Line must be an object.')
        for key in ['id','speaker','text']:
            if not isinstance(line.get(key),str) or not line[key].strip():bad(pointer+'/'+key,'Provide a nonempty string.',line.get(key))
        if line['id'] in seen:raise StudioInputError('E_DUPLICATE_ID',pointer+'/id','Dialogue line ids must be unique.',line['id'])
        seen.add(line['id'])
        for key in ['pause_before','overlap','audio_gain']:
            if key in line and (type(line[key]) not in (int,float) or not np.isfinite(line[key]) or line[key]<0):bad(pointer+'/'+key,'Expected a finite nonnegative number.',line[key])
    if 'cast' in script and not isinstance(script['cast'],dict):bad('/cast','Cast must be an object.')
    script.setdefault('title','Untitled programme')
    return script
