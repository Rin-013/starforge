"""Build episode audio: per-line TTS (STT-verified retakes) -> overlap-aware timeline, mix, captions.

python -m starforge.voice.tts.build_v3 --script SCRIPT.json --out output/NEW_DIR [--rerender id1,id2]
Outputs: immutable content-keyed WAVs; mix.wav (mono 48 kHz PCM16), timeline.json, captions.srt, result.json.
timeline.json: lines[] with speaker/start/duration/audio_path (+ gesture,
look_at, expression, text) and events[] (fan / gust / camera / fan_launch / sfx). Times are absolute seconds.
Line WAVs are reused by content/settings, with explicit reviewed legacy adoption available.
"""
import argparse
import json
import subprocess
import sys
import wave
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # run by path, in a process of its own
from starforge.project import ROOT
from starforge.voice.tts.build_data import (words, normalize, trim_silence, resolve_cast, model_identity,
                                           line_payload, cache_line, ensure_mix, load_whisper, legacy_line, save_result,
                                           ffmpeg_runtime, require_model_cache, stt_identity, preferred_stt, validate_script)
from starforge.stage.inputs import project_path, StudioInputError

OUT = None  # set by main
MIX_SR = 48000


def recall(want, heard):
    pool, miss = list(words(heard)), 0
    for w in words(want):
        if w in pool:
            pool.remove(w)
        else:
            miss += 1
    return 1 - miss / max(1, len(words(want)))


def tts_text(t):
    # Pocket TTS reads em-dashes/ellipses oddly; keep the words, soften punctuation.
    import re
    t = t.replace("—", ", ").replace("...", "").strip(" ,")
    # ALL-CAPS emphasis gets spelled out by the TTS ("HAIR" -> "H.A.R."): lowercase it, keep real acronyms.
    return re.sub(r"\b([A-Z]{2,})('S)?\b", lambda m: m.group(0) if m.group(1) in {"FAA"} else m.group(0).lower(), t)


def stretch(audio, sr, tempo):
    if abs(tempo - 1) < 1e-3:
        return audio
    executable,_=ffmpeg_runtime(ROOT)
    p = subprocess.run([str(executable), "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                        "-filter:a", f"atempo={tempo}", "-f", "f32le", "pipe:1"], input=audio.astype("<f4").tobytes(),
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype="<f4").copy()


def resample(audio, sr, target):
    if sr == target:
        return audio
    n = int(round(len(audio) * target / sr))
    return np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio).astype(np.float32)


def sfx(name, sr):
    rng = np.random.default_rng(7)
    if name == "bleep":
        t = np.arange(int(0.6 * sr)) / sr
        return (0.35 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    if name == "crash":  # original synthesized impact + rattle, illustrative only
        t = np.arange(int(1.1 * sr)) / sr
        noise = rng.normal(0, 1, len(t)).astype(np.float32)
        thump = np.sin(2 * np.pi * 70 * t) * np.exp(-t * 9)
        rattle = noise * np.exp(-t * 5) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 23 * t)))
        return (0.5 * thump + 0.35 * rattle).astype(np.float32)
    if name == "drumroll":  # original synthesized snare-ish roll + hit
        t = np.arange(int(1.6 * sr)) / sr
        hits = (np.sin(2 * np.pi * 18 * t * (1 + t)) > 0.6).astype(np.float32)
        roll = rng.normal(0, 1, len(t)).astype(np.float32) * np.convolve(hits, np.ones(200) / 200, mode="same") * 0.25 * (0.4 + t / 1.6)
        crash_t = t[t >= 1.35] - 1.35
        roll[-len(crash_t):] += rng.normal(0, 1, len(crash_t)).astype(np.float32) * np.exp(-crash_t * 6) * 0.4
        return roll.astype(np.float32)
    raise ValueError(name)


def two_shot(a, b, seats):
    x, y = sorted({a, b}, key=seats.index)
    return f"two_{x}_{y}"


def choose_shot(line, prior, start, seats):
    """Director's shot list. Cut to the speaker; vary shot size; never repeat the previous shot.
    Vocabulary (camera presets): ext_wide, wide, med_wide, two_<l>_<r>,
    med_<host>, cu_<host>, ecu_<host>, insert_dial, insert_fan, insert_photo, insert_ceiling."""
    spk = line["speaker"]
    prev = prior[-2] if len(prior) >= 2 else None  # prior[-1] is this line
    last_shot = prev.get("shot") if prev else None
    if line.get("shot"):
        return line["shot"]
    if prev is None or prev.get("seg") != line.get("seg"):
        return "wide" if prev else "ext_wide"
    overlapping = prev and start < prev["start"] + prev["duration"]
    if overlapping:
        three_way = len(prior) >= 3 and prior[-3]["start"] + prior[-3]["duration"] > start and \
            len({prior[-3]["speaker"], prev["speaker"], spk}) == 3
        shot = "med_wide" if three_way else (two_shot(spk, prev["speaker"], seats) if prev["speaker"] != spk else f"cu_{spk}")
    else:
        n_words = len(line["text"].split())
        ladder = [f"med_{spk}", f"cu_{spk}", f"ecu_{spk}"]
        if prev["speaker"] == spk and last_shot in ladder:  # same speaker continues: push in
            shot = ladder[min(2, ladder.index(last_shot) + 1)]
        elif line.get("expression") == "angry" or n_words <= 5:
            shot = f"cu_{spk}"
        elif n_words >= 16:
            shot = f"med_{spk}"
        else:
            shot = f"med_{spk}" if (len(prior) % 2) else f"cu_{spk}"
    if shot == last_shot:
        kind = shot.split("_")[0]
        shot = ({"med": "cu", "cu": "med", "ecu": "cu"}[kind] + "_" + spk) if kind in ("med", "cu", "ecu") else f"med_{spk}"
    return shot


INTERRUPT_OVERLAP = 0.45  # seconds of real co-speech: interrupter starts this long before the cut-off voice stops
DUCK_GAIN = 0.45         # outgoing voice level under the interrupter
MIN_HOLD = 0.9      # no shot on screen shorter than this (avoids flicker in the dial war)
DIAL_GAP = 3.0      # at most one dial insert per this many seconds


def voiced_seconds(clip, sr, thresh=0.02):
    """Time of the last voiced sample (ignores trailing trim padding / EOS silence)."""
    idx = np.flatnonzero(np.abs(clip) > thresh)
    return (idx[-1] + 1) / sr if idx.size else len(clip) / sr


def edit_cameras(events):
    """Editor pass over camera events: ration dial inserts, enforce a minimum hold, drop no-op cuts."""
    cams = sorted((e for e in events if e["type"] == "camera"), key=lambda e: e["time"])
    other = [e for e in events if e["type"] != "camera"]
    kept, last_dial = [], -1e9
    for e in cams:
        if e["shot"] == "insert_dial":
            if e["time"] - last_dial < DIAL_GAP:
                continue
            last_dial = e["time"]
        if kept and e["time"] - kept[-1]["time"] < MIN_HOLD:
            # too soon: the newer cut wins only if the held shot was a brief insert; otherwise drop it
            if kept[-1]["shot"].startswith("insert") and e["shot"] != kept[-1]["shot"]:
                e = dict(e, time=round(kept[-1]["time"] + MIN_HOLD, 3))
            else:
                continue
        if kept and kept[-1]["shot"] == e["shot"]:
            continue
        kept.append(e)
    return sorted(other + kept, key=lambda e: e["time"])


class AudioArgumentParser(argparse.ArgumentParser):
    def error(self,message):raise StudioInputError('E_BAD_ARGUMENT','/arguments',message)


def _build(argv=None) -> int:
    ap = AudioArgumentParser()
    ap.add_argument("--rerender", default="")
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument('--stt-device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--cache-dir", help="Project-relative immutable line cache (default: <out>/line_cache)")
    ap.add_argument("--legacy-timeline", help="Explicitly adopt matching reviewed legacy takes from this project timeline; unknown historical seed/model are recorded")
    ap.add_argument('--legacy-allow-unrecorded-settings',action='store_true',help='Explicitly adopt historical takes even when rendering settings were not recorded; mark those fields unknown')
    ap.add_argument("--out", required=True, help="project-relative output dir")
    ap.add_argument("--script", required=True, help="project-relative script JSON")
    args = ap.parse_args(argv)
    if args.takes<1:ap.error('--takes must be positive')
    force = set(filter(None, args.rerender.split(",")))
    global OUT
    requested_out=project_path(ROOT,args.out,must_exist=False)
    cache_root=project_path(ROOT,args.cache_dir,must_exist=False) if args.cache_dir else requested_out/'line_cache'
    OUT=requested_out
    if any((OUT/name).exists() for name in ['mix.wav','timeline.json','result.json']):
        OUT=requested_out/'builds'/datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        try:script = json.loads(project_path(ROOT,args.script).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:raise StudioInputError('E_BAD_ARGUMENT','/script','Script is not valid JSON.',str(exc)) from exc
        validate_script(script)
        script['cast']=resolve_cast(ROOT,script)
        seats=list(script['cast'])
        names={actor:spec['name'].upper() for actor,spec in script['cast'].items()}
        tts = stt = None
        states, report = {}, []
        clips = {};audio_paths={}
        model=model_identity()
        planned_stt=stt_identity(args.stt_device)
        selected_stt=preferred_stt(cache_root,planned_stt) if args.stt_device=='auto' else planned_stt
        legacy_timeline=json.loads(project_path(ROOT,args.legacy_timeline).read_text(encoding='utf-8')) if args.legacy_timeline else None
        for line in script["lines"]:
            cast = script["cast"][line["speaker"]]
            payload=line_payload(ROOT,line,cast,model=model,takes=args.takes,seed=args.seed,rendered_text=tts_text(line['text']),stt=stt.identity if stt else selected_stt)
            def generate(generation):
                nonlocal tts,stt
                require_model_cache(ROOT,cast,model)
                if tts is None:
                    for variable,folder in [('HF_HOME','huggingface'),('HF_HUB_CACHE','huggingface/hub'),('HUGGINGFACE_HUB_CACHE','huggingface/hub'),('TORCH_HOME','torch')]:
                        os.environ[variable]=str(ROOT/'local-models'/folder)
                    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
                    from faster_whisper import WhisperModel
                    from pocket_tts import TTSModel
                    tts=TTSModel.load_model()
                    stt=load_whisper(WhisperModel,device=selected_stt['device'])
                if line['speaker'] not in states:
                    states[line['speaker']]=tts.get_state_for_audio_prompt(cast['voice'])
                sr=tts.sample_rate;best=None;take_paths=[]
                import torch
                for take in range(1,args.takes+1):
                    torch.manual_seed(args.seed+take-1)
                    a=tts.generate_audio(states[line['speaker']],tts_text(line['text']),frames_after_eos=cast['frames_after_eos']).numpy()
                    a=trim_silence(normalize(stretch(a,sr,cast['tempo'])),threshold=cast['trim_threshold'],pad=cast['trim_pad'],sr=sr)
                    take_path=generation/f'take{take:02}.wav'
                    wavfile.write(take_path,sr,a.astype(np.float32))
                    take_paths.append(take_path);fallbacks_before=stt.fallbacks
                    heard=' '.join(s.text for s in stt.transcribe(str(take_path),language='en',beam_size=5)[0]).strip()
                    r=recall(line['text'],heard)
                    if stt.fallbacks!=fallbacks_before:
                        best=None
                        for prior_number,prior_path in enumerate(take_paths[:-1],1):
                            prior_heard=' '.join(s.text for s in stt.transcribe(str(prior_path),language='en',beam_size=5)[0]).strip()
                            prior_r=recall(line['text'],prior_heard)
                            if best is None or prior_r>best[0]:best=(prior_r,wavfile.read(prior_path)[1],prior_heard,prior_number)
                    if best is None or r>best[0]:best=(r,a,heard,take)
                    if r>=.95:break
                return sr,best[1],dict(recall=round(best[0],2),take=best[3],heard=best[2],stt_identity=stt.identity,take_policy=payload['take_policy'])
            legacy=(lambda:legacy_line(ROOT,legacy_timeline,line,cast,allow_unrecorded_settings=args.legacy_allow_unrecorded_settings)) if legacy_timeline else None
            path,line_report=cache_line(cache_root,payload,generate,force=line['id'] in force,legacy=legacy)
            sr,a=wavfile.read(path)
            if np.issubdtype(a.dtype,np.integer):a=a.astype(np.float32)/max(abs(np.iinfo(a.dtype).min),np.iinfo(a.dtype).max)
            clips[line['id']]=(a.astype(np.float32),sr)
            audio_paths[line['id']]=path.relative_to(ROOT).as_posix()
            report.append(dict(id=line['id'],**line_report))
            print(f"{line['id']}: {line_report}",file=sys.stderr if args.json else sys.stdout,flush=True)

        # Timeline with overlaps
        tl_lines, events, cursor_end, t_prev_start = [], [], 0.0, 0.0
        mix = np.zeros(0, dtype=np.float32)
        prev_line, prev_s, prev_clip = None, 0, None
        for line in script["lines"]:
            a, sr = clips[line["id"]]
            dur = len(a) / sr
            ov = line.get("overlap", 0)
            cut_off = prev_line is not None and prev_line["text"].rstrip().endswith("—") and prev_line["speaker"] != line["speaker"]
            if cut_off:  # an interruption must be heard as one, both voices at once
                ov = max(ov, INTERRUPT_OVERLAP)
            if ov > 0 and tl_lines:
                voiced_end = t_prev_start + voiced_seconds(prev_clip, MIX_SR) if prev_clip is not None else cursor_end
                onset = np.flatnonzero(np.abs(a) > 0.02)
                onset = onset[0] / sr if onset.size else 0.0  # incoming line's own lead-in silence
                start = max(t_prev_start + 0.4, min(cursor_end, voiced_end) - ov - onset)
            else:
                start = cursor_end + line.get("pause_before", 0.12) + script["cast"][line["speaker"]].get("extra_pause", 0)
            a48 = resample(a, sr, MIX_SR)
            s = int(start * MIX_SR)
            mix=ensure_mix(mix,s+len(a48))
            mix[s:s + len(a48)] += a48 * float(line.get("audio_gain", 1.0))
            if cut_off and prev_clip is not None and s < prev_s + len(prev_clip):
                # outgoing voice keeps going under the interrupter, ducked (no hard cut)
                tail = prev_clip[s - prev_s:]
                ramp = np.minimum(1, np.arange(len(tail)) / (0.08 * MIX_SR)) * (1 - DUCK_GAIN)
                mix[s:s + len(tail)] -= tail * ramp
            prev_line, prev_s, prev_clip = line, s, a48 * float(line.get("audio_gain", 1.0))
            if line.get("sfx_under") == "fan_high":  # original synthesized roar under the line, illustrative only
                n = len(a48) + int(0.3 * MIX_SR)
                rng = np.random.default_rng(310)
                noise = np.convolve(rng.normal(0, 1, n).astype(np.float32), np.ones(9, dtype=np.float32) / 9, mode="same")
                tt = np.arange(n) / MIX_SR
                roar = (noise * 0.24 + np.sin(2 * np.pi * 95 * tt) * 0.055) * np.minimum(1, np.minimum(tt / .15, (tt[-1] - tt) / .15))
                mix=ensure_mix(mix,s+n)
                mix[s:s + n] += roar.astype(np.float32)
                events.append({"type": "sfx", "time": round(start, 3), "name": "fan_high"})
            end = start + dur
            tl_lines.append({k: line[k] for k in ("id", "speaker", "text", "gesture", "look_at", "expression", "caption") if k in line} |
                            {"start": round(start, 3), "duration": round(dur, 3), "audio_path": audio_paths[line['id']], "seg": line.get("seg")})
            if "fan" in line:
                events.append({"type": "fan", "time": round(start + 0.1, 3), "setting": line["fan"]})
            if line.get("gust"):
                events.append({"type": "gust", "time": round(start + 0.3, 3)})
            shot = choose_shot(line, tl_lines, start,seats)
            tl_lines[-1]["shot"] = shot
            events.append({"type": "camera", "time": round(max(0, start - 0.05), 3), "shot": shot})
            if shot.split("_")[0] in ("wide", "ext", "insert") and dur > 2.2:
                # establisher/insert is brief: then cut to whoever is talking
                hold = 2.5 if shot == "insert_photo" else 1.3
                follow = f"med_{line['speaker']}" if line.get("expression") != "angry" else f"cu_{line['speaker']}"
                events.append({"type": "camera", "time": round(start + min(hold, dur / 2), 3), "shot": follow})
                tl_lines[-1]["shot"] = follow  # next line's 'no repeat' rule compares against what's on screen at the end
            if "fan" in line and not shot.startswith("insert"):
                # brief dial insert on the click, then back to the speaker
                events.append({"type": "camera", "time": round(start + 0.05, 3), "shot": "insert_dial"})
                events.append({"type": "camera", "time": round(start + 0.75, 3), "shot": shot})
            cursor_end = max(cursor_end, end)
            t_prev_start = start
            if line.get("sfx_after"):
                fx = sfx(line["sfx_after"], MIX_SR)
                s2 = int(cursor_end * MIX_SR)
                mix=ensure_mix(mix,s2+len(fx))
                mix[s2:s2 + len(fx)] += fx
                events.append({"type": "sfx", "time": round(cursor_end, 3), "name": line["sfx_after"]})
                if line.get("event_after"):
                    events.append({"type": line["event_after"], "time": round(cursor_end, 3)})
                    if line["event_after"] == "fan_launch":  # show where it went before anyone comments
                        events.append({"type": "camera", "time": round(cursor_end + 0.35, 3), "shot": "insert_ceiling"})
                        events.append({"type": "camera", "time": round(cursor_end + 1.6, 3), "shot": "ext_wide"})
                cursor_end += len(fx) / MIX_SR
        events = edit_cameras(events)
        total = cursor_end + 1.5
        mix=ensure_mix(mix,int(total*MIX_SR))
        mix = mix[:int(total * MIX_SR)]
        peak = float(np.abs(mix).max())
        if peak > 0.95:
            mix *= 0.95 / peak
        with wave.open(str(OUT / "mix.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(MIX_SR)
            w.writeframes((mix * 32767).astype("<i2").tobytes())

        def stamp(x):
            h, m = divmod(int(x), 3600); m, s = divmod(m, 60)
            return f"{h:02}:{m:02}:{s:02},{int(round((x % 1) * 1000)) % 1000:03}"
        srt = "\n\n".join(f"{i+1}\n{stamp(l['start'])} --> {stamp(l['start'] + l['duration'])}\n{names[l['speaker']]}: {l.get('caption', l['text'])}"
                          for i, l in enumerate(tl_lines)) + "\n"
        (OUT / "captions.srt").write_text(srt, encoding="utf-8")
        overlaps = sum(1 for a, b in zip(tl_lines, tl_lines[1:]) if b["start"] < a["start"] + a["duration"])
        timeline = {"schema_version": 3, "title": script["title"], "mix": (OUT/'mix.wav').relative_to(ROOT).as_posix(), "duration": round(total, 3),
                    "credits_start": round(cursor_end, 3), "lines": tl_lines, "events": sorted(events, key=lambda e: e["time"]),
                    "cast": script["cast"]}
        (OUT / "timeline.json").write_text(json.dumps(timeline, indent=1, ensure_ascii=False), encoding="utf-8")
        (OUT / "stt_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        low = [r["id"] for r in report if r.get("recall") is not None and r["recall"] < 0.9]
        result=dict(ok=True,timeline=(OUT/'timeline.json').relative_to(ROOT).as_posix(),mix=timeline['mix'],stt_report=(OUT/'stt_report.json').relative_to(ROOT).as_posix(),issues=[])
        save_result(requested_out,OUT,result)
        print(json.dumps(result) if args.json else f"duration {total:.1f}s, {len(tl_lines)} lines, {overlaps} overlapping starts, peak-normalised; low-recall lines: {low}")
        return 0
    except Exception as exc:
        result=dict(ok=False,timeline=None,mix=None,stt_report=None,issues=[getattr(exc,'issue',dict(code='E_TTS_FAILED',severity='error',path='',message=str(exc),auto_fixable=False))])
        save_result(requested_out,OUT,result)
        print(json.dumps(result) if args.json else str(exc),file=sys.stdout if args.json else sys.stderr)
        return 2



def main(argv=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    try:return _build(arguments)
    except (StudioInputError,ValueError,TypeError,OSError) as exc:
        result=dict(ok=False,timeline=None,mix=None,stt_report=None,issues=[getattr(exc,'issue',dict(code='E_BAD_ARGUMENT',severity='error',path='/arguments',message=str(exc),auto_fixable=False))])
        print(json.dumps(result) if '--json' in arguments else str(exc),file=sys.stdout if '--json' in arguments else sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
