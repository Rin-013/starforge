"""The speech stages of a plan: line audio (tts), word times and mouth shapes."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping

from starforge import cache as _cache

from starforge.project import ROOT

from .stage_kit import (
    _cache_state, _clean, _forced, _issue, _json_file, _per_line, _report, _store, _VOICE_NON_ACOUSTIC, _wav_seconds,
    inside, PlanFailed, rel, RUNTIME, STAGE_VERSIONS, TTS_TAKES)


# ----------------------------------------------------------------------------------------- tts
def _voice_spec(voice: Any) -> Any:
    """The parts of a v3 cast voice that change the sound (licence/provisional/notes do not)."""
    if not isinstance(voice, Mapping):
        return voice
    return {k: v for k, v in voice.items() if k not in _VOICE_NON_ACOUSTIC}


def _speaker_prompts(doc: Mapping, voices: Mapping) -> dict:
    """{speaker: voice prompt} - a cast voice given inline, or the presenter profile's prompt for 'profile'
    (resolved through the registry, as build_v3 does)."""
    out: dict = {}
    need = []
    for spk, v in voices.items():
        if isinstance(v, Mapping):
            out[spk] = v.get("voice")
        elif isinstance(v, str) and v not in ("", "profile"):
            out[spk] = v
        else:
            need.append(spk)
    if need:
        try:
            from starforge.registry import describe
            show = doc.get("show") if isinstance(doc.get("show"), str) else None
            reg = describe(show=show, section="voices")
            by_p = {x.get("presenter"): x.get("prompt") for x in reg.get("voices") or [] if isinstance(x, Mapping)}
        except Exception:
            by_p = {}
        pres = {c.get("id"): c.get("presenter") or c.get("id") for c in doc.get("cast") or [] if isinstance(c, Mapping)}
        for spk in need:
            out[spk] = by_p.get(pres.get(spk, spk))
    return out


_BUILD_V3_VOICE_DEFAULTS = {"tempo": 1.0, "frames_after_eos": 4, "trim_threshold": 0.01, "trim_pad": 0.03,
                            "extra_pause": 0}     # build_data.VOICE_DEFAULTS when it cannot be imported


def _profile_voice_settings(doc: Mapping, voices: Mapping) -> dict:
    """{speaker: the presenter profile's acoustic voice settings} for every speaker whose cast voice is a
    reference to the profile (``"profile"`` or none), which build_v3's resolve_cast expands into the profile's
    prompt, tempo and trim settings. The cast value alone is just the string 'profile', so a TTS cache key
    without these settings never saw a profile tempo change (a re-voice after a tempo change of 1.0 -> 0.92 was a
    cache hit on the old take). Inline voices (objects) and built-in voice names carry their settings in the
    cast value and are left out. Read through the registry (``describe(section='voices')``), like the prompts."""
    need = [spk for spk, v in voices.items() if v in (None, "", "profile") or v == {}]
    if not need:
        return {}
    try:
        from starforge.registry import describe
        show = doc.get("show") if isinstance(doc.get("show"), str) else None
        reg = describe(show=show, section="voices")
        by_p = {x.get("presenter"): x for x in reg.get("voices") or [] if isinstance(x, Mapping)}
    except Exception:
        by_p = {}
    pres = {c.get("id"): c.get("presenter") or c.get("id") for c in doc.get("cast") or [] if isinstance(c, Mapping)}
    out: dict = {}
    for spk in need:
        v = by_p.get(pres.get(spk, spk))
        if not isinstance(v, Mapping):
            continue
        d = {"engine": v.get("engine"), "prompt": v.get("prompt"), "tempo": v.get("tempo", 1.0),
             **dict(v.get("params") or {})}
        out[spk] = {k: x for k, x in sorted(d.items()) if k not in _VOICE_NON_ACOUSTIC}
    return out


def _build_v3_voice_defaults() -> dict:
    try:
        from starforge.voice.tts.build_data import VOICE_DEFAULTS
        return dict(VOICE_DEFAULTS)
    except Exception:  # pragma: no cover - production tree missing
        return dict(_BUILD_V3_VOICE_DEFAULTS)


class _LineCacheProvenance:
    """What build_v3's own line cache (``<state>/tts_lines/<key>/<gen>/metadata.json``) recorded about the
    WAVs it made, indexed by WAV sha256: the voice prompt and the voice settings each take was synthesized
    with. Used to check a TTS cache entry written before the key carried the profile voice settings."""

    def __init__(self):
        self._by_sha: dict | None = None

    def payload(self, wav_sha: str) -> dict | None:
        if self._by_sha is None:
            self._by_sha = {}
            root = _cache.state_dir() / "tts_lines"
            for m in sorted(root.glob("*/*/metadata.json")) if root.is_dir() else []:
                d = _json_file(m)
                if isinstance(d, Mapping) and isinstance(d.get("payload"), Mapping) and d.get("wav_sha256"):
                    self._by_sha.setdefault(d["wav_sha256"], dict(d["payload"]))
        return self._by_sha.get(wav_sha)


def _legacy_take_matches(entry, settings: Mapping, prov: _LineCacheProvenance) -> tuple[bool, str]:
    """(usable, why) for a TTS cache entry stored under the old key (no profile voice settings): usable only
    when build_v3's line cache shows that exact WAV was made with the profile's current prompt and settings."""
    payload = prov.payload(str(entry.outputs.get("wav_sha256") or ""))
    if payload is None:
        return False, "no record of the voice settings its cached take was made with"
    want = {**_build_v3_voice_defaults(), **{k: v for k, v in settings.items() if k not in ("engine", "prompt")}}
    if payload.get("voice") != settings.get("prompt"):
        return False, f"voice prompt changed since its cached take ({payload.get('voice')!r} -> " \
                      f"{settings.get('prompt')!r})"
    got = payload.get("settings") if isinstance(payload.get("settings"), Mapping) else {}
    diff = {k: (got[k], want.get(k)) for k in sorted(got) if not _same_number(got[k], want.get(k))}
    if diff:
        return False, "voice settings changed since its cached take (" + ", ".join(
            f"{k} {a!r} -> {b!r}" for k, (a, b) in diff.items()) + ")"
    return True, "made with the current profile voice settings (build_v3 line cache record)"


def _same_number(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def _line_spec(ln: Mapping, voices: Mapping) -> dict:
    """What a line's audio must say and sound like: compared with where an existing WAV came from."""
    return {"text": ln.get("tts_text") or ln["text"], "speaker": ln["speaker"],
            "voice": _voice_spec(voices.get(ln["speaker"]))}


def _audio_origin(p: Path) -> tuple[dict | None, str | None]:
    """(spec the WAV ``p`` was made from, where that record is): the build timeline beside it (build_v3
    writes ``timeline.json`` next to its line WAVs, with the cast voices), or a starforge TTS cache entry.
    (None, None) when neither knows the WAV."""
    tl = _json_file(p.parent / "timeline.json")
    if isinstance(tl, Mapping):
        target = os.path.normcase(str(p))
        for ln in tl.get("lines") or []:
            a = ln.get("audio_path") or ln.get("audio") if isinstance(ln, Mapping) else None
            q = inside(a) if a else None
            if q is not None and os.path.normcase(str(q)) == target:
                cast = tl.get("cast") if isinstance(tl.get("cast"), Mapping) else {}
                spec = {"text": ln.get("tts_text") or ln.get("text"), "speaker": ln.get("speaker")}
                if ln.get("speaker") in cast:
                    spec["voice"] = _voice_spec(cast[ln["speaker"]])
                return spec, rel(p.parent / "timeline.json")
    m = _json_file(p.parent / "manifest.json")
    if isinstance(m, Mapping) and m.get("stage") == "tts" and isinstance(m.get("outputs"), Mapping):
        o = m["outputs"]
        if isinstance(o.get("spec"), Mapping):
            return dict(o["spec"]), rel(p.parent / "manifest.json")
        return {k: o[k] for k in ("text", "speaker") if k in o}, rel(p.parent / "manifest.json")
    return None, None


def _audio_changes(scene_id: Any, line_id: str, p: Path, wav_sha: str, spec: dict) -> tuple[list[str], dict, str]:
    """(fields that differ from what the WAV was made from, that origin spec, where it is recorded).
    Unknown WAVs are bound to this scene id's first plan of them (per scene, never workspace-global)."""
    origin, src = _audio_origin(p)
    if origin is None:
        key = _cache.make_key("tts_bind", {"scene": scene_id, "line": line_id, "wav_sha256": wav_sha},
                              versions={"stage": STAGE_VERSIONS["tts_bind"]})
        e = _cache.lookup("tts_bind", key) or _cache.put("tts_bind", key, {"spec": spec, "line": line_id,
                                                                           "scene": scene_id, "wav_sha256": wav_sha})
        origin, src = dict(e.outputs.get("spec") or {}), f"the first plan of scene {scene_id!r} ({e.rel()})"
    changed = [k for k in ("text", "speaker", "voice")
               if k in origin and origin[k] is not None and not (k == "voice" and not isinstance(spec[k], Mapping))
               and _cache.sha256_json(origin[k]) != _cache.sha256_json(spec[k])]
    return changed, origin, src


def _pin_key(scene_id: Any, line_id: str, wav_sha: str) -> str:
    return _cache.make_key("tts_pin", {"scene": scene_id, "line": line_id, "wav_sha256": wav_sha},
                           versions={"stage": STAGE_VERSIONS["tts_pin"]})


def _pinned_take(scene_id: Any, line_id: str, wav_sha: str, spec: dict):
    """The forced re-take recorded for this scene's imported line, if it still matches the line's spec."""
    pin = _cache.lookup("tts_pin", _pin_key(scene_id, line_id, wav_sha))
    if pin is None or pin.outputs.get("spec_sha256") != _cache.sha256_json(spec):
        return None
    k = pin.outputs.get("key")
    return _cache.lookup("tts", k) if isinstance(k, str) else None


def stage_tts(ctx, doc: dict, mode: str, force: set, seed: int, issues: list) -> tuple[dict, dict]:
    from starforge.spec import parse_scene
    from starforge.spec.compile import cast_to_v3
    t0 = time.perf_counter()
    voices = cast_to_v3(parse_scene(doc))
    prompts = _speaker_prompts(doc, voices)
    profile_voices = _profile_voice_settings(doc, voices)
    prov = _LineCacheProvenance()
    versions = {"stage": STAGE_VERSIONS["tts"], **RUNTIME.tts_version(), "takes": TTS_TAKES, "seed": seed}
    sid = doc.get("id")
    items: dict = {}
    pending: list[tuple] = []          # (index, line, key, forced, why, imported wav sha | None)
    hits = misses = nforced = 0
    missed: list = []
    pinned: list = []
    adopted: list = []
    blocked = False
    for i, ln in enumerate(doc.get("lines") or []):
        lid = ln["id"]
        forced = _forced(force, "tts", lid) and mode != "reuse"
        timing = ln.get("timing") or {}
        audio = timing.get("audio")
        spec = _line_spec(ln, voices)
        why = "no audio yet"
        imported = None
        if mode != "synthesize" and audio:
            p = inside(audio)
            if p is not None and p.is_file():
                sha = _cache.sha256_file(p)
                imported = sha
                take = None if forced else _pinned_take(sid, lid, sha, spec)
                if take is not None:
                    items[lid] = {**take.outputs, "audio": take.rel("line.wav"), "source": "tts_pin", "key": take.key,
                                  "authored": False, "had_timing": True}
                    pinned.append(lid)
                    hits += 1
                    continue
                if forced:
                    why = "forced re-take"
                else:
                    changed, origin, src = _audio_changes(sid, lid, p, sha, spec)
                    if not changed or mode == "reuse":
                        if changed:
                            ptr = f"/lines/{i}" if "text" not in changed else \
                                f"/lines/{i}/{'tts_text' if ln.get('tts_text') else 'text'}"
                            issues.append(_issue("W_PLAN_AUDIO_STALE", ptr,
                                                 f"line {lid!r}: {', '.join(changed)} changed since {rel(p)} was made "
                                                 f"(recorded in {src}: {({k: origin.get(k) for k in changed})!r}); "
                                                 "tts='reuse' keeps the old audio, so speech and script disagree",
                                                 stage="tts"))
                        dur = timing.get("duration") or _wav_seconds(p)
                        items[lid] = {"source": "line_audio", "audio": rel(p), "wav_sha256": sha, "duration": dur,
                                      "authored": True}
                        hits += 1
                        continue
                    why = f"{'/'.join(changed)} changed since its audio was made"
            elif mode == "reuse":
                issues.append(_issue("E_PLAN_AUDIO_MISSING", f"/lines/{i}/timing/audio", f"line {lid!r}: audio "
                                     f"{audio!r} does not exist and tts='reuse' never synthesizes", got=audio,
                                     line=lid, stage="tts"))
                blocked = True
                continue
        elif mode == "reuse":
            issues.append(_issue("E_PLAN_AUDIO_MISSING", f"/lines/{i}", f"line {lid!r} has no timing.audio and "
                                 "tts='reuse' never synthesizes (use tts='auto')", line=lid, stage="tts"))
            blocked = True
            continue
        _ok, prompt_sha = RUNTIME.voice_prompt_status(prompts.get(ln["speaker"]))
        lseed = _line_tts_seed(ln, seed)
        key_inputs = {"text": spec["text"], "speaker": ln["speaker"], "voice": voices.get(ln["speaker"]),
                      "prompt": prompts.get(ln["speaker"]), "gain": ln.get("gain"), "prompt_sha256": prompt_sha}
        if _speaks_tts_text(ln):
            # build_v3 is now handed tts_text as the words to say; entries stored before that hold audio of the
            # script text under this same text key, so a line with its own tts_text keys on the fix
            key_inputs["sent_as"] = "text=tts_text"
        lversions = versions if lseed == seed else {**versions, "seed": lseed}
        settings = profile_voices.get(ln["speaker"])
        # a profile voice keys on the profile's acoustic settings (tempo, trim...), not on the word 'profile'
        key = _cache.make_key("tts", {**key_inputs, "voice_settings": settings} if settings else key_inputs,
                              versions=lversions)
        if not forced:
            e = _cache.lookup("tts", key)
            if e is not None:
                items[lid] = {**e.outputs, "audio": e.rel("line.wav"), "source": "tts_cache", "key": key,
                              "authored": False, "had_timing": bool(timing)}
                hits += 1
                continue
            if settings:
                # a take cached before the key carried the profile settings: reuse it only when build_v3's line
                # cache shows it was made with the current settings; otherwise the voice changed: synthesize
                old = _cache.lookup("tts", _cache.make_key("tts", key_inputs, versions=lversions))
                if old is not None:
                    ok_old, why_old = _legacy_take_matches(old, settings, prov)
                    if ok_old:
                        e = _store("tts", key, {**old.outputs, "voice_settings": settings, "adopted_from": old.key},
                                   False, files={"line.wav": old.file("line.wav")}, inputs={"line": lid})
                        items[lid] = {**e.outputs, "audio": e.rel("line.wav"), "source": "tts_cache", "key": key,
                                      "authored": False, "had_timing": bool(timing)}
                        adopted.append(lid)
                        hits += 1
                        continue
                    why = why_old
        pending.append((i, ln, key, forced, why, imported))
    if blocked:
        rep = _report(ctx, "tts", "miss", t0, {"lines": len(items)}, **_per_line(hits, 0, []), status="failed")
        raise PlanFailed([i for i in issues if i["severity"] == "error"]) from _attach(rep)
    if pending:
        ids = [ln["id"] for _, ln, *_ in pending]
        ok, why = RUNTIME.tts_available()
        offline: dict = {}
        if ok:
            for _i, ln, *_ in pending:
                prompt = prompts.get(ln["speaker"])
                if not RUNTIME.voice_prompt_status(prompt)[0]:
                    offline.setdefault(str(prompt), []).append(ln["id"])
            if offline:
                ok = False
                why = (f"voice prompt(s) {sorted(offline)} would be fetched from the network (not cached under "
                       "local-models/huggingface/hub); the engine never downloads")
        if not ok:
            issues.append(_issue("I_NETWORK_REQUIRED", "", f"text-to-speech needs a one-time download: {why}",
                                 stage="tts", got=sorted(offline) or None))
            issues.append(_issue("E_TTS_FAILED", f"/lines/{pending[0][0]}", f"{len(ids)} line(s) need new speech "
                                 f"({pending[0][4]}: {ids[:8]}{'...' if len(ids) > 8 else ''}) but TTS cannot run "
                                 f"offline: {why}. Nothing was launched. Lines that already carry timing.audio are "
                                 "reused; an imported build timeline needs no TTS.", line=ids[0], stage="tts", got=ids))
            rep = _report(ctx, "tts", "miss", t0, {"lines": len(items)},
                          **_per_line(hits, len(pending), ids), status="failed")
            raise PlanFailed([issues[-1]]) from _attach(rep)
        by_seed: dict = {}
        for item in pending:
            by_seed.setdefault(_line_tts_seed(item[1], seed), []).append(item)
        built: dict = {}
        for s, group in sorted(by_seed.items()):
            built.update(_run_build_v3(ctx, doc, group, s, issues))
        for i, ln, key, forced, _why, imported in pending:
            lid = ln["id"]
            got = built[lid]
            p = ROOT / got["audio"]
            spec = _line_spec(ln, voices)
            out = {"duration": got["duration"], "wav_sha256": _cache.sha256_file(p), "text": ln["text"],
                   "speaker": ln["speaker"], "spec": spec, "tts_seed": _line_tts_seed(ln, seed),
                   **({"voice_settings": profile_voices[ln["speaker"]]} if ln["speaker"] in profile_voices else {})}
            before = _cache.lookup("tts", key) if forced else None
            e = _store("tts", key, out, forced, files={"line.wav": p}, inputs={"line": lid})
            if before is not None and before.outputs.get("wav_sha256") == out["wav_sha256"]:
                issues.append(_issue("I_TTS_RETAKE_SAME", f"/lines/{i}", f"line {lid!r}: the forced take is "
                                     f"identical to the cached one (TTS is deterministic for seed "
                                     f"{out['tts_seed']}); for a different take set lines[{i}].tts_seed to a new "
                                     f"value, e.g. {out['tts_seed'] + TTS_TAKES}", line=lid, stage="tts",
                                     fix=[{"op": "add", "path": f"/lines/{i}/tts_seed",
                                           "value": out["tts_seed"] + TTS_TAKES}]))
            if forced and imported:
                _cache.put("tts_pin", _pin_key(sid, lid, imported), {"key": key, "spec_sha256": _cache.sha256_json(spec),
                                                                    "line": lid, "scene": sid}, replace=True)
            items[lid] = {**e.outputs, "audio": e.rel("line.wav"), "source": "build_v3", "key": key, "authored": False,
                          "had_timing": bool(ln.get("timing"))}
            if forced:
                nforced += 1
            else:
                misses += 1
            missed.append(lid)
    reasons = {ln["id"]: why for _i, ln, _k, _f, why, _imp in pending}
    rep = _report(ctx, "tts", _cache_state(hits, misses, nforced), t0,
                  {"lines": len(items), "synthesized": missed, **({"pinned_takes": pinned} if pinned else {}),
                   **({"synthesized_why": reasons} if reasons else {}),
                   **({"verified_earlier_takes": adopted} if adopted else {})},
                  **_per_line(hits, misses, missed, nforced))
    return items, rep


def _speaks_tts_text(ln: Mapping) -> bool:
    """Does the line carry its own pronunciation text, different from its script text?"""
    t = ln.get("tts_text")
    return isinstance(t, str) and bool(t.strip()) and t != ln.get("text")


def _line_tts_seed(ln: Mapping, seed: int) -> int:
    """The TTS seed of one line: its own ``tts_seed`` (a per-line retake), else the scene's."""
    v = ln.get("tts_seed")
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else int(seed)


def _attach(rep: dict) -> Exception:
    e = RuntimeError("stage report")
    e.report = rep  # type: ignore[attr-defined]
    return e


def _build_v3_cast(doc: Mapping, cast: Mapping) -> dict:
    """The script cast build_v3 accepts: one object per speaker (build_data.resolve_cast rejects anything else).

    ``spec.compile.cast_to_v3`` keeps a scene's string voices as strings ('profile', a built-in voice name or a
    prompt path), which is right for exporting a v3 script but not for synthesis: build_v3 raised
    ``E_BAD_ARGUMENT "Cast entries must be objects."`` for every scene whose cast says ``"voice": "profile"``.
    A string becomes ``{"voice": <string>}`` (resolve_cast reads 'profile' as "use the presenter profile's
    voice, tempo and settings"), a missing voice becomes ``{"voice": "profile"}``, and the scene's ``presenter``
    is carried over when it differs from the cast id so the right profile is found."""
    pres = {c.get("id"): c.get("presenter") for c in doc.get("cast") or [] if isinstance(c, Mapping)}
    out: dict = {}
    for actor, v in (cast or {}).items():
        if isinstance(v, Mapping):
            entry = dict(v)
        elif isinstance(v, str) and v.strip():
            entry = {"voice": v}
        else:
            entry = {"voice": "profile"}
        p = pres.get(actor)
        if isinstance(p, str) and p and p != actor:
            entry.setdefault("presenter", p)
        out[actor] = entry
    return out


def _run_build_v3(ctx, doc: dict, pending: list, seed: int, issues: list) -> dict:
    """Synthesize the pending lines with one build_v3 run; returns {line_id: {audio, duration}}."""
    from starforge.jobs import GpuLock
    from starforge.spec.compile import to_v3_script
    want = {ln["id"] for _, ln, *_ in pending}
    script = to_v3_script(doc)
    script["cast"] = _build_v3_cast(doc, script.get("cast") or {})
    script["lines"] = [ln for ln in script["lines"] if ln.get("id") in want]
    for ln in script["lines"]:
        # build_v3 synthesizes (and STT-checks takes against) line['text'] and never reads 'tts_text', so an
        # owner-approved pronunciation was silently ignored: hand it the words TTS must say
        if _speaks_tts_text(ln):
            ln["text"] = ln["tts_text"]
    script.setdefault("title", doc.get("title") or doc.get("id"))
    d = ctx.dir / "tts"
    n = 0
    while (d / f"script{n or ''}.json").exists() or (d / f"build{n or ''}").exists():
        n += 1
    sp, out = d / f"script{n or ''}.json", d / f"build{n or ''}"
    d.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(script, indent=1, ensure_ascii=False), encoding="utf-8")
    cmd = RUNTIME.tts_command() + ["--script", rel(sp), "--out", rel(out), "--json", "--takes", str(TTS_TAKES),
                                   "--seed", str(seed), "--cache-dir", rel(_cache.state_dir() / "tts_lines")]
    rerender = [ln["id"] for _, ln, _k, forced, *_ in pending if forced]
    if rerender:
        cmd += ["--rerender", ",".join(rerender)]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}   # fail fast, never download
    with GpuLock(job_id=ctx.id, purpose="tts", timeout=3600, wait_external=False, cancel=ctx.check_cancel) as lock:
        run = ctx.run(cmd, log="tts", timeout=3600, gpu=lock, env=env)
    res = None
    for cand in (out / "result.json",):
        try:
            res = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if res is None:
        try:
            tail = (ROOT / run["stdout"]).read_text(encoding="utf-8", errors="replace").strip().splitlines()
            res = json.loads(tail[-1]) if tail else None
        except (OSError, ValueError, IndexError):
            res = None
    if not isinstance(res, dict) or not res.get("ok"):
        errs = [dict(i) for i in (res or {}).get("issues") or [] if isinstance(i, dict)]
        msg = errs[0].get("message", "") if errs else ""
        if any(w in msg.lower() for w in ("network", "download", "huggingface", "hf_hub", "internet",
                                          "connection", "offline")):
            issues.append(_issue("I_NETWORK_REQUIRED", "", f"text-to-speech needs a one-time model download: {msg}",
                                 stage="tts"))
        first = pending[0][0]
        err = _issue("E_TTS_FAILED", f"/lines/{first}", f"build_v3 failed (exit {run['returncode']}) for lines "
                     f"{sorted(want)}: {msg or 'no result.json'}; logs: {run['stderr']}", stage="tts",
                     got=sorted(want))
        errs = [_clean({"severity": "error", **e, "source": "starforge.voice.tts.build_v3"}) for e in errs]
        issues.extend(errs + [err])
        raise PlanFailed([err])
    tl = json.loads((ROOT / res["timeline"]).read_text(encoding="utf-8"))
    built = {}
    for ln in tl.get("lines") or []:
        a = ln.get("audio_path") or ln.get("audio")
        if ln.get("id") in want and a:
            p = inside(a)
            if p is not None and p.is_file():
                built[ln["id"]] = {"audio": rel(p), "duration": float(ln.get("duration") or _wav_seconds(p) or 0)}
    lost = sorted(want - set(built))
    if lost:
        err = _issue("E_TTS_FAILED", "", f"build_v3 reported ok but produced no audio for {lost}", stage="tts",
                     got=lost)
        issues.append(err)
        raise PlanFailed([err])
    return built


# ------------------------------------------------------------------------------- words, visemes
def stage_words(ctx, doc: dict, layout: dict, force: set, issues: list) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    versions = {"stage": STAGE_VERSIONS["words"], **RUNTIME.words_version()}
    words: dict = {}
    hits = misses = 0
    missed: list = []
    unavailable = None
    for i, ln in enumerate(doc.get("lines") or []):
        lid = ln["id"]
        v = layout[lid]
        key = _cache.make_key("words", {"wav_sha256": v["wav_sha256"], "text": ln["text"]}, versions=versions)
        forced = _forced(force, "words", lid)
        e = None if forced else _cache.lookup("words", key)
        if e is not None:
            words[lid] = e.outputs.get("words") or []
            hits += 1
            continue
        if unavailable:
            continue
        try:
            got = RUNTIME.words(ROOT / v["audio"])
        except Exception as ex:  # WordTimingsUnavailable or a decoder problem: words are optional
            code = getattr(ex, "code", None) or "E_RUNTIME"
            unavailable = f"{code}: {getattr(ex, 'message', None) or ex}"
            issues.append(_issue("W_PLAN_WORDS_UNAVAILABLE", f"/lines/{i}", f"word timings skipped ({unavailable}); "
                                 "word time refs (L.word:...) cannot resolve and auto-performance uses estimated "
                                 "word positions", stage="words", fetch=getattr(ex, "fetch", None)))
            if code == "E_WHISPER_MODEL_NOT_CACHED":
                issues.append(_issue("I_NETWORK_REQUIRED", "", "word timings need a one-time faster-whisper model "
                                     f"download: {getattr(ex, 'fetch', '')}", stage="words"))
            continue
        _store("words", key, {"words": got, "line": lid}, forced, inputs={"audio": v["audio"]})
        words[lid] = got
        misses += 1
        missed.append(lid)
    rep = _report(ctx, "words", "skipped" if unavailable and not words else _cache_state(hits, misses), t0,
                  {"lines": len(words)}, **_per_line(hits, misses, missed),
                  **({"status": "unavailable", "reason": unavailable} if unavailable else {}))
    return words, rep


def stage_visemes(ctx, doc: dict, layout: dict, force: set, issues: list) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    fps = int(doc.get("fps") or 24)
    out: dict = {}
    hits = misses = 0
    missed: list = []
    reused: list = []
    failed = None
    try:
        versions = {"stage": STAGE_VERSIONS["visemes"], **RUNTIME.visemes_version()}
    except Exception as e:  # pragma: no cover
        versions = {"stage": STAGE_VERSIONS["visemes"], "error": str(e)}
    for i, ln in enumerate(doc.get("lines") or []):
        lid = ln["id"]
        v = layout[lid]
        key = _cache.make_key("visemes", {"wav_sha256": v["wav_sha256"], "text": ln["text"], "fps": fps,
                                          "line": lid}, versions=versions)
        forced = _forced(force, "visemes", lid)
        e = None if forced else _cache.lookup("visemes", key)
        if e is not None:
            out[lid] = e.rel("visemes.json")
            hits += 1
            continue
        if failed:
            continue
        try:
            res = RUNTIME.visemes(ROOT / v["audio"], ln["text"], fps, lid)
        except Exception as ex:
            failed = f"{getattr(ex, 'code', type(ex).__name__)}: {getattr(ex, 'message', None) or ex}"
            issues.append(_issue("W_PLAN_VISEMES_FALLBACK", f"/lines/{i}", f"visemes skipped ({failed}); the renderer "
                                 "falls back to loudness-driven mouths", stage="visemes"))
            continue
        e = _store("visemes", key, {"line": lid, "backend": res.get("backend"), "frame_count":
                                    res.get("frame_count"), "duration": res.get("duration")}, forced,
                   files={"visemes.json": Path(res["path"])}, inputs={"audio": v["audio"]})
        out[lid] = e.rel("visemes.json")
        misses += 1
        missed.append(lid)
        if res.get("cache_hit"):
            reused.append(lid)
    rep = _report(ctx, "visemes", "skipped" if failed and not out else _cache_state(hits, misses), t0,
                  {"lines": len(out), "rhubarb_runs": len(missed) - len(reused),
                   "lipsync_cache_hits": reused,
                   "note": "hits/misses count the plan cache; a plan miss whose line is in the lipsync cache "
                           "(lipsync_cache_hits) did not run Rhubarb again"},
                  **_per_line(hits, misses, missed), **({"status": "fallback", "reason": failed} if failed else {}))
    return out, rep
