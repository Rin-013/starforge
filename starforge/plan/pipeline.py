"""plan_shots: scene -> render doc through cached stages.

Stages, in order (each reports ``{name, cache, seconds, outputs}``; per-line stages add ``hits``,
``misses`` and ``missed`` line ids):

=============  ==========================================================================================
validate       ``validate_scene(level="plan")``; errors stop the plan.                       (cache: off)
tts            one item per line. A line whose ``timing.audio`` exists is reused (cache hit) unless what
               it should say changed since that WAV was made: text (or tts_text), speaker or the
               speaker's voice, compared with the build timeline that made the WAV (``timeline.json``
               beside it, e.g. an imported build_v3 output), a starforge TTS cache entry, or else the
               first plan of this scene id. Other lines are synthesized by
               ``starforge/voice/tts/build_v3.py --json`` (subprocess, one call for all missing lines,
               shared ``--cache-dir``, env HF_HUB_OFFLINE=1 so nothing is downloaded) and stored per
               line. A missing local TTS model, or a voice prompt that would be fetched from the network
               (``hf://`` not cached under local-models/), is reported (``E_TTS_FAILED`` +
               ``I_NETWORK_REQUIRED``) without launching anything. TTS takes use the line's
               ``tts_seed``, else ``plan.tts_seed`` (default 0), independent of ``plan.seed``; lines are
               synthesized with one build_v3 run per distinct seed. RETAKES: Pocket TTS is deterministic
               per seed, so a different take of the same words needs a different seed: set
               ``lines[].tts_seed`` (3, 6, 9... since build_v3 tries seed..seed+2 per take). Every seed's
               take has its own cache entry, so going back to an earlier seed reuses that take.
               PROFILE VOICES: a cast voice of ``"profile"`` keys on the presenter profile's acoustic settings
               (prompt, tempo, trim...), so a profile tempo change re-synthesizes that presenter's lines. A take
               cached under the older key (no settings) is reused only when build_v3's line cache records it was
               made with the current settings (``outputs.verified_earlier_takes``); the stage reports why each
               line was synthesized (``outputs.synthesized_why``). TTS_TEXT: build_v3 speaks ``text`` only,
               so a line's ``tts_text`` is sent to it as ``text`` (the scene keeps both).
               ``force=['tts:L3']`` re-synthesizes one line with its current seed (repairs a damaged or
               suspect entry); the new take replaces the cached one (the old entry is moved aside, never
               deleted) and, for a line with imported audio, is pinned for this scene id so later plans
               keep it. A forced take that comes back byte-identical is reported (``I_TTS_RETAKE_SAME``).
timing         line layout on the program clock (authored timing kept; re-synthesized lines shift the
               lines after them; new lines follow ``pause_before`` / ``overlap_prev``) and, when any
               line changed, a fresh mono mix of the line WAVs.
words          opt-in (``stages`` containing 'words'), per line: ``replay.cues.word_timings`` with the
               studio model folders only (output/.starforge/models/faster-whisper, then local-models/whisper)
               on the CPU, so it never reads outside the studio or competes for the GPU. The model is env
               STARFORGE_WORDS_MODEL, else the best cached one (small, small.en, base.en, base); skipped with
               ``W_PLAN_WORDS_UNAVAILABLE`` when none is cached there.
visemes        optional, per line: ``starforge.lipsync`` (Rhubarb) -> ``lines[].visemes`` for the renderer.
performance    optional (scene ``plan.auto_performance`` or ``stages`` containing it):
               ``plan.performance.plan_performance`` 'auto' entries, limited to gestures the renderer
               implements (strict) or implements at least partly.
shots          camera locks + the default shot policy (``shot_rules.json``) unless
               ``tracks.camera.auto == "none"``.
lighting       preset / moods passthrough.
compile        ``spec.compile.to_render_doc`` -> ``render.json`` in the job folder, then the renderer's own
               pure preflight (``production/v3/studio_vocab.validate_render_vocab``, loaded by path).
=============  ==========================================================================================

Cache keys hash the stage inputs, stage/component versions and upstream keys, so editing one line's
text re-runs only that line's tts/words/visemes (plus the cheap whole-scene stages). Versions cover the
code and data a stage depends on: every whole-scene stage includes :func:`engine_version` (a hash of the
engine's spec/plan/registry/lipsync/cache sources); tts the build_v3/build_data sources, the TTS model
identity and local voice-prompt bytes; words the word-timing code and model; visemes the lipsync code,
viseme map and Rhubarb binary; performance the registry vocabulary it reads (gesture renderer support,
expressions, avatars) and the show config. ``force`` recomputes a stage and replaces its cache entry
when the result differs ('all' = every stage except tts, which must be named). Nothing here edits the
scene file: derived data goes to the resolved scene in the job folder.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from starforge import cache as _cache

from starforge.project import ENGINE, ROOT
PROFILES_PATH = Path(__file__).resolve().parent / "render_profiles.json"
STAGES = ("validate", "tts", "timing", "words", "visemes", "performance", "shots", "lighting", "compile")
OPTIONAL = ("words", "visemes", "performance")
CACHED = ("tts", "timing", "words", "visemes", "performance", "shots", "lighting", "compile")
DEFAULT_OPTIONAL = ("visemes",)          # words is opt-in (review F6 / spec gap: CPU + studio model only)
TTS_MODES = ("auto", "reuse", "synthesize")
# bump a stage version when its output layout or maths changes (invalidates that stage's cache keys)
STAGE_VERSIONS = {"tts": 2, "tts_bind": 2, "tts_pin": 1, "timing": 3, "mix": 1, "words": 2, "visemes": 1,
                  "performance": 2, "shots": 3, "lighting": 1, "compile": 2}
ENGINE_DIRS = ("spec", "plan", "registry", "lipsync", "cache", "replay")
MIX_TOLERANCE_S = 0.5    # an audio.mix longer than the scene by more than this is cut to the scene
_VOICE_NON_ACOUSTIC = ("licence", "license", "provisional", "notes", "name", "credit")
LEAD_IN_S = 0.3          # first line start when nothing is authored
DEFAULT_PAUSE_S = 0.25   # gap before a line whose pause_before is not set
TTS_TAKES = 3            # STT-checked takes per synthesized line (build_v3 --takes)
BUILD_V3 = ENGINE / "voice" / "tts" / "build_v3.py"
BUILD_DATA = ENGINE / "voice" / "tts" / "build_data.py"
STUDIO_VOCAB_PY = ROOT / "production" / "v3" / "studio_vocab.py"


def _issue(code: str, path: str, message: str, **kw) -> dict:
    """An Issue (starforge.issue/1 fields only); ``stage`` becomes ``source`` 'starforge.plan.<stage>'."""
    sev = kw.pop("severity", None) or ("warning" if code.startswith("W_") else "info" if code.startswith("I_")
                                       else "error")
    out = {"code": code, "severity": sev, "path": path, "message": message}
    for k in ("got", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = bool(kw.get("auto_fixable", False) and out.get("fix"))
    stage = kw.get("stage")
    out["source"] = kw.get("source") or (f"starforge.plan.{stage}" if stage else "starforge.plan")
    return out


_ISSUE_KEYS = ("code", "severity", "path", "message", "got", "allowed_ref", "did_you_mean", "fix", "auto_fixable",
               "source")


def _clean(i: Mapping, stage: str | None = None) -> dict:
    """Keep only starforge.issue/1 fields; tag the stage in ``source`` when the issue has none."""
    out = {k: i[k] for k in _ISSUE_KEYS if k in i}
    out.setdefault("auto_fixable", False)
    out.setdefault("path", "")
    if stage and not out.get("source"):
        out["source"] = f"starforge.plan.{stage}"
    return out


def rel(p: Path | str) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def inside(arg: Any) -> Path | None:
    from starforge.validate.paths import inside as _inside
    return _inside(arg, ROOT) if isinstance(arg, (str, os.PathLike)) and str(arg) else None


def load_profiles() -> dict:
    return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))["profiles"]


def _file_sha(p: Path) -> str | None:
    try:
        return _cache.sha256_file(p)
    except OSError:
        return None


def _wav_seconds(p: Path) -> float | None:
    import wave
    try:
        with wave.open(str(p), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        try:
            import soundfile as sf
            info = sf.info(str(p))
            return info.frames / float(info.samplerate)
        except Exception:
            return None


_ENGINE_VERSION: str | None = None


def engine_version() -> str:
    """sha256 over the engine sources and data that shape planned output (starforge/{spec, plan, registry,
    lipsync, cache, replay}/**/*.py|json), computed once per process. Part of every whole-scene stage key,
    so an engine change re-runs those (cheap) stages instead of serving stale render docs."""
    global _ENGINE_VERSION
    if _ENGINE_VERSION is None:
        base = Path(__file__).resolve().parents[1]
        parts = []
        for sub in ENGINE_DIRS:
            for f in sorted((base / sub).rglob("*")):
                if f.suffix in (".py", ".json") and "__pycache__" not in f.parts and f.is_file():
                    parts.append([f.relative_to(base).as_posix(), _file_sha(f)])
        _ENGINE_VERSION = _cache.sha256_json(parts)
    return _ENGINE_VERSION


def _dir_sha(d: Path, pattern: str = "*.py") -> str:
    return _cache.sha256_json([[f.name, _file_sha(f)] for f in sorted(d.glob(pattern)) if f.is_file()])


_JSON_MEMO: dict = {}


def _json_file(p: Path) -> Any:
    """Parsed JSON, memoised per (path, size, mtime) for this process; None when unreadable."""
    try:
        st = p.stat()
    except OSError:
        return None
    memo = (str(p), st.st_size, st.st_mtime_ns)
    if memo not in _JSON_MEMO:
        try:
            _JSON_MEMO[memo] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _JSON_MEMO[memo] = None
    return _JSON_MEMO[memo]


# ------------------------------------------------------------------------------------- runtime
class Runtime:
    """External steps, replaceable in tests (``pipeline.RUNTIME.tts_command = lambda: [...]``)."""

    def tts_command(self) -> list[str]:
        return [sys.executable, str(BUILD_V3)]

    def tts_version(self) -> dict:
        """build_v3 + build_data sources and the TTS model identity (same fields build_v3's own line cache
        keys on: build_data.model_identity), so a code or model upgrade re-synthesizes."""
        return {"build_v3": _file_sha(BUILD_V3), "build_data": _file_sha(BUILD_DATA), "model": self.tts_model()}

    def tts_model(self) -> dict:
        try:
            from importlib.metadata import PackageNotFoundError, version
            try:
                v = version("pocket-tts")
            except PackageNotFoundError:
                v = "not-installed"
        except Exception:  # pragma: no cover
            v = "unknown"
        return {"id": "pocket-tts/default", "version": v}

    def voice_prompt_status(self, prompt: Any) -> tuple[bool, str | None]:
        """(usable offline, sha256 of a local prompt file). ``hf://org/repo/path`` prompts are usable only
        when already cached under local-models/huggingface/hub (where build_v3 points HF_HOME); a
        project-relative WAV is hashed so a re-recorded prompt re-synthesizes; a bare name is a built-in
        voice of the TTS model."""
        if not isinstance(prompt, str) or not prompt:
            return True, None
        if "://" in prompt:
            scheme, rest = prompt.split("://", 1)
            parts = rest.split("/")
            if scheme == "hf" and len(parts) >= 3:
                snaps = ROOT / "local-models" / "huggingface" / "hub" / f"models--{parts[0]}--{parts[1]}" / "snapshots"
                sub = "/".join(parts[2:])
                try:
                    if snaps.is_dir() and any((s / sub).is_file() for s in snaps.iterdir()):
                        return True, None
                except OSError:
                    pass
            return False, None
        lp = inside(prompt)
        if lp is not None and lp.is_file():
            return True, _file_sha(lp)
        return True, None

    def tts_available(self) -> tuple[bool, str]:
        """Is a local TTS model cached? build_v3 points HF_HOME at local-models/huggingface; without a
        Pocket TTS snapshot there it would try a download, which the engine never starts by itself."""
        if not BUILD_V3.is_file():
            return False, f"{rel(BUILD_V3)} is missing"
        if os.environ.get("STARFORGE_TTS_MODEL_READY") == "1":   # the operator says the model is local
            return True, "STARFORGE_TTS_MODEL_READY=1"
        hub = ROOT / "local-models" / "huggingface" / "hub"
        found = [p.name for p in hub.iterdir() if "pocket" in p.name.lower()] if hub.is_dir() else []
        if found:
            return True, ", ".join(found)
        return False, (f"no Pocket TTS model is cached under {rel(hub)} (build_v3 sets HF_HOME to local-models/"
                       "huggingface); synthesizing new lines needs a one-time model download")

    def words_model(self) -> str:
        """faster-whisper model for word timings: STARFORGE_WORDS_MODEL, else the best one cached in a studio
        model folder (output/.starforge/models/faster-whisper, local-models/whisper), else 'small'."""
        from starforge.replay.cues import studio_words_model
        return studio_words_model()

    def words(self, wav: Path) -> list[dict]:
        from starforge.replay.cues import word_timings
        return word_timings(wav, model_size=self.words_model(), device="cpu", studio_only=True)

    def words_version(self) -> dict:
        from starforge.replay import cues
        return {"model": self.words_model(), "device": "cpu", "cues": _file_sha(Path(cues.__file__))}

    def visemes(self, wav: Path, text: str, fps: int, line_id: str) -> dict:
        from starforge.lipsync import run_detailed
        return run_detailed(wav, text, fps=fps, line_id=line_id)

    _rhubarb: dict | None = None

    def visemes_version(self) -> dict:
        from starforge import lipsync
        try:
            msha = lipsync.load_map()["sha256"]
        except Exception:
            msha = None
        if Runtime._rhubarb is None:
            try:
                d = lipsync.doctor()
                Runtime._rhubarb = {"version": d.get("version"), "exe_sha256": d.get("exe_sha256")}
            except Exception:
                Runtime._rhubarb = {}
        return {"format": lipsync.FORMAT_VERSION, "map": msha, "rhubarb": Runtime._rhubarb,
                "lipsync": _dir_sha(Path(lipsync.__file__).parent)}

    def renderer_vocab_module(self):
        """production/v3/studio_vocab.py loaded read-only by path (pure, no bpy); None if absent."""
        if not STUDIO_VOCAB_PY.is_file():
            return None
        prev = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec = importlib.util.spec_from_file_location("_starforge_studio_vocab", STUDIO_VOCAB_PY)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            sys.dont_write_bytecode = prev


RUNTIME = Runtime()


class PlanFailed(Exception):
    def __init__(self, issues: list[dict]):
        super().__init__(issues[0]["message"] if issues else "plan failed")
        self.issues = issues


def _forced(force: set, stage: str, line: str | None = None) -> bool:
    """Is ``stage`` (or one line of it) forced? 'all' covers every stage except tts: re-synthesizing speech
    must be asked for by name ('tts' or 'tts:<line>')."""
    if stage == "tts":
        return "tts" in force or (line is not None and f"tts:{line}" in force)
    return "all" in force or stage in force or (line is not None and f"{stage}:{line}" in force)


def _store(stage: str, key: str, outputs: Mapping, forced: bool, **kw) -> "_cache.Entry":
    """cache.put; a forced recompute replaces a differing entry (moved aside, never deleted)."""
    return _cache.put(stage, key, outputs, replace=forced, **kw)


def _forced_report(forced: bool, hit: bool, e) -> dict:
    if not forced:
        return {}
    return {"forced": True, "changed": bool(getattr(e, "superseded", None)),
            **({"superseded": e.superseded} if getattr(e, "superseded", None) else {})}


def _report(ctx, name: str, cache: str, t0: float, outputs: dict | None = None, **extra) -> dict:
    rep = {"name": name, "cache": cache, "seconds": round(time.perf_counter() - t0, 3), "outputs": outputs or {},
           **extra}
    if ctx is not None:
        ctx.progress(rep)
    return rep


def _per_line(hits: int, misses: int, missed: list, forced: int = 0) -> dict:
    return {"hits": hits, "misses": misses, "missed": missed, **({"forced": forced} if forced else {})}


def _cache_state(hits: int, misses: int, forced: int = 0) -> str:
    return "forced" if forced and not hits and not misses else "miss" if misses or forced else "hit"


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


# -------------------------------------------------------------------------------------- timing
def stage_timing(ctx, doc: dict, tts: dict, issues: list, force: set = frozenset()) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    lines = doc.get("lines") or []
    layout = {}
    shift = 0.0
    prev_end = None
    changed: list[str] = []
    for ln in lines:
        lid = ln["id"]
        it = tts[lid]
        timing = ln.get("timing") or {}
        if it.get("authored"):
            start, dur = float(timing["start"]) + shift, float(timing.get("duration") or it["duration"])
            if shift:
                changed.append(lid)
        elif timing.get("start") is not None:
            start, dur = float(timing["start"]) + shift, float(it["duration"])
            shift += dur - float(timing.get("duration") or dur)
            changed.append(lid)
        else:
            ov = float(ln.get("overlap_prev") or 0.0)
            if ov > 0 and prev_end is not None:
                # overlap_prev = seconds this line overlaps the previous one: it starts exactly that long before
                # the previous line ends, with no pause first (as validate's estimated timing places it). The old
                # 'end + pause - overlap' put every pause-less overlap DEFAULT_PAUSE_S late (0.4 -> 0.15 s).
                start = max(0.0, prev_end - ov)
            else:
                pause = ln.get("pause_before")
                pause = DEFAULT_PAUSE_S if pause is None else float(pause)
                start = LEAD_IN_S if prev_end is None and ln.get("pause_before") is None else (prev_end or 0.0) + pause
            dur = float(it["duration"])
            changed.append(lid)
        layout[lid] = {"start": round(start, 6), "duration": round(dur, 6), "audio": it["audio"],
                       "wav_sha256": it.get("wav_sha256"), "gain": ln.get("gain")}
        # the next line follows whichever line ends last (an overlapping line can end before the one it overlaps)
        prev_end = start + dur if prev_end is None else max(prev_end, start + dur)
    ends = [v["start"] + v["duration"] for v in layout.values()]
    max_end = max(ends) if ends else 0.0
    authored_ends = [float(ln["timing"]["start"]) + float(ln["timing"]["duration"]) for ln in lines
                     if isinstance(ln.get("timing"), dict) and ln["timing"].get("start") is not None
                     and ln["timing"].get("duration") is not None]
    if doc.get("duration") is not None and not changed:
        duration = float(doc["duration"])
    elif doc.get("duration") is not None and authored_ends:
        duration = max(max_end, float(doc["duration"]) + shift)
    else:
        duration = max_end + 1.0
    duration = round(max(duration, max_end), 6)
    mix_arg = (doc.get("audio") or {}).get("mix")
    mix_path = inside(mix_arg) if mix_arg and not changed else None
    mix_len = _wav_seconds(mix_path) if mix_path is not None and mix_path.is_file() else None
    key = _cache.make_key("timing", {"layout": layout, "duration": duration, "mix_in": mix_arg, "changed": changed,
                                     "mix_in_seconds": round(mix_len, 3) if mix_len else None},
                          versions={"stage": STAGE_VERSIONS["timing"], "mix": STAGE_VERSIONS["mix"],
                                    "engine": engine_version()})
    forced = _forced(force, "timing")
    e = None if forced else _cache.lookup("timing", key)
    hit = e is not None
    if e is None:
        mix_in = mix_arg if not changed else None
        files: dict = {}
        trimmed = None
        if changed and layout:
            data, why = _mix(layout, duration)
            if data is not None:
                files["mix.wav"] = data
            else:
                issues.append(_issue("W_PLAN_MIX_UNAVAILABLE", "/audio/mix", f"no new mix was built ({why}); the "
                                     "render doc has no mix", stage="timing"))
        elif mix_len and mix_len > duration + MIX_TOLERANCE_S:
            data, why = _cut_mix(mix_path, duration)
            if data is not None:
                files["mix.wav"] = data
                trimmed = round(mix_len, 3)
            else:
                issues.append(_issue("W_PLAN_MIX_UNAVAILABLE", "/audio/mix", f"audio.mix is {mix_len:.1f} s but the "
                                     f"scene is {duration:.1f} s and it could not be cut ({why}); the render doc keeps "
                                     "the long mix", stage="timing"))
        e = _store("timing", key, {"lines": layout, "duration": duration, "mix_in": mix_in, "changed": changed,
                                   "mix_trimmed_from": trimmed}, forced, files=files)
    out = dict(e.outputs)
    out["mix"] = e.rel("mix.wav") if "mix.wav" in e.files else out.get("mix_in")
    if out.get("mix_trimmed_from"):
        issues.append(_issue("W_PLAN_MIX_TRIMMED", "/audio/mix", f"audio.mix {out.get('mix_in')!r} is "
                             f"{out['mix_trimmed_from']:.1f} s but this scene ends at {out['duration']:.1f} s (e.g. a "
                             f"trimmed import); the plan uses the first {out['duration']:.1f} s of it ({out['mix']}) so "
                             "previews and run_qa loudness measure this scene only. Lines keep their program times. "
                             "Remove audio.mix to get a lines-only mix instead.", stage="timing",
                             got=out.get("mix_in")))
    return out, _report(ctx, "timing", "hit" if hit else "miss", t0,
                        {"duration": out["duration"], "mix": out["mix"], "changed": out.get("changed", []),
                         **({"mix_trimmed_from": out["mix_trimmed_from"]} if out.get("mix_trimmed_from") else {})},
                        **_forced_report(forced, hit, e))


def _cut_mix(src: Path, duration: float) -> tuple[bytes | None, str]:
    """The first ``duration`` seconds of a mix WAV as PCM16 bytes (channels kept)."""
    try:
        import io

        import soundfile as sf
    except ImportError as e:
        return None, f"{e.name} is not installed"
    try:
        info = sf.info(str(src))
        frames = min(int(math.ceil(duration * info.samplerate)), info.frames)
        data, sr = sf.read(str(src), frames=frames, dtype="float32", always_2d=True)
    except Exception as e:
        return None, f"cannot read {rel(src)}: {e}"
    out = io.BytesIO()
    sf.write(out, data, sr, subtype="PCM_16", format="WAV")
    return out.getvalue(), ""


def _mix(layout: dict, duration: float) -> tuple[bytes | None, str]:
    """Mono PCM16 mix of the line WAVs at their starts, at the highest line sample rate (other rates are
    resampled linearly), peak-limited to -1 dBFS. A rough edit mix for previews; the delivery master is
    still made by the audio stage / assembler."""
    try:
        import io

        import numpy as np
        import soundfile as sf
    except ImportError as e:
        return None, f"{e.name} is not installed"
    clips = []
    for lid, v in layout.items():
        p = ROOT / v["audio"]
        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as e:  # unreadable audio is reported, never fatal for planning
            return None, f"cannot read {v['audio']}: {e}"
        clips.append((v["start"], data.mean(axis=1) * float(v.get("gain") or 1.0), sr))
    if not clips:
        return None, "no lines"
    rate = max(sr for _, _, sr in clips)
    total = int(math.ceil(duration * rate)) + 1
    buf = np.zeros(total, dtype=np.float32)
    for start, a, sr in clips:
        if sr != rate and len(a) > 1:
            n_out = int(round(len(a) * rate / sr))
            a = np.interp(np.arange(n_out) * (sr / rate), np.arange(len(a)), a).astype(np.float32)
        i0 = int(round(start * rate))
        n = min(len(a), total - i0)
        if n > 0:
            buf[i0:i0 + n] += a[:n]
    peak = float(np.max(np.abs(buf))) if len(buf) else 0.0
    limit = 10 ** (-1 / 20)
    if peak > limit:
        buf *= limit / peak
    out = io.BytesIO()
    sf.write(out, buf, rate, subtype="PCM_16", format="WAV")
    return out.getvalue(), ""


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


# ----------------------------------------------------------------------- performance, shots
def _perf_registry(rdoc: Mapping) -> dict:
    """The registry view plan_performance reads (describe for the scene's show; engine vocabulary on error)."""
    from starforge.registry import describe
    show = rdoc.get("show") if isinstance(rdoc.get("show"), str) else None
    try:
        return dict(describe(show=show))
    except Exception:
        return dict(describe())


def _perf_versions(reg: Mapping, rdoc: Mapping) -> dict:
    """Everything outside the scene that changes the planner's output: its code and rules, the registry
    sections it reads (gesture renderer support from the studio vocab, expressions, avatars, presenters)
    and the show config (performance.speaker_gaze)."""
    from starforge.plan import performance as perf
    view = {k: reg.get(k) for k in ("gestures", "expressions", "avatars", "presenters", "shows")}
    # an avatar record's 'cache' field says whether describe read it from the avatar cache (hit/miss/off):
    # bookkeeping, not content - keyed in, a cold avatar cache made the second identical plan miss (F7)
    if isinstance(view.get("avatars"), list):
        view["avatars"] = [{k: v for k, v in a.items() if k != "cache"} if isinstance(a, Mapping) else a
                           for a in view["avatars"]]
    try:
        reg_sha = _cache.sha256_json(view)
    except _cache.CacheError:
        reg_sha = _cache.sha256_bytes(json.dumps(view, sort_keys=True, default=str).encode("utf-8"))
    show = rdoc.get("show")
    rec = next((x for x in reg.get("shows") or [] if isinstance(x, Mapping) and x.get("id") == show), None)
    cfg = inside(rec["config"]) if rec and isinstance(rec.get("config"), str) else None
    return {"stage": STAGE_VERSIONS["performance"], "planner": _file_sha(Path(perf.__file__)),
            "rules": _file_sha(perf.RULES_PATH), "registry": reg_sha, "show_config": _file_sha(cfg) if cfg else None,
            "engine": engine_version()}


def stage_performance(ctx, rdoc: dict, words: dict, visemes: dict, seed: int, strict: bool, backend: str | None,
                      force: set, issues: list) -> tuple[dict, dict]:
    from starforge.plan import performance as perf
    from starforge.validate import apply_patch
    t0 = time.perf_counter()
    rules = {"backend": {"allow_status": ["implemented"]}} if strict and backend else None
    reg = _perf_registry(rdoc)
    # only what the planner reads: a camera, lighting or prop edit does not re-run it (E2E F7)
    tracks = rdoc.get("tracks") if isinstance(rdoc.get("tracks"), Mapping) else {}
    base = {k: rdoc.get(k) for k in ("lines", "duration", "cast", "show", "markers")}
    base["tracks"] = {t: tracks.get(t) for t in perf.TRACKS}
    key = _cache.make_key("performance", {"scene": base, "words": words, "visemes": visemes, "seed": seed,
                                          "rules": rules, "backend": backend}, versions=_perf_versions(reg, rdoc))
    forced = _forced(force, "performance")
    e = None if forced else _cache.lookup("performance", key)
    hit = e is not None
    if e is None:
        res = perf.plan_performance(rdoc, words=words or None, visemes=dict(visemes) or None, seed=seed,
                                    rules=rules, backend=backend, validate=False, registry=reg)
        out = {"patch": res["patch"], "stats": {k: res["stats"].get(k) for k in ("proposed", "by_kind", "speakers")
                                                if k in res["stats"]},
               "by_track": {t: sum(1 for x in res.get("proposed") or [] if x.get("track") == t) for t in perf.TRACKS},
               "issues": [i for i in res["issues"] if i.get("severity") != "info"]}
        e = _store("performance", key, out, forced)
    patch = e.outputs.get("patch") or []
    for i in e.outputs.get("issues") or []:
        issues.append(_clean(i, "performance"))
    new = apply_patch(rdoc, patch) if patch else rdoc
    rep = _report(ctx, "performance", "hit" if hit else "miss", t0,
                  {"proposed": (e.outputs.get("stats") or {}).get("proposed", len(patch)),
                   "by_kind": (e.outputs.get("stats") or {}).get("by_kind"),
                   "by_track": e.outputs.get("by_track"),
                   "where": "auto entries (\"auto\": true) are in the RESOLVED scene: tracks.gestures (beats, nods), "
                            "tracks.gaze, tracks.expressions (blinks)"},
                  **_forced_report(forced, hit, e))
    return new, rep


def stage_shots(ctx, rdoc: dict, table: dict, duration: float, issues: list,
                force: set = frozenset()) -> tuple[dict, dict]:
    from starforge.plan import shots as _shots
    from starforge.spec import timeref as _tr
    t0 = time.perf_counter()
    tracks = rdoc.setdefault("tracks", {})
    cam = tracks.setdefault("camera", {})
    locks = cam.setdefault("locks", [])
    auto = cam.get("auto")
    show_over = _show_shot_rules(rdoc.get("show"))
    over = _shots.merge_rules(show_over, (rdoc.get("plan") or {}).get("shot_rules"))
    markers = {k: (v or {}).get("at") for k, v in (rdoc.get("markers") or {}).items()}

    def resolve(ref):
        if ref is None:
            return None
        try:
            return _tr.resolve(ref, table, markers)
        except Exception:
            return None
    times = [resolve(lk.get("at")) for lk in locks]
    until = [resolve(lk.get("to")) for lk in locks]
    replay_events = _replay_screen_events(rdoc, issues) if auto != "none" else []
    graphics = _graphic_windows(tracks.get("graphics") or [], resolve)
    authored = [{"at": t, "shot": lk.get("shot") or lk.get("camera"), "subject": lk.get("subject")}
                for lk, t in zip(locks, times) if t is not None]
    # the resolved lock windows (markers and word refs included) are part of the key, so moving a marker
    # a lock points at re-runs the policy around the moved lock
    key = _cache.make_key("shots", {"table": {k: [v["start"], v["end"]] for k, v in table.items()}, "locks": locks,
                                    "auto": auto, "rules": over, "duration": duration, "markers": markers,
                                    "lock_times": times, "lock_until": until, "replay_events": replay_events,
                                    "graphics": graphics,
                                    "speakers": {ln["id"]: ln["speaker"] for ln in rdoc.get("lines") or []}},
                          versions={"stage": STAGE_VERSIONS["shots"], "policy": _file_sha(Path(_shots.__file__)),
                                    "rules": _file_sha(_shots.RULES_PATH), "engine": engine_version()})
    forced = _forced(force, "shots")
    e = None if forced else _cache.lookup("shots", key)
    hit = e is not None
    if e is None:
        added: list = []
        delays: list = []
        if auto != "none":
            try:
                rules = _shots.load_rules(over)
            except _shots.ShotRulesError as ex:
                issues.extend(ex.issues)
                rep = _report(ctx, "shots", "miss", t0, status="failed")
                raise PlanFailed(ex.issues) from _attach(rep)
            lines = [{"id": ln["id"], "speaker": ln["speaker"], "start": table[ln["id"]]["start"],
                      "end": table[ln["id"]]["end"]} for ln in rdoc.get("lines") or [] if ln["id"] in table]
            windows = _shots.lock_windows(locks, times, until, rules)
            cast = [c.get("id") for c in rdoc.get("cast") or [] if isinstance(c, dict) and c.get("id")]
            added = _shots.policy_locks(lines, rules, windows=windows, duration=duration,
                                        replay_events=replay_events, cast=cast or None, authored=authored,
                                        graphics=graphics)
            delays = _shots.graphic_delays(authored + [{"at": a["at"], "shot": a["shot"]} for a in added],
                                           graphics, rules, duration=duration)
        e = _store("shots", key, {"added": added, "policy": auto != "none", "locks": len(locks),
                                  "graphic_delays": delays}, forced)
    added = e.outputs.get("added") or []
    locks.extend(copy.deepcopy(added))
    delays = e.outputs.get("graphic_delays") or []
    gtrack = tracks.get("graphics") or []
    for d in delays:
        i = d.get("index")
        if isinstance(i, int) and 0 <= i < len(gtrack) and isinstance(gtrack[i], dict):
            # the resolved scene only (the agent's scene file is never changed): the graphic waits for a clear shot
            gtrack[i]["x_legacy"] = {**(gtrack[i].get("x_legacy") or {}), "graphic_safe": {
                "authored_at": gtrack[i].get("at"), "delay_s": round(d["to"] - d["from"], 3), "reason": d["reason"]}}
            gtrack[i]["at"] = d["to"]
    rep = _report(ctx, "shots", "hit" if hit else "miss", t0, {"locks": len(locks) - len(added),
                                                               "policy_shots": len(added),
                                                               "policy": auto != "none",
                                                               "show_rules": bool(show_over),
                                                               "graphic_delays": len(delays),
                                                               "moving_wides": sum(1 for a in added if "move" in (
                                                                   a.get("x_legacy") or {}))},
                  **_forced_report(forced, hit, e))
    return rdoc, rep


def _show_shot_rules(show: Any) -> dict | None:
    """The show config's ``plan.shot_rules`` (partial shot policy overrides under the scene's own), or None."""
    if not isinstance(show, str) or not show:
        return None
    from starforge.render import _show_config
    r = ((_show_config(show) or {}).get("plan") or {}).get("shot_rules")
    return dict(r) if isinstance(r, dict) and r else None


def _graphic_windows(track: list, resolve) -> list[dict]:
    """``[{index, type, start, end}]`` of the scene's graphics (template default durations from the compositing
    stage) for the shot policy's ``graphic_safe`` rule."""
    from starforge.broadcast.composite import DEFAULT_DURATION
    out = []
    for i, g in enumerate(track):
        if not isinstance(g, dict) or g.get("type") not in DEFAULT_DURATION:
            continue
        t = resolve(g.get("at"))
        if t is None:
            continue
        dur = g.get("duration")
        out.append({"index": i, "type": g["type"], "start": round(float(t), 6),
                    "end": round(float(t) + float(dur if dur is not None else DEFAULT_DURATION[g["type"]]), 6)})
    return out


def _replay_screen_events(rdoc: dict, issues: list) -> list[dict]:
    """Replay program events played on a set screen (cue layout ``monitor``), in scene seconds, for the shot
    policy's ``replay_insert`` rule: ``[{t, type, span, screen, id}]``. ``span`` is how long the event keeps
    changing the picture (a drawing's reveal, a slow-motion replay's length). A program whose refs do not
    resolve on the planned timing contributes nothing (W_SHOT_REPLAY_INSERT). Events at the program's own start
    (its opening seek / hold / credit) are setup, not cues, and are skipped."""
    from starforge.spec import SpecError
    from starforge.spec import compile as _cp
    out: list[dict] = []
    cues = ((rdoc.get("tracks") or {}).get("replay")) or []
    for i, cue in enumerate(cues):
        if not isinstance(cue, dict) or (cue.get("layout") or "monitor") != "monitor":
            continue
        try:
            prog = _cp.resolve_replay_program(rdoc, index=i, word_edge="end")
        except (SpecError, IndexError, ValueError, OSError, KeyError, TypeError) as ex:
            issues.append(_issue("W_SHOT_REPLAY_INSERT", f"/tracks/replay/{i}", "replay program events could not be "
                                 f"placed for the shot policy's screen inserts: {ex}", got=i))
            continue
        t0 = float(prog.get("scene_start") or 0.0)
        for e in prog.get("events") or []:
            if not isinstance(e, dict) or not isinstance(e.get("at"), (int, float)):
                continue
            if float(e["at"]) <= 1e-6:
                continue    # the program's opening state (cue-up seek, hold, credit) is not a cue to cut to
            span = 0.0
            if e.get("type") == "replay":
                try:
                    span = (float(e["end"]) - float(e["start"])) / float(e.get("speed", 1) or 1)
                except (KeyError, TypeError, ValueError, ZeroDivisionError):
                    span = 0.0
            elif e.get("type") in ("circle", "arrow", "trajectory", "freehand", "cross", "highlight", "label"):
                span = float(e.get("draw_duration", 0.5) or 0.0)
            out.append({"t": round(t0 + float(e["at"]), 6), "type": e.get("type"), "span": round(span, 6),
                        "screen": cue.get("screen") or "replay", "id": e.get("id")})
    return out


def stage_lighting(ctx, rdoc: dict, force: set = frozenset()) -> dict:
    t0 = time.perf_counter()
    light = rdoc.get("lighting") or {}
    key = _cache.make_key("lighting", light, versions={"stage": STAGE_VERSIONS["lighting"], "engine": engine_version()})
    forced = _forced(force, "lighting")
    e = None if forced else _cache.lookup("lighting", key)
    hit = e is not None
    if e is None:
        e = _store("lighting", key, {"preset": light.get("preset"), "rig": light.get("rig"),
                                     "moods": [{"at": m.get("at"), "preset": m.get("preset"),
                                                "transition": m.get("transition")}
                                               for m in light.get("moods") or []]}, forced)
    return _report(ctx, "lighting", "hit" if hit else "miss", t0, e.outputs, **_forced_report(forced, hit, e))


# ------------------------------------------------------------------------------------ compile
def stage_compile(ctx, rdoc: dict, resolved: dict, profile: dict, vocab_path: str | None,
                  issues: list, force: set = frozenset(), backend: str = "legacy") -> tuple[dict, str, dict]:
    """Compile the resolved scene for ``backend`` (``legacy`` | ``stage``): what that backend cannot play is
    omitted with a W_BACKEND_UNSUPPORTED warning (starforge/render/backend_caps.json)."""
    from starforge.registry import cameras as _cams
    from starforge.render import capabilities as _bc
    from starforge.spec import SpecError
    from starforge.spec import compile as _cp
    t0 = time.perf_counter()
    vpath = _cams.studio_vocab_path(vocab_path)
    vfile = (vpath if vpath is None or vpath.is_absolute() else ROOT / vpath)
    key = _cache.make_key("compile", {"scene": {k: v for k, v in rdoc.items() if k != "provenance"},
                                      "resolved": resolved, "width": profile["width"], "height": profile["height"],
                                      "vocab": str(vpath) if vpath else None, "backend": backend},
                          versions={"stage": STAGE_VERSIONS["compile"], "compiler": _file_sha(Path(_cp.__file__)),
                                    "cameras": _file_sha(Path(_cams.__file__)), "backend_caps": _bc.caps_sha(),
                                    "vocab": _file_sha(vfile) if vfile else None, "engine": engine_version()})
    forced = _forced(force, "compile")
    e = None if forced else _cache.lookup("compile", key)
    hit = e is not None
    if e is None:
        report: list = []
        try:
            doc = _cp.to_render_doc(rdoc, resolved, width=profile["width"], height=profile["height"], report=report,
                                    vocab=vocab_path, backend=backend)
        except SpecError as ex:
            errs = [_clean(i, "compile") for i in ex.issues]
            issues.extend(errs)
            rep = _report(ctx, "compile", "miss", t0, status="failed")
            raise PlanFailed(errs) from _attach(rep)
        e = _store("compile", key, {"warnings": report}, forced,
                   files={"render.json": json.dumps(doc, ensure_ascii=False) + "\n"})
    for w in e.outputs.get("warnings") or []:
        issues.append(_clean(w, "compile"))
    doc = json.loads(e.file("render.json").read_text(encoding="utf-8"))
    dst = ctx.dir / "render.json"
    dst.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc, rel(dst), _report(ctx, "compile", "hit" if hit else "miss", t0,
                                  {"render_doc": rel(dst), "lines": len(doc.get("lines") or []),
                                   "events": len(doc.get("events") or []), "duration": doc.get("duration"),
                                   "width": doc.get("width"), "height": doc.get("height"), "backend": backend},
                                  **_forced_report(forced, hit, e))


def _backend_preflight(doc: Mapping, *, strict: bool, backend: str, show: str | None) -> tuple[list, str] | None:
    """(raw issues, source) from the backend's own pure preflight, or None when it is unavailable."""
    if backend == "stage":
        from starforge.render import stage_blender
        return list(stage_blender.preflight_doc(dict(doc), strict=strict, show=show)), \
            "starforge.render.stage_blender"
    mod = RUNTIME.renderer_vocab_module()
    if mod is None:
        return None
    actor_ids = {str(c.get("id")).lower() for c in (doc.get("stage") or {}).get("cast") or [] if c.get("id")}
    return mod.validate_render_vocab(doc, actor_ids, strict=strict), "production.v3.studio_vocab"


def preflight(doc: Mapping, *, strict: bool, scene: Mapping | None = None,
              original: Mapping | None = None, backend: str = "legacy", show: str | None = None) -> list[dict]:
    """The render backend's own pure preflight on a render doc: ``legacy`` =
    studio_vocab.validate_render_vocab, ``stage`` = stage_blender.preflight_doc (``show`` picks its set).

    Issue paths are re-pointed from the render doc into ``scene`` (the resolved scene the doc was
    compiled from) and, when ``original`` (the agent's scene) is given, into that document - so a
    ``fix`` can go straight to patch_scene. Entries that exist only in the resolved scene (auto
    performance, policy shots) keep ``path`` "" and say so in the message."""
    got = _backend_preflight(doc, strict=strict, backend=backend,
                             show=show if show is not None else (original or scene or {}).get("show"))
    if got is None:
        return [_issue("W_RENDERER_PREFLIGHT_UNAVAILABLE", "", f"{rel(STUDIO_VOCAB_PY)} is missing; the render doc "
                       "was not checked against the renderer vocabulary", stage="compile")]
    raws, source = got
    out = []
    for raw in raws:
        i = _clean(raw)
        i["source"] = source
        rptr = i.get("path") or ""
        sp = _scene_path(doc, scene, rptr) if scene is not None else None
        note = ""
        if sp and original is not None:
            sp, note = _in_original(sp, scene, original)
        i["path"] = sp or ""
        i.pop("fix", None)
        if sp and raw.get("code") in ("E_BACKEND_UNSUPPORTED", "E_UNKNOWN_GESTURE", "W_BACKEND_UNSUPPORTED") \
                and "/gestures/" in sp:
            entry = sp.rsplit("/", 1)[0] if sp.endswith("/gesture") else sp
            fix = [{"op": "remove", "path": entry}]
            try:   # guard: the patch fails instead of removing a different entry if indices have moved
                fix.insert(0, {"op": "test", "path": entry + "/gesture",
                               "value": _ptr(original if original is not None else scene, entry + "/gesture")})
            except (KeyError, IndexError, ValueError, TypeError):
                pass
            i["fix"] = fix
        mode = "strict" if strict else "non-strict"
        who = "stage renderer preflight" if backend == "stage" else "renderer preflight"
        i["message"] = f"{who} ({mode}), render doc {rptr or '/'}{note}: {i.get('message', '')}"
        out.append(i)
    return out


def combined_fix(issues: list[dict]) -> list[dict]:
    """One JSON Patch for every error's remove-fix, safe to apply as a whole: ordered so a remove never
    shifts an index a later op uses (highest index first within each array) and each remove keeps its
    ``test`` guard. Separate index-based fixes applied one by one in issue order would remove the wrong
    entries (E2E F4)."""
    groups: dict[str, list] = {}
    for i in issues:
        if i.get("severity") != "error" or not i.get("fix"):
            continue
        rm = [op for op in i["fix"] if op.get("op") == "remove"]
        if len(rm) != 1:
            continue
        groups.setdefault(rm[0]["path"], i["fix"])

    def order(path: str) -> tuple:
        head, _, idx = path.rpartition("/")
        return (head, -int(idx) if idx.isdigit() else 0)
    out: list = []
    for path in sorted(groups, key=order):
        out += groups[path]
    return out


def _ptr(doc: Any, pointer: str) -> Any:
    cur = doc
    for part in pointer.strip("/").split("/"):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _in_original(sp: str, resolved: Mapping, original: Mapping) -> tuple[str | None, str]:
    """Map a resolved-scene pointer to the same entry in the agent's scene (indices can differ when the
    performance stage replaced earlier auto entries)."""
    parts = sp.strip("/").split("/")
    if len(parts) < 3 or parts[0] != "tracks":
        return sp, ""
    container, tail = "/" + "/".join(parts[:2]), "/".join(parts[3:])
    try:
        entry = _ptr(resolved, "/" + "/".join(parts[:3]))
        items = _ptr(original, container)
    except (KeyError, IndexError, ValueError, TypeError):
        return None, " (an entry the plan added; not in the scene file)"
    for k, it in enumerate(items if isinstance(items, list) else []):
        if it == entry:
            return f"{container}/{k}" + (f"/{tail}" if tail else ""), ""
    if isinstance(entry, Mapping) and entry.get("auto"):
        return None, " (an auto entry from the performance stage)"
    if isinstance(entry, Mapping) and (entry.get("x_legacy") or {}).get("source") == "shot_policy":
        return None, " (a shot from the default shot policy)"
    return None, " (an entry the plan added; not in the scene file)"


def _scene_path(doc: Mapping, scene: Mapping, ptr: str) -> str | None:
    """Best-effort map from a render-doc pointer to the scene entry that produced it."""
    parts = ptr.strip("/").split("/")
    tracks = scene.get("tracks") or {}
    try:
        if parts[0] == "lines" and len(parts) >= 3 and parts[2] == "gesture":
            ln = doc["lines"][int(parts[1])]
            for k, g in enumerate(tracks.get("gestures") or []):
                if g.get("actor") == ln["speaker"] and g.get("gesture") == ln.get("gesture") and \
                        g.get("at") == f"{ln['id']}.start":
                    return f"/tracks/gestures/{k}/gesture"
            return f"/lines/{[x.get('id') for x in scene.get('lines') or []].index(ln['id'])}"
        if parts[0] == "performance" and len(parts) >= 2:
            cue = doc["performance"][int(parts[1])]
            cands = [k for k, g in enumerate(tracks.get("gestures") or [])
                     if g.get("actor") == cue.get("actor") and g.get("gesture") == cue.get("gesture")]
            if len(cands) == 1:
                return f"/tracks/gestures/{cands[0]}/gesture"
            for k in cands:
                at = tracks["gestures"][k].get("at")
                if isinstance(at, (int, float)) and abs(float(at) - float(cue.get("time", -1))) < 1e-6:
                    return f"/tracks/gestures/{k}/gesture"
        if parts[0] == "events" and len(parts) >= 2:
            ev = doc["events"][int(parts[1])]
            if ev.get("type") == "prop_state":
                for k, p in enumerate(tracks.get("props") or []):
                    if p.get("prop") == ev.get("prop") and p.get("state") == ev.get("state"):
                        return f"/tracks/props/{k}"
            if ev.get("type") == "camera":
                for k, lk in enumerate((tracks.get("camera") or {}).get("locks") or []):
                    if lk.get("shot") == ev.get("shot") and (lk.get("camera") == ev.get("camera") or
                                                             lk.get("camera") is None):
                        return f"/tracks/camera/locks/{k}"
    except (IndexError, KeyError, ValueError, TypeError):
        return None
    return None


# --------------------------------------------------------------------------------------- plan
def plan(ctx, doc: dict, *, profile: str = "preview", stages: Iterable[str] | None = None,
         force: Iterable[str] | None = None, tts: str | None = None, strict: bool = True, seed: int | None = None,
         vocab_path: str | None = None, backend: str | None = None) -> dict:
    """Run every stage for ``doc`` inside job context ``ctx``. Returns ``{ok, result, issues}`` for the
    job runner (``result`` is the plan_shots payload).

    ``backend`` (``legacy`` | ``stage``; default env STARFORGE_RENDERER, else the show config's
    ``stage.renderer``, else legacy) is the render backend the doc is compiled for and preflighted against."""
    from starforge import render as _render
    from starforge.registry import cameras as _cams
    from starforge.validate import to_dicts
    from starforge.validate import validate_scene as _validate
    issues: list[dict] = []
    reports: list[dict] = []
    profiles = load_profiles()
    prof = profiles[profile]
    opts = doc.get("plan") or {}
    seed = int(opts.get("seed") or 0) if seed is None else int(seed)
    tts_seed = int(opts.get("tts_seed") or 0)
    mode = tts or opts.get("tts") or "auto"
    force_set = set(force or [])
    if stages is None:
        optional = list(DEFAULT_OPTIONAL) + (["performance"] if opts.get("auto_performance") else [])
    else:
        optional = [s for s in stages if s in OPTIONAL]
    kind = _render.resolve_backend(doc, backend)
    result: dict = {"scene_id": doc.get("id"), "scene_rev": doc.get("rev", 0), "profile": profile, "tts_mode": mode,
                    "seed": seed, "tts_seed": tts_seed, "strict": bool(strict), "backend": kind,
                    "stages_run": [s for s in STAGES if s not in OPTIONAL or s in optional]}

    def finish(ok: bool) -> dict:
        result["stages"] = reports
        errs = [i for i in issues if i.get("severity") == "error"]
        result["render_ready"] = bool(ok and not errs and result.get("render_doc"))
        # the job is 'done' once a render doc exists; render_ready says whether errors block rendering
        return {"ok": bool(result.get("render_doc")), "result": result, "issues": _sorted(issues)}

    snap = ctx.dir / "scene.json"
    snap.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    result["scene_snapshot"] = rel(snap)
    try:
        # 0 validate --------------------------------------------------------------------------
        t0 = time.perf_counter()
        v = _errors_first(to_dicts(_validate(doc, level="plan")))
        errs = [i for i in v if i["severity"] == "error"]
        issues.extend(_clean(i, "validate") for i in v if i["severity"] != "info")
        reports.append(_report(ctx, "validate", "off", t0, {"errors": len(errs), "warnings":
                                                           sum(1 for i in v if i["severity"] == "warning")},
                               **({"status": "failed"} if errs else {})))
        if errs:
            return finish(False)
        ctx.check_cancel()
        # 1 tts ----------------------------------------------------------------------------------
        try:
            tts_items, rep = stage_tts(ctx, doc, mode, force_set, tts_seed, issues)
        except PlanFailed as ex:
            reports.append(getattr(ex.__cause__, "report", None) or {"name": "tts", "cache": "miss", "status":
                                                                       "failed"})
            return finish(False)
        reports.append(rep)
        ctx.check_cancel()
        # 2 timing ---------------------------------------------------------------------------
        timing, rep = stage_timing(ctx, doc, tts_items, issues, force_set)
        reports.append(rep)
        layout = timing["lines"]
        # 3 words ----------------------------------------------------------------------------
        words: dict = {}
        if "words" in optional:
            words, rep = stage_words(ctx, doc, layout, force_set, issues)
            reports.append(rep)
            ctx.check_cancel()
        # 4 visemes --------------------------------------------------------------------------
        visemes: dict = {}
        if "visemes" in optional:
            visemes, rep = stage_visemes(ctx, doc, layout, force_set, issues)
            reports.append(rep)
            ctx.check_cancel()
        # resolved scene: timing (+ absolute words) on every line; derived, never written back
        rdoc = copy.deepcopy(doc)
        for ln in rdoc.get("lines") or []:
            lay = layout[ln["id"]]
            t = {"start": lay["start"], "duration": lay["duration"], "audio": lay["audio"]}
            if words.get(ln["id"]):
                t["words"] = [{**w, "start": round(lay["start"] + float(w["start"]), 6),
                               "end": round(lay["start"] + float(w["end"]), 6)} for w in words[ln["id"]]]
            ln["timing"] = t
        rdoc["duration"] = timing["duration"]
        if timing.get("mix"):
            rdoc.setdefault("audio", {})["mix"] = timing["mix"]
        # 5 performance ----------------------------------------------------------------------
        vdoc = _cams.load_studio_vocab(vocab_path)
        # the registry's per-gesture support table knows the legacy renderer only; the stage backend judges
        # gestures with its own preflight after compile
        renderer_id = (vdoc or {}).get("renderer") if kind == "legacy" else None
        if "performance" in optional:
            rdoc, rep = stage_performance(ctx, rdoc, words, visemes, seed, strict, renderer_id, force_set, issues)
            reports.append(rep)
        # 6 shots ----------------------------------------------------------------------------
        table = {lid: {"start": v["start"], "end": v["start"] + v["duration"],
                       "words": next((ln["timing"].get("words") or [] for ln in rdoc["lines"] if ln["id"] == lid), [])}
                 for lid, v in layout.items()}
        try:
            rdoc, rep = stage_shots(ctx, rdoc, table, timing["duration"], issues, force_set)
        except PlanFailed as ex:
            reports.append(getattr(ex.__cause__, "report", None) or {"name": "shots", "status": "failed"})
            return finish(False)
        reports.append(rep)
        # 7 lighting -------------------------------------------------------------------------
        reports.append(stage_lighting(ctx, rdoc, force_set))
        # 8 compile --------------------------------------------------------------------------
        resolved = {"lines": {lid: {"start": v["start"], "duration": v["duration"], "audio_path": v["audio"],
                                    **({"words": table[lid]["words"]} if table[lid]["words"] else {}),
                                    **({"visemes": visemes[lid]} if lid in visemes else {})}
                              for lid, v in layout.items()},
                    "duration": timing["duration"]}
        if timing.get("mix"):
            resolved["mix"] = timing["mix"]
        rpath = ctx.dir / "scene.resolved.json"
        rpath.write_text(json.dumps(rdoc, indent=1, ensure_ascii=False), encoding="utf-8")
        result["resolved_scene"] = rel(rpath)
        try:
            render_doc, doc_rel, rep = stage_compile(ctx, rdoc, resolved, prof, vocab_path, issues, force_set,
                                                     backend=kind)
        except PlanFailed as ex:
            reports.append(getattr(ex.__cause__, "report", None) or {"name": "compile", "status": "failed"})
            return finish(False)
        reports.append(rep)
        result["render_doc"] = doc_rel
        pf = preflight(render_doc, strict=strict, scene=rdoc, original=doc, backend=kind)
        issues.extend(pf)
        fix_all = combined_fix(pf)
        if fix_all:
            result["fix_patch"] = fix_all
        if strict:
            loose = [i for i in preflight(render_doc, strict=False, scene=rdoc, original=doc, backend=kind)
                     if i["severity"] == "error"]
            result["render_ready_nonstrict"] = not loose
        from starforge.plan.shots import shot_list
        shots = shot_list(render_doc)
        result["shots"] = shots
        result["shot_count"] = {"total": len(shots), "policy": sum(1 for s in shots if s["source"] == "policy")}
        frames = int(round(float(render_doc.get("duration") or 0) * int(render_doc.get("fps") or 24)))
        est = {"frames": frames, "fps": render_doc.get("fps")}
        for name in ("preview", "final"):
            c = profiles[name]["cost"]
            est[f"seconds_{name}"] = round(c["startup_s"] + c["per_frame_s"] * frames, 1)
        pc = profiles["preview"]["cost"]
        est["seconds_preview_still"] = round(pc["startup_s"] + pc["per_frame_s"], 1)
        result["estimate"] = est
        return finish(True)
    except PlanFailed:
        return finish(False)
    except _cache.CacheError as ex:     # a damaged entry that could not even be moved aside: say where
        issues.append(_issue("E_CACHE_CORRUPT", "", f"{ex}. The cache folder could not be repaired automatically "
                             "(it is in use or not writable); close whatever holds it and plan again.",
                             got=getattr(ex, "path", None)))
        return finish(False)


def _errors_first(issues: list[dict]) -> list[dict]:
    rank = {"error": 0, "warning": 1, "info": 2}
    return sorted(issues, key=lambda i: rank.get(i.get("severity"), 3))


def _sorted(issues: list[dict]) -> list[dict]:
    """Errors first, exact duplicates dropped, and a warning dropped when an error already reports the same
    entry (same path and value, e.g. validate's W_BACKEND_UNSUPPORTED and the strict preflight's
    E_BACKEND_UNSUPPORTED for one gesture: E2E F3)."""
    seen = set()
    errs = {(i.get("path"), json.dumps(i.get("got"), sort_keys=True, default=str)) for i in issues
            if i.get("severity") == "error" and i.get("path")}
    out = []
    for i in _errors_first(issues):
        k = (i.get("code"), i.get("path"), i.get("message"))
        if k in seen:
            continue
        if i.get("severity") == "warning" and i.get("path") and \
                (i.get("path"), json.dumps(i.get("got"), sort_keys=True, default=str)) in errs:
            continue
        seen.add(k)
        out.append(i)
    return out


__all__ = ["plan", "preflight", "RUNTIME", "Runtime", "STAGES", "OPTIONAL", "TTS_MODES", "load_profiles",
           "PlanFailed", "STAGE_VERSIONS", "engine_version", "combined_fix", "DEFAULT_OPTIONAL"]
