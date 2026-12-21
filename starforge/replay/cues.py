"""Resolve dialogue-relative event times against ACTUAL TTS timings.

An event may use a symbolic time instead of seconds:

    {"at": {"cue": "c3", "edge": "start"}}                     # when line c3 starts
    {"at": {"cue": "c3", "word": 4, "offset": -0.05}}           # 5th spoken word of c3, 50 ms early
    {"at": {"cue": "c3", "phrase": "the wall", "edge": "end"}}  # end of the phrase "the wall" in c3

Line starts/durations come from the audio build's timeline.json (starforge/voice/tts/build_v3.py
format: lines[].id/start/duration/audio_path). Word times come from faster-whisper word
timestamps on each line's own WAV, so drawings land on the words actually spoken, never on
guessed reading speeds.

Offline: the Whisper model is loaded with ``local_files_only=True`` (never downloaded at run
time) from ``output/.starforge/models/faster-whisper``, then ``local-models/whisper``, then the default
Hugging Face cache. Word timings are cached by WAV content under ``output/.starforge/words/``; legacy
``<wav>.words.json`` files next to a WAV are still read.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from starforge.project import ROOT
STARFORGE_CACHE = ROOT / "output" / ".starforge"
WORDS_CACHE_DIR = STARFORGE_CACHE / "words"
WHISPER_MODELS_DIR = STARFORGE_CACHE / "models" / "faster-whisper"
# Studio model folders, searched in this order (studio_only never looks anywhere else): the engine's own
# download folder, then the studio's shared offline model store (local-models/whisper holds base.en).
LOCAL_WHISPER_DIR = ROOT / "local-models" / "whisper"
STUDIO_MODEL_DIRS = (WHISPER_MODELS_DIR, LOCAL_WHISPER_DIR)
# Word-timing models the plan may use, best first; STARFORGE_WORDS_MODEL names one explicitly.
WORDS_MODEL_PREFERENCE = ("small", "small.en", "base.en", "base")
_WORD = re.compile(r"[a-z0-9']+")


def _norm(s: str) -> list[str]:
    return _WORD.findall(s.lower().replace("’", "'"))


class WordTimingsUnavailable(RuntimeError):
    """Word timings need a runtime that is not installed or a model that is not cached locally.

    ``code`` is stable (E_WHISPER_NOT_INSTALLED / E_WHISPER_MODEL_NOT_CACHED); ``fetch`` is the
    one-time command that makes it available (needs network once, never run by the engine).
    """

    def __init__(self, code: str, message: str, fetch: str | None = None):
        self.code, self.message, self.fetch = code, message, fetch
        super().__init__(f"{code}: {message}")


def _fetch_command(model_size: str) -> str:
    return ("python -c \"from faster_whisper import WhisperModel; "
            f"WhisperModel('{model_size}', download_root='output/.starforge/models/faster-whisper')\"")


def _load_whisper(model_size: str, device: str, studio_only: bool = False):
    try:
        from faster_whisper import WhisperModel  # local model, no paid API
    except ImportError:
        raise WordTimingsUnavailable("E_WHISPER_NOT_INSTALLED",
                                     "faster-whisper is not installed in this interpreter; word timings need it",
                                     "pip install faster-whisper") from None
    misses = []
    roots = STUDIO_MODEL_DIRS if studio_only else (*STUDIO_MODEL_DIRS, None)
    for root in roots:  # studio cache first, then (unless studio_only) the default HF cache
        try:
            return WhisperModel(model_size, device=device, compute_type="auto",
                                download_root=str(root) if root is not None else None, local_files_only=True)
        except FileNotFoundError as e:  # huggingface_hub LocalEntryNotFoundError subclasses it
            misses.append(f"{root or 'default Hugging Face cache'}: {e.__class__.__name__}")
    fetch = _fetch_command(model_size)
    raise WordTimingsUnavailable(
        "E_WHISPER_MODEL_NOT_CACHED",
        f"faster-whisper model {model_size!r} is not cached locally ({'; '.join(misses)}). Starforge never "
        f"downloads at run time. One-time fetch (needs network): {fetch}", fetch)


def cached_model(model_size: str) -> Path | None:
    """The studio folder holding a complete local copy of faster-whisper ``model_size`` (a Hugging Face
    snapshot with model.bin under ``models--Systran--faster-whisper-<size>``), or None. Pure file check."""
    for d in STUDIO_MODEL_DIRS:
        snaps = d / f"models--Systran--faster-whisper-{model_size}" / "snapshots"
        try:
            if snaps.is_dir() and any((s / "model.bin").is_file() for s in snaps.iterdir()):
                return d
        except OSError:
            continue
    return None


def studio_words_model() -> str:
    """The faster-whisper model the plan's words stage uses: env STARFORGE_WORDS_MODEL when set, else the
    first of :data:`WORDS_MODEL_PREFERENCE` cached in a studio folder, else 'small' (whose absence is then
    reported with its one-time fetch command)."""
    env = (os.environ.get("STARFORGE_WORDS_MODEL") or "").strip()
    if env:
        return env
    return next((m for m in WORDS_MODEL_PREFERENCE if cached_model(m) is not None), "small")


def _words_cache_path(audio_path: Path, model_size: str) -> Path:
    h = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_size)
    return WORDS_CACHE_DIR / f"{h}.{safe}.json"


def word_timings(audio_path: str | Path, *, model_size: str = "small", cache: bool = True,
                 device: str = "auto", studio_only: bool = False) -> list[dict]:
    """[{word, start, end}] relative to the start of ``audio_path``.

    Cached by WAV content at ``output/.starforge/words/<sha256>.<model>.json`` (a legacy
    ``<wav>.words.json`` beside the WAV is still honoured). Raises :class:`WordTimingsUnavailable`
    when faster-whisper or the model is not available offline. ``studio_only`` looks for the model in
    the studio folder only (output/.starforge/models/faster-whisper), never the user's default Hugging Face
    cache; the plan pipeline uses it with ``device="cpu"`` so word timing never takes the shared GPU.
    """
    audio_path = Path(audio_path)
    legacy = audio_path.with_suffix(audio_path.suffix + ".words.json")
    if cache and legacy.is_file():
        return json.loads(legacy.read_text(encoding="utf-8"))
    cache_path = _words_cache_path(audio_path, model_size) if cache else None
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    model = _load_whisper(model_size, device, studio_only)
    segments, _ = model.transcribe(str(audio_path), word_timestamps=True, language="en", beam_size=5)
    words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
             for seg in segments for w in (seg.words or [])]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(words, indent=1), encoding="utf-8")
        os.replace(tmp, cache_path)
    return words


def load_cue_table(timeline_path: str | Path, *, with_words: bool = False, model_size: str = "small",
                   word_timings_path: str | Path | None = None, studio_only: bool = False) -> dict:
    """{line_id: {start, end, speaker, text, words: [{word, start, end}] absolute}}"""
    tl = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
    explicit=json.loads(Path(word_timings_path).read_text(encoding='utf-8')) if word_timings_path else tl.get('caption_word_timings')
    if explicit is not None:
        from starforge.telestrator.sync import word_cue_table
        return word_cue_table(tl,explicit,root=ROOT)
    table = {}
    for ln in tl.get("lines", []):
        start = float(ln["start"])
        entry = {"start": start, "end": start + float(ln["duration"]), "speaker": ln.get("speaker"),
                 "text": ln.get("text", ""), "words": []}
        if with_words and ln.get("audio_path"):
            wav = Path(ln["audio_path"])
            wav = wav if wav.is_absolute() else ROOT / wav
            entry["words"] = [{**w, "start": start + w["start"], "end": start + w["end"]}
                              for w in word_timings(wav, model_size=model_size,studio_only=studio_only)]
        table[ln["id"]] = entry
    return table


class CueError(ValueError):
    pass


def resolve_time(spec, table: dict) -> float:
    if not isinstance(spec, dict):
        return spec
    cue = spec.get("cue")
    if cue not in table:
        raise CueError(f"unknown cue {cue!r}")
    line = table[cue]
    edge = spec.get("edge", "start")
    off = float(spec.get("offset", 0.0))
    if "word" in spec or "phrase" in spec:
        words = line.get("words") or []
        if not words:
            raise CueError(f"cue {cue!r} has no word timings (load_cue_table(with_words=True))")
        if "word" in spec:
            i = int(spec["word"])
            if not -len(words) <= i < len(words):
                raise CueError(f"cue {cue!r} has {len(words)} words; word {i} out of range")
            w0 = w1 = words[i]
        else:
            target = _norm(spec["phrase"])
            toks = [(_norm(w["word"]) or [""])[0] for w in words]
            hit = next((k for k in range(len(toks) - len(target) + 1) if toks[k:k + len(target)] == target), None)
            if hit is None:
                raise CueError(f"phrase {spec['phrase']!r} not found in cue {cue!r}: {' '.join(toks)}")
            w0, w1 = words[hit], words[hit + len(target) - 1]
        t = w1["end"] if edge == "end" else w0["start"]
    else:
        t = line["end"] if edge == "end" else line["start"]
    return max(0.0, round(t + off, 6))


def resolve_cues(events: list[dict], table: dict) -> list[dict]:
    """Copy of events with every symbolic ``at`` replaced by seconds. Raises CueError on misses."""
    out = []
    for e in events:
        e2 = dict(e)
        if isinstance(e2.get("at"), dict):
            e2["cue_spec"] = e2["at"]
            e2["at"] = resolve_time(e2["at"], table)
        out.append(e2)
    return out
