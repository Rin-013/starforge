"""Per-line lip sync: speech WAV (+ optional transcript) -> ``starforge.visemes/1``.

    from starforge import lipsync
    path = lipsync.run(Path("line.wav"), "I wrote the manual.", line_id="L3")   # -> cached JSON path
    info = lipsync.run_detailed(...)   # {ok, path, cache_hit, cache_key, seconds, warnings, ...}

CLI: ``python -m starforge.lipsync <wav> --text "..." [--fps 24] [--line-id L3] [--json]``.

Output (line-relative seconds; the consumer adds the line's program start):
    schema, line_id, wav_sha256, text_sha256, duration, backend ("rhubarb-<version>"),
    backend_info {name, version, version_output, exe_sha256, exe, recognizer, release_zip_sha256},
    map {id, sha256}, smoothing {method, attack_ms, release_ms}, timebase, frames_fps,
    frame_count, channels [aa ih ou ee oh], weights [[5 floats in 0..1] per frame],
    cues [{start, end, shape}], cache_key, warnings [Issue].

Weights are already smoothed (zero-lag crossfades, attack/release from the map file). The
Rhubarb shape -> VRM channel table is data: ``starforge/lipsync/maps/rhubarb_vrm1.json``.

Results are cached by content at ``output/.starforge/lipsync/<key>.json`` where key = sha256 of
(wav bytes hash, transcript, backend version + exe hash + release hash, map hash, fps, line_id,
format version). A repeat call returns the cached path without running the backend. Errors are
``LipsyncError`` with ``.issues`` (code, path, message, did_you_mean, fix); nothing else escapes.
Offline: no network access anywhere in this package.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from . import rhubarb as _rhubarb
from .errors import EXIT_BACKEND_FAILED, EXIT_OK, ISSUE_CODES, LipsyncError, issue

__all__ = ["run", "run_detailed", "load_map", "weights_from_cues", "validate_visemes", "doctor", "main",
           "LipsyncError", "ISSUE_CODES", "SCHEMA_ID", "CHANNELS", "BACKENDS", "CACHE_DIR", "MAP_PATH"]

from starforge.project import ENGINE, ROOT
SCHEMA_ID = "starforge.visemes/1"
SCHEMA_PATH = ENGINE / "schemas" / "visemes.schema.json"
MAP_PATH = Path(__file__).resolve().parent / "maps" / "rhubarb_vrm1.json"
CACHE_DIR = ROOT / "output" / ".starforge" / "lipsync"
CHANNELS = ("aa", "ih", "ou", "ee", "oh")
BACKENDS = ("rhubarb",)
FORMAT_VERSION = 1           # bump when the output layout or weight maths changes (invalidates cache)
MAX_FPS = 240


# ----------------------------------------------------------------------------- mapping table
def load_map(path: Path | str = MAP_PATH) -> dict:
    """Validated mapping table plus ``sha256`` of its bytes. Raises E_LIPSYNC_MAP_INVALID."""
    path = Path(path)
    try:
        data = path.read_bytes()
        m = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise LipsyncError("E_LIPSYNC_MAP_INVALID", f"cannot read mapping table {path.name}: {e}",
                           path="/map", exit_code=EXIT_BACKEND_FAILED) from None

    def bad(msg: str, ptr: str):
        raise LipsyncError("E_LIPSYNC_MAP_INVALID", f"{path.name}: {msg}", path=f"/map{ptr}",
                           exit_code=EXIT_BACKEND_FAILED)

    if list(m.get("channels", [])) != list(CHANNELS):
        bad(f"channels must be {list(CHANNELS)}", "/channels")
    shapes = m.get("shapes")
    if not isinstance(shapes, dict):
        bad("missing 'shapes' object", "/shapes")
    for s in _rhubarb.SHAPES:
        w = (shapes.get(s) or {}).get("weights")
        if not isinstance(w, dict):
            bad(f"shape {s} has no weights", f"/shapes/{s}")
        for ch in CHANNELS:
            v = w.get(ch, 0.0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                bad(f"shape {s} weight {ch}={v!r} is not a number in [0, 1]", f"/shapes/{s}/weights/{ch}")
    sm = m.get("smoothing") or {}
    for k in ("attack_ms", "release_ms"):
        v = sm.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 500:
            bad(f"smoothing.{k} must be a number of milliseconds in [0, 500]", f"/smoothing/{k}")
    m["sha256"] = hashlib.sha256(data).hexdigest()
    return m


# ----------------------------------------------------------------------------- weights
def weights_from_cues(cues: list[dict], mapping: dict, *, fps: int, duration: float) -> list[list[float]]:
    """Per-frame smoothed channel weights (frame k sampled at k/fps, line-relative).

    Each channel is piecewise constant per cue; at every cue boundary it crossfades linearly over
    ``attack_ms`` when rising or ``release_ms`` when falling, centred on the boundary (no lag), with
    each half-ramp clamped to half of the neighbouring cue so short cues still register.
    """
    import numpy as np

    shapes = mapping["shapes"]
    attack = float(mapping["smoothing"]["attack_ms"]) / 1000.0
    release = float(mapping["smoothing"]["release_ms"]) / 1000.0
    n = max(1, int(math.ceil(duration * fps - 1e-9)))
    t = np.arange(n, dtype=np.float64) / fps
    vals = np.array([[float(shapes[c["shape"]]["weights"].get(ch, 0.0)) for ch in CHANNELS] for c in cues])
    starts = np.array([c["start"] for c in cues], dtype=np.float64)
    ends = np.array([c["end"] for c in cues], dtype=np.float64)
    dur = ends - starts
    out = np.zeros((n, len(CHANNELS)), dtype=np.float64)
    for j in range(len(CHANNELS)):
        xs, ys = [float(starts[0])], [vals[0, j]]
        for i in range(1, len(cues)):
            v0, v1 = vals[i - 1, j], vals[i, j]
            if v0 == v1:
                continue
            width = attack if v1 > v0 else release
            half = min(width / 2.0, dur[i - 1] / 2.0, dur[i] / 2.0)
            tb = float(starts[i])
            xs += [max(tb - half, xs[-1]), max(tb + half, xs[-1])]
            ys += [v0, v1]
        xs.append(max(float(ends[-1]), xs[-1]))
        ys.append(vals[-1, j])
        out[:, j] = np.interp(t, np.asarray(xs), np.asarray(ys))
    out = np.clip(out, 0.0, 1.0)
    return [[round(float(v), 4) for v in row] for row in out]


# ----------------------------------------------------------------------------- helpers
def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _check_args(wav, text, backend, fps, line_id) -> tuple[Path, str | None]:
    if backend not in BACKENDS:
        near = difflib.get_close_matches(str(backend), BACKENDS, n=1, cutoff=0.0)
        raise LipsyncError("E_LIPSYNC_UNKNOWN_BACKEND", f"unknown lip-sync backend {backend!r}; available: "
                           f"{list(BACKENDS)}", path="/backend", got=backend, did_you_mean=near,
                           fix=[{"op": "replace", "path": "/backend", "value": near[0]}])
    if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= MAX_FPS:
        fixed = 24
        if isinstance(fps, (int, float)) and not isinstance(fps, bool) and math.isfinite(fps):
            fixed = min(MAX_FPS, max(1, int(round(fps))))
        raise LipsyncError("E_LIPSYNC_BAD_FPS", f"fps must be an integer from 1 to {MAX_FPS}, got {fps!r}",
                           path="/fps", got=fps, did_you_mean=[str(fixed)],
                           fix=[{"op": "replace", "path": "/fps", "value": fixed}])
    if text is not None and not isinstance(text, str):
        raise LipsyncError("E_LIPSYNC_BAD_TEXT", f"text must be a string or null, got {type(text).__name__}",
                           path="/text", got=repr(text)[:80])
    if line_id is not None and (not isinstance(line_id, str) or not line_id or any(c.isspace() for c in line_id)):
        raise LipsyncError("E_LIPSYNC_BAD_LINE_ID", f"line_id must be a non-empty string without whitespace, "
                           f"got {line_id!r}", path="/line_id", got=repr(line_id)[:80])
    try:
        wav = Path(wav)
    except TypeError:
        raise LipsyncError("E_LIPSYNC_WAV_NOT_FOUND", f"wav must be a path, got {type(wav).__name__}",
                           path="/wav", got=repr(wav)[:80]) from None
    if not wav.is_absolute():
        wav = (Path.cwd() / wav) if (Path.cwd() / wav).exists() else ROOT / wav
    if not wav.is_file():
        near = []
        if wav.parent.is_dir():
            near = difflib.get_close_matches(wav.name, [p.name for p in wav.parent.iterdir() if p.is_file()], n=3)
        fix = [{"op": "replace", "path": "/wav", "value": str(wav.parent / near[0])}] if near else None
        raise LipsyncError("E_LIPSYNC_WAV_NOT_FOUND", f"audio file not found: {wav}", path="/wav", got=str(wav),
                           did_you_mean=near or None, fix=fix)
    if text is not None and not text.strip():
        text = None
    return wav, text


def _audio_info(wav: Path) -> tuple[float, str]:
    try:
        import soundfile as sf
        info = sf.info(str(wav))
    except Exception as e:  # soundfile raises RuntimeError / LibsndfileError for non-audio
        raise LipsyncError("E_LIPSYNC_WAV_UNREADABLE", f"not readable audio: {wav.name}: {e}", path="/wav",
                           got=str(wav)) from None
    if info.frames <= 0 or info.samplerate <= 0:
        raise LipsyncError("E_LIPSYNC_WAV_EMPTY", f"audio file has no samples: {wav.name}", path="/wav",
                           got=str(wav))
    return info.frames / float(info.samplerate), info.format


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_cached(path: Path, key: str) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("schema") == SCHEMA_ID and doc.get("cache_key") == key and doc.get("weights"):
        return doc
    return None


# ----------------------------------------------------------------------------- public API
def run_detailed(wav: Path | str, text: str | None = None, *, backend: str = "rhubarb", fps: int = 24,
                 line_id: str | None = None, cache_dir: Path | str | None = None, refresh: bool = False) -> dict:
    """Like :func:`run` but returns ``{ok, path, cache_hit, cache_key, seconds, backend, frame_count,
    duration, warnings}`` for tool front doors (CLI, MCP, plan stage reports)."""
    t0 = time.perf_counter()
    wav, text = _check_args(wav, text, backend, fps, line_id)
    mapping = load_map()
    exe = _rhubarb.require_exe()
    info = _rhubarb.exe_info(exe)
    source = _rhubarb.source_record() or {}
    wav_bytes = wav.read_bytes()
    wav_sha = _sha256_bytes(wav_bytes)
    text_sha = _sha256_bytes(text.encode("utf-8")) if text is not None else None
    backend_label = f"{backend}-{info['version']}"
    key = _sha256_bytes(_canonical({
        "format": FORMAT_VERSION, "wav_sha256": wav_sha, "text": text, "backend": backend_label,
        "exe_sha256": info["sha256"], "release_zip_sha256": source.get("zip_sha256"),
        "recognizer": _rhubarb.RECOGNIZER, "extended_shapes": _rhubarb.EXTENDED_SHAPES,
        "map_sha256": mapping["sha256"], "fps": fps, "line_id": line_id}))
    cache = Path(cache_dir).resolve() if cache_dir is not None else CACHE_DIR
    out_path = cache / f"{key}.json"

    def result(doc: dict, hit: bool) -> dict:
        return {"ok": True, "path": str(out_path), "cache_hit": hit, "cache_key": key,
                "seconds": round(time.perf_counter() - t0, 3), "backend": doc["backend"],
                "frame_count": doc["frame_count"], "duration": doc["duration"], "warnings": doc.get("warnings", [])}

    if not refresh:
        cached = _load_cached(out_path, key)
        if cached is not None:
            return result(cached, True)

    duration, fmt = _audio_info(wav)
    cache.mkdir(parents=True, exist_ok=True)
    src = wav
    if wav.suffix.lower() not in (".wav", ".ogg") or fmt not in ("WAV", "OGG", "WAVEX"):
        import soundfile as sf  # Rhubarb reads WAV/OGG only: decode once to a PCM16 WAV beside the cache
        src = cache / f"{wav_sha}.pcm16.wav"
        if not src.is_file():
            data, sr = sf.read(str(wav), always_2d=False)
            sf.write(str(src), data, sr, subtype="PCM_16")
    dialog = None
    if text is not None:
        dialog = cache / f"{key}.dialog.txt"
        _write_atomic(dialog, text)
    raw, warnings = _rhubarb.analyze(exe, src, dialog, timeout=max(60.0, 20.0 * duration))
    cues = _rhubarb.cues_from_document(raw, duration)
    weights = weights_from_cues(cues, mapping, fps=fps, duration=duration)
    doc = {
        "schema": SCHEMA_ID,
        "line_id": line_id,
        "wav_sha256": wav_sha,
        "text_sha256": text_sha,
        "text": text,
        "duration": round(duration, 6),
        "backend": backend_label,
        "backend_info": {"name": backend, "version": info["version"], "version_output": info["version_output"],
                         "exe": info["path"], "exe_sha256": info["sha256"], "recognizer": _rhubarb.RECOGNIZER,
                         "extended_shapes": _rhubarb.EXTENDED_SHAPES, "dialog_file": text is not None,
                         "release_zip_sha256": source.get("zip_sha256"), "source_url": source.get("source_url"),
                         "licence": source.get("licence")},
        "map": {"id": mapping.get("id", MAP_PATH.stem), "sha256": mapping["sha256"]},
        "smoothing": {"method": mapping["smoothing"].get("method", "piecewise_linear_crossfade"),
                      "attack_ms": mapping["smoothing"]["attack_ms"],
                      "release_ms": mapping["smoothing"]["release_ms"]},
        "timebase": "line_relative_seconds",
        "frames_fps": fps,
        "frame_count": len(weights),
        "channels": list(CHANNELS),
        "weights": weights,
        "cues": cues,
        "cache_key": key,
        "warnings": warnings,
    }
    _write_atomic(out_path, json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
    return result(doc, False)


def run(wav: Path | str, text: str | None = None, *, backend: str = "rhubarb", fps: int = 24,
        line_id: str | None = None, cache_dir: Path | str | None = None, refresh: bool = False) -> Path:
    """Visemes for one spoken line -> path of a ``starforge.visemes/1`` JSON (cached by content).

    ``text`` is the line's transcript (passed to Rhubarb as a dialog file); ``None`` lets Rhubarb
    recognise the words itself. ``refresh=True`` recomputes even on a cache hit.
    """
    return Path(run_detailed(wav, text, backend=backend, fps=fps, line_id=line_id, cache_dir=cache_dir,
                             refresh=refresh)["path"])


def validate_visemes(doc: dict) -> list[dict]:
    """Issues for a ``starforge.visemes/1`` document against starforge/schemas/visemes.schema.json
    plus shape checks JSON Schema cannot express (row widths, frame count)."""
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    issues = []
    for err in sorted(jsonschema.Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path)):
        ptr = "".join(f"/{str(p).replace('~', '~0').replace('/', '~1')}" for p in err.absolute_path)
        issues.append(issue("E_VISEMES_SCHEMA", err.message, path=ptr))
    if not issues:
        width = len(doc["channels"])
        for k, row in enumerate(doc["weights"]):
            if len(row) != width:
                issues.append(issue("E_VISEMES_SCHEMA", f"frame {k} has {len(row)} weights, expected {width}",
                                    path=f"/weights/{k}"))
                break
        if doc.get("frame_count") is not None and doc["frame_count"] != len(doc["weights"]):
            issues.append(issue("E_VISEMES_SCHEMA", f"frame_count {doc['frame_count']} != {len(doc['weights'])} "
                                "rows", path="/frame_count"))
    return issues


def doctor() -> dict:
    """Runtime report for ``starforge doctor``: {backend, available, exe, version, exe_sha256, ...}."""
    rec = _rhubarb.source_record()
    out = {"backend": "rhubarb", "available": False, "exe": None, "version": None, "exe_sha256": None,
           "source": rec, "map": MAP_PATH.relative_to(ENGINE.parent).as_posix(), "cache_dir":
           CACHE_DIR.relative_to(ROOT).as_posix(), "network": False, "issues": []}
    try:
        info = _rhubarb.exe_info(_rhubarb.require_exe())
        out.update(available=True, exe=info["path"], version=info["version"], exe_sha256=info["sha256"])
        out["map_sha256"] = load_map()["sha256"]
    except LipsyncError as e:
        out["issues"] = e.issues
    return out


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starforge.lipsync",
                                 description="Speech WAV -> starforge.visemes/1 (cached, offline).")
    ap.add_argument("wav", nargs="?", help="line audio (WAV/OGG; other formats are converted)")
    ap.add_argument("--text", help="transcript of the line (recommended)")
    ap.add_argument("--text-file", help="read the transcript from a UTF-8 file instead")
    ap.add_argument("--backend", default="rhubarb")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--line-id")
    ap.add_argument("--cache-dir", help="default output/.starforge/lipsync")
    ap.add_argument("--refresh", action="store_true", help="recompute even when cached")
    ap.add_argument("--doctor", action="store_true", help="report backend availability and exit")
    ap.add_argument("--json", action="store_true", help="print the result as JSON (default prints the path)")
    a = ap.parse_args(argv)
    if a.doctor:
        rep = doctor()
        print(json.dumps(rep, indent=1))
        return EXIT_OK if rep["available"] else 4
    try:
        if not a.wav:
            raise LipsyncError("E_LIPSYNC_WAV_NOT_FOUND", "no audio file given", path="/wav")
        text = a.text
        if a.text_file:
            try:
                text = Path(a.text_file).read_text(encoding="utf-8")
            except OSError as e:
                raise LipsyncError("E_LIPSYNC_BAD_TEXT", f"cannot read --text-file: {e}", path="/text") from None
        res = run_detailed(a.wav, text, backend=a.backend, fps=a.fps, line_id=a.line_id,
                           cache_dir=a.cache_dir, refresh=a.refresh)
    except LipsyncError as e:
        if a.json:
            print(json.dumps(e.to_dict(), indent=1))
        else:
            for it in e.issues:
                print(f"{it['code']} {it['path']}: {it['message']}", file=sys.stderr)
        return e.exit_code
    print(json.dumps(res, indent=1) if a.json else res["path"])
    return EXIT_OK
