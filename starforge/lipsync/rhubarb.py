"""Rhubarb Lip Sync backend: the pinned Windows binary under ``tools/rhubarb/`` (MIT).

The executable is found through ``tools/rhubarb/SOURCE.json`` (its ``executable`` field, written
when the release zip was fetched) or the ``STARFORGE_RHUBARB_EXE`` environment variable. Starforge
never downloads it. The recogniser is Rhubarb's default PocketSphinx (English); when a transcript
is given it is passed with ``--dialogFile`` so recognition is guided by the known words.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .errors import EXIT_BACKEND_FAILED, EXIT_RUNTIME_MISSING, LipsyncError, issue

from starforge.project import ROOT
SOURCE_JSON = ROOT / "tools" / "rhubarb" / "SOURCE.json"
ENV_EXE = "STARFORGE_RHUBARB_EXE"
RECOGNIZER = "pocketSphinx"
EXTENDED_SHAPES = "GHX"
SHAPES = tuple("ABCDEFGHX")
_VERSION_RE = re.compile(r"version\s+(\S+)", re.I)
_info_memo: dict[tuple, dict] = {}


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_record() -> dict | None:
    """Provenance written when the release was fetched (url, zip sha256, licence), or None."""
    try:
        return json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_exe() -> Path | None:
    env = os.environ.get(ENV_EXE)
    if env:
        p = Path(env)
        return p if p.is_file() else None
    rec = source_record() or {}
    if rec.get("executable"):
        p = ROOT / rec["executable"]
        if p.is_file():
            return p
    return None


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def require_exe() -> Path:
    exe = find_exe()
    if exe is None:
        rec = source_record()
        where = (rec or {}).get("executable") or "tools/rhubarb/<release>/rhubarb.exe"
        hint = f" Release: {rec['source_url']} (sha256 {rec.get('zip_sha256')})." if rec and rec.get("source_url") else ""
        raise LipsyncError("E_LIPSYNC_BACKEND_MISSING",
                           f"Rhubarb executable not found at {where} (or ${ENV_EXE}). Extract the pinned release "
                           f"zip there once; Starforge never downloads at run time.{hint}",
                           path="/backend", exit_code=EXIT_RUNTIME_MISSING, got="rhubarb")
    return exe


def exe_info(exe: Path) -> dict:
    """{path, sha256, version, version_output} for the binary; memoised per (path, size, mtime)."""
    st = exe.stat()
    key = (str(exe.resolve()), st.st_size, st.st_mtime_ns)
    if key in _info_memo:
        return _info_memo[key]
    try:
        cp = subprocess.run([str(exe), "--version"], capture_output=True, timeout=30, creationflags=_no_window())
    except (OSError, subprocess.SubprocessError) as e:
        raise LipsyncError("E_LIPSYNC_BACKEND_FAILED", f"'rhubarb --version' failed: {e}", path="/backend",
                           exit_code=EXIT_BACKEND_FAILED) from None
    text = (cp.stdout or b"").decode("utf-8", "replace").strip() or (cp.stderr or b"").decode("utf-8", "replace").strip()
    m = _VERSION_RE.search(text)
    if cp.returncode != 0 or not m:
        raise LipsyncError("E_LIPSYNC_BACKEND_FAILED", f"'rhubarb --version' gave no version (exit {cp.returncode}): "
                           f"{text[:200]!r}", path="/backend", exit_code=EXIT_BACKEND_FAILED)
    info = {"path": _rel(exe), "sha256": sha256_file(exe), "version": m.group(1), "version_output": text}
    _info_memo[key] = info
    return info


def _parse_log(stderr: str) -> tuple[list[dict], str | None]:
    """Rhubarb --machineReadable stderr -> (warning Issues, failure reason or None)."""
    warnings, failure = [], None
    for raw in stderr.splitlines():
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if ev.get("type") == "failure":
            failure = str(ev.get("reason") or ev.get("log", {}).get("message") or "unknown failure")
        level = str(ev.get("log", {}).get("level", ""))
        if level in ("Warn", "Error") and ev.get("type") != "failure":
            warnings.append(issue("W_LIPSYNC_BACKEND_WARNING", str(ev["log"].get("message", "")), path="/text"))
    return warnings, failure


def analyze(exe: Path, wav: Path, dialog_file: Path | None, *, timeout: float) -> tuple[dict, list[dict]]:
    """Run Rhubarb once -> (its JSON document {metadata, mouthCues}, warning Issues)."""
    cmd = [str(exe), "-f", "json", "--machineReadable", "-r", RECOGNIZER, "--extendedShapes", EXTENDED_SHAPES]
    if dialog_file is not None:
        cmd += ["-d", str(dialog_file)]
    cmd.append(str(wav))
    try:
        cp = subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=_no_window())
    except subprocess.TimeoutExpired:
        raise LipsyncError("E_LIPSYNC_BACKEND_FAILED", f"Rhubarb timed out after {timeout:.0f} s on {_rel(wav)}",
                           path="/wav", exit_code=EXIT_BACKEND_FAILED) from None
    except OSError as e:
        raise LipsyncError("E_LIPSYNC_BACKEND_FAILED", f"could not start Rhubarb: {e}", path="/backend",
                           exit_code=EXIT_BACKEND_FAILED) from None
    warnings, failure = _parse_log((cp.stderr or b"").decode("utf-8", "replace"))
    out = (cp.stdout or b"").decode("utf-8", "replace")
    if failure or cp.returncode != 0 or not out.strip():
        reason = (failure or f"exit code {cp.returncode}, no output").replace("\n", " ")
        raise LipsyncError("E_LIPSYNC_BACKEND_FAILED", f"Rhubarb failed on {_rel(wav)}: {reason}", path="/wav",
                           exit_code=EXIT_BACKEND_FAILED)
    try:
        doc = json.loads(out)
    except ValueError as e:
        raise LipsyncError("E_LIPSYNC_BAD_OUTPUT", f"Rhubarb printed non-JSON output: {e}", path="/backend",
                           exit_code=EXIT_BACKEND_FAILED) from None
    return doc, warnings


def cues_from_document(doc: dict, duration: float) -> list[dict]:
    """Validated, contiguous [{start, end, shape}] covering [0, duration]; gaps are filled with X."""
    raw = doc.get("mouthCues") if isinstance(doc, dict) else None
    if not isinstance(raw, list):
        raise LipsyncError("E_LIPSYNC_BAD_OUTPUT", "Rhubarb JSON has no mouthCues list", path="/backend",
                           exit_code=EXIT_BACKEND_FAILED)
    cues: list[dict] = []
    t = 0.0
    for i, c in enumerate(raw):
        try:
            s, e, shape = float(c["start"]), float(c["end"]), str(c["value"])
        except (KeyError, TypeError, ValueError):
            raise LipsyncError("E_LIPSYNC_BAD_OUTPUT", f"mouthCues[{i}] is malformed: {c!r}", path="/backend",
                               exit_code=EXIT_BACKEND_FAILED) from None
        if shape not in SHAPES or e <= s or s < t - 1e-6:
            raise LipsyncError("E_LIPSYNC_BAD_OUTPUT", f"mouthCues[{i}] is out of order or has unknown shape "
                               f"{shape!r}", path="/backend", exit_code=EXIT_BACKEND_FAILED)
        if s > t + 1e-6:
            cues.append({"start": round(t, 3), "end": round(s, 3), "shape": "X"})
        cues.append({"start": round(s, 3), "end": round(e, 3), "shape": shape})
        t = e
    if duration > t + 1e-3:
        cues.append({"start": round(t, 3), "end": round(duration, 3), "shape": "X"})
    if not cues:
        cues.append({"start": 0.0, "end": round(max(duration, 1e-3), 3), "shape": "X"})
    return cues
