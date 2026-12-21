"""Content-hash cache for plan and render stages.

    from starforge import cache
    key = cache.make_key("visemes", {"wav_sha256": ..., "text": ...}, versions={"lipsync": 1},
                         upstream=[tts_key])
    hit = cache.lookup("visemes", key)          # Entry or None
    if hit is None:
        hit = cache.put("visemes", key, {"path": "..."}, files={"visemes.json": src_path})
    hit.outputs, hit.file("visemes.json")

Layout: ``<state>/cache/<stage>/<key>/manifest.json`` plus the entry's artifact files, where
``<state>`` is ``output/.starforge`` (env ``STARFORGE_STATE_DIR`` may point at another folder under
``output/``, e.g. for tests). ``key = sha256(canonical_json({stage, inputs, versions, upstream}))``.

Canonical JSON: sorted keys, no whitespace, UTF-8, floats rounded to 1e-6 (``-0.0`` -> ``0``,
integral floats written as integers so ``1.0`` and ``1`` hash alike), tuples as lists, paths as
POSIX strings. NaN/inf are refused (they would make keys unstable).

Never-delete policy: an entry is written once (into a temporary folder, then renamed into place)
and never modified or removed by the engine. A second ``put`` of an existing key keeps the first
entry and returns it. Stale inputs simply produce new keys.

Two exceptions move an entry *aside* (rename, never delete) so the key can be written again:

* ``put(..., replace=True)`` (a forced recompute): if the new outputs/files differ from the stored
  entry, the old one is renamed to ``<stage>/.superseded-<key16>-<time>-<rand>`` and the new one takes
  the key (``entry.superseded`` names the old folder; identical results keep the entry as is).
* A damaged entry (manifest unreadable, key mismatch or an artifact file missing) is renamed to
  ``<stage>/.broken-<key16>-<time>-<rand>`` by the next ``put`` of that key, which then writes a fresh
  entry. :func:`check_entry` says why an entry is not usable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

from starforge.project import ROOT
STATE_ENV = "STARFORGE_STATE_DIR"
DEFAULT_STATE = "output/.starforge"
FORMAT = "starforge.cache_entry/1"
_STAGE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CacheError(ValueError):
    """Bad cache arguments (stage name, file name, non-finite numbers), or an entry that could not be
    written (``code`` E_CACHE_CORRUPT, ``path`` the entry folder)."""

    def __init__(self, message: str, *, code: str = "E_CACHE_ERROR", path: str | None = None):
        super().__init__(message)
        self.code, self.path = code, path


def state_dir() -> Path:
    """The engine state folder (cache, jobs, locks, renders): ``output/.starforge`` unless
    ``STARFORGE_STATE_DIR`` names another project-relative folder under ``output/``."""
    env = os.environ.get(STATE_ENV, "").strip()
    rel = env or DEFAULT_STATE
    p = Path(rel)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    out = (ROOT / "output").resolve()
    if p != out and out not in p.parents:
        raise CacheError(f"{STATE_ENV}={env!r} must be a folder under output/")
    return p


def cache_root() -> Path:
    return state_dir() / "cache"


# ------------------------------------------------------------------------------------ hashing
def _norm(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise CacheError(f"non-finite number {obj!r} cannot be hashed")
        r = round(obj, 6)
        if r == 0:
            return 0
        return int(r) if r.is_integer() and abs(r) < 2 ** 53 else r
    if isinstance(obj, Mapping):
        return {str(k): _norm(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_norm(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_norm(v) for v in obj)
    if isinstance(obj, os.PathLike):
        return Path(obj).as_posix()
    raise CacheError(f"cannot hash a {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON bytes for hashing (see module doc)."""
    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj))


_FILE_SHA: dict = {}


def sha256_file(p: str | Path) -> str:
    """sha256 of a file's bytes, memoised per (path, size, mtime_ns) for this process."""
    p = Path(p)
    st = p.stat()
    memo = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if memo not in _FILE_SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _FILE_SHA[memo] = h.hexdigest()
    return _FILE_SHA[memo]


def make_key(stage: str, inputs: Any, *, versions: Mapping | None = None, upstream: Iterable[str] | None = None) -> str:
    """sha256 over the stage name, its inputs, the engine/component versions and upstream keys."""
    _check_stage(stage)
    return sha256_json({"stage": stage, "inputs": inputs, "versions": dict(versions or {}),
                        "upstream": list(upstream or [])})


def _check_stage(stage: str) -> None:
    if not isinstance(stage, str) or not _STAGE_RE.match(stage):
        raise CacheError(f"stage name {stage!r} must match {_STAGE_RE.pattern}")


def _check_key(key: str) -> None:
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise CacheError(f"cache key {key!r} must be a sha256 hex digest")


# -------------------------------------------------------------------------------------- store
class Entry:
    """One cache entry: ``outputs`` (JSON), ``files`` (artifact names) and the folder holding them."""

    def __init__(self, stage: str, key: str, path: Path, manifest: dict):
        self.stage, self.key, self.dir, self.manifest = stage, key, path, manifest
        self.superseded: str | None = None     # set by put(replace=True) when an older entry was moved aside
        self.repaired: str | None = None       # set by put() when a damaged entry was moved aside

    @property
    def outputs(self) -> dict:
        return self.manifest.get("outputs") or {}

    @property
    def files(self) -> list[str]:
        return list(self.manifest.get("files") or [])

    def file(self, name: str) -> Path:
        return self.dir / name

    def rel(self, name: str | None = None) -> str:
        p = self.dir / name if name else self.dir
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return str(p)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Entry({self.stage}/{self.key[:12]})"


def entry_dir(stage: str, key: str) -> Path:
    _check_stage(stage)
    _check_key(key)
    return cache_root() / stage / key


def check_entry(stage: str, key: str) -> str | None:
    """None when the entry is complete; otherwise why it is not ('missing', 'manifest unreadable', ...)."""
    d = entry_dir(stage, key)
    if not d.exists():
        return "missing"
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "manifest unreadable"
    if not isinstance(manifest, dict) or manifest.get("key") != key or manifest.get("stage") != stage:
        return "manifest does not match the key"
    gone = [f for f in manifest.get("files") or [] if not (d / f).is_file()]
    if gone:
        return f"artifact file(s) missing: {gone}"
    return None


def lookup(stage: str, key: str) -> Entry | None:
    """The entry for ``key`` when it is complete (manifest readable, key matches, files present)."""
    d = entry_dir(stage, key)
    m = d / "manifest.json"
    try:
        manifest = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("key") != key or manifest.get("stage") != stage:
        return None
    if any(not (d / f).is_file() for f in manifest.get("files") or []):
        return None
    return Entry(stage, key, d, manifest)


def _move_aside(d: Path, tag: str, key: str) -> Path | None:
    """Rename an entry folder out of the key's way (never deletes). Returns the new folder or None."""
    for attempt in range(10):
        aside = d.parent / f".{tag}-{key[:16]}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}"
        try:
            os.replace(d, aside)
            return aside
        except FileNotFoundError:
            return None
        except PermissionError:          # Windows: a reader has a file in it open right now
            time.sleep(0.05 * (attempt + 1))
        except OSError:
            return None
    return None


def _same_content(e: Entry, outputs: Mapping, files: Mapping[str, Any]) -> bool:
    if e.outputs != _norm_json(outputs) or sorted(e.files) != sorted(files):
        return False
    for name, src in files.items():
        try:
            have = e.file(name).read_bytes()
        except OSError:
            return False
        if isinstance(src, (bytes, bytearray)):
            want = bytes(src)
        elif isinstance(src, str) and not os.path.exists(src) and ("\n" in src or src.lstrip()[:1] in "{["):
            want = src.encode("utf-8")
        else:
            try:
                want = Path(src).read_bytes()
            except OSError:
                return False
        if have != want:
            return False
    return True


def put(stage: str, key: str, outputs: Mapping, *, files: Mapping[str, Any] | None = None,
        inputs: Any = None, seconds: float | None = None, replace: bool = False) -> Entry:
    """Store an entry once. ``files`` maps artifact names to a source path (copied), ``bytes`` or
    ``str`` (written). ``inputs`` is an optional human-readable summary kept in the manifest.
    Returns the stored entry; if ``key`` already exists the existing entry is returned unchanged -
    unless ``replace`` (a forced recompute) and the content differs: then the old entry is moved aside
    (``.superseded-*``, never deleted) and the new one stored. A damaged entry at ``key`` is moved
    aside (``.broken-*``) and rewritten. Raises CacheError (code E_CACHE_CORRUPT) only when the key's
    folder can neither be used nor moved aside."""
    files = dict(files or {})
    for name in files:
        if not isinstance(name, str) or not _FILE_RE.match(name) or name == "manifest.json":
            raise CacheError(f"cache file name {name!r} is not allowed")
    existing = lookup(stage, key)
    d = entry_dir(stage, key)
    superseded = repaired = None
    if existing is not None:
        if not replace or _same_content(existing, outputs, files):
            return existing
        moved = _move_aside(d, "superseded", key)
        if moved is None:
            raise CacheError(f"cache entry {stage}/{key} could not be replaced (folder in use): {_rel(d)}",
                             code="E_CACHE_CORRUPT", path=_rel(d))
        superseded = _rel(moved)
    elif d.exists():
        why = check_entry(stage, key)
        if why is None:                      # another writer completed it a moment ago
            again = lookup(stage, key)
            if again is not None:
                return again
        moved = _move_aside(d, "broken", key)
        if moved is None and d.exists():
            raise CacheError(f"cache entry {stage}/{key} is damaged ({why}) and could not be moved aside: {_rel(d)}",
                             code="E_CACHE_CORRUPT", path=_rel(d))
        repaired = f"{_rel(moved)} ({why})" if moved is not None else None
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.parent / f".tmp-{key[:16]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        for name, src in files.items():
            dst = tmp / name
            if isinstance(src, (bytes, bytearray)):
                dst.write_bytes(bytes(src))
            elif isinstance(src, str) and not os.path.exists(src) and ("\n" in src or src.lstrip()[:1] in "{["):
                dst.write_bytes(src.encode("utf-8"))    # bytes as given (no newline translation)
            else:
                shutil.copyfile(Path(src), dst)
        manifest = {"schema": FORMAT, "stage": stage, "key": key, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime()),
                    "outputs": _norm_json(outputs), "files": sorted(files)}
        if inputs is not None:
            manifest["inputs"] = _norm_json(inputs)
        if seconds is not None:
            manifest["seconds"] = round(float(seconds), 3)
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        for attempt in range(10):
            try:
                os.replace(tmp, d)
                break
            except PermissionError:
                # Windows: a scanner/indexer briefly holds a file just written into tmp (Access is denied with
                # no target yet); retry like _move_aside. If the target exists, another writer won.
                if d.exists():
                    break
                time.sleep(0.05 * (attempt + 1))
            except OSError:
                # another writer stored the same key first (never-delete: keep theirs, drop ours)
                break
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    got = lookup(stage, key)
    if got is None:
        raise CacheError(f"cache entry {stage}/{key} could not be written ({check_entry(stage, key)}): {_rel(d)}",
                         code="E_CACHE_CORRUPT", path=_rel(d))
    got.superseded, got.repaired = superseded, repaired
    return got


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _norm_json(v: Any) -> Any:
    """JSON round trip (rejects non-serialisable values early, keeps floats as written)."""
    return json.loads(json.dumps(v, ensure_ascii=False, default=lambda o: Path(o).as_posix()
                                 if isinstance(o, os.PathLike) else str(o)))


def stats(stage: str | None = None) -> dict:
    """Entry counts per stage (read-only)."""
    root = cache_root()
    out: dict = {}
    if not root.is_dir():
        return out
    for sd in sorted(root.iterdir()):
        if sd.is_dir() and (stage is None or sd.name == stage):
            out[sd.name] = sum(1 for k in sd.iterdir() if k.is_dir() and not k.name.startswith("."))
    return out


__all__ = ["state_dir", "cache_root", "canonical_json", "sha256_bytes", "sha256_json", "sha256_file", "make_key",
           "lookup", "put", "entry_dir", "Entry", "CacheError", "stats", "STATE_ENV", "check_entry"]
