"""What every agent tool shares: result and Issue shapes, exit codes, and safe reading and writing inside the project.

This file and the other ``api_*`` files read the project folder as ``api.ROOT`` when a tool runs, so whoever points
that one name at another folder (the tests do) moves every tool with it.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

EXIT_CODES = {"ok": 0, "invalid": 2, "runtime": 3, "exists": 3, "not_implemented": 4, "conflict": 5}


# ------------------------------------------------------------------------------------------ results
def _ok(**fields) -> dict:
    return {"ok": True, **fields}


def _issue(code: str, message: str, path: str = "", **kw) -> dict:
    sev = "warning" if code.startswith("W_") else "info" if code.startswith("I_") else "error"
    out = {"code": code, "severity": sev, "path": path, "message": message}
    for k in ("got", "allowed_ref", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = bool(kw.get("auto_fixable", False) and out.get("fix"))
    return out


def _fail(code: str, message: str, *, kind: str = "invalid", issues: list[dict] | None = None, path: str = "",
          **fields) -> dict:
    if not issues:
        issues = [_issue(code, message, path, **{k: fields.pop(k) for k in ("got", "did_you_mean", "fix",
                                                                              "auto_fixable") if k in fields})]
    return {"ok": False, "code": code, "error_kind": kind, "message": message, "issues": issues, **fields}


def _errors_first(issues: list[dict]) -> list[dict]:
    """Errors, then warnings, then info; check order kept within each severity."""
    rank = {"error": 0, "warning": 1, "info": 2}
    return sorted(issues, key=lambda i: rank.get(i.get("severity"), 3))


def exit_code(result: dict) -> int:
    """CLI exit code for a tool result: 0 ok, 2 invalid, 3 runtime/exists, 4 not implemented, 5 conflict."""
    if result.get("ok"):
        return 0
    return EXIT_CODES.get(result.get("error_kind", "invalid"), 2)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _rel(p: Path) -> str:
    from starforge import api
    try:
        return p.resolve().relative_to(api.ROOT).as_posix()
    except ValueError:
        return str(p)


def _json_schema_head(schema_id: str):
    """Predicate: a JSON file whose first 2 KB declare ``"schema": "<schema_id>"`` (did_you_mean filter)."""
    import re as _re
    rx = _re.compile(rb'"schema"\s*:\s*"' + _re.escape(schema_id.encode()) + rb'"')

    def accept(p: Path) -> bool:
        try:
            with open(p, "rb") as f:
                return bool(rx.search(f.read(2048)))
        except OSError:
            return False
    return accept


def _studio_file(arg: Any, name: str, *, must_exist: bool = True, pattern: str = "*",
                 accept=None) -> tuple[Path | None, dict | None]:
    """Resolve a file argument (project-relative or absolute inside the studio). Returns (path, failure).

    Containment is checked lexically before anything touches the disk, so UNC (``//host/share``),
    device and other-drive paths are refused without a network or filesystem call. When the file is
    missing, did_you_mean / fix only name files matching ``pattern`` ('|'-separated globs) and, with
    ``accept`` (a predicate on the path), only files of the right kind - never an unrelated file.
    """
    from starforge import api
    from starforge.validate.paths import inside, nearby_files
    if not isinstance(arg, (str, os.PathLike)) or not str(arg).strip():
        return None, _fail("E_BAD_ARGUMENT", f"'{name}' must be a non-empty path string", path=f"/{name}", got=arg)
    p = inside(arg, api.ROOT)
    if p is None:
        return None, _fail("E_PATH_OUTSIDE_STUDIO", f"{name} {str(arg)!r} is outside the studio folder; pass a "
                           "project-relative path", path=f"/{name}", got=str(arg))
    if must_exist and not p.exists():
        from starforge.validate.issues import suggest
        near = nearby_files(p, api.ROOT, pattern)
        dym = suggest(_rel(p), near, n=3 if accept is None else 25, cutoff=0.5)
        if accept is not None:
            dym = [d for d in dym if accept(api.ROOT / d)][:3]
        return None, _fail("E_FILE_NOT_FOUND", f"{name} {str(arg)!r} does not exist", path=f"/{name}",
                           got=str(arg), did_you_mean=dym or None,
                           fix=[{"op": "replace", "path": f"/{name}", "value": dym[0]}] if dym else None)
    return p, None


def writable_dirs() -> list[str]:
    """Project-relative folders agents may write to: ``output/`` plus any listed in shows/registry.json
    under ``starforge.writable_dirs`` (protected folders such as shows/ or starforge/ never qualify)."""
    from starforge import api
    from starforge.validate.paths import DEFAULT_WRITABLE
    dirs = list(DEFAULT_WRITABLE)
    try:
        reg = json.loads((api.ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))
        extra = (reg.get("starforge") or {}).get("writable_dirs") if isinstance(reg, dict) else None
        if isinstance(extra, list):
            dirs += [d for d in extra if isinstance(d, str) and d.strip("/\\")]
    except (OSError, ValueError, AttributeError):
        pass
    return list(dict.fromkeys(dirs))


def _engine_owned(p: Path) -> str | None:
    """Why ``p`` belongs to the engine (job records, cache entries): derived files agents must not edit."""
    try:
        from starforge.cache import state_dir
        st = state_dir()
        rp = p.resolve()
    except Exception:
        return None
    for sub, what in (("jobs", "a job folder (plan/render records; re-run plan_shots instead)"),
                      ("cache", "the plan cache")):
        d = st / sub
        if rp == d or d in rp.parents:
            return f"inside {what}, which the engine owns"
    return None


def _write_guard(p: Path, name: str, arg: Any) -> dict | None:
    """E_PATH_PROTECTED unless ``p`` is under a writable folder (and not a protected or engine-owned one)."""
    from starforge import api
    from starforge.validate.paths import write_problem
    why = write_problem(p, api.ROOT, writable_dirs()) or _engine_owned(p)
    if why is None:
        return None
    return _fail("E_PATH_PROTECTED", f"{name} {str(arg)!r} is {why}; agents may only write under "
                 f"{[d + '/' for d in writable_dirs()]} (copy the file there and edit the copy)", path=f"/{name}",
                 got=str(arg), writable=writable_dirs())


def _read_json(p: Path, name: str) -> tuple[Any, dict | None]:
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except json.JSONDecodeError as e:
        return None, _fail("E_JSON", f"{_rel(p)} is not valid JSON: line {e.lineno} column {e.colno}: {e.msg}",
                           path=f"/{name}", got=_rel(p))
    except OSError as e:
        return None, _fail("E_FILE_UNREADABLE", f"cannot read {_rel(p)}: {e}", kind="runtime", path=f"/{name}")


def _write_atomic(p: Path, text: str) -> None:
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _dump_scene(doc: dict) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def _maybe_json(v: Any) -> Any:
    """MCP clients sometimes send objects as JSON strings; accept both."""
    if isinstance(v, str) and v.lstrip()[:1] in ("{", "["):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v
