"""The single Starforge tool surface for AI agents. The CLI and the MCP server wrap it.

Every tool returns a JSON-serialisable dict and never raises for caller mistakes:

    {"ok": true,  ...tool fields...}
    {"ok": false, "code": "E_...", "error_kind": "invalid|runtime|not_implemented|conflict|exists",
     "message": "...", "issues": [Issue, ...]}

Issues follow ``starforge.issue/1``: code, severity, JSON Pointer path, message, got, did_you_mean,
RFC 6902 fix, auto_fixable. ``TOOLS`` holds each tool's JSON Schema and AI-facing description;
``call_tool(name, arguments)`` is the checked dispatcher the MCP server uses.

Scene -> media: ``plan_shots`` (cached stages -> render doc, a ``plan`` job), ``render_preview`` /
``render_final`` (Blender under the GPU lock, ``render_*`` jobs), ``inspect_render`` (labelled contact
sheet), ``job_status`` / ``list_jobs`` / ``cancel_job``. Jobs live in ``output/.starforge/jobs/<id>/``.

Tools on the roadmap but not built yet (register_asset, synthesize_lines) resolve through the module
``__getattr__`` and return ``E_NOT_IMPLEMENTED`` with ``status: "planned"``.

File arguments are project-relative (resolved against the studio root, never the caller's cwd) and
must stay inside the studio folder. Importing this module imports no renderer, warp, torch, bpy or
newton; numpy-heavy components load only inside the tool that needs them.
"""
from __future__ import annotations

import datetime as _dt
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from starforge.corridorkey import TOOLS as KEY_TOOLS, key_footage
from starforge.motion_tools import TOOLS as MOTION_TOOLS, check_motion, make_motion
from starforge.project import ENGINE, ROOT
SCHEMA_DIR = ENGINE / "schemas"
EXIT_CODES = {"ok": 0, "invalid": 2, "runtime": 3, "exists": 3, "not_implemented": 4, "conflict": 5}
PLANNED = {
    "register_asset": "Register a prop, sfx, b-roll or music asset with licence and provenance.",
    "synthesize_lines": "Audio-only plan stage: TTS for changed lines (today: plan_shots runs it as its tts stage).",
}
PLANNED_SCHEMAS = ("render_doc", "episode", "stage", "render_result")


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
    try:
        return p.resolve().relative_to(ROOT).as_posix()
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
    from starforge.validate.paths import inside, nearby_files
    if not isinstance(arg, (str, os.PathLike)) or not str(arg).strip():
        return None, _fail("E_BAD_ARGUMENT", f"'{name}' must be a non-empty path string", path=f"/{name}", got=arg)
    p = inside(arg, ROOT)
    if p is None:
        return None, _fail("E_PATH_OUTSIDE_STUDIO", f"{name} {str(arg)!r} is outside the studio folder; pass a "
                           "project-relative path", path=f"/{name}", got=str(arg))
    if must_exist and not p.exists():
        from starforge.validate.issues import suggest
        near = nearby_files(p, ROOT, pattern)
        dym = suggest(_rel(p), near, n=3 if accept is None else 25, cutoff=0.5)
        if accept is not None:
            dym = [d for d in dym if accept(ROOT / d)][:3]
        return None, _fail("E_FILE_NOT_FOUND", f"{name} {str(arg)!r} does not exist", path=f"/{name}",
                           got=str(arg), did_you_mean=dym or None,
                           fix=[{"op": "replace", "path": f"/{name}", "value": dym[0]}] if dym else None)
    return p, None


def writable_dirs() -> list[str]:
    """Project-relative folders agents may write to: ``output/`` plus any listed in shows/registry.json
    under ``starforge.writable_dirs`` (protected folders such as shows/ or starforge/ never qualify)."""
    from starforge.validate.paths import DEFAULT_WRITABLE
    dirs = list(DEFAULT_WRITABLE)
    try:
        reg = json.loads((ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))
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
    from starforge.validate.paths import write_problem
    why = write_problem(p, ROOT, writable_dirs()) or _engine_owned(p)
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


# ------------------------------------------------------------------------------------- discovery
_HEAVY_AVATAR_KEYS = ("bones", "finger_chains", "native_expressions", "canonical_map", "look_at", "validation",
                      "meta", "spring_groups", "custom_expressions", "empty_expressions", "has", "collider_groups",
                      "generator", "bytes", "sha256", "cache", "status_source", "spec_version")


def _summarise(doc: dict) -> dict:
    out = dict(doc)
    if isinstance(out.get("avatars"), list):
        out["avatars"] = [{k: v for k, v in a.items() if k not in _HEAVY_AVATAR_KEYS} | (
            {"licence": {k: a["licence"].get(k) for k in ("name", "commercial_ok")}} if isinstance(a.get("licence"), dict)
            else {}) for a in out["avatars"]]
    if isinstance(out.get("components"), list):
        keep = ("id", "kind", "runtime", "status", "licence", "commercial_ok", "gpu", "description", "reason")
        out["components"] = [{k: c.get(k) for k in keep if c.get(k) is not None} | (
            {"network_required": (c.get("network") or {}).get("required")} if isinstance(c.get("network"), dict)
            else {}) for c in out["components"]]
    if isinstance(out.get("lighting_presets"), list):
        out["lighting_presets"] = [{k: v for k, v in p.items() if k != "lights"} for p in out["lighting_presets"]]
    if isinstance(out.get("presenters"), list):
        out["presenters"] = [{k: v for k, v in p.items() if k not in ("canon",)} for p in out["presenters"]]
    return out


def describe(show: str | None = None, section: str | None = None, detail: str = "summary") -> dict:
    """Capability document (starforge.capabilities/1): what exists and may be used."""
    from starforge.registry import RegistryError
    from starforge.registry import describe as _describe
    if detail not in ("summary", "full"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'summary' or 'full'", path="/detail", got=detail,
                     did_you_mean=["summary"], fix=[{"op": "replace", "path": "/detail", "value": "summary"}],
                     auto_fixable=True)
    try:
        doc = _describe(show=show, section=section)
    except RegistryError as e:
        return _fail(e.issues[0]["code"], e.issues[0]["message"], issues=e.issues)
    return _ok(detail=detail, capabilities=doc if detail == "full" else _summarise(doc))


def list_assets(kind: str, show: str | None = None, query: str | None = None) -> dict:
    """One asset kind (gesture, avatar, lighting_preset, ...), optionally filtered."""
    from starforge.registry import RegistryError
    from starforge.registry import list_assets as _list
    if kind in ("scene", "scenes"):
        items = list_scenes(query)
        if show:
            items = [s for s in items if s.get("show") == show]
        return _ok(kind="scene", count=len(items), items=items, searched=[d + "/" for d in writable_dirs()])
    try:
        items = _list(kind, show=show, query=query)
    except RegistryError as e:
        return _fail(e.issues[0]["code"], e.issues[0]["message"], issues=e.issues)
    return _ok(kind=kind, count=len(items), items=items)


def schema_names() -> list[str]:
    names = sorted(p.name[:-len(".schema.json")] for p in SCHEMA_DIR.glob("*.schema.json"))
    return names + ["issue_codes"]


def get_schema(name: str) -> dict:
    """A published JSON Schema (or the issue-code catalogue) by name."""
    from starforge.validate.issues import suggest
    names = schema_names()
    if name in PLANNED_SCHEMAS:
        return _fail("E_NOT_IMPLEMENTED", f"schema {name!r} is planned but not published yet; available: {names}",
                     kind="not_implemented", path="/name", got=name, status="planned")
    if name not in names:
        dym = suggest(str(name), names, cutoff=0.5)
        return _fail("E_UNKNOWN_SCHEMA", f"unknown schema {name!r}; available: {names}", path="/name", got=name,
                     did_you_mean=dym or None, fix=[{"op": "replace", "path": "/name", "value": dym[0]}] if dym else None,
                     auto_fixable=len(dym) == 1)
    p = SCHEMA_DIR / ("issue_codes.json" if name == "issue_codes" else f"{name}.schema.json")
    doc, err = _read_json(p, "name")
    if err:
        return err
    return _ok(name=name, id=doc.get("$id", f"starforge://schema/{name}"), path=_rel(p), schema=doc)


# ------------------------------------------------------------------------------------ scene tools
def _load_scene_arg(scene: Any, path: Any) -> tuple[Any, str | None, dict | None]:
    scene = _maybe_json(scene)
    if scene is not None and path is not None:
        return None, None, _fail("E_BAD_ARGUMENT", "pass either 'scene' (the document) or 'path', not both",
                                 path="/path")
    if scene is None and path is None:
        return None, None, _fail("E_BAD_ARGUMENT", "pass 'scene' (a starforge.scene/1 object) or 'path' "
                                 "(project-relative scene file)", path="/scene")
    if isinstance(scene, str):  # a path given positionally
        path, scene = scene, None
    if path is not None:
        p, err = _studio_file(path, "path", pattern="*.json", accept=_json_schema_head("starforge.scene/1"))
        if err:
            return None, None, err
        doc, err = _read_json(p, "path")
        return doc, _rel(p), err
    return scene, None, None


def validate_scene(scene: Any = None, *, path: str | None = None, fix: bool = False, level: str = "plan") -> dict:
    """Validate a scene; with fix=True also apply auto-fixable patches (in memory) and re-validate."""
    from starforge.validate import LEVELS, apply_fixes, counts, to_dicts
    from starforge.validate import validate_scene as _validate
    if level not in LEVELS:
        return _fail("E_BAD_ARGUMENT", f"level must be one of {list(LEVELS)}", path="/level", got=level,
                     did_you_mean=["plan"], fix=[{"op": "replace", "path": "/level", "value": "plan"}])
    doc, src, err = _load_scene_arg(scene, path)
    if err:
        return err
    issues = _validate(doc, level=level)
    result: dict = {"level": level}
    if src:
        result["path"] = src
    if isinstance(doc, dict):
        result["rev"] = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
        prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
        result["last_editor"] = prov.get("last_editor")
    if fix:
        if not _is_scene(doc):
            patched, applied = doc, []
            skipped = [{"code": "E_NOT_A_SCENE", "skip_reason": "fixes are only applied to starforge.scene/1 "
                        "documents (top-level \"schema\": \"starforge.scene/1\")"}]
        else:
            patched, applied, skipped = apply_fixes(doc, issues)
        if applied:
            issues = _validate(patched, level=level)
        ops = [op for a in applied for op in a.get("fix", [])]
        result.update(patched=patched, applied_fixes=applied, skipped_fixes=skipped, fix_patch=ops)
        if src and ops:
            result["next_step"] = (f"nothing was written; to save, call patch_scene(path={src!r}, patch=fix_patch, "
                                   f"if_rev={result.get('rev', 0)})")
    errors = [i for i in issues if i.severity == "error"]
    issue_dicts = _errors_first(to_dicts(issues))
    result.update(valid=not errors, counts=counts(issue_dicts), issues=issue_dicts)
    if errors:
        return {"ok": False, "code": "E_SCENE_INVALID", "error_kind": "invalid",
                "message": f"{len(errors)} error(s); first: {errors[0].path or '/'}: {errors[0].message}", **result}
    return _ok(**result)


def patch_scene(path: str, patch: Any, if_rev: int | None = None, *, agent_id: str | None = None,
                force: bool = False, level: str = "plan", dry_run: bool = False) -> dict:
    """Apply an RFC 6902 patch to a scene file with optimistic concurrency on ``rev``."""
    from starforge.validate import LEVELS, apply_patch, counts, to_dicts
    from starforge.validate import PatchError
    from starforge.validate import validate_scene as _validate
    p, err = _studio_file(path, "path", pattern="*.json")
    if err:
        return err
    if not dry_run:
        err = _write_guard(p, "path", path)
        if err:
            return err
    if not isinstance(if_rev, int) or isinstance(if_rev, bool):
        return _fail("E_BAD_ARGUMENT", "if_rev (the integer 'rev' you last read) is required for optimistic "
                     "concurrency", path="/if_rev", got=if_rev)
    if level not in LEVELS:
        return _fail("E_BAD_ARGUMENT", f"level must be one of {list(LEVELS)}", path="/level", got=level)
    patch = _maybe_json(patch)
    if isinstance(patch, dict):
        patch = [patch]
    raw = p.read_bytes()
    doc, err = _read_json(p, "path")
    if err:
        return err
    if not isinstance(doc, dict):
        return _fail("E_SCHEMA_TYPE", f"{_rel(p)} is not a JSON object", path="/path")
    if doc and not _is_scene(doc):  # force never overrides this: patch_scene edits scenes only
        return _fail("E_NOT_A_SCENE", f"{_rel(p)} is not a starforge.scene/1 document (its top-level 'schema' is "
                     f"{doc.get('schema')!r}); patch_scene only edits scene files", path="/path", got=_rel(p))
    cur = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
    if if_rev != cur:
        last = (doc.get("provenance") or {}).get("last_editor") if isinstance(doc.get("provenance"), dict) else None
        return _fail("E_REV_CONFLICT", f"{_rel(p)} is at rev {cur} (last editor {last!r}), not {if_rev}; 'scene' "
                     "holds the current document: rebase your patch on it and retry with if_rev=current_rev",
                     kind="conflict", path="/if_rev", got=if_rev,
                     fix=[{"op": "replace", "path": "/if_rev", "value": cur}], current_rev=cur, last_editor=last,
                     scene=doc)
    try:
        new = apply_patch(doc, patch)
    except PatchError as e:
        iss = dict(e.issue)
        iss["path"] = "/patch" + iss["path"]
        return _fail(e.code, e.issue["message"], issues=[iss])
    if not isinstance(new, dict):
        return _fail("E_SCHEMA_TYPE", "the patch replaced the scene with a non-object", path="/patch")
    if not _is_scene(new):
        return _fail("E_NOT_A_SCENE", "the patched document is not a starforge.scene/1 document (top-level 'schema' "
                     "must stay \"starforge.scene/1\")", path="/patch", got=new.get("schema"))
    new["rev"] = cur + 1
    prov = new.get("provenance") if isinstance(new.get("provenance"), dict) else {}
    prov = dict(prov)
    prov["last_editor"] = agent_id or prov.get("last_editor") or "unknown"
    prov["updated"] = _now()
    new["provenance"] = prov
    issues = _validate(new, level=level)
    issue_dicts = _errors_first(to_dicts(issues))
    errors = [i for i in issues if i.severity == "error"]
    if errors and not force:
        return _fail("E_SCENE_INVALID", f"patched scene has {len(errors)} error(s); nothing was written (fix the "
                     "patch, or pass force=true to save anyway)", issues=issue_dicts, counts=counts(issue_dicts),
                     current_rev=cur)
    result = dict(path=_rel(p), rev=new["rev"], previous_rev=cur, counts=counts(issue_dicts), issues=issue_dicts,
                  forced=bool(errors), written=not dry_run)
    if dry_run:   # nothing written: the file stays at rev=cur; would_be_rev is what a real call would write
        result.update(rev=cur, would_be_rev=new["rev"], previous_rev=None)
        return _ok(scene=new, note="dry run: nothing was written", **result)
    # re-check the revision right before replacing (another agent may have written meanwhile)
    if p.read_bytes() != raw:
        return _fail("E_REV_CONFLICT", f"{_rel(p)} changed while the patch was being applied; re-read and retry",
                     kind="conflict", path="/if_rev")
    bak = p.with_name(f"{p.name}.rev{cur}.bak")
    n = 1
    while bak.exists():
        bak = p.with_name(f"{p.name}.rev{cur}.{n}.bak")
        n += 1
    bak.write_bytes(raw)
    _write_atomic(p, _dump_scene(new))
    return _ok(backup=_rel(bak), **result)


def _is_scene(doc: Any) -> bool:
    return isinstance(doc, dict) and doc.get("schema") == "starforge.scene/1"


def get_scene(path: str) -> dict:
    """Read a scene file: the document, its rev and last editor (read before patch_scene)."""
    p, err = _studio_file(path, "path", pattern="*.json")
    if err:
        return err
    doc, err = _read_json(p, "path")
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", f"{_rel(p)} is not a starforge.scene/1 document", path="/path", got=_rel(p))
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    from starforge.validate.paths import write_problem
    return _ok(path=_rel(p), rev=doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0,
               last_editor=prov.get("last_editor"),
               writable=write_problem(p, ROOT, writable_dirs()) is None and _engine_owned(p) is None, scene=doc)


_SCENE_HEAD = re.compile(rb'"schema"\s*:\s*"starforge\.scene/1"')


def list_scenes(query: str | None = None, limit: int = 500) -> list[dict]:
    """Scene files under the writable folders: [{path, id, rev, title, show, last_editor}]."""
    out: list[dict] = []
    q = query.lower() if isinstance(query, str) and query else None
    visited = 0
    for d in writable_dirs():
        top = ROOT / d
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames.sort()
            for fn in sorted(filenames):
                visited += 1
                if visited > 300000 or len(out) >= limit:
                    return out
                if not fn.endswith(".json") or fn.endswith(".bak"):
                    continue
                fp = Path(dirpath) / fn
                try:
                    if fp.stat().st_size > 8_000_000:
                        continue
                    with open(fp, "rb") as f:
                        head = f.read(4096)
                    if not _SCENE_HEAD.search(head):
                        continue
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not _is_scene(doc):
                    continue
                prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
                rec = {"path": _rel(fp), "id": doc.get("id"), "rev": doc.get("rev", 0), "title": doc.get("title"),
                       "show": doc.get("show"), "last_editor": prov.get("last_editor")}
                if q and q not in json.dumps(rec, ensure_ascii=False).lower():
                    continue
                out.append(rec)
    return out


def scaffold_scene(show: str, cast: list[str] | None = None, out: str | None = None, *, scene_id: str | None = None,
                   title: str | None = None, agent_id: str | None = None) -> dict:
    """A minimal valid scene for a show, using registry defaults; optionally written to ``out``."""
    from starforge.registry import RegistryError
    from starforge.registry import describe as _describe
    from starforge.validate import counts, suggest, to_dicts
    from starforge.validate import validate_scene as _validate
    try:
        caps = _describe(show=show)
    except RegistryError as e:
        return _fail(e.issues[0]["code"], e.issues[0]["message"], issues=e.issues)
    srec = next(s for s in caps["shows"] if s["id"] == show)
    presenters = {p["id"]: p for p in caps.get("presenters", [])}
    show_cast = [p["id"] for p in srec.get("presenters", []) if p.get("id")]
    cast = _maybe_json(cast)
    if cast is None:
        cast = show_cast
    if not isinstance(cast, list) or not all(isinstance(c, str) for c in cast):
        return _fail("E_BAD_ARGUMENT", "cast must be a list of presenter ids", path="/cast", got=cast)
    if scene_id is not None:
        import re as _re
        from starforge.spec.models import SCENE_ID_PATTERN
        if not isinstance(scene_id, str) or not _re.match(SCENE_ID_PATTERN, scene_id):
            fixed = _re.sub(r"[^A-Za-z0-9_.\-]+", "-", str(scene_id)).strip("-._") or "scene"
            return _fail("E_BAD_ARGUMENT", f"scene_id {scene_id!r} must match {SCENE_ID_PATTERN} (letters, digits, "
                         "'_', '-', '.'; starting with a letter or digit)", path="/scene_id", got=scene_id,
                         did_you_mean=[fixed], fix=[{"op": "replace", "path": "/scene_id", "value": fixed}],
                         auto_fixable=True)
    if out is not None and (not isinstance(out, str) or not out.lower().endswith(".json")):
        stem = str(out).rsplit(".", 1)[0] if "." in str(out).rsplit("/", 1)[-1] else str(out)
        return _fail("E_BAD_ARGUMENT", f"out {out!r} must be a project-relative path ending in .json", path="/out",
                     got=out, did_you_mean=[stem + ".json"], fix=[{"op": "replace", "path": "/out",
                                                                   "value": stem + ".json"}])
    bad = []
    seen: dict = {}
    for i, c in enumerate(cast):
        if c in seen:
            bad.append(_issue("E_DUPLICATE_ID", f"presenter {c!r} is listed twice (first at /cast/{seen[c]})",
                              f"/cast/{i}", got=c, fix=[{"op": "remove", "path": f"/cast/{i}"}]))
            continue
        seen[c] = i
        if c not in presenters:
            dym = suggest(c, presenters)
            bad.append(_issue("E_UNKNOWN_PRESENTER", f"presenter {c!r} is not in the registry; known: "
                              f"{sorted(presenters)}", f"/cast/{i}", got=c, did_you_mean=dym or None,
                              fix=[{"op": "replace", "path": f"/cast/{i}", "value": dym[0]}] if dym else None,
                              auto_fixable=len(dym) == 1))
    if bad:
        return _fail(bad[0]["code"], bad[0]["message"], issues=bad)
    outputs = srec.get("outputs") or {}
    fps = next((o.get("fps") for o in outputs.values() if isinstance(o, dict) and o.get("fps")), 24)
    lighting = [x["id"] for x in caps.get("lighting_presets", [])]
    preset = srec.get("lighting_preset") if srec.get("lighting_preset") in lighting else (lighting[0] if lighting else None)
    sid = scene_id or f"{show}-scene-{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    who = agent_id or "unknown"
    doc: dict = {"schema": "starforge.scene/1", "id": sid, "rev": 0}
    if title:
        doc["title"] = title
    doc.update({"show": show, "fps": fps, "outputs": list(outputs),
                "provenance": {"created_by": who, "created": _now(), "last_editor": who, "updated": _now(),
                               "source": "scaffold_scene"}})
    if preset:
        doc["lighting"] = {"preset": preset}
    doc["cast"] = [{"id": c, "presenter": c, **({"avatar": presenters[c]["avatar"]} if presenters[c].get("avatar") else {}),
                    "voice": "profile"} for c in cast]
    doc.update({"markers": {}, "lines": [], "tracks": {}, "captions": {"mode": "spoken", "style": "show"},
                "audio": {"target_lufs": -16.0, "true_peak_db": -1.0}})
    issues = _validate(doc, level="plan", registry=caps)
    issue_dicts = _errors_first(to_dicts(issues))
    result = dict(scene=doc, counts=counts(issue_dicts), issues=issue_dicts,
                  next_step="add lines[] ({id, speaker, text}) and tracks, then validate_scene; write with "
                            "scaffold_scene(out=...) once and patch_scene afterwards")
    errors = [i for i in issue_dicts if i["severity"] == "error"]
    if errors:  # documented as a minimal VALID scene: never hand back (or write) one with errors
        return _fail("E_SCENE_INVALID", f"the scaffolded scene has {len(errors)} error(s); nothing was written: "
                     f"{errors[0]['path'] or '/'}: {errors[0]['message']}", issues=issue_dicts,
                     counts=counts(issue_dicts), scene=doc)
    if out is not None:
        p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(p, "out", out)
        if err:
            return err
        if p.exists():
            return _fail("E_EXISTS", f"{_rel(p)} already exists; scaffold never overwrites (use patch_scene to edit "
                         "it)", kind="exists", path="/out", got=out)
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(p, _dump_scene(doc))
        result["path"] = _rel(p)
    return _ok(**result)


IMPORT_KINDS = ("v3_timeline", "v3_script", "replay_program")


def _detect_import_kind(doc: Any) -> str | None:
    if not isinstance(doc, dict):
        return None
    if str(doc.get("schema", "")).startswith("starforge.replay") or ("events" in doc and "lines" not in doc):
        return "replay_program"
    lines = doc.get("lines")
    if isinstance(lines, list) and lines and isinstance(lines[0], dict):
        return "v3_timeline" if "start" in lines[0] and "duration" in lines[0] else "v3_script"
    return None


def import_scene(src: str, out: str | None = None, *, kind: str = "auto", scene_id: str | None = None,
                 show: str | None = None, agent_id: str | None = None, detail: str = "full",
                 normalize: bool = True) -> dict:
    """Import a legacy document into a starforge.scene/1 scene (starforge.spec.importers).

    ``kind``: ``v3_timeline`` (a build timeline.json: lines get resolved ``timing`` with audio paths, so
    plan_performance and run_qa work on real timing), ``v3_script`` (script_v3.json, estimated timing),
    ``replay_program`` (a replay program.json as a one-segment scene) or ``auto`` (detected). Returns the
    scene plus its validation issues; with ``out`` (project-relative .json under a writable folder,
    never overwritten) the scene is also written there for patch_scene. ``normalize`` (default) rewrites
    legacy per-subject camera names (``med_<cast id>``) as a shot type plus subject (``med_single`` +
    ``<cast id>``) - the validator's own fix, which compiles to the same renderer camera - so an import does
    not come back with dozens of self-inflicted W_UNVERIFIED_REF warnings.
    """
    from starforge.spec import importers
    from starforge.validate import apply_patch, counts, suggest, to_dicts
    from starforge.validate import validate_scene as _validate
    if detail not in ("full", "summary"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'full' or 'summary'", path="/detail", got=detail,
                     fix=[{"op": "replace", "path": "/detail", "value": "full"}])
    if kind != "auto" and kind not in IMPORT_KINDS:
        dym = suggest(str(kind), IMPORT_KINDS, cutoff=0.4)
        return _fail("E_BAD_ARGUMENT", f"kind must be 'auto' or one of {list(IMPORT_KINDS)}", path="/kind", got=kind,
                     did_you_mean=dym or None, fix=[{"op": "replace", "path": "/kind", "value": dym[0] if dym else
                                                     "auto"}], auto_fixable=len(dym) == 1)
    if out is not None and (not isinstance(out, str) or not out.lower().endswith(".json")):
        stem = str(out).rsplit(".", 1)[0] if "." in str(out).rsplit("/", 1)[-1] else str(out)
        return _fail("E_BAD_ARGUMENT", f"out {out!r} must be a project-relative path ending in .json", path="/out",
                     got=out, did_you_mean=[stem + ".json"], fix=[{"op": "replace", "path": "/out",
                                                                   "value": stem + ".json"}])
    p, err = _studio_file(src, "src", pattern="*.json")
    if err:
        return err
    doc, err = _read_json(p, "src")
    if err:
        return err
    detected = _detect_import_kind(doc)
    use = detected if kind == "auto" else kind
    if use is None:
        return _fail("E_IMPORT_UNKNOWN_FORMAT", f"{_rel(p)} is not a recognised legacy document (a build "
                     "timeline.json or script_v3.json with lines[], or a replay program.json with events[]); pass "
                     f"kind= one of {list(IMPORT_KINDS)} if it is one", path="/src", got=_rel(p))
    out_p = None
    if out is not None:
        out_p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(out_p, "out", out)
        if err:
            return err
        if out_p.exists():
            return _fail("E_EXISTS", f"{_rel(out_p)} already exists; import never overwrites (patch_scene edits it, "
                         "or pick a new out)", kind="exists", path="/out", got=out)
    try:
        if use == "v3_timeline":
            scene = importers.from_v3_timeline(p, scene_id=scene_id, show=show)
        elif use == "v3_script":
            scene = importers.from_v3_script(p, scene_id=scene_id, show=show)
        else:
            scene = importers.from_replay_program(p, scene_id=scene_id)
            if show:
                scene["show"] = show
    except Exception as e:  # a malformed legacy file is the caller's data problem, not a crash
        return _fail("E_IMPORT_FAILED", f"importing {_rel(p)} as {use} failed: {type(e).__name__}: {e}", path="/src",
                     got=_rel(p), kind_detected=detected)
    prov = scene.get("provenance") if isinstance(scene.get("provenance"), dict) else {}
    who = agent_id or prov.get("last_editor") or "unknown"
    note = f"import_scene ({use}) from {_rel(p)}"
    scene["provenance"] = {**prov, "last_editor": who, "updated": _now(),
                           **({"notes": f"{prov['notes']}; {note}"} if isinstance(prov.get("notes"), str) and
                              prov.get("source") else {"notes": note} if prov.get("source") else {"source": note})}
    issue_dicts = _errors_first(to_dicts(_validate(scene, level="plan")))
    normalized = 0
    if normalize:
        for i in issue_dicts:
            if i["code"] == "W_UNVERIFIED_REF" and i.get("fix") and i["path"].startswith("/tracks/camera/locks/") \
                    and i["path"].endswith("/shot") and all(op.get("op") in ("replace", "add") for op in i["fix"]):
                try:
                    scene = apply_patch(scene, i["fix"])
                    normalized += 1
                except Exception:
                    continue
        if normalized:
            issue_dicts = _errors_first(to_dicts(_validate(scene, level="plan")))
    lines = [ln for ln in scene.get("lines") or [] if isinstance(ln, dict)]
    timed = bool(lines) and all(isinstance(ln.get("timing"), dict) for ln in lines)
    result: dict = {"kind": use, "src": _rel(p), "scene_id": scene.get("id"), "lines": len(lines),
                    "timing": ("audio" if timed else "estimated") if lines else None,
                    "counts": counts(issue_dicts), "issues": issue_dicts}
    if normalized:
        result["normalized_shots"] = normalized
        result["normalized_note"] = (f"{normalized} legacy per-subject camera name(s) (e.g. med_<cast id>) were "
                                     "written as shot type + subject (med_single + <cast id>); they compile to the same "
                                     "cameras. Pass normalize=false to keep them verbatim.")
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(out_p, _dump_scene(scene))
        result["path"] = _rel(out_p)
        result["rev"] = scene.get("rev", 0) if isinstance(scene.get("rev", 0), int) else 0
        result["next_step"] = (f"plan_performance(path={result['path']!r}) and run_qa(path={result['path']!r}); fix "
                               "errors with patch_scene (validate_scene fix=true gives fix_patch)")
    else:
        result["next_step"] = ("pass out=<output/...json> to save it, or use the returned scene inline with "
                               "plan_performance / run_qa / validate_scene")
    if detail == "full":
        result["scene"] = scene
    return _ok(**result)


def trim_scene(path: str, out: str, *, from_line: str | None = None, to_line: str | None = None,
               lines: Any = None, tail: float = 1.0, agent_id: str | None = None) -> dict:
    """Write a new scene holding a run of ``path``'s lines and everything anchored on them (spec.trim)."""
    from starforge.spec.trim import TrimError, trim_lines
    from starforge.validate import counts, to_dicts
    from starforge.validate import validate_scene as _validate
    p, err = _studio_file(path, "path", pattern="*.json")
    if err:
        return err
    doc, err = _read_json(p, "path")
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", f"{_rel(p)} is not a starforge.scene/1 document", path="/path", got=_rel(p))
    if not isinstance(out, str) or not out.lower().endswith(".json"):
        return _fail("E_BAD_ARGUMENT", "out must be a project-relative path ending in .json", path="/out", got=out)
    out_p, err = _studio_file(out, "out", must_exist=False)
    if err:
        return err
    err = _write_guard(out_p, "out", out)
    if err:
        return err
    if out_p.exists():
        return _fail("E_EXISTS", f"{_rel(out_p)} already exists; trim_scene never overwrites (pick a new out)",
                     kind="exists", path="/out", got=out)
    lines = _maybe_json(lines)
    if isinstance(lines, str):
        lines = [x.strip() for x in lines.split(",") if x.strip()]
    if lines is not None and (from_line is not None or to_line is not None):
        return _fail("E_BAD_ARGUMENT", "pass lines=[ids] OR from_line/to_line, not both", path="/lines")
    if lines is None and from_line is None and to_line is None:
        return _fail("E_BAD_ARGUMENT", "pass from_line and/or to_line (inclusive line ids) or lines=[ids]",
                     path="/from_line")
    if isinstance(tail, bool) or not isinstance(tail, (int, float)) or not 0 <= tail <= 30:
        return _fail("E_BAD_ARGUMENT", "tail must be 0-30 seconds", path="/tail", got=tail)
    try:
        new, rep = trim_lines(doc, first=from_line, last=to_line, lines=lines, tail=float(tail))
    except TrimError as e:
        return _fail("E_BAD_ARGUMENT", str(e), path=e.path, got=e.got, did_you_mean=e.did_you_mean or None,
                     fix=[{"op": "replace", "path": e.path, "value": e.did_you_mean[0]}] if e.did_you_mean else None)
    prov = dict(new.get("provenance") or {}) if isinstance(new.get("provenance"), dict) else {}
    note = f"trim_scene from {_rel(p)} rev {doc.get('rev', 0)}: lines {rep['kept_lines'][0]}..{rep['kept_lines'][-1]}"
    prov.update(last_editor=agent_id or prov.get("last_editor") or "unknown", updated=_now(),
                notes=f"{prov['notes']}; {note}" if isinstance(prov.get("notes"), str) else note)
    new["provenance"] = prov
    issue_dicts = _errors_first(to_dicts(_validate(new, level="plan")))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_p, _dump_scene(new))
    return _ok(path=_rel(out_p), rev=0, src=_rel(p), **rep, counts=counts(issue_dicts), issues=issue_dicts,
               next_step=f"plan_shots(path={_rel(out_p)!r}); its audio.mix (if any) is cut to the trimmed scene "
                         "by the plan (W_PLAN_MIX_TRIMMED)")


# ------------------------------------------------------------------------------- production tools
def lipsync(wav: str, text: str | None = None, *, fps: int = 24, line_id: str | None = None,
            refresh: bool = False) -> dict:
    """Per-line visemes (starforge.visemes/1) from a WAV and its transcript; cached by content hash."""
    p, err = _studio_file(wav, "wav", pattern="*.wav")
    if err:
        return err
    from starforge.lipsync import LipsyncError, run_detailed
    try:
        res = run_detailed(p, text, fps=fps, line_id=line_id, refresh=refresh)
    except LipsyncError as e:
        kind = "runtime" if e.exit_code in (1, 4) else "invalid"
        return _fail(e.code, e.message, kind=kind, issues=e.issues)
    res = dict(res)
    res.pop("ok", None)
    res["path"] = _rel(Path(res["path"]))
    return _ok(**res)


def plan_performance(scene: Any = None, *, path: str | None = None, apply: bool = False, seed: int = 0,
                     density: Any = 1.0, include: list[str] | None = None, words: Any = None,
                     visemes: Any = None, rules: dict | None = None, replace_auto: bool = True,
                     detail: str = "full", backend: str | None = None) -> dict:
    """Auto-performance planner (starforge.plan.performance): proposed ``"auto": true`` track entries.

    Returns ``{ok, proposed, patch, stats, issues, counts}``; ``apply=True`` adds the patched scene
    (in memory only - save it with ``patch_scene(path, patch, if_rev=rev)``). ``detail="summary"``
    leaves out ``proposed``/``patch``/``scene`` (stats and issues only).
    """
    from starforge.plan import PlanError
    from starforge.plan import plan_performance as _plan
    from starforge.validate import counts, to_dicts
    from starforge.validate import validate_scene as _validate
    if detail not in ("full", "summary"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'full' or 'summary'", path="/detail", got=detail,
                     fix=[{"op": "replace", "path": "/detail", "value": "full"}])
    doc, src, err = _load_scene_arg(scene, path)
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", "plan_performance needs a starforge.scene/1 document (top-level \"schema\": "
                     "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                     got=doc.get("schema") if isinstance(doc, dict) else type(doc).__name__)
    schema_errors = [i for i in to_dicts(_validate(doc, level="schema")) if i["severity"] == "error"]
    if schema_errors:
        return _fail("E_SCENE_INVALID", f"the scene has {len(schema_errors)} schema error(s); fix them first "
                     f"(validate_scene shows each with a fix). First: {schema_errors[0]['path'] or '/'}: "
                     f"{schema_errors[0]['message']}", issues=schema_errors)
    if isinstance(seed, str) and seed.strip().lstrip("-").isdigit():
        seed = int(seed)
    words, visemes, rules = _maybe_json(words), _maybe_json(visemes), _maybe_json(rules)
    for name, arg in (("words", words), ("visemes", visemes)):
        if isinstance(arg, str):
            _p, err = _studio_file(arg, name, pattern="*.json")
            if err:
                return err
    try:
        res = _plan(doc, words=words, visemes=visemes, seed=seed, density=density, include=include, rules=rules,
                    replace_auto=replace_auto, apply=apply, backend=backend)
    except PlanError as e:
        return _fail(e.code, str(e), issues=[e.issue])
    issues = _errors_first(res["issues"])
    out: dict = {}
    if src:
        out["path"] = src
        out["rev"] = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
    out.update(stats=res["stats"], counts=counts(issues), issues=issues)
    if detail == "full":
        out.update(proposed=res["proposed"], patch=res["patch"])
        if apply:
            out["scene"] = res["scene"]
    if src and res["patch"]:
        out["next_step"] = (f"nothing was written; to save the plan call patch_scene(path={src!r}, patch=<patch>, "
                            f"if_rev={out['rev']}). Re-planning later replaces only auto entries.")
    elif res["patch"]:
        out["next_step"] = ("nothing was written; apply 'patch' to the scene (patch_scene for a scene file) or use "
                            "apply=true to get the patched scene")
    return _ok(**out)


_RUNDOWN_KEYS =("schema_version", "width", "height", "fps", "background", "audio", "items", "transitions")
_RUNDOWN_AUDIO_KEYS = ("rate", "target_lufs", "true_peak_db", "fade_ms")
_RUNDOWN_ITEM_KEYS = ("id", "type", "path", "chapter", "gain_db", "in", "out", "duration", "audio")
_RUNDOWN_TRANSITION_KEYS = ("between", "type", "frames", "color", "video", "audio", "cut_frame", "gain_db")
_RUNDOWN_MEDIA = {"items": ("path", "audio"), "transitions": ("video", "audio")}


def _rundown_preflight(doc: Any, base: Path) -> list[dict]:
    """What starforge.edit does not report: unknown keys (did_you_mean + safe rename) and media paths
    that leave the studio folder (absolute elsewhere, UNC, or '..'). Pointers are into the rundown."""
    from starforge.spec.check import unknown_key_fix
    from starforge.validate.issues import suggest
    from starforge.validate.paths import lexical
    out: list[dict] = []
    if not isinstance(doc, dict):
        return out

    def unknown(container: dict, allowed: tuple, base_ptr: str):
        for k in container:
            if k in allowed:
                continue
            p = f"{base_ptr}/{k}"
            dym = suggest(str(k), allowed, cutoff=0.75)
            fix, auto, note = (unknown_key_fix(container, str(k), p, dym[0], f"{base_ptr}/{dym[0]}") if dym else
                               ([{"op": "remove", "path": p}], False, ""))
            out.append(_issue("E_RUNDOWN_UNKNOWN_FIELD", f"unknown rundown field {k!r}; allowed: {list(allowed)}"
                              + note, p, got=k, did_you_mean=dym or None, fix=fix, auto_fixable=auto and len(dym) == 1))

    unknown(doc, _RUNDOWN_KEYS, "")
    if isinstance(doc.get("audio"), dict):
        unknown(doc["audio"], _RUNDOWN_AUDIO_KEYS, "/audio")
    for key, allowed in (("items", _RUNDOWN_ITEM_KEYS), ("transitions", _RUNDOWN_TRANSITION_KEYS)):
        seq = doc.get(key)
        if not isinstance(seq, list):
            continue
        for i, it in enumerate(seq):
            if not isinstance(it, dict):
                continue
            unknown(it, allowed, f"/{key}/{i}")
            for f in _RUNDOWN_MEDIA[key]:
                v = it.get(f)
                if not isinstance(v, str) or not v:
                    continue
                # starforge.edit resolves relative paths against the rundown folder, then the studio root
                from_base = v if os.path.isabs(v) or v.replace("/", "\\").startswith("\\\\") else os.path.join(str(base), v)
                if lexical(from_base, ROOT) is None or lexical(v, ROOT) is None:
                    out.append(_issue("E_PATH_OUTSIDE_STUDIO", f"{key}[{i}].{f} {v!r} is outside the studio folder; "
                                      "media must be project-relative and stay inside it", f"/{key}/{i}/{f}", got=v))
    return out


def assemble_episode(rundown: Any, out: str | None = None, *, validate_only: bool = False,
                     workers: int | None = None) -> dict:
    """Assemble a starforge.edit rundown into an mp4 (wraps starforge.edit.assemble; never overwrites)."""
    from starforge.validate import problems_to_issues, to_dicts
    from starforge.validate.paths import inside
    rundown = _maybe_json(rundown)
    base_dir = None
    if isinstance(rundown, str):
        p, err = _studio_file(rundown, "rundown", pattern="*.json")
        if err:
            return err
        rundown_arg: Any = p
        doc, err = _read_json(p, "rundown")
        if err:
            return err
        base = p.parent
    elif isinstance(rundown, dict):
        rundown_arg, base_dir, doc, base = rundown, ROOT, rundown, ROOT
    else:
        return _fail("E_BAD_ARGUMENT", "rundown must be a project-relative path or a rundown object", path="/rundown")
    if not validate_only and out is None:
        return _fail("E_BAD_ARGUMENT", "'out' (project-relative .mp4 path) is required unless validate_only=true",
                     path="/out")
    pre = _rundown_preflight(doc, base)
    outside = [i for i in pre if i["code"] == "E_PATH_OUTSIDE_STUDIO"]
    if outside:  # refuse before starforge.edit touches any of it
        return _fail("E_PATH_OUTSIDE_STUDIO", f"rundown media outside the studio ({len(outside)}): "
                     f"{outside[0]['message']}", issues=pre)
    if inside(base, ROOT) is None:
        return _fail("E_PATH_OUTSIDE_STUDIO", "the rundown folder is outside the studio", path="/rundown")
    out_p = None
    if out is not None:
        out_p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(out_p, "out", out)
        if err:
            return err
    try:
        from starforge.edit.assemble import ValidationError, assemble, check_rundown  # heavy: av, cv2, numpy
    except ImportError as e:
        return _fail("E_RUNTIME_MISSING", f"starforge.edit cannot be imported in this interpreter: {e}",
                     kind="runtime")

    def invalid(e=None) -> dict:
        iss = pre + (to_dicts(problems_to_issues(e.problems, code="E_RUNDOWN_INVALID", source="starforge.edit",
                                                 known_keys=_RUNDOWN_KEYS)) if e is not None else [])
        return _fail("E_RUNDOWN_INVALID", f"rundown is invalid ({len(iss)} problem(s)): {iss[0]['message']}",
                     issues=iss)
    if pre:  # unknown keys: report them together with everything starforge.edit finds, never assemble
        from starforge.edit.assemble import validate_rundown
        try:
            validate_rundown(doc, base_dir=base)
        except ValidationError as e:
            return invalid(e)
        return invalid()
    try:
        if validate_only:
            rep = check_rundown(rundown_arg, base_dir=base_dir)
            return _ok(validated=True, frames=rep["frames"], duration=rep["duration"],
                       clipped_sting_frames=rep["clipped_sting_frames"])
        rep = assemble(rundown_arg, out_p, workers=workers, base_dir=base_dir)
    except ValidationError as e:
        return invalid(e)
    except FileExistsError as e:
        return _fail("E_EXISTS", str(e), kind="exists", path="/out")
    except (OSError, RuntimeError, ValueError) as e:
        return _fail("E_RUNTIME", f"{type(e).__name__}: {e}", kind="runtime")
    lo = rep.get("audio", {}).get("loudness", {})
    return _ok(output=_rel(Path(rep["output"])), report=_rel(out_p.with_suffix(".report.json")),
               frames=rep.get("frames"), duration=rep.get("duration"), chapters=rep.get("chapters"),
               loudness_before=lo.get("before"), loudness_after=lo.get("after_output"),
               warnings=rep.get("loudness_warnings", []))


def run_qa(scene: Any = None, *, path: str | None = None, assembled: str | None = None, mix: str | None = None,
           gates: Any = None, visemes: Any = None, thresholds: Any = None) -> dict:
    """Data-level quality gates (starforge.qa): audio, lip sync, timing, pacing, performance, refs.

    Returns the ``starforge.qa/1`` document. A failed gate gives ``ok: false`` with code
    ``E_QA_FAILED`` (exit 2) plus the full document; warnings keep ``ok: true``. ``scene``/``path``
    may be omitted when only ``assembled``/``mix`` audio is checked.
    """
    from starforge.qa.gates import QAError
    from starforge.qa.gates import run as _run
    scene_doc, src = None, None
    if scene is not None or path is not None:
        scene_doc, src, err = _load_scene_arg(scene, path)
        if err:
            return err
        if not _is_scene(scene_doc):
            return _fail("E_NOT_A_SCENE", "run_qa needs a starforge.scene/1 document (top-level \"schema\": "
                         "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                         got=scene_doc.get("schema") if isinstance(scene_doc, dict) else type(scene_doc).__name__)
    elif assembled is None and mix is None:
        return _fail("E_BAD_ARGUMENT", "pass 'scene' (object) or 'path' (scene file), and/or 'assembled' / 'mix' "
                     "audio to check", path="/scene")
    files: dict = {}
    for name, arg, pat in (("assembled", assembled, "*.mp4|*.mov|*.mkv|*.m4v|*.wav"),
                           ("mix", mix, "*.wav|*.flac|*.mp4|*.m4a")):
        if arg is not None:
            files[name], err = _studio_file(arg, name, pattern=pat)
            if err:
                return err
    visemes = _maybe_json(visemes)
    vis: dict = {}
    if visemes is not None:
        if not isinstance(visemes, dict):
            return _fail("E_BAD_ARGUMENT", "visemes must be an object {line_id: project-relative visemes .json}",
                         path="/visemes", got=visemes if not isinstance(visemes, list) else None)
        for lid, v in visemes.items():
            esc = str(lid).replace("~", "~0").replace("/", "~1")
            vis[lid], err = _studio_file(v, f"visemes/{esc}", pattern="*.json",
                                         accept=_json_schema_head("starforge.visemes/1"))
            if err:
                return err
    try:
        doc = _run(scene_doc, scene_path=src, assembled=files.get("assembled"), mix=files.get("mix"),
                   gates=_maybe_json(gates), visemes=vis, thresholds=_maybe_json(thresholds), root=ROOT)
    except QAError as e:
        return _fail(e.code, e.issues[0]["message"], issues=e.issues)
    ok = doc.pop("ok")
    if ok:
        return _ok(**doc)
    failed = [g for g in doc["gates"] if g["status"] == "fail"]
    return {"ok": False, "code": "E_QA_FAILED", "error_kind": "invalid",
            "message": f"{len(failed)} QA gate(s) failed ({', '.join(g['id'] for g in failed)}); first: "
                       f"{failed[0]['id']}: {failed[0]['message']}", **doc}


# ----------------------------------------------------------------------------------------- doctor
_DEPS = {"pydantic": "scene/issue models", "jsonschema": "schema checks", "av": "PyAV video I/O (edit, replay)",
         "soundfile": "audio I/O (lipsync, edit)", "numpy": "numerics", "cv2": "OpenCV (edit, replay)",
         "PIL": "Pillow (graphics)", "faster_whisper": "word timings (optional)",
         "mcp": "official MCP SDK (optional; starforge.mcp_server needs no SDK)"}
_REQUIRED_DEPS = ("pydantic", "jsonschema")


def doctor() -> dict:
    """What this machine can run: interpreter, packages, binaries, runtimes and network needs."""
    deps = {}
    for mod, why in _DEPS.items():
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        deps[mod] = {"present": spec is not None, "for": why}
    missing = [m for m in _REQUIRED_DEPS if not deps[m]["present"]]
    try:
        from starforge.lipsync import doctor as _lip_doctor
        rhubarb = _lip_doctor()
    except Exception as e:  # pragma: no cover
        rhubarb = {"available": False, "issues": [_issue("E_LIPSYNC_BACKEND_MISSING", str(e))]}
    if not rhubarb.get("available"):
        missing.append("rhubarb")

    def which(name: str) -> str | None:
        return shutil.which(name) or shutil.which(name + ".exe")

    blender = which("blender")
    binaries = {"blender": {"path": blender, "found_via": "PATH" if blender else None,
                            "note": None if blender else "not on PATH (renders need it)"},
                "ffmpeg": {"path": which("ffmpeg")}, "ffprobe": {"path": which("ffprobe")}}
    for b in ("blender", "ffmpeg"):
        if not binaries[b]["path"]:
            missing.append(b)
    addon_dir = ROOT / "tools" / "blender_addons"
    vrm_addon = sorted(p.name for p in addon_dir.iterdir() if "vrm" in p.name.lower()) if addon_dir.is_dir() else []
    llama = ROOT / "local-llm" / "bin" / "llama-server.exe"
    vlm_models = sorted(p.name for p in (ROOT / "local-llm" / "models").iterdir()) \
        if (ROOT / "local-llm" / "models").is_dir() else []
    embedded = ROOT / "tools" / "starforge-python" / "python.exe"
    whisper_cache = ROOT / "output" / ".starforge" / "models" / "faster-whisper"
    network = []
    try:
        from starforge.registry import describe as _describe
        caps = _describe(section="components")
        for c in caps.get("components", []):
            net = c.get("network") or {}
            if net.get("required"):
                network.append({"component": c.get("id"), "what": net.get("what")})
        for v in _describe(section="voices").get("voices", []):
            if v.get("requires_fetch"):
                network.append({"voice": v.get("id"), "what": f"voice prompt {v.get('prompt')} (fetched once)"})
    except Exception as e:  # pragma: no cover
        network.append({"error": f"registry unavailable: {e}"})
    if not whisper_cache.is_dir():
        network.append({"component": "replay.cues.word_timings", "what": "faster-whisper model not under "
                        f"{_rel(whisper_cache)}; one-time download (or a cached Hugging Face copy) needed"})
    return _ok(
        interpreter={"executable": sys.executable, "version": platform.python_version(),
                     "implementation": platform.python_implementation(), "platform": platform.platform()},
        studio_root=str(ROOT), dependencies=deps, missing=missing,
        runtimes={"rhubarb": rhubarb, "blender": binaries["blender"], "ffmpeg": binaries["ffmpeg"],
                  "ffprobe": binaries["ffprobe"],
                  "vrm_addon": {"dir": _rel(addon_dir), "present": bool(vrm_addon), "entries": vrm_addon},
                  "local_vlm": {"llama_server": _rel(llama), "present": llama.is_file(), "models": vlm_models},
                  "embedded_python": {"path": _rel(embedded), "present": embedded.is_file(),
                                      "note": "Python 3.13 with Pillow only; run starforge tools with the base "
                                              "interpreter"},
                  "whisper_models": {"dir": _rel(whisper_cache), "present": whisper_cache.is_dir()}},
        network_needed=network,
        fetch_manifest=_check_fetch_manifest())


_FETCH_MANIFESTS = (ROOT / "config" / "starforge.fetch_manifest.json", ENGINE / "registry" / "fetch_manifest.json")
_SHA_CACHE: dict = {}


def _sha256_file(p: Path) -> str:
    import hashlib
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def _check_fetch_manifest() -> dict:
    """The one-time download manifest: every entry pinned, present and hash-checked."""
    from starforge.validate.paths import inside
    found = next((m for m in _FETCH_MANIFESTS if m.is_file()), None)
    if found is None:
        searched = [_rel(m) for m in _FETCH_MANIFESTS]
        return {"path": None, "present": False, "searched": searched, "entries": [],
                "issues": [_issue("W_FETCH_MANIFEST_MISSING", f"no fetch manifest at {searched}")]}
    path = _rel(found)
    doc, err = _read_json(found, "fetch_manifest")
    if err:
        return {"path": path, "present": True, "entries": [], "issues": err["issues"]}
    entries, issues = [], []
    for i, e in enumerate(doc.get("entries") or []):
        if not isinstance(e, dict):
            continue
        rec = {k: e.get(k) for k in ("id", "component", "url", "sha256", "size", "licence", "local", "required")}
        rec["pinned"] = bool(e.get("sha256"))
        local = inside(e["local"], ROOT) if isinstance(e.get("local"), str) else None
        rec["local_present"] = bool(local and local.exists())
        if not rec["pinned"]:
            issues.append(_issue("W_FETCH_UNPINNED", f"{e.get('id')!r} has no sha256 pin; record the hash of the "
                                 "fetched copy", f"/entries/{i}/sha256"))
        if rec["pinned"] and local is not None and local.is_file():
            got = _sha256_file(local)
            rec["sha256_ok"] = got == e["sha256"]
            if not rec["sha256_ok"]:
                issues.append(_issue("E_FETCH_SHA_MISMATCH", f"{rec['local']} sha256 {got} does not match the pinned "
                                     f"{e['sha256']}", f"/entries/{i}/sha256", got=got))
        entries.append(rec)
    return {"path": path, "present": True, "entries": entries, "issues": issues}


# --------------------------------------------------------------------------- plan, render, jobs
JOB_TOOLS = ("plan_shots", "render_preview", "render_final", "inspect_render", "job_status", "list_jobs",
             "cancel_job")
_RUNTIME_CODES = ("E_TTS_FAILED", "E_RENDER_FAILED", "E_GPU_BUSY", "E_JOB_TIMEOUT", "E_JOB_ABANDONED",
                  "E_RUNTIME_MISSING", "E_INTERNAL", "E_LIPSYNC_BACKEND_MISSING")


def _job_kind(code: str) -> str:
    return "runtime" if code in _RUNTIME_CODES else "invalid"


def _names_arg(v: Any, name: str, allowed: tuple, *, extra=lambda s: False) -> tuple[list | None, dict | None]:
    """A list of names (or a comma-separated string) checked against ``allowed``."""
    from starforge.validate.issues import suggest
    v = _maybe_json(v)
    if v is None:
        return None, None
    if isinstance(v, str):
        v = [x.strip() for x in v.split(",") if x.strip()]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        return None, _fail("E_BAD_ARGUMENT", f"{name} must be a list of names from {list(allowed)}", path=f"/{name}",
                           got=v if not isinstance(v, (dict, list)) else None)
    for i, x in enumerate(v):
        if x not in allowed and not extra(x):
            dym = suggest(x, allowed, cutoff=0.5)
            return None, _fail("E_BAD_ARGUMENT", f"{name}[{i}] {x!r} is not one of {list(allowed)}",
                               path=f"/{name}/{i}", got=x, did_you_mean=dym or None,
                               fix=[{"op": "replace", "path": f"/{name}/{i}", "value": dym[0]}] if dym else None,
                               auto_fixable=len(dym) == 1)
    return v, None


def _job_or_fail(job_id: Any, name: str = "job_id", kinds: tuple | None = None) -> tuple[dict | None, dict | None]:
    from starforge import jobs
    from starforge.validate.issues import suggest
    if not jobs.valid_id(job_id):
        recent = [j["id"] for j in jobs.list_jobs(limit=50) if kinds is None or j["kind"] in kinds]
        dym = suggest(str(job_id), recent, cutoff=0.5) if isinstance(job_id, str) else []
        return None, _fail("E_JOB_NOT_FOUND", f"{name} {job_id!r} is not a job id (list_jobs lists them, e.g. "
                           f"{recent[:3]})", path=f"/{name}", got=job_id if not isinstance(job_id, (dict, list))
                           else None, did_you_mean=dym or None)
    job = jobs.status(job_id)
    if job is None:
        return None, _fail("E_JOB_NOT_FOUND", f"no job {job_id!r} under {jobs.rel(jobs.jobs_dir())}", path=f"/{name}",
                           got=job_id)
    if kinds and job["kind"] not in kinds:
        return None, _fail("E_BAD_ARGUMENT", f"{name} {job_id!r} is a {job['kind']} job; this needs one of {list(kinds)}",
                           path=f"/{name}", got=job_id)
    return job, None


def _counts(issues: list[dict]) -> dict:
    out = {"error": 0, "warning": 0, "info": 0}
    for i in issues:
        out[i.get("severity", "error")] = out.get(i.get("severity", "error"), 0) + 1
    return out


def _plan_payload(job: dict, detail: str = "summary") -> dict:
    """The plan_shots result for a (finished or running) plan job."""
    res = job.get("result") or {}
    issues = _errors_first(job.get("issues") or [])
    out = {"job_id": job["id"], "status": job["status"], "scene_id": job.get("scene_id"),
           "scene_rev": job.get("scene_rev"), "profile": res.get("profile") or (job.get("params") or {}).get("profile"),
           "backend": res.get("backend") or (job.get("params") or {}).get("backend"),
           "render_doc": res.get("render_doc"), "resolved_scene": res.get("resolved_scene"),
           "render_ready": bool(res.get("render_ready")), "stages": job.get("stages") or res.get("stages") or [],
           "estimate": res.get("estimate"), "shot_count": res.get("shot_count"), "issues": issues,
           "counts": _counts(issues)}
    if "render_ready_nonstrict" in res:
        out["render_ready_nonstrict"] = res["render_ready_nonstrict"]
    if res.get("fix_patch"):
        out["fix_patch"] = res["fix_patch"]
    shots = res.get("shots") or []
    out["shots"] = shots if detail == "full" else shots[:40]
    if detail != "full" and len(shots) > 40:
        out["shots_truncated"] = len(shots)
    if detail == "full":
        for k in ("render_doc", "resolved_scene"):
            if res.get(k):
                doc, err = _read_json(ROOT / res[k], k)
                if not err:
                    out.setdefault("documents", {})[k] = doc
    if job["status"] in ("queued", "running"):
        return _ok(**out, next_step=f"poll job_status(job_id={job['id']!r}) until status is done")
    if job["status"] == "done" and out["render_ready"]:
        return _ok(**out, next_step=f"render_preview(job_id={job['id']!r}, stills=[...]) and inspect_render for a "
                                    f"look; run_qa(path={out['resolved_scene']!r}) checks timing/lip sync on the "
                                    "resolved scene; then render_final(job_id=...)")
    errs = [i for i in issues if i.get("severity") == "error"]
    code = errs[0]["code"] if errs else ("E_JOB_CANCELLED" if job["status"] == "cancelled" else "E_PLAN_FAILED")
    if job["status"] == "done":
        msg = (f"plan finished (render doc {out['render_doc']}) but {len(errs)} error(s) block a "
               f"{'strict ' if res.get('strict') else ''}render; first: {errs[0]['path'] or '/'}: {errs[0]['message']}"
               if errs else "plan finished but is not render-ready")
        if res.get("render_ready_nonstrict"):
            msg += " (render_preview with strict=false would accept it)"
        nxt = ("apply fix_patch in ONE patch_scene call (ordered and test-guarded; separate index-based fixes "
               "shift each other), then plan_shots again" if out.get("fix_patch") else
               "fix the issues (patch_scene), then plan_shots again")
        # a finished plan with findings is not a tool failure: 'blocked' (MCP isError stays false)
        return {"ok": False, "blocked": True, "code": code, "error_kind": _job_kind(code), "message": msg,
                "next_step": nxt, **out}
    msg = f"plan {job['status']}" + (f": {errs[0]['message']}" if errs else "")
    return {"ok": False, "code": code, "error_kind": _job_kind(code), "message": msg, **out}


def plan_shots(scene: Any = None, *, path: str | None = None, profile: str = "preview", stages: Any = None,
               force: Any = None, tts: str | None = None, strict: bool = True, seed: int | None = None,
               wait: bool = True, detail: str = "summary", agent_id: str | None = None,
               backend: str | None = None) -> dict:
    """Scene -> render doc through cached stages (starforge.plan.pipeline); runs as a ``plan`` job.
    ``backend`` (``legacy`` | ``stage``; default env STARFORGE_RENDERER, else the show config's
    ``stage.renderer``, else legacy) is the render backend the doc is compiled for: tracks it cannot play are
    omitted with W_BACKEND_UNSUPPORTED warnings, and its own preflight decides render_ready."""
    from starforge import jobs
    from starforge.plan import pipeline
    profiles = pipeline.load_profiles()
    if profile not in profiles:
        return _fail("E_BAD_ARGUMENT", f"profile must be one of {sorted(profiles)}", path="/profile", got=profile,
                     fix=[{"op": "replace", "path": "/profile", "value": "preview"}])
    if detail not in ("summary", "full"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'summary' or 'full'", path="/detail", got=detail,
                     fix=[{"op": "replace", "path": "/detail", "value": "summary"}])
    if tts is not None and tts not in pipeline.TTS_MODES:
        from starforge.validate.issues import suggest
        dym = suggest(str(tts), pipeline.TTS_MODES, cutoff=0.5)
        return _fail("E_BAD_ARGUMENT", f"tts must be one of {list(pipeline.TTS_MODES)}", path="/tts", got=tts,
                     did_you_mean=dym or None, fix=[{"op": "replace", "path": "/tts", "value": dym[0] if dym else
                                                     "auto"}], auto_fixable=len(dym) == 1)
    if isinstance(seed, str) and seed.strip().isdigit():
        seed = int(seed)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        return _fail("E_BAD_ARGUMENT", "seed must be a non-negative integer", path="/seed", got=seed)
    stages, err = _names_arg(stages, "stages", pipeline.STAGES)
    if err:
        return err
    force, err = _names_arg(force, "force", pipeline.CACHED + ("all",),
                            extra=lambda x: ":" in x and x.split(":", 1)[0] in ("tts", "words", "visemes"))
    if err:
        return err
    doc, src, err = _load_scene_arg(scene, path)
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", "plan_shots needs a starforge.scene/1 document (top-level \"schema\": "
                     "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                     got=doc.get("schema") if isinstance(doc, dict) else type(doc).__name__)
    kind, err = _backend_or_fail(doc, backend)
    if err:
        return err
    params = {"path": src, "profile": profile, "stages": stages, "force": force, "tts": tts, "strict": bool(strict),
              "seed": seed, "agent_id": agent_id, "backend": kind}
    job = jobs.create("plan", scene_id=doc.get("id"), scene_rev=doc.get("rev", 0), params=params)
    rec = jobs.run(job, lambda ctx: pipeline.plan(ctx, doc, profile=profile, stages=stages, force=force, tts=tts,
                                                  strict=bool(strict), seed=seed, backend=kind), background=not wait)
    out = _plan_payload(rec, detail)
    if src:
        out["path"] = src
    return out


def _plan_for_render(scene: Any, path: Any, job_id: Any, *, profile: str, strict: bool,
                     agent_id: str | None, backend: str | None = None) -> tuple[dict | None, dict | None, dict | None]:
    """(plan job, render doc, failure): an existing plan job by id, or a fresh (cached) plan."""
    from starforge import jobs
    if job_id is not None:
        if scene is not None or path is not None:
            return None, None, _fail("E_BAD_ARGUMENT", "pass job_id (a plan job) OR scene/path, not both",
                                     path="/job_id")
        job, err = _job_or_fail(job_id, kinds=("plan",))
        if err:
            return None, None, err
        if job["status"] != "done" or not (job.get("result") or {}).get("render_doc"):
            return None, None, _fail("E_PLAN_NOT_READY", f"plan job {job_id} is {job['status']} and has no render doc; "
                                     "wait for it (job_status) or run plan_shots again", path="/job_id", got=job_id,
                                     job=_plan_payload(job))
        err = _stale_plan(job)
        if err:
            return None, None, err
    else:
        r = plan_shots(scene, path=path, profile=profile, strict=strict, agent_id=agent_id, backend=backend)
        if not r.get("job_id"):
            return None, None, r
        job = jobs.load(r["job_id"])
        if not r.get("render_doc"):
            return None, None, r
    doc, err = _read_json(ROOT / job["result"]["render_doc"], "job_id")
    if err:
        return None, None, err
    return job, doc, None


def _stale_plan(job: dict) -> dict | None:
    """E_PLAN_STALE when the plan job came from a scene file that has been patched since."""
    params = job.get("params") or {}
    src = params.get("path")
    if not src:
        return None
    p = _inside_root(src)
    doc, err = _read_json(p, "path") if p is not None and p.is_file() else (None, True)
    if err or not isinstance(doc, dict):
        return None       # the file is gone or unreadable: the job's own snapshot is all there is
    rev = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
    if rev == job.get("scene_rev"):
        return None
    return _fail("E_PLAN_STALE", f"plan job {job['id']} was made from {src} at rev {job.get('scene_rev')}, but the file "
                 f"is now at rev {rev}; rendering it would show the old revision. Run plan_shots(path={src!r}) and "
                 "render that job (or pass path= instead of job_id)", path="/job_id", got=job["id"],
                 current_rev=rev, plan_rev=job.get("scene_rev"),
                 fix=[{"op": "remove", "path": "/job_id"}, {"op": "add", "path": "/path", "value": src}])


def _render_summary(job: dict) -> dict:
    res = job.get("result") or {}
    issues = _errors_first(job.get("issues") or [])
    out = {"job_id": job["id"], "status": job["status"], "kind": job["kind"], "plan_job": job.get("parent"),
           **res, "issues": issues, "counts": _counts(issues)}
    if job["status"] in ("queued", "running"):
        return _ok(**out, next_step=f"poll job_status(job_id={job['id']!r})")
    if job["status"] == "done":
        return _ok(**out)
    errs = [i for i in issues if i.get("severity") == "error"]
    code = errs[0]["code"] if errs else ("E_JOB_CANCELLED" if job["status"] == "cancelled" else "E_RENDER_FAILED")
    return {"ok": False, "code": code, "error_kind": _job_kind(code),
            "message": f"{job['kind']} {job['status']}" + (f": {errs[0]['message']}" if errs else ""), **out}


def _check_times(doc: dict, stills: Any, frames: Any, prof: dict) -> tuple[list | None, list | None, dict | None]:
    stills, frames = _maybe_json(stills), _maybe_json(frames)
    if isinstance(stills, (int, float)) and not isinstance(stills, bool):
        stills = [stills]
    if isinstance(stills, str):
        try:
            stills = [float(x) for x in stills.split(",") if x.strip()]
        except ValueError:
            return None, None, _fail("E_BAD_ARGUMENT", "stills must be a list of seconds", path="/stills", got=stills)
    if isinstance(frames, str) and re.fullmatch(r"\s*\d+\s*-\s*\d+\s*", frames):
        frames = [int(x) for x in frames.split("-")]
    fps = int(doc.get("fps") or 24)
    dur = float(doc.get("duration") or 0)
    last = max(0, int(round(dur * fps)) - 1)
    if (stills is None) == (frames is None):
        return None, None, _fail("E_BAD_ARGUMENT", f"pass exactly one of stills=[seconds, ...] or frames=[first, last] "
                                 f"(scene is {dur:.2f} s = frames 0-{last})", path="/stills")
    if stills is not None:
        if not isinstance(stills, list) or not stills or not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                                                                 for t in stills):
            return None, None, _fail("E_BAD_ARGUMENT", "stills must be a non-empty list of seconds", path="/stills",
                                     got=stills if not isinstance(stills, (dict, list)) else None)
        cap = int(prof.get("max_stills") or 1000)
        if len(stills) > cap:
            return None, None, _fail("E_BAD_ARGUMENT", f"at most {cap} stills per preview", path="/stills",
                                     got=len(stills))
        for i, t in enumerate(stills):
            if not (0 <= float(t) <= dur):
                return None, None, _fail("E_BAD_ARGUMENT", f"stills[{i}] = {t} is outside the scene (0-{dur:.3f} s)",
                                         path=f"/stills/{i}", got=t,
                                         fix=[{"op": "replace", "path": f"/stills/{i}",
                                               "value": round(min(max(float(t), 0.0), dur), 3)}])
        return [float(t) for t in stills], None, None
    if not (isinstance(frames, list) and len(frames) == 2 and all(isinstance(f, int) and not isinstance(f, bool)
                                                                  for f in frames)):
        return None, None, _fail("E_BAD_ARGUMENT", "frames must be [first, last] (inclusive global frame indices)",
                                 path="/frames", got=frames if not isinstance(frames, (dict, list)) else None)
    a, b = frames
    if not (0 <= a <= b <= last):
        return None, None, _fail("E_BAD_ARGUMENT", f"frames {a}-{b} must satisfy 0 <= first <= last <= {last}",
                                 path="/frames", got=frames, fix=[{"op": "replace", "path": "/frames",
                                                                   "value": [min(max(a, 0), last), min(max(b, 0), last)]}])
    cap = prof.get("max_frames")
    if cap and b - a + 1 > cap:
        return None, None, _fail("E_BAD_ARGUMENT", f"a {prof.get('renderer_profile')} render is limited to {cap} frames "
                                 f"(asked {b - a + 1}); use stills, a shorter range, or render_final", path="/frames",
                                 got=frames, fix=[{"op": "replace", "path": "/frames", "value": [a, a + cap - 1]}])
    return None, [a, b], None


def _blender_or_fail() -> tuple[Path | None, dict | None]:
    from starforge import render as _render
    b = _render.find_blender()
    if b is None:
        return None, _fail("E_RUNTIME_MISSING", "Blender was not found (env STARFORGE_BLENDER, tools/starforge-blender/"
                           "**/blender.exe, or PATH); see doctor", kind="runtime")
    return b, None


def _composite_outcome(gres: dict | None, err: BaseException | None) -> tuple[dict | None, list]:
    """``(summary["graphics"] or None, issues)`` of one ``composite_dir`` call (its result, or what it raised)."""
    if err is not None or gres is None:   # the clean render stands; say why there are no graphics on it
        return None, [{"code": "W_GRAPHICS_COMPOSITE", "severity": "warning", "path": "/overlays/graphics",
                       "message": f"broadcast graphics were not composited onto the frames: "
                                  f"{type(err).__name__}: {err}", "auto_fixable": False}]
    # face-safe placement QA (W_GRAPHIC_OVER_FACE): a graphic no allowed anchor keeps off a face
    issues = [{**i, "source": "starforge.broadcast.composite"} for i in gres.pop("issues", None) or []]
    return {k: v for k, v in gres.items() if k not in ("frames", "layout")}, issues


def _issue_defaults(issues: list) -> list:
    for i in issues:
        i.setdefault("severity", "warning" if str(i.get("code", "")).startswith("W_") else "error")
        i.setdefault("path", "")
        i.setdefault("auto_fixable", False)
    return issues


def _render_once(ctx, lock_wait: float, cmd: list, out_dir: Path, timeout: float,
                 source: str = "production.v3.studio_scene", composite: dict | None = None,
                 composite_async: bool = False) -> tuple[dict, list]:
    """Run one Blender render under the GPU lock -> (manifest summary, issues). ``composite`` =
    ``{doc, show}``: the render doc's broadcast graphics are then drawn over the frames
    (``starforge.broadcast.composite``; clean plates kept in ``clean_frames/``). ``composite_async``: do not
    composite here; the summary then carries ``graphics_pending: True`` when the frames need it (the caller
    composites them, see ``render_final(background_composite=True)``)."""
    from starforge import render as _render
    from starforge.jobs import GpuLock
    with GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=lock_wait, cancel=ctx.check_cancel) as lock:
        run = ctx.run(cmd, log=f"blender-{out_dir.name}", timeout=timeout, gpu=lock)
    m = _render.read_manifest(out_dir)
    summ = _render.manifest_summary(m, out_dir)
    summ.update(out_dir=_rel(out_dir), returncode=run["returncode"], logs={"stdout": run["stdout"],
                                                                          "stderr": run["stderr"]})
    issues = []
    for i in (m or {}).get("errors") or []:
        if isinstance(i, dict):
            issues.append({k: i[k] for k in ("code", "severity", "path", "message", "got", "did_you_mean", "fix",
                                             "auto_fixable") if k in i} | {"source": source})
    for i in (m or {}).get("warnings") or []:
        if isinstance(i, dict):
            issues.append({k: i[k] for k in ("code", "severity", "path", "message", "got", "auto_fixable") if k in i}
                          | {"source": source})
    if composite and m is not None and m.get("ok") and summ.get("pngs"):
        if composite_async:
            summ["graphics_pending"] = True
        else:
            gres, err = None, None
            try:
                from starforge.broadcast.composite import composite_dir
                gres = composite_dir(out_dir, composite["doc"], show=composite.get("show"))
            except Exception as e:
                err = e
            graphics, giss = _composite_outcome(gres, err)
            issues += giss
            if graphics is not None:
                summ["graphics"] = graphics
    if m is None or run["returncode"] != 0 or not m.get("ok"):
        issues.insert(0, _issue("E_RENDER_FAILED", f"Blender exited {run['returncode']}"
                                + ("" if m else " without render_manifest.json") + f"; logs: {run['stderr']}",
                                ""))
    return summ, _issue_defaults(issues)


def _backend_or_fail(show_doc: Any, backend: Any) -> tuple[str | None, dict | None]:
    """``legacy`` | ``stage`` for a render: the ``backend`` argument, else env STARFORGE_RENDERER, else the
    show config's ``stage.renderer``, else ``legacy``."""
    from starforge import render as _render
    if backend is not None and not isinstance(backend, str):
        return None, _fail("E_BAD_ARGUMENT", "backend must be 'legacy' or 'stage'", path="/backend",
                           got=backend if not isinstance(backend, (dict, list)) else None)
    try:
        return _render.resolve_backend(show_doc, backend), None
    except ValueError as e:
        from starforge.validate.issues import suggest
        dym = suggest(str(backend), list(_render.BACKENDS), cutoff=0.4) if backend is not None else []
        extra = {"did_you_mean": dym, "fix": [{"op": "replace", "path": "/backend", "value": dym[0]}]} if dym else {}
        return None, _fail("E_BAD_ARGUMENT", str(e), path="/backend", got=backend, **extra)


def _stage_preflight(doc: dict, *, strict: bool, show: str | None) -> list[dict]:
    """The stage backend's own pure preflight (starforge/render/stage_blender.py), Issue-shaped."""
    from starforge.render import stage_blender
    out = []
    for raw in stage_blender.preflight_doc(doc, strict=bool(strict), show=show):
        i = {k: raw[k] for k in ("code", "severity", "path", "message", "got", "auto_fixable") if k in raw}
        i.setdefault("auto_fixable", False)
        i["source"] = "starforge.render.stage_blender"
        mode = "strict" if strict else "non-strict"
        i["message"] = f"stage renderer preflight ({mode}), render doc {i.get('path') or '/'}: {i.get('message', '')}"
        out.append(i)
    return out


def render_preview(scene: Any = None, *, path: str | None = None, job_id: str | None = None, stills: Any = None,
                   frames: Any = None, profile: str = "preview", strict: bool = True, wait: bool = True,
                   gpu_wait: float = 600.0, agent_id: str | None = None, backend: str | None = None) -> dict:
    """Preview stills or a short frame range through the studio renderer, as a ``render_preview`` job.
    ``backend``: ``legacy`` (production/v3/studio_scene.py) or ``stage`` (starforge/render/stage_blender.py);
    default from the show config's ``stage.renderer`` (else legacy)."""
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    from starforge.plan import pipeline
    profiles = pipeline.load_profiles()
    if profile != "preview":
        # render_final is the only full-quality route: it applies the level='final' gate (approved avatars)
        return _fail("E_BAD_ARGUMENT", "render_preview renders the 'preview' profile only (640x360, <= 12 stills / "
                     "<= 240 frames); full quality goes through render_final, which applies the publication gate",
                     path="/profile", got=profile, fix=[{"op": "replace", "path": "/profile", "value": "preview"}],
                     auto_fixable=True)
    prof = profiles[profile]
    if backend is not None:   # a bad name fails before any planning
        _k, err = _backend_or_fail(None, backend)
        if err:
            return err
    plan_job, doc, err = _plan_for_render(scene, path, job_id, profile=profile, strict=strict, agent_id=agent_id,
                                          backend=backend)
    if err:
        return err
    st, fr, err = _check_times(doc, stills, frames, prof)
    if err:
        return err
    snap = _job_json(plan_job, "scene_snapshot")
    show = (snap or {}).get("show") if isinstance((snap or {}).get("show"), str) else doc.get("show")
    kind, err = _backend_or_fail(show, backend)
    if err:
        return err
    if kind == "stage":
        pre = _stage_preflight(doc, strict=bool(strict), show=show)
    else:
        pre = pipeline.preflight(doc, strict=bool(strict), scene=_job_json(plan_job, "resolved_scene"),
                                 original=snap)
    mismatch = _plan_backend_mismatch(plan_job, kind)
    bad = [i for i in pre if i["severity"] == "error"]
    if bad:
        return _fail(bad[0]["code"], f"the renderer preflight refuses this render doc ({len(bad)} error(s)); nothing "
                     f"was launched. First: {bad[0]['message']}", issues=_errors_first(pre + mismatch),
                     plan_job=plan_job["id"])
    blender, err = _blender_or_fail()
    if err:
        return err
    rjob = jobs.create("render_preview", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"stills": st, "frames": fr, "profile": profile,
                                                      "strict": bool(strict), "agent_id": agent_id,
                                                      "render_doc": plan_job["result"]["render_doc"],
                                                      "backend": kind})
    out_dir = state_dir() / "renders" / rjob["id"]
    cmd = _render.blender_command(blender, render_doc=plan_job["result"]["render_doc"], out=_rel(out_dir),
                                  profile=prof.get("renderer_profile", profile), stills=st, frames=fr, strict=strict,
                                  renderer=_render.RENDERERS[kind])

    def body(ctx) -> dict:
        summ, issues = _render_once(ctx, gpu_wait, cmd, out_dir, float(prof.get("timeout_s", 1800)),
                                    source=_render.RENDERER_SOURCES[kind], composite={"doc": doc, "show": show})
        result = {"render": summ, "output_dir": _rel(out_dir), "pngs": summ.get("pngs", []),
                  "render_doc": plan_job["result"]["render_doc"], "backend": kind}
        if summ.get("pngs"):
            cs = _render.contact_sheet(out_dir, doc, _render.new_path(ctx.dir / "contact_sheet.png"))
            result["contact_sheet"] = cs["path"]
            result["frames"] = cs["frames"]
        issues = mismatch + issues
        return {"ok": not any(i["severity"] == "error" for i in issues), "result": result, "issues": issues}
    rec = jobs.run(rjob, body, background=not wait)
    return _render_summary(rec)


def _plan_backend_mismatch(plan_job: dict, kind: str) -> list[dict]:
    """A warning when a plan job compiled for one backend is rendered with another: the doc lacks what the
    planned backend cannot play (e.g. a legacy plan has no expression/gaze/lighting tracks for the stage)."""
    planned = ((plan_job or {}).get("result") or {}).get("backend") or ((plan_job or {}).get("params") or {}).get(
        "backend") or "legacy"
    if planned == kind:
        return []
    return [{"code": "W_PLAN_BACKEND_MISMATCH", "severity": "warning", "path": "/backend",
             "message": f"plan job {plan_job.get('id')} compiled its render doc for the {planned!r} backend, which "
                        f"omits what {planned!r} cannot play; rendering it with {kind!r} shows only what that doc "
                        f"kept. Run plan_shots(backend={kind!r}) (or render_preview with path/scene and "
                        f"backend={kind!r}) for a doc compiled for {kind!r}.",
             "got": kind, "auto_fixable": False, "source": "starforge.api"}]


def _job_json(plan_job: dict | None, key: str) -> dict | None:
    """A JSON file a plan job recorded in its result (resolved_scene, scene_snapshot, render_doc)."""
    p = ((plan_job or {}).get("result") or {}).get(key)
    if not p:
        return None
    doc, err = _read_json(ROOT / p, key)
    return None if err else doc


def _show_render_root(doc: dict) -> Path | None:
    """<show paths.output_root>/renders from the show registry (only when it stays under output/)."""
    show = doc.get("show")
    if not isinstance(show, str):
        return None
    try:
        from starforge.registry import shows as _shows
        cfg = _shows.show(show)
    except Exception:
        return None
    root = (cfg.get("paths") or {}).get("output_root")
    p = _inside_root(root) if isinstance(root, str) else None
    if p is None:
        return None
    from starforge.validate.paths import write_problem
    return p / "renders" if write_problem(p / "renders", ROOT, writable_dirs()) is None else None


def _inside_root(arg: Any) -> Path | None:
    from starforge.validate.paths import inside as _inside
    return _inside(arg, ROOT)


def render_final(scene: Any = None, *, path: str | None = None, job_id: str | None = None, frames: Any = None,
                 chunk_frames: int | None = None, strict: bool = True, wait: bool = True, gpu_wait: float = 1800.0,
                 agent_id: str | None = None, backend: str | None = None, background_composite: bool = False) -> dict:
    """Final-quality render in frame chunks (one Blender at a time). Refuses scenes that fail validation at
    level 'final' (unapproved/candidate avatars, licence blocks). Never publishes and never records approval.
    ``backend``: ``legacy`` | ``stage`` (default from the show config's ``stage.renderer``, else legacy).
    ``background_composite``: composite each chunk's graphics on one ordered background worker
    (``composite.CompositeWorker``) while the next chunk renders, instead of between chunks (same pixels and
    layouts: chunks are composited one at a time, in order). The job record then lists a chunk only once its
    graphics are on it, so a resume after a crash re-renders a chunk whose compositing had not finished."""
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    from starforge.plan import pipeline
    from starforge.validate import to_dicts
    from starforge.validate import validate_scene as _validate
    prof = pipeline.load_profiles()["final"]
    if job_id is not None:
        if scene is not None or path is not None:
            return _fail("E_BAD_ARGUMENT", "pass job_id (a plan job) OR scene/path, not both", path="/job_id")
        pj, err = _job_or_fail(job_id, kinds=("plan",))
        if err:
            return err
        err = _stale_plan(pj)
        if err:
            return err
        snap = (pj.get("result") or {}).get("scene_snapshot")
        sdoc, err = _read_json(ROOT / snap, "job_id") if snap else (None, _fail(
            "E_PLAN_NOT_READY", f"plan job {job_id} has no scene snapshot", path="/job_id"))
        if err:
            return err
    else:
        sdoc, _src, err = _load_scene_arg(scene, path)
        if err:
            return err
        if not _is_scene(sdoc):
            return _fail("E_NOT_A_SCENE", "render_final needs a starforge.scene/1 document", path="/scene")
    kind, err = _backend_or_fail(sdoc.get("show") if isinstance(sdoc, dict) else None, backend)
    if err:
        return err
    final_issues = _errors_first(to_dicts(_validate(sdoc, level="final")))
    blocking = [i for i in final_issues if i["severity"] == "error"]
    if blocking:
        return _fail("E_RENDER_FINAL_BLOCKED", f"render_final refuses this scene: {len(blocking)} final-level error(s) "
                     f"(e.g. avatars not approved for publication). First: {blocking[0]['path'] or '/'}: "
                     f"{blocking[0]['message']}. A human approves avatars and episodes; no tool can.",
                     issues=blocking)
    if chunk_frames is not None and (isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int)
                                     or chunk_frames < 1):
        return _fail("E_BAD_ARGUMENT", "chunk_frames must be a positive integer", path="/chunk_frames",
                     got=chunk_frames)
    if not isinstance(background_composite, bool):
        return _fail("E_BAD_ARGUMENT", "background_composite must be true or false", path="/background_composite",
                     got=background_composite if not isinstance(background_composite, (dict, list)) else None)
    # the plan is compiled for the render backend and judged by that backend's own preflight
    plan = plan_shots(sdoc, profile="final", strict=strict, agent_id=agent_id, backend=kind)
    if not plan.get("render_doc") or not plan.get("render_ready"):
        return plan if not plan.get("ok") else _fail("E_PLAN_NOT_READY", "the final plan is not render-ready",
                                                     issues=plan.get("issues"))
    plan_job = jobs.load(plan["job_id"])
    doc, err = _read_json(ROOT / plan["render_doc"], "render_doc")
    if err:
        return err
    if kind == "stage":
        pre = _stage_preflight(doc, strict=bool(strict), show=sdoc.get("show") if isinstance(sdoc, dict) else None)
        bad = [i for i in pre if i["severity"] == "error"]
        if bad:
            return _fail(bad[0]["code"], f"the stage renderer preflight refuses this render doc ({len(bad)} "
                         f"error(s)); nothing was launched. First: {bad[0]['message']}", issues=_errors_first(pre),
                         plan_job=plan_job["id"])
    fps = int(doc.get("fps") or 24)
    last = max(0, int(round(float(doc.get("duration") or 0) * fps)) - 1)
    if frames is None:
        frames = [0, last]
    _st, fr, err = _check_times(doc, None, frames, {**prof, "max_frames": None})
    if err:
        return err
    blender, err = _blender_or_fail()
    if err:
        return err
    size = int(chunk_frames or prof.get("chunk_frames") or 480)
    chunks = [[a, min(a + size - 1, fr[1])] for a in range(fr[0], fr[1] + 1, size)]
    rjob = jobs.create("render_final", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"frames": fr, "chunks": chunks, "strict": bool(strict),
                                                      "agent_id": agent_id, "render_doc": plan["render_doc"],
                                                      "backend": kind})
    base = (_show_render_root(sdoc) or state_dir() / "renders") / str(sdoc.get("id")) / rjob["id"]

    def body(ctx) -> dict:
        done, per_chunk = [], []
        comp = {"doc": doc, "show": sdoc.get("show") if isinstance(sdoc, dict) else None}
        worker, pending = None, set()
        if background_composite:
            from starforge.broadcast.composite import CompositeWorker
            worker = CompositeWorker()

        failed = []                        # chunks whose background composite raised (first one stops the job)

        def absorb(finished) -> None:      # background composites, in chunk order
            for k, gres, err in finished:
                graphics, giss = _composite_outcome(gres, err)
                pending.discard(k)
                if graphics is not None:
                    done[k]["graphics"] = graphics
                    per_chunk[k] += _issue_defaults(giss)
                    continue
                # Background mode fails loudly: a chunk without its graphics is not finished. It and every later
                # chunk (whose face-safe anchors continue it via prior_layouts) are marked not ok, so the job
                # fails and a resume (final_run._complete_to / frame_map skip not-ok chunks) re-renders them.
                failed.append(k)
                per_chunk[k] += _issue_defaults([{
                    "code": "E_GRAPHICS_COMPOSITE", "severity": "error", "path": "/overlays/graphics",
                    "message": f"chunk {k}: {giss[0]['message'] if giss else 'no composite result'}; the chunk "
                               f"and the chunks after it are marked not ok (re-render them)",
                    "auto_fixable": False}])
            if failed:
                for c in done:
                    if c["chunk"] >= min(failed) and c.get("ok") is not False:
                        c["ok"] = False
                        c["graphics_error"] = (f"background compositing failed on chunk {min(failed)}"
                                               if c["chunk"] != min(failed) else giss_msg(min(failed)))

        def giss_msg(k: int) -> str:
            return next((i["message"] for i in per_chunk[k] if i.get("code") == "E_GRAPHICS_COMPOSITE"), "")

        def publish(n: int) -> None:       # the job record lists only chunks whose graphics are on them
            shown = []
            for c in done:
                if c["chunk"] in pending:
                    break
                shown.append(c)
            res = {"output_dir": _rel(base), "chunks": shown, "progress": f"{n + 1}/{len(chunks)} chunks"}
            if worker is not None:
                res["composite_pending"] = sorted(pending)
            ctx.set(result=res)

        try:
            for n, (a, b) in enumerate(chunks):
                ctx.check_cancel()
                out_dir = base / f"chunk-{n:03d}-{a:05d}-{b:05d}"
                cmd = _render.blender_command(blender, render_doc=plan["render_doc"], out=_rel(out_dir),
                                              profile=prof.get("renderer_profile", "final"), frames=[a, b],
                                              strict=strict, renderer=_render.RENDERERS[kind])
                summ, iss = _render_once(ctx, gpu_wait, cmd, out_dir, float(prof.get("timeout_s", 21600)),
                                         source=_render.RENDERER_SOURCES[kind], composite=comp,
                                         composite_async=worker is not None)
                pngs = summ.pop("pngs", [])
                later = summ.pop("graphics_pending", False)
                summ["png_count"] = len(pngs)
                done.append({"chunk": n, **summ, "frame_count": summ.get("frames"), "frames": [a, b]})
                per_chunk.append(iss)
                if later:
                    pending.add(n)
                    worker.submit(n, out_dir, comp["doc"], show=comp["show"])
                if worker is not None:
                    absorb(worker.collect())
                publish(n)
                if failed or any(i["severity"] == "error" for i in iss):
                    break
        finally:
            if worker is not None:
                absorb(worker.drain())
                if done:
                    try:
                        publish(len(done) - 1)
                    except Exception:
                        pass
        issues = [i for iss in per_chunk for i in iss]
        result = {"output_dir": _rel(base), "chunks": done, "frames": fr, "chunk_count": len(chunks),
                  "rendered_frames": sum(c.get("png_count", 0) for c in done), "render_doc": plan["render_doc"],
                  "backend": kind,
                  "publication": "not published: publication needs a human approval record that no tool writes"}
        if any(c.get("png_count") for c in done):
            cs = _render.contact_sheet(base, doc, _render.new_path(ctx.dir / "contact_sheet.png"), max_frames=24)
            result["contact_sheet"] = cs["path"]
        return {"ok": not any(i["severity"] == "error" for i in issues), "result": result, "issues": issues}
    rec = jobs.run(rjob, body, background=not wait)
    return _render_summary(rec)


def inspect_render(job_id: str | None = None, *, render_dir: str | None = None, mode: str = "contact_sheet",
                   at: float | None = None, max_frames: int = 48, columns: int = 4) -> dict:
    """Contact sheet (labelled PNG grid) or one frame's metadata for a render job or render folder."""
    from starforge import jobs
    from starforge import render as _render
    if mode == "vlm":
        return _fail("E_NOT_IMPLEMENTED", "inspect_render mode 'vlm' (advisory local VLM) is planned; use "
                     "mode='contact_sheet' and look at the PNG", kind="not_implemented", path="/mode",
                     status="planned")
    if mode not in ("contact_sheet", "frame"):
        return _fail("E_BAD_ARGUMENT", "mode must be 'contact_sheet' or 'frame' ('vlm' is planned)", path="/mode",
                     got=mode, fix=[{"op": "replace", "path": "/mode", "value": "contact_sheet"}])
    if (job_id is None) == (render_dir is None):
        return _fail("E_BAD_ARGUMENT", "pass exactly one of job_id (a render job) or render_dir", path="/job_id")
    doc = None
    if job_id is not None:
        job, err = _job_or_fail(job_id, kinds=("render_preview", "render_final"))
        if err:
            return err
        out = (job.get("result") or {}).get("output_dir")
        if not out:
            return _fail("E_JOB_NOT_READY", f"render job {job_id} is {job['status']} and has no output yet",
                         path="/job_id", got=job_id)
        d = ROOT / out
        rd = (job.get("params") or {}).get("render_doc")
        if rd:
            doc, _ = _read_json(ROOT / rd, "render_doc")
    else:
        d, err = _studio_file(render_dir, "render_dir")
        if err:
            return err
        if not d.is_dir():
            return _fail("E_BAD_ARGUMENT", f"render_dir {render_dir!r} is not a folder", path="/render_dir")
        m = _render.read_manifest(d) or next((_render.read_manifest(c) for c in sorted(d.iterdir()) if c.is_dir()
                                              and _render.read_manifest(c)), None)
        if m and m.get("timeline"):
            p = _inside_root(m["timeline"])
            if p is not None and p.is_file():
                doc, _ = _read_json(p, "render_doc")
    if mode == "frame":
        if not isinstance(at, (int, float)) or isinstance(at, bool):
            return _fail("E_BAD_ARGUMENT", "mode='frame' needs at=<seconds>", path="/at", got=at)
        meta = _render.frame_metadata(d, doc)
        if not meta:
            return _fail("E_RENDER_NO_FRAMES", f"no rendered frames under {_rel(d)}", path="/job_id")
        best = min(meta, key=lambda m: abs(m["time"] - float(at)))
        return _ok(mode="frame", render_dir=_rel(d), frame=best, delta_s=round(best["time"] - float(at), 4))
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= 400:
        return _fail("E_BAD_ARGUMENT", "max_frames must be an integer 1-400", path="/max_frames", got=max_frames)
    target = _render.new_path(d / "inspect" / "contact_sheet.png")
    from starforge.validate.paths import write_problem
    if write_problem(target, ROOT, writable_dirs()) is not None:
        return _fail("E_PATH_PROTECTED", f"{_rel(d)} is not under a writable folder", path="/render_dir")
    cs = _render.contact_sheet(d, doc, target, max_frames=max_frames, columns=max(1, int(columns)))
    if not cs["path"]:
        return _fail("E_RENDER_NO_FRAMES", f"no rendered frames under {_rel(d)}", path="/job_id")
    return _ok(mode="contact_sheet", render_dir=_rel(d), contact_sheet=cs["path"], shown=cs["shown"],
               total=cs["total"], frames=cs["frames"])


# ------------------------------------------------------------------------------------------ storyboard
STORYBOARD_PANELS = ("render", "schematic")
STORYBOARD_LOOKS = ("clay", "texture")


def _storyboard_shots(table: dict) -> list[dict]:
    """The shot table, trimmed for a tool result (storyboard.json has everything)."""
    out = []
    for s in table.get("shots") or []:
        out.append({"n": s["n"], "id": s["id"], "tc_in": s.get("tc_in"), "start": s["start"], "end": s["end"],
                    "duration": s["duration"], "shot_type": s["shot_type"], "subjects": s["subjects"],
                    "move": s["move"].get("kind"), "move_label": s["move"].get("label"),
                    "planned_move": s["move"].get("planned"), "speakers": s.get("speakers"),
                    "lines": [{"speaker": x["speaker"], "excerpt": x["excerpt"]} for x in s.get("lines") or []],
                    "gestures": [f"{g['gesture']} ({g['actor']})" for g in s.get("gestures") or []],
                    "graphics": [{"type": g["type"], "rect": g["rect"], "index": g.get("index")}
                                 for g in s.get("graphics") or []],
                    "replay": [r["kind"] for r in s.get("replay") or []], "scene_lock": s.get("scene_lock"),
                    "panels": [{"id": p["id"], "role": p["role"], "time": p["time"], "image": p.get("image"),
                                "overlay": p.get("overlay"), "cached": p.get("cached")} for p in s["panels"]]})
    return out


def storyboard(scene: Any = None, *, path: str | None = None, job_id: str | None = None, out: str | None = None,
               pages: bool = True, animatic: bool = True, panels: str = "render", look: str = "clay",
               notes: Any = None, wait: bool = True, gpu_wait: float = 600.0, agent_id: str | None = None,
               detail: str = "summary") -> dict:
    """Storyboard a scene (``starforge.storyboard``): shot table, Blender clay panels (cached by content hash),
    pages + PDF and an animatic, as a ``storyboard`` job. ``scene`` may be a scene path (positional) or the
    document. ``notes`` (storyboard_notes/1: file, JSON or object) are applied first: their patches go to
    ``patch_scene`` in ONE call with ``if_rev``, then the scene is re-planned and only changed panels render."""
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    if isinstance(scene, str) and path is None and not scene.lstrip().startswith("{"):
        scene, path = None, scene
    for name, val, allowed in (("panels", panels, STORYBOARD_PANELS), ("look", look, STORYBOARD_LOOKS),
                               ("detail", detail, ("summary", "full"))):
        if val not in allowed:
            from starforge.validate.issues import suggest
            dym = suggest(str(val), allowed, cutoff=0.4)
            return _fail("E_BAD_ARGUMENT", f"{name} must be one of {list(allowed)}", path=f"/{name}", got=val,
                         did_you_mean=dym or None, fix=[{"op": "replace", "path": f"/{name}",
                                                         "value": dym[0] if dym else allowed[0]}])
    for name, val in (("pages", pages), ("animatic", animatic), ("wait", wait)):
        if not isinstance(val, bool):
            return _fail("E_BAD_ARGUMENT", f"{name} must be true or false", path=f"/{name}", got=val)
    # -- output folder: new, under a writable folder
    if out is not None:
        p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(p, "out", out)
        if err:
            return err
        if p.exists():
            return _fail("E_OUTPUT_EXISTS", f"out {out!r} already exists; storyboards never overwrite (pick a new "
                         "folder or omit out)", kind="exists", path="/out", got=out)
        out_dir = p
    else:
        out_dir = None
    # -- review notes: validate, bind to shots, apply the patches through patch_scene (if_rev)
    notes_doc, bound, applied, previous = None, [], None, None
    if notes is not None:
        from starforge.storyboard import notes as _notes
        notes_doc, problems = _notes.load_notes(_maybe_json(notes), root=ROOT)
        if problems:
            return _fail(problems[0]["code"], f"storyboard notes: {problems[0]['message']}", issues=problems)
        prev_path = notes_doc.get("storyboard")
        if prev_path:
            pp, err = _studio_file(prev_path, "notes/storyboard", pattern="storyboard.json")
            if err:
                return err
            previous, err = _read_json(pp, "notes/storyboard")
            if err:
                return err
        target = notes_doc.get("scene") or path or (previous or {}).get("scene_path")
        if any(n.get("patch") for n in notes_doc["notes"]):
            if job_id is not None or scene is not None or not target:
                return _fail("E_BAD_ARGUMENT", "notes with a patch edit a scene FILE: pass path= (or notes.scene) "
                             "instead of job_id / an inline scene", path="/notes/scene")
            if path is not None and notes_doc.get("scene") and _inside_root(path) != _inside_root(notes_doc["scene"]):
                return _fail("E_BAD_ARGUMENT", f"notes.scene {notes_doc['scene']!r} is not the scene being "
                             f"storyboarded ({path!r})", path="/notes/scene", got=notes_doc["scene"])
        if previous is not None:
            table = previous
        else:
            # bind shot numbers to the storyboard of the scene as it is now (before the patch)
            pj, pdoc, err = _plan_for_render(scene, None if (scene is not None or job_id is not None) else
                                             (path or target), job_id, profile="preview", strict=False,
                                             agent_id=agent_id, backend="stage")
            if err:
                return err
            from starforge.storyboard.table import build_table
            table = build_table(pdoc, graphics=[])
        bound, problems = _notes.resolve(notes_doc, table)
        if problems:
            return _fail(problems[0]["code"], problems[0]["message"], issues=problems)
        ops = _notes.combined_patch(bound)
        if ops:
            applied = patch_scene(target, ops, if_rev=notes_doc.get("if_rev"),
                                  agent_id=notes_doc.get("agent_id") or agent_id)
            if not applied.get("ok"):
                applied.setdefault("message", "storyboard notes patch was refused")
                applied["notes"] = [{"shot": n["shot_id"], "note": n["note"]} for n in bound]
                return applied
            path = target          # re-plan the patched file (inline scene / job_id were refused above)
    # -- plan (stage backend: the storyboard renderer is the stage backend's own scene assembly)
    plan_job, doc, err = _plan_for_render(scene, path, job_id, profile="preview", strict=False, agent_id=agent_id,
                                          backend="stage")
    if err:
        return err
    mismatch = _plan_backend_mismatch(plan_job, "stage")
    snap = _job_json(plan_job, "scene_snapshot")
    show = (snap or {}).get("show") if isinstance((snap or {}).get("show"), str) else doc.get("show")
    if show and not doc.get("show"):
        doc = {**doc, "show": show}
    sid = str(plan_job.get("scene_id") or "scene")
    sjob = jobs.create("storyboard", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"panels": panels, "look": look, "pages": pages,
                                                      "animatic": animatic, "agent_id": agent_id,
                                                      "render_doc": plan_job["result"]["render_doc"],
                                                      "notes": bool(notes_doc), "path": path})
    if out_dir is None:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sid)[:60]
        out_dir = state_dir() / "storyboards" / f"{safe}-{sjob['id'].split('-', 1)[1]}"
    blender = _render.find_blender() if panels == "render" else None
    render_doc = plan_job["result"]["render_doc"]
    set_rel = None

    def body(ctx) -> dict:
        from starforge.jobs import GpuLock
        from starforge.render import stage_storyboard as _sbr
        from starforge.storyboard.notes import review_log
        from starforge.storyboard.run import make_storyboard
        issues = list(mismatch)

        def render_fn(req: Path, rdir: Path):
            cmd = _sbr.command(blender, render_doc=render_doc, panels=_rel(req), out=_rel(rdir), look=look,
                               set_path=set_rel)
            with GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=gpu_wait, cancel=ctx.check_cancel) as lock:
                run = ctx.run(cmd, log="blender-storyboard", timeout=1800, gpu=lock)
            try:
                man = json.loads((rdir / "storyboard_render.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                man = {"ok": False, "errors": [{"code": "E_RENDER_FAILED", "message": f"Blender exited "
                                                f"{run['returncode']} without storyboard_render.json; logs: "
                                                f"{run['stderr']}"}]}
            return man
        if panels == "render" and blender is None:
            issues.append({"code": "W_STORYBOARD_NO_RENDER", "severity": "warning", "path": "/panels",
                           "message": "Blender was not found (doctor); panels are drawn schematically",
                           "auto_fixable": False})
        # scene_lock indexes the scene FILE's locks (the snapshot), not the resolved scene's (it also holds the
        # shot policy's cuts)
        res = make_storyboard(doc, out_dir, render_doc=render_doc, plan_job=plan_job["id"], scene=snap,
                              scene_path=path, render_fn=render_fn if blender is not None else None, panels=panels,
                              pages=pages, animatic=animatic, look=look, show=show, previous=previous,
                              progress=lambda rep: ctx.progress(rep))
        issues += res["issues"]
        result = {"storyboard": res["outputs"]["table"], "output_dir": res["outputs"]["dir"], **res["outputs"],
                  "shot_counts": res["table"]["counts"], "camera_source": res["table"]["camera_source"],
                  "panel_source": res["table"].get("panel_source"), "render_doc": render_doc,
                  "scene_rev": res["table"].get("scene_rev"), "stats": res["stats"]}
        if res["table"].get("changed_panels") is not None:
            result["changed_panels"] = res["table"]["changed_panels"]
        if notes_doc is not None:
            log = review_log(notes_doc, bound, applied=applied, previous=previous, current=res["table"])
            rp = out_dir / "review.json"
            rp.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
            result["review"] = _rel(rp)
            result["applied_patch"] = log["patch"]
        return {"ok": True, "result": result, "issues": issues}

    rec = jobs.run(sjob, body, background=not wait)
    summ = _render_summary(rec)
    if rec.get("status") == "done":
        tpath = (rec.get("result") or {}).get("storyboard")
        table, err = _read_json(ROOT / tpath, "storyboard") if tpath else (None, None)
        if table:
            summ["shots"] = table if detail == "full" else _storyboard_shots(table)
            summ["scene_id"], summ["scene_rev"] = table.get("scene_id"), table.get("scene_rev")
        summ["plan_job"] = plan_job["id"]
        summ["next_step"] = ("review the pages/PDF/animatic; request changes per shot with a storyboard_notes/1 "
                             f"document (if_rev={summ.get('scene_rev')}, shots by number, RFC 6902 patches against "
                             "the scene) passed as storyboard(path=..., notes=...): only changed panels re-render; "
                             "when every shot is approved, render_final")
    return summ


def job_status(job_id: str) -> dict:
    """The job record (status, stages, result, issues); abandoned running jobs are reported failed."""
    job, err = _job_or_fail(job_id)
    if err:
        return err
    if job["kind"] == "plan":
        payload = _plan_payload(job)
        payload["job"] = job
        return payload
    out = _render_summary(job)
    out["job"] = job
    return out


def list_jobs(kind: str | None = None, status: str | None = None, scene_id: str | None = None,
              limit: int = 20) -> dict:
    """Recent jobs, newest first."""
    from starforge import jobs
    if kind is not None and kind not in jobs.KINDS:
        return _fail("E_BAD_ARGUMENT", f"kind must be one of {list(jobs.KINDS)}", path="/kind", got=kind)
    if status is not None and status not in jobs.STATUSES:
        return _fail("E_BAD_ARGUMENT", f"status must be one of {list(jobs.STATUSES)}", path="/status", got=status)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        return _fail("E_BAD_ARGUMENT", "limit must be an integer 1-500", path="/limit", got=limit)
    items = jobs.list_jobs(kind=kind, status_=status, scene_id=scene_id, limit=limit)
    from starforge.jobs import gpu
    return _ok(count=len(items), jobs=items, gpu=gpu.status())


def cancel_job(job_id: str) -> dict:
    """Cancel a queued or running job: its subprocess tree is terminated and the job marked cancelled."""
    from starforge import jobs
    job, err = _job_or_fail(job_id)
    if err:
        return err
    if job["status"] in jobs.TERMINAL:
        orphans = jobs.live_children(job)
        if not orphans:
            return _ok(job_id=job_id, status=job["status"], cancelled=False,
                       message=f"job already {job['status']}; nothing to cancel")
        rec = jobs.cancel(job_id)      # an abandoned job's still-running children (identity-checked)
        return _ok(job_id=job_id, status=rec["status"], cancelled=False, orphans_killed=rec.get("orphans_killed", []),
                   message=f"job already {job['status']}; terminated its orphaned child process(es)")
    rec = jobs.cancel(job_id)
    return _ok(job_id=job_id, status=rec["status"], cancelled=rec["status"] == "cancelled")


# ------------------------------------------------------------------------------------- planned tools
def _planned(name: str):
    def tool(*_args, **_kwargs) -> dict:
        return _fail("E_NOT_IMPLEMENTED", f"{name} is on the roadmap but not implemented yet: {PLANNED[name]}",
                     kind="not_implemented", status="planned", tool=name)
    tool.__name__ = name
    tool.__doc__ = f"[planned] {PLANNED[name]} Returns E_NOT_IMPLEMENTED."
    return tool


def __getattr__(name: str):  # PEP 562: planned tools exist but are not 'implemented' to the registry
    if name in PLANNED:
        return _planned(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ------------------------------------------------------------------------------- tool definitions
_PATH = {"type": "string", "description": "Project-relative path inside the studio folder (forward slashes)."}
_AGENT = {"type": "string", "description": "Your agent id (e.g. 'agent:1a2b3c4d'); recorded as "
                                           "provenance.last_editor."}
_BACKEND = {"type": "string", "enum": ["legacy", "stage"],
            "description": "Renderer backend: 'legacy' (production/v3/studio_scene.py) or 'stage' (Stage v2, "
                           "starforge/render/stage_blender.py: modular set, lit actors, framing solver, motivated "
                           "lighting; also writes performance_trace.json). Precedence: this argument > env "
                           "STARFORGE_RENDERER > the show config's stage.renderer > legacy."}
_LEVEL ={"type": "string", "enum": ["schema", "refs", "plan", "preview", "final"], "default": "plan",
          "description": "schema = JSON Schema only; refs = + ids, registry names, time refs, files, replay "
                         "programs; plan = + timing sanity, licence gate, renderer support (default); preview = "
                         "same as plan; final = plan + publish gate: an avatar variant that is not 'approved' in "
                         "its presenter profile (describe -> presenters[].variants) is the error "
                         "E_AVATAR_CANDIDATE_FINAL instead of the warning W_AVATAR_CANDIDATE, and an avatar "
                         "without an approved conformance sidecar (audited licence) is E_AVATAR_UNAPPROVED_FINAL "
                         "instead of W_AVATAR_UNAPPROVED - the same rule as describe avatars[].publish_ok / "
                         "presenters[].variants[].publish_ok. Use final before anything meant for publication."}

TOOLS: dict[str, dict] = {
    "describe": {
        "description": (
            "Discover what the studio has: shows, presenters, avatars (expressions each can really show, licence "
            "status), voices, gestures (with renderer support), canonical expressions, lighting presets, replay "
            "event types, graphics, camera shot types, QA gates, components and tools. Call this FIRST, before "
            "writing or editing a scene, and use only names it lists. Read-only, no side effects, ~0.2 s. "
            "Narrow it with 'section' (e.g. 'gestures') and 'show'; detail='full' adds bone lists and raw "
            "metadata."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "show": {"type": "string", "description": "Registry show id to scope presenters, layouts and show "
                                                      "vocab (see shows[].id)."},
            "section": {"type": "string", "description": "Return only one section, e.g. gestures, expressions, "
                                                         "avatars, lighting_presets, replay, shows, presenters, "
                                                         "voices, components, tools, qa_gates."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "summary (default) trims avatar bone lists and raw metadata."}}},
        "annotations": {"title": "Describe studio capabilities", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "list_assets": {
        "description": (
            "List one kind of asset with optional show scope and text query, e.g. kind='gesture', query='lean'. "
            "Kinds: show, presenter, avatar, voice, gesture, expression, lighting_preset, replay_event, graphic, "
            "transition, set, mark, camera, shot_type, prop, sfx, pose, motion_clip, layout, qa_gate, component, tool, "
            "and scene (scene files under the writable folders, with id, rev and last editor). Cheaper than "
            "describe when you need one list. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["kind"], "properties": {
            "kind": {"type": "string", "description": "Asset kind (singular or plural)."},
            "show": {"type": "string", "description": "Registry show id."},
            "query": {"type": "string", "description": "Case-insensitive text filter."}}},
        "annotations": {"title": "List assets", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "get_schema": {
        "description": (
            "Return a published JSON Schema (draft 2020-12) by name: 'scene' (starforge.scene/1, the document "
            "you write), 'rundown' (the assemble_episode input), 'issue', 'visemes', 'avatar', 'capabilities', "
            "'profile' (presenter profile incl. avatar variants), 'storyboard' / 'storyboard_notes' (the storyboard "
            "table and its review notes), or 'issue_codes' (catalogue of every error/warning code with its "
            "meaning). Every field carries a "
            "description; read 'scene' before authoring a scene from scratch. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["name"], "properties": {
            "name": {"type": "string", "description": "Schema name, e.g. 'scene'."}}},
        "annotations": {"title": "Get JSON Schema", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "get_scene": {
        "description": (
            "Read a scene file (project-relative 'path'): returns the starforge.scene/1 document as 'scene' plus "
            "its 'rev' (pass it as patch_scene if_rev), 'last_editor' and whether the file is 'writable' by "
            "patch_scene. list_assets kind='scene' lists scene files. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path"],
                         "properties": {"path": _PATH}},
        "annotations": {"title": "Read scene file", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "validate_scene": {
        "description": (
            "Validate a starforge.scene/1 document (inline 'scene' object or project-relative 'path'). Returns "
            "ok/valid plus issues[]: each has a stable code, severity, a JSON Pointer 'path' into the scene, a "
            "message, and when possible did_you_mean and an RFC 6902 'fix'. Errors block rendering; warnings do "
            "not. fix=true applies only auto_fixable fixes IN MEMORY, re-validates, and returns 'patched' and "
            "'fix_patch' (pass fix_patch to patch_scene to save). With 'path' the result also carries the file's "
            "'rev' and 'last_editor' (use get_scene to read the document). Never writes files. Run after every "
            "edit."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH, "fix": {"type": "boolean", "default": False,
                                   "description": "Apply auto_fixable fixes in memory and re-validate."},
            "level": _LEVEL}},
        "annotations": {"title": "Validate scene", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "patch_scene": {
        "description": (
            "Edit a scene FILE with an RFC 6902 JSON Patch (ops add/remove/replace/move/copy/test, JSON Pointer "
            "paths). Optimistic concurrency: if_rev must equal the file's current 'rev', otherwise nothing is "
            "written and you get E_REV_CONFLICT with current_rev and the current 'scene' (rebase on it, retry). "
            "Read a scene first with get_scene. On success the file is validated, rev is bumped by 1, "
            "provenance.last_editor/updated are set, the previous version is kept as '<file>.rev<N>.bak', and "
            "the write is atomic. Only starforge.scene/1 files under the writable folders (output/ by default) "
            "can be written: anything else gives E_NOT_A_SCENE or E_PATH_PROTECTED, even with force. Refuses to "
            "save a scene with errors unless force=true. dry_run=true validates and returns the result without "
            "writing. Side effect: writes the scene file and a backup."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path", "patch", "if_rev"],
                         "properties": {
            "path": _PATH,
            "patch": {"type": "array", "description": "RFC 6902 operations, e.g. [{\"op\":\"replace\",\"path\":"
                      "\"/tracks/gestures/0/gesture\",\"value\":\"nod\"}].",
                      "items": {"type": "object", "required": ["op", "path"], "properties": {
                          "op": {"type": "string", "enum": ["add", "remove", "replace", "move", "copy", "test"]},
                          "path": {"type": "string"}, "from": {"type": "string"}, "value": {}}}},
            "if_rev": {"type": "integer", "minimum": 0, "description": "The scene 'rev' you based the patch on."},
            "agent_id": _AGENT,
            "force": {"type": "boolean", "default": False, "description": "Save even if errors remain."},
            "level": _LEVEL,
            "dry_run": {"type": "boolean", "default": False, "description": "Validate only; write nothing."}}},
        "annotations": {"title": "Patch scene file", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "scaffold_scene": {
        "description": (
            "Create a minimal VALID starforge.scene/1 for a show using registry defaults (cast = the show's "
            "presenters with their default avatars and profile voices, show fps/outputs, show lighting preset). "
            "Returns the scene; with 'out' (a .json path under the writable folders, output/ by default) it is "
            "also written there (never overwrites; E_EXISTS if the file exists). A bad scene_id, a duplicate or "
            "unknown cast member, or any validation error returns ok=false and writes nothing. Start new scenes "
            "here, then add lines/tracks via patch_scene."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["show"], "properties": {
            "show": {"type": "string", "description": "Registry show id (describe -> shows[].id)."},
            "cast": {"type": "array", "items": {"type": "string"}, "description": "Presenter ids (default: the "
                                                                                   "show's presenters)."},
            "out": {"type": "string", "description": "Optional project-relative .json path to write (under "
                                                     "output/ unless the studio allows more)."},
            "scene_id": {"type": "string", "description": "Scene id: letters, digits, '_', '-', '.', starting with "
                                                          "a letter or digit."},
            "title": {"type": "string"}, "agent_id": _AGENT}},
        "annotations": {"title": "Scaffold scene", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "lipsync": {
        "description": (
            "Generate per-frame viseme weights (starforge.visemes/1: channels aa ih ou ee oh, line-relative) for "
            "one line's WAV using the pinned offline Rhubarb binary. Pass the transcript in 'text' for better "
            "accuracy. Cached by content hash under output/.starforge/lipsync (cache hit ~0.03 s, miss ~2 s). "
            "Returns the visemes file path, frame_count, duration and backend warnings. Side effect: writes a "
            "cache file."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["wav"], "properties": {
            "wav": _PATH, "text": {"type": "string", "description": "What is said in the WAV."},
            "fps": {"type": "integer", "minimum": 1, "maximum": 240, "default": 24},
            "line_id": {"type": "string", "description": "Scene line id recorded in the output."},
            "refresh": {"type": "boolean", "default": False, "description": "Recompute even when cached."}}},
        "annotations": {"title": "Lip sync a line", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False}},
    "trim_scene": {
        "description": (
            "Cut a scene down to a run of its lines and write it as a NEW scene file (never overwrites): pass "
            "from_line and/or to_line (inclusive line ids) or lines=[ids]. Everything anchored on the kept "
            "lines stays (gestures, expressions, gaze, camera locks, sfx, events, markers, lighting moods whose "
            "refs only name kept lines and start inside the window); the rest is dropped and counted. Times "
            "stay on the original program clock, the shot on screen when the window opens is carried in, and "
            "duration = end of the last kept line + tail. audio.mix is kept; plan_shots cuts it to the scene "
            "(W_PLAN_MIX_TRIMMED). Returns path, rev 0, kept_lines, window, dropped, issues. ~0.1 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path", "out"],
                         "properties": {
            "path": {**_PATH, "description": "The scene file to trim (read only)."},
            "out": {**_PATH, "description": "New project-relative .json under output/ (must not exist)."},
            "from_line": {"type": "string", "description": "First line id to keep (default: the first line)."},
            "to_line": {"type": "string", "description": "Last line id to keep, inclusive (default: the last)."},
            "lines": {"type": "array", "items": {"type": "string"},
                      "description": "Explicit line ids to keep (instead of from_line/to_line); scene order is kept."},
            "tail": {"type": "number", "minimum": 0, "maximum": 30, "default": 1.0,
                     "description": "Seconds kept after the last kept line ends."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Trim a scene to some lines", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "import_scene": {
        "description": (
            "Turn a legacy production file into a starforge.scene/1 scene: kind 'v3_timeline' (a build "
            "timeline.json; lines get resolved timing with their audio paths, so plan_performance and run_qa "
            "use real speech timing), 'v3_script' (script_v3.json; timing estimated) or 'replay_program' (a "
            "replay program.json as a one-segment scene); 'auto' detects it. Returns the scene (detail='summary' "
            "leaves it out), its validation issues (plan level; JSON Pointers, did_you_mean, fixes) and timing "
            "'audio' | 'estimated'. With 'out' (project-relative .json under output/) it also writes the scene, "
            "never overwriting; then edit it with patch_scene. Start here when you have a timeline but no scene. "
            "~0.1-0.5 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["src"], "properties": {
            "src": {**_PATH, "description": "Project-relative legacy file (timeline.json, script_v3.json or "
                                            "program.json)."},
            "out": {**_PATH, "description": "Optional project-relative .json to write the scene to (under a "
                                            "writable folder such as output/; never overwritten)."},
            "kind": {"type": "string", "enum": ["auto", "v3_timeline", "v3_script", "replay_program"],
                     "default": "auto"},
            "scene_id": {"type": "string", "description": "Scene id (default: derived from the source)."},
            "show": {"type": "string", "description": "Registry show id to stamp on the scene."},
            "agent_id": _AGENT,
            "detail": {"type": "string", "enum": ["full", "summary"], "default": "full",
                       "description": "summary leaves out the scene document."},
            "normalize": {"type": "boolean", "default": True,
                          "description": "Rewrite legacy per-subject camera names (med_<cast id>) as shot "
                                         "type + subject (med_single + <cast id>); same cameras, no W_UNVERIFIED_REF noise."}}},
        "annotations": {"title": "Import a legacy scene", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "plan_performance": {
        "description": (
            "Propose body language for a scene from its speech timing: speaker beat gestures on stressed/long "
            "words and phrase onsets (>= 1 per 6 s of each speaker's speech), head_tilt on questions, listener "
            "nods at sentence ends, listener gaze to the speaker, speaker gaze at line starts, and blinks every "
            "2-6 s off viseme peaks. Never more than beats.max_per_min (30) gestures per minute of a speaker's "
            "own speech at any density, so its output passes run_qa performance.density. Input: inline 'scene' "
            "or project-relative 'path'; lines should carry resolved timing (lines[].timing; import_scene gives "
            "it for a build timeline), otherwise times are estimated (W_PLAN_TIMING_ESTIMATED). Optional "
            "'words' ({line_id: [{word,start,end}]} line-relative, the word-timings format) and 'visemes' "
            "({line_id: starforge.visemes/1 doc or path}, e.g. lipsync output) sharpen it. Every proposed entry "
            "is a normal scene track entry with \"auto\": true; authored entries are never changed, removed or "
            "overlapped, and re-planning replaces only earlier auto entries. Only registry gesture/expression "
            "names are emitted; with 'backend' (a renderer id from describe gestures[].backends) only gestures "
            "that renderer shows are proposed and density is measured on those. Deterministic for a given seed. "
            "Returns 'proposed' ([{track, entry, t, line, "
            "kind, reason}]), 'patch' (RFC 6902; pass it to patch_scene with if_rev=rev to save), 'stats' "
            "(per-speaker gestures_per_6s and max gap, blinks per minute, validation counts) and 'issues'. "
            "apply=true also returns the patched 'scene' IN MEMORY. Issue paths under /tracks point into the "
            "patched scene. Never writes files; ~0.2 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "apply": {"type": "boolean", "default": False,
                      "description": "Also return the patched scene (in memory; nothing is written)."},
            "seed": {"type": "integer", "default": 0, "description": "Random seed for nods, blinks and gesture "
                                                                     "choice; same seed, same plan."},
            "density": {"type": ["number", "string"], "default": 1.0,
                        "description": "Gesture density multiplier in (0, 3] or 'low' | 'normal' | 'high'. "
                                       "1.0 keeps a gesture at least every 6 s of speech."},
            "include": {"type": "array", "items": {"type": "string", "enum": ["beats", "head_tilts", "nods",
                                                                            "listener_gaze", "speaker_gaze",
                                                                            "blinks"]},
                        "description": "Which kinds to propose (default: all)."},
            "words": {"type": ["object", "string"], "description": "Word timings per line id (line-relative "
                      "seconds), or a project-relative JSON file holding that object."},
            "visemes": {"type": ["object", "array", "string"], "description": "starforge.visemes/1 per line: "
                        "{line_id: document or path}, a list of documents/paths carrying line_id, or a path."},
            "rules": {"type": "object", "description": "PARTIAL overrides deep-merged into performance_rules.json "
                      "(full shape: get_schema name=performance_rules), e.g. {\"nods\": {\"probability\": 0.5}} or "
                      "{\"beats\": {\"gestures\": {\"default\": {\"lean_in\": 3, \"point\": 1}}}} (gesture "
                      "choices are {name: weight > 0} maps per category default|emphatic|question). Wrong types or "
                      "ranges return E_PLAN_RULES_INVALID with a /rules/... path and a fix restoring the default."},
            "backend": {"type": "string", "description": "Renderer id (describe section=gestures -> backends keys, "
                        "e.g. the studio renderer). Only gestures it implements (or partly implements) are "
                        "proposed; stats.speakers[].renderable reports density on those."},
            "replace_auto": {"type": "boolean", "default": True, "description": "Replace earlier auto entries "
                             "(false: keep them; new gestures are spaced around kept auto gestures, but gaze and "
                             "blinks are planned afresh and may repeat)."},
            "detail": {"type": "string", "enum": ["full", "summary"], "default": "full",
                       "description": "summary = stats and issues only (no proposed/patch/scene)."}}},
        "annotations": {"title": "Plan performance", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "assemble_episode": {
        "description": (
            "Assemble EXISTING media into an episode: a starforge.edit rundown (get_schema name='rundown'; a "
            "project-relative rundown.json path or an inline object) of clips, stills and transitions becomes a "
            "loudness-normalised, chaptered H.264/AAC mp4 at 'out' (under output/). It does not render scenes: "
            "scene -> media goes through plan_shots, render_preview and render_final first. validate_only=true "
            "checks the rundown and media (frames, duration) without encoding. Media paths must stay inside the "
            "studio. Never overwrites existing outputs (E_EXISTS). Slow (encodes video) and CPU-heavy. Side "
            "effect: writes <out>, <out>.report.json, <out>.chapters.txt. Does not upload anything; publication "
            "needs human approval."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["rundown"], "properties": {
            "rundown": {"type": ["string", "object"], "description": "Rundown path or object (schema_version 1)."},
            "out": {"type": "string", "description": "Project-relative output .mp4 (required unless validate_only)."},
            "validate_only": {"type": "boolean", "default": False},
            "workers": {"type": "integer", "minimum": 1, "description": "Encoder threads."}}},
        "annotations": {"title": "Assemble episode", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "run_qa": {
        "description": (
            "Check a scene and its media with data-level quality gates (no renderer, no pixels) and get a "
            "starforge.qa/1 report: gates[] each with status pass|warn|fail|skipped, what was measured, the "
            "threshold used, a message and a fix_hint naming the line/actor/file; issues[] carry codes, JSON "
            "Pointers into the scene, and JSON Patch fixes where one exists (pass them to patch_scene); fix_calls "
            "give exact tool calls (e.g. lipsync for a line). Gates: refs.unresolved, timing.overlap, "
            "timing.dead_air, pacing.words_per_minute, performance.density, lipsync.coverage, lipsync.offset "
            "(mouth vs voice: <= 1 frame late, <= 1.5 frames early; unreliable measurements are warnings with no "
            "direction), audio.clipping, audio.loudness (target = assembler report, scene audio, or -16 LUFS +-1, "
            "true peak <= -1 dBTP; it blocks only on 'assembled' or 'mix'; the scene's own pre-master audio.mix "
            "is measured as a warning). Audio/lip-sync gates need lines[].timing.audio "
            "(after the audio stage); visemes are taken from 'visemes' or found in the lipsync cache by WAV hash. "
            "Gates whose inputs are missing are 'skipped' with the reason; if every selected gate is skipped the "
            "report status is 'skipped' (W_QA_NOTHING_MEASURED), never 'pass'. A gate may carry fix_patch (one "
            "combined JSON Patch for patch_scene). Any failed gate returns ok=false, code "
            "E_QA_FAILED with the full report; warnings keep ok=true. describe section=qa_gates lists every gate "
            "(planned pixel/VLM gates included). Read-only; ~0.1-2 s (loudness runs FFmpeg)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "assembled": {"type": "string", "description": "Project-relative assembled episode/clip (e.g. "
                                                           "assemble_episode output .mp4): delivery loudness is "
                                                           "checked on it (blocking)."},
            "mix": {"type": "string", "description": "Project-relative MASTERED mix WAV, checked like delivered "
                                                     "audio (blocking). Without assembled/mix the scene's own "
                                                     "audio.mix is measured as pre-master (warning only)."},
            "gates": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                      "description": "Gate ids or families to run, e.g. [\"lipsync\", \"audio.loudness\"] "
                                     "(omit for every implemented gate; an empty list is E_BAD_ARGUMENT)."},
            "visemes": {"type": "object", "additionalProperties": {"type": "string"},
                        "description": "{line_id: project-relative starforge.visemes/1 file} (default: lipsync "
                                       "cache lookup by the line WAV's sha256)."},
            "thresholds": {"type": "object", "description": "Per-run overrides {gate_id: {key: number}}, e.g. "
                           "{\"timing.dead_air\": {\"max_gap_s\": 2.5}}; keys as in describe section=qa_gates."}}},
        "annotations": {"title": "Run QA gates", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "plan_shots": {
        "description": (
            "Turn a scene into a render doc through cached stages, as a 'plan' job (output/.starforge/jobs/<id>/): "
            "validate -> tts (reuses each line's timing.audio, e.g. from import_scene of a build timeline; "
            "synthesizes missing or text-changed lines with the studio TTS; a missing local TTS model is "
            "E_TTS_FAILED + I_NETWORK_REQUIRED and nothing is launched) -> timing (layout + new mix if lines "
            "changed) -> words (opt-in via stages, offline word timings, studio model + CPU only) -> visemes "
            "(Rhubarb) -> performance "
            "(only if the scene sets plan.auto_performance or stages includes it) -> shots (camera locks, plus "
            "the default shot policy unless tracks.camera.auto='none') -> lighting -> compile (render doc + the "
            "renderer's own preflight). Every stage reports cache hit|miss and seconds; after you patch one line "
            "only that line's tts/words/visemes re-run; a camera-only edit re-runs only shots + compile. "
            "Returns job_id, render_doc and resolved_scene "
            "(project-relative files in the job folder; detail='full' inlines both), render_ready, stages[], "
            "shots[] (t, camera, shot, subject, source lock|policy), issues (paths point into the SCENE, with "
            "remove fixes for gestures the renderer refuses) and estimate {frames, seconds_preview, "
            "seconds_final}. Never edits the scene file. A finished plan whose errors block a strict render "
            "returns ok=false with blocked=true (not a tool failure; MCP isError=false), render_ready_nonstrict, "
            "and fix_patch: every remove-fix as ONE ordered, test-guarded JSON Patch for patch_scene (apply it "
            "whole; separate index-based fixes shift each other). Seconds when cached; minutes when lines need "
            "speech."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "profile": {"type": "string", "enum": ["preview", "final"], "default": "preview",
                        "description": "Render doc size: preview 640x360, final 1920x1080."},
            "stages": {"type": "array", "items": {"type": "string", "enum": ["validate", "tts", "timing", "words",
                                                                                "visemes", "performance", "shots",
                                                                                "lighting", "compile"]},
                       "description": "Optional stages to run: words, visemes, performance (core stages always "
                                      "run). Default: visemes, + performance when plan.auto_performance. 'words' "
                                      "is opt-in (faster-whisper on the CPU with the studio model folder only)."},
            "force": {"type": "array", "items": {"type": "string"},
                      "description": "Recompute ignoring the cache and replace the cached result when it differs "
                                     "(the old entry is moved aside, never deleted): stage names, 'all' (every "
                                     "stage except tts), or '<stage>:<line_id>' for tts/words/visemes (e.g. "
                                     "'tts:L3' re-synthesizes one line with its current seed; the result is kept by "
                                     "later plans, also for a line with imported audio). Speech is re-synthesized "
                                     "only when 'tts' or 'tts:<id>' is named. Pocket TTS is deterministic per seed, "
                                     "so for a DIFFERENT take (a retake) set the line's tts_seed instead (3, 6, 9...); "
                                     "an identical forced take is reported as I_TTS_RETAKE_SAME with that fix."},
            "tts": {"type": "string", "enum": ["auto", "reuse", "synthesize"],
                    "description": "Override scene plan.tts: auto (default), reuse (never synthesize), synthesize."},
            "strict": {"type": "boolean", "default": True,
                       "description": "Renderer preflight in strict mode: partial/unimplemented gestures and events "
                                      "are errors (the auto-performance planner then proposes only implemented "
                                      "gestures)."},
            "seed": {"type": "integer", "minimum": 0, "description": "Seed for auto-performance variation "
                                                                     "(default scene plan.seed or 0). TTS takes use "
                                                                     "lines[].tts_seed, else scene plan.tts_seed, so "
                                                                     "changing this never re-synthesizes speech."},
            "wait": {"type": "boolean", "default": True,
                     "description": "false: return the job_id at once and run in the background (poll job_status)."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "full inlines the render doc and resolved scene and lists every shot."},
            "backend": {**_BACKEND, "description": "Render backend the doc is compiled for: tracks it cannot play "
                                                   "(legacy: expression/gaze/motion tracks, lighting presets and "
                                                   "moods, data-driven props) are omitted with W_BACKEND_UNSUPPORTED "
                                                   "warnings, and its own preflight decides render_ready. "
                                                   "Precedence: this argument > env STARFORGE_RENDERER > the "
                                                   "show config's stage.renderer > legacy."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Plan shots (scene -> render doc)", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False}},
    "render_preview": {
        "description": (
            "Render preview stills or a short frame range of a scene with the studio Blender renderer, as a "
            "'render_preview' job. Pass job_id (a finished plan_shots job) or scene/path (planned first; cached "
            "stages make that fast) and exactly one of stills=[seconds, ...] (<= 12) or frames=[first, last] "
            "(global frame indices, <= 240 frames), always at the preview profile (640x360; full quality is "
            "render_final). A job_id whose scene file was patched since that plan is refused (E_PLAN_STALE). "
            "The renderer's preflight runs first in Python (nothing is "
            "launched when it refuses). Blender runs only while holding the studio GPU lock "
            "(output/.starforge/gpu.lock; one render at a time; E_GPU_BUSY if it stays busy for gpu_wait "
            "seconds). Output: output/.starforge/renders/<job_id>/ (never reused). Returns pngs[], a labelled "
            "contact_sheet PNG, per-frame metadata (time, camera, speakers, expression weights) and the "
            "render_manifest summary with renderer warnings/errors. A few seconds for a handful of stills. "
            "cancel_job stops it, also while this call waits."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A finished plan_shots job id (instead of scene/path)."},
            "stills": {"type": "array", "items": {"type": "number", "minimum": 0},
                       "description": "Program times in seconds, rounded to frames."},
            "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
                       "description": "[first, last] inclusive global frame indices."},
            "profile": {"type": "string", "enum": ["preview"], "default": "preview",
                        "description": "Always 'preview' (640x360). Full quality: render_final."},
            "strict": {"type": "boolean", "default": True, "description": "Renderer --strict (refuse partial "
                                                                          "gestures/unimplemented events)."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 600,
                         "description": "Seconds to wait for the GPU lock."},
            "backend": _BACKEND,
            "agent_id": _AGENT}},
        "annotations": {"title": "Render preview", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "render_final": {
        "description": (
            "Final-quality render (1920x1080) of a whole scene or a frame range, in frame chunks rendered one "
            "after another under the GPU lock, as a 'render_final' job. Refuses (E_RENDER_FINAL_BLOCKED) when "
            "validate_scene level='final' has errors - e.g. an avatar variant that is not human-approved or has "
            "no audited licence - and when the plan is not render-ready. Output goes to the show's output_root "
            "(<output_root>/renders/<scene_id>/<job_id>/chunk-NNN-A-B/) or output/.starforge/renders/. It never "
            "publishes, uploads or records approval: publication needs a human approval record no tool writes. "
            "Long (minutes to hours): use wait=false and poll job_status; cancel_job stops it (also while a "
            "wait=true call is still running). A job_id whose scene file was patched since is refused "
            "(E_PLAN_STALE)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A plan_shots job id; its scene snapshot is re-planned at "
                                                        "the final profile."},
            "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
                       "description": "[first, last] inclusive; default the whole scene."},
            "chunk_frames": {"type": "integer", "minimum": 1, "description": "Frames per Blender run (default 480)."},
            "strict": {"type": "boolean", "default": True, "description": "Renderer --strict."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 1800,
                         "description": "Seconds to wait for the GPU lock per chunk."},
            "background_composite": {"type": "boolean", "default": False,
                                     "description": "Composite each chunk's graphics on one ordered background "
                                                    "worker while the next chunk renders (same pixels)."},
            "backend": _BACKEND,
            "agent_id": _AGENT}},
        "annotations": {"title": "Render final", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "inspect_render": {
        "description": (
            "Look at a render: mode='contact_sheet' writes a labelled PNG grid (time, frame, camera, who is "
            "speaking) under <render_dir>/inspect/ (never overwrites) and returns its path plus per-frame "
            "metadata from cameras.json and expression_trace.json (camera id, lens, active lines, speakers, top "
            "expression weights per actor). mode='frame' with at=<seconds> returns the nearest rendered frame's "
            "PNG and metadata. Pass job_id (a render_preview/render_final job) or render_dir (a renderer output "
            "folder under output/). mode='vlm' is planned. CPU only, ~1 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "job_id": {"type": "string", "description": "A render_preview or render_final job id."},
            "render_dir": {"type": "string", "description": "Project-relative renderer output folder."},
            "mode": {"type": "string", "enum": ["contact_sheet", "frame", "vlm"], "default": "contact_sheet",
                     "description": "contact_sheet | frame | vlm (planned)."},
            "at": {"type": "number", "minimum": 0, "description": "Seconds (mode='frame')."},
            "max_frames": {"type": "integer", "minimum": 1, "maximum": 400, "default": 48,
                           "description": "Most thumbnails on the sheet (evenly sampled)."},
            "columns": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4,
                        "description": "Thumbnails per row."}}},
        "annotations": {"title": "Inspect render", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "storyboard": {
        "description": (
            "Storyboard a scene so its shots are approved BEFORE the shot list goes to render_final. Plans the scene "
            "for the stage backend (cached plan_shots), then builds a shot table (schema 'storyboard', "
            "starforge.storyboard/1: shot number, start/end/duration, shot type + subjects, the camera move read "
            "from the stage camera planner - static/float/push_in/truck/pan/arc/crane/zoom with start and end "
            "CamSpecs - speaker + line excerpt, gestures, broadcast graphics with their measured screen rectangles, "
            "replay inserts, scene_lock = the tracks.camera.locks index behind the shot). Panels: panels='render' "
            "(default) renders fast Workbench clay + outline stills of the stage backend's own set, poses and "
            "camera (starforge/render/stage_storyboard.py, under the GPU lock; one panel per static shot, start + "
            "end for a moving shot; well under 1 s per panel plus ~6 s scene setup), cached by content hash under "
            "output/.starforge/cache/storyboard/ so a re-run renders only changed panels; panels='schematic' draws "
            "projected line drawings without Blender. pages=true writes 1920x1080 pages (shot list + 3x2 "
            "captioned panels with move arrows, labelled graphic boxes and replay badges) and storyboard.pdf; "
            "animatic=true writes animatic.mp4 (panels held for their shot durations, start->end dissolve on "
            "moves, burned-in timecode + shot id, the scene's voice mix). Review loop: pass notes= a "
            "storyboard_notes/1 document (get_schema storyboard_notes) - per shot {shot, note, status, patch: RFC "
            "6902 ops against the SCENE} with if_rev; the patches are applied in ONE patch_scene call "
            "(E_REV_CONFLICT if the scene moved on), the scene is re-planned and only affected panels re-render; "
            "review.json records every note. Output: a NEW folder (out, else output/.starforge/storyboards/"
            "<scene>-<stamp>/) with storyboard.json, panels/, pages/, storyboard.pdf, animatic.mp4. Runs as a "
            "'storyboard' job (wait=false returns the job_id; cancel_job stops it)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": ["object", "string"], "description": "The scene document, or a project-relative scene "
                                                                   "path (same as 'path')."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A finished plan_shots job id (instead of scene/path); "
                                                        "plan with backend='stage' for exact cameras."},
            "out": {"type": "string", "description": "New project-relative output folder under output/ (never "
                                                     "overwritten). Default output/.starforge/storyboards/..."},
            "pages": {"type": "boolean", "default": True, "description": "Write page PNGs and storyboard.pdf."},
            "animatic": {"type": "boolean", "default": True, "description": "Write animatic.mp4 with the voice mix."},
            "panels": {"type": "string", "enum": list(STORYBOARD_PANELS), "default": "render",
                       "description": "render = Blender clay panels (cached); schematic = no Blender."},
            "look": {"type": "string", "enum": list(STORYBOARD_LOOKS), "default": "clay",
                     "description": "clay = tinted clay + outline (default); texture = avatar textures + outline."},
            "notes": {"type": ["object", "string", "array"],
                      "description": "storyboard_notes/1 document (object, JSON text or project-relative file) to "
                                     "apply before re-storyboarding."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 600,
                         "description": "Seconds to wait for the GPU lock."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "full returns the whole storyboard.json as 'shots'."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Storyboard", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "job_status": {
        "description": (
            "State of a job: status queued|running|done|failed|cancelled, per-stage reports (cache hit/miss, "
            "seconds), result and issues, plus the full record as 'job'. A running job whose process died is "
            "reported failed (E_JOB_ABANDONED, listing any child process still running; only cancel_job "
            "terminates it). Never kills anything."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["job_id"], "properties": {
            "job_id": {"type": "string", "description": "Job id from plan_shots / render_* / list_jobs."}}},
        "annotations": {"title": "Job status", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "list_jobs": {
        "description": (
            "Recent jobs, newest first (id, kind, status, scene_id, scene_rev, created), filtered by kind "
            "(plan|render_preview|render_final|assemble|storyboard|key), status and scene_id; also reports the GPU lock holder "
            "(gpu.locked, holder, stale, orphan_child). Read-only: never kills anything."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "kind": {"type": "string", "enum": ["plan", "render_preview", "render_final", "assemble", "storyboard", "key"],
                     "description": "Job kind filter."},
            "status": {"type": "string", "enum": ["queued", "running", "done", "failed", "cancelled"],
                       "description": "Status filter."},
            "scene_id": {"type": "string", "description": "Scene id filter."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 20,
                      "description": "Most jobs returned."}}},
        "annotations": {"title": "List jobs", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "cancel_job": {
        "description": (
            "Cancel a queued or running job: its subprocesses (Blender, TTS) are terminated, the GPU lock is "
            "released and the job is marked cancelled. Partial outputs are kept. Works while another call is "
            "still waiting on that job. A finished job is left as is, except that an abandoned job's orphaned "
            "child processes (still verifiably the ones it launched) are terminated."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["job_id"], "properties": {
            "job_id": {"type": "string", "description": "The job to cancel."}}},
        "annotations": {"title": "Cancel job", "readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": True, "openWorldHint": False}},
    "doctor": {
        "description": (
            "Report what this machine can run: Python interpreter, required/optional packages, Rhubarb binary and "
            "sha256, Blender and FFmpeg on PATH, VRM add-on, local VLM server, whisper models, and which "
            "components need a one-time network fetch. Use it when a tool reports a runtime error. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}},
        "annotations": {"title": "Studio doctor", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    **MOTION_TOOLS,
    **KEY_TOOLS,
}


def _type_ok(v: Any, spec: dict) -> bool:
    types = spec.get("type")
    if types is None:
        return True
    types = types if isinstance(types, list) else [types]
    check = {"string": lambda x: isinstance(x, str), "object": lambda x: isinstance(x, dict),
             "array": lambda x: isinstance(x, list), "boolean": lambda x: isinstance(x, bool),
             "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
             "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
             "null": lambda x: x is None}
    return any(check[t](v) for t in types if t in check)


def check_arguments(name: str, arguments: Any) -> list[dict]:
    """Issues for tool arguments against the tool's input schema (unknown/missing keys, types, enums)."""
    from starforge.validate.issues import suggest
    schema = TOOLS[name]["input_schema"]
    props = schema.get("properties", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return [_issue("E_BAD_ARGUMENT", "arguments must be an object", "")]
    out = []
    for k in arguments:
        if k not in props:
            dym = suggest(k, props, cutoff=0.5)
            note = ""
            if dym and dym[0] in arguments:  # a 'move' would overwrite the argument that is already there
                fix, auto = [{"op": "remove", "path": f"/{k}"}], False
                note = f"; {dym[0]!r} is already given, so the fix drops {k!r}"
            elif dym:
                fix, auto = [{"op": "move", "from": f"/{k}", "path": f"/{dym[0]}"}], len(dym) == 1
            else:
                fix, auto = [{"op": "remove", "path": f"/{k}"}], False
            out.append(_issue("E_BAD_ARGUMENT", f"unknown argument {k!r} for {name}; allowed: {sorted(props)}" + note,
                              f"/{k}", got=k, did_you_mean=dym or None, fix=fix, auto_fixable=auto))
    for k in schema.get("required", []):
        if k not in arguments:
            out.append(_issue("E_BAD_ARGUMENT", f"missing required argument {k!r}: {props[k].get('description', '')}",
                              f"/{k}"))
    for k, v in arguments.items():
        spec = props.get(k)
        if spec is None:
            continue
        val = _maybe_json(v) if spec.get("type") in ("object", "array") else v
        if spec.get("type") == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            continue
        if not _type_ok(val, spec):
            out.append(_issue("E_BAD_ARGUMENT", f"argument {k!r} must be of type {spec.get('type')}, got "
                              f"{type(v).__name__}", f"/{k}", got=v if not isinstance(v, (dict, list)) else None))
        elif "enum" in spec and val not in spec["enum"]:
            dym = suggest(str(val), spec["enum"], cutoff=0.4)
            out.append(_issue("E_BAD_ARGUMENT", f"argument {k!r} must be one of {spec['enum']}", f"/{k}", got=val,
                              did_you_mean=dym or None,
                              fix=[{"op": "replace", "path": f"/{k}", "value": dym[0]}] if dym else None,
                              auto_fixable=len(dym) == 1))
    return out


def call_tool(name: str, arguments: Any = None) -> dict:
    """Checked dispatch used by the MCP server: argument errors and crashes come back as results."""
    from starforge.validate.issues import suggest
    if name in PLANNED:
        return _planned(name)()
    if name not in TOOLS:
        names = sorted(TOOLS) + sorted(PLANNED)
        dym = suggest(str(name), names, cutoff=0.5)
        return _fail("E_UNKNOWN_TOOL", f"unknown tool {name!r}; available: {sorted(TOOLS)}", path="/name", got=name,
                     did_you_mean=dym or None)
    problems = check_arguments(name, arguments)
    if problems:
        return _fail("E_BAD_ARGUMENT", problems[0]["message"], issues=problems)
    args = dict(arguments or {})
    if name == "patch_scene" and isinstance(args.get("if_rev"), str):
        args["if_rev"] = int(args["if_rev"])
    fn = globals()[name]
    try:
        return fn(**args)
    except Exception as e:  # never let a crash reach the agent as a protocol error
        tb = traceback.extract_tb(e.__traceback__)[-1]
        return _fail("E_INTERNAL", f"{name} crashed: {type(e).__name__}: {e} ({Path(tb.filename).name}:{tb.lineno})",
                     kind="runtime")


__all__ = ["describe", "list_assets", "get_schema", "get_scene", "list_scenes", "writable_dirs", "validate_scene",
           "patch_scene", "scaffold_scene", "import_scene", "trim_scene", "lipsync", "plan_performance", "run_qa",
           "assemble_episode", "doctor", "plan_shots", "render_preview", "render_final", "inspect_render",
           "job_status", "list_jobs", "cancel_job", "storyboard", "make_motion", "check_motion", "key_footage", "call_tool", "check_arguments", "exit_code", "TOOLS", "PLANNED",
           "schema_names"]
