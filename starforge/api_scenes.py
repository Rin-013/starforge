"""Scene document tools: validate, patch, read, list, scaffold, import and trim."""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
from pathlib import Path
from typing import Any

from starforge.api_results import (
    _dump_scene, _engine_owned, _errors_first, _fail, _issue, _json_schema_head, _maybe_json, _now, _ok, _read_json,
    _rel, _studio_file, _write_atomic, _write_guard, writable_dirs)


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
    from starforge import api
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
               writable=write_problem(p, api.ROOT, writable_dirs()) is None and _engine_owned(p) is None, scene=doc)


_SCENE_HEAD = re.compile(rb'"schema"\s*:\s*"starforge\.scene/1"')


def list_scenes(query: str | None = None, limit: int = 500) -> list[dict]:
    """Scene files under the writable folders: [{path, id, rev, title, show, last_editor}]."""
    from starforge import api
    out: list[dict] = []
    q = query.lower() if isinstance(query, str) and query else None
    visited = 0
    for d in writable_dirs():
        top = api.ROOT / d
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
