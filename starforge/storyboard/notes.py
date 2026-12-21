"""Storyboard review notes (``starforge.storyboard_notes/1``): per-shot change requests and approvals.

A notes document::

    {"schema": "starforge.storyboard_notes/1", "scene": "output/.../scene.json", "if_rev": 3,
     "agent_id": "director", "notes": [
        {"shot": 3, "note": "too tight, go medium", "patch": [
            {"op": "replace", "path": "/tracks/camera/locks/2/shot", "value": "med_single"}]},
        {"shot": "S05", "note": "love it", "status": "approve"}]}

:func:`load_notes` reads and checks it (Issue-shaped errors with JSON Pointers into the notes); :func:`resolve`
binds every note to a shot of the storyboard table (number, ``S05`` or panel id ``S05b``); :func:`combined_patch`
concatenates the patches in note order - the storyboard applies them as ONE ``patch_scene`` call with
``if_rev`` (optimistic concurrency), then re-plans and re-renders only the panels whose content hash changed.
:func:`review_log` is the record written next to the storyboard (``review.json``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "starforge.storyboard_notes/1"
OPS = ("add", "remove", "replace", "move", "copy", "test")
STATUSES = ("change", "approve", "question")


def _issue(code: str, path: str, message: str, got: Any = None) -> dict:
    i = {"code": code, "severity": "error", "path": path, "message": message, "auto_fixable": False}
    if got is not None:
        i["got"] = got
    return i


def load_notes(arg: Any, *, root: Path) -> tuple[dict | None, list[dict]]:
    """``(notes doc, issues)`` from a dict, a JSON string, or a project-relative file."""
    doc = arg
    if isinstance(arg, (str, Path)) and not str(arg).lstrip().startswith("{"):
        p = Path(arg)
        p = p if p.is_absolute() else root / p
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, [_issue("E_FILE_NOT_FOUND" if isinstance(exc, OSError) else "E_BAD_ARGUMENT", "/notes",
                                 f"notes {str(arg)!r} unreadable: {exc}", str(arg))]
    elif isinstance(arg, str):
        try:
            doc = json.loads(arg)
        except ValueError as exc:
            return None, [_issue("E_BAD_ARGUMENT", "/notes", f"notes is not JSON: {exc}")]
    if isinstance(doc, list):                       # a bare list of notes is accepted
        doc = {"schema": SCHEMA, "notes": doc}
    if not isinstance(doc, dict):
        return None, [_issue("E_BAD_ARGUMENT", "/notes", "notes must be an object (schema storyboard_notes)")]
    issues = []
    if doc.get("schema", SCHEMA) != SCHEMA:
        issues.append(_issue("E_UNKNOWN_SCHEMA", "/schema", f"expected {SCHEMA}", doc.get("schema")))
    allowed = {"schema", "scene", "if_rev", "agent_id", "storyboard", "notes"}
    for k in doc:
        if k not in allowed:
            issues.append(_issue("E_BAD_ARGUMENT", f"/{k}", f"unknown notes field {k!r}; allowed: {sorted(allowed)}", k))
    notes = doc.get("notes")
    if not isinstance(notes, list) or not notes:
        issues.append(_issue("E_BAD_ARGUMENT", "/notes", "notes must be a non-empty list"))
        return doc, issues
    if doc.get("if_rev") is not None and (isinstance(doc["if_rev"], bool) or not isinstance(doc["if_rev"], int)
                                          or doc["if_rev"] < 0):
        issues.append(_issue("E_BAD_ARGUMENT", "/if_rev", "if_rev must be a non-negative integer", doc["if_rev"]))
    for i, n in enumerate(notes):
        base = f"/notes/{i}"
        if not isinstance(n, dict):
            issues.append(_issue("E_BAD_ARGUMENT", base, "a note must be an object {shot, note, patch?, status?}"))
            continue
        for k in n:
            if k not in ("shot", "note", "patch", "status"):
                issues.append(_issue("E_BAD_ARGUMENT", f"{base}/{k}", f"unknown note field {k!r}", k))
        if "shot" not in n or isinstance(n.get("shot"), bool) or not isinstance(n.get("shot"), (int, str)):
            issues.append(_issue("E_BAD_ARGUMENT", f"{base}/shot", "shot must be a number, 'S03' or a panel id"))
        if not isinstance(n.get("note"), str) or not n["note"].strip():
            issues.append(_issue("E_BAD_ARGUMENT", f"{base}/note", "note must be a non-empty string"))
        if n.get("status", "change") not in STATUSES:
            issues.append(_issue("E_BAD_ARGUMENT", f"{base}/status", f"status must be one of {list(STATUSES)}",
                                 n.get("status")))
        patch = n.get("patch")
        if patch is None:
            continue
        if not isinstance(patch, list):
            issues.append(_issue("E_BAD_ARGUMENT", f"{base}/patch", "patch must be an RFC 6902 operation list"))
            continue
        for j, op in enumerate(patch):
            if not isinstance(op, dict) or op.get("op") not in OPS or not isinstance(op.get("path"), str):
                issues.append(_issue("E_BAD_ARGUMENT", f"{base}/patch/{j}",
                                     f"each operation needs op ({'|'.join(OPS)}) and a JSON Pointer path", op))
            elif op["op"] in ("add", "replace", "test") and "value" not in op:
                issues.append(_issue("E_BAD_ARGUMENT", f"{base}/patch/{j}/value", f"{op['op']} needs a value"))
            elif op["op"] in ("move", "copy") and not isinstance(op.get("from"), str):
                issues.append(_issue("E_BAD_ARGUMENT", f"{base}/patch/{j}/from", f"{op['op']} needs from"))
    if any(isinstance(n, dict) and n.get("patch") for n in notes) and doc.get("if_rev") is None:
        issues.append(_issue("E_BAD_ARGUMENT", "/if_rev", "notes with a patch need if_rev (the storyboard's "
                             "scene_rev) so a scene that moved on is not overwritten"))
    return doc, issues


def resolve(doc: Mapping, table: Mapping | None) -> tuple[list[dict], list[dict]]:
    """``(bound notes, issues)``: each note with ``shot_id`` / ``n`` from the table (unknown shots are errors)."""
    from .table import find_shot
    out, issues = [], []
    for i, n in enumerate(doc.get("notes") or []):
        s = find_shot(table, n.get("shot")) if table else None
        if table is not None and s is None:
            ids = [x["id"] for x in table.get("shots") or []]
            issues.append(_issue("E_STORYBOARD_NOTE_SHOT", f"/notes/{i}/shot", f"no shot {n.get('shot')!r} in the "
                                 f"storyboard (shots {ids[0] if ids else '-'}..{ids[-1] if ids else '-'})",
                                 n.get("shot")))
            continue
        out.append({**n, "status": n.get("status", "change"), "n": s["n"] if s else None,
                    "shot_id": s["id"] if s else None, "index": i})
    return out, issues


def combined_patch(bound: list[dict]) -> list[dict]:
    ops: list[dict] = []
    for n in bound:
        ops.extend(n.get("patch") or [])
    return ops


def review_log(doc: Mapping, bound: list[dict], *, applied: Mapping | None, previous: Mapping | None,
               current: Mapping | None) -> dict:
    """The review record: every note with its shot, whether its patch was applied, and which shots changed."""
    def hashes(t):
        return {s["id"]: [p.get("hash") for p in s.get("panels") or []] for s in (t or {}).get("shots") or []}
    before, after = hashes(previous), hashes(current)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k)) if previous else None
    return {"schema": "starforge.storyboard_review/1", "notes_schema": SCHEMA, "agent_id": doc.get("agent_id"),
            "scene": doc.get("scene"), "if_rev": doc.get("if_rev"),
            "notes": [{"shot": n.get("shot_id"), "n": n.get("n"), "status": n["status"], "note": n["note"],
                       "patch_ops": len(n.get("patch") or []),
                       "applied": bool(applied and applied.get("ok") and n.get("patch"))} for n in bound],
            "patch": {k: applied.get(k) for k in ("ok", "code", "message", "rev", "previous_rev", "backup")
                      if k in applied} if applied else None,
            "approved": [n.get("shot_id") for n in bound if n["status"] == "approve"],
            "changed_shots": changed}


__all__ = ["load_notes", "resolve", "combined_patch", "review_log", "SCHEMA"]
