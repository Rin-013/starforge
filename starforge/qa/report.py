"""Gate results and the ``starforge.qa/1`` document (schema: starforge/schemas/qa.schema.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from . import SCHEMA_ID

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "qa.schema.json"
_RANK = {"fail": 0, "warn": 1, "pass": 2, "skipped": 3}
_SEV = {"error": 0, "warning": 1, "info": 2}


def gate_result(gate: dict, status: str, measured: Any, message: str, fix_hint: str | None = None, *,
                path: str | None = None, issues: Iterable[dict] = (), **extra) -> dict:
    """One gate's entry in ``gates[]``. ``threshold`` is the resolved threshold the gate used."""
    out = {"id": gate["id"], "status": status, "blocking": bool(gate.get("blocking", False)),
           "cost": gate.get("cost"), "measured": measured, "threshold": gate.get("threshold_resolved",
                                                                                   gate.get("threshold", {})),
           "message": message, "fix_hint": fix_hint}
    if path is not None:
        out["path"] = path
    out["issues"] = list(issues)
    for k, v in extra.items():
        if v is not None:
            out[k] = v
    return out


def skipped(gate: dict, message: str, fix_hint: str | None = None, *, measured: Any = None, **extra) -> dict:
    return gate_result(gate, "skipped", measured, message, fix_hint, **extra)


def build(gates: list[dict], *, scene_id: Any = None, scene_path: str | None = None, fps: int | None = None,
          timing: str | None = None, inputs: dict | None = None) -> dict:
    """The starforge.qa/1 document: ok is False exactly when a gate failed."""
    counts = {s: 0 for s in ("pass", "warn", "fail", "skipped")}
    for g in gates:
        counts[g["status"]] += 1
    status = "fail" if counts["fail"] else "warn" if counts["warn"] else "pass" if counts["pass"] else "skipped"
    issues = sorted((i for g in gates for i in g.get("issues", [])), key=lambda i: _SEV.get(i.get("severity"), 3))
    if status == "skipped":   # nothing was measured: never let that read as a pass
        from starforge.validate.issues import make
        why = "; ".join(f"{g['id']}: {g['message']}" for g in gates[:3]) or "no gate selected"
        issues.append(make("W_QA_NOTHING_MEASURED", "/gates", f"no gate measured anything ({len(gates)} skipped), so "
                           f"this is not a pass: {why}", replace_with_match=False, source="starforge.qa").to_dict())
    steps = [f"{g['id']}: {g['fix_hint']}" for g in sorted(gates, key=lambda g: _RANK[g["status"]])
             if (g["status"] in ("fail", "warn") or status == "skipped") and g.get("fix_hint")]
    doc = {"schema": SCHEMA_ID, "ok": not counts["fail"], "status": status, "scene_id": scene_id}
    if scene_path:
        doc["scene_path"] = scene_path
    doc.update({"fps": fps, "timing": timing, "inputs": inputs or {}, "counts": counts, "gates": gates,
                "issues": issues, "next_steps": steps})
    return doc


def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_report(doc: dict) -> list[str]:
    """JSON Schema problems of a starforge.qa/1 document ([] = valid). Used by tests and callers."""
    import jsonschema
    issue = json.loads((SCHEMA_PATH.parent / "issue.schema.json").read_text(encoding="utf-8"))
    try:  # jsonschema >= 4.18
        from referencing import Registry, Resource
        reg = Registry().with_resource(issue["$id"], Resource.from_contents(issue))
        v = jsonschema.Draft202012Validator(schema(), registry=reg)
    except ImportError:  # pragma: no cover - older jsonschema
        v = jsonschema.Draft202012Validator(schema(), resolver=jsonschema.RefResolver.from_schema(
            schema(), store={issue["$id"]: issue}))
    return [f"{'/'.join(str(p) for p in e.absolute_path)}: {e.message}" for e in v.iter_errors(doc)]


def summary_text(doc: dict) -> str:
    """Short human summary (CLI without --json)."""
    c = doc.get("counts", {})
    head = (f"QA {doc.get('status', '?').upper()} for {doc.get('scene_id') or doc.get('scene_path') or 'audio'}: "
            f"{c.get('pass', 0)} pass, {c.get('warn', 0)} warn, {c.get('fail', 0)} fail, {c.get('skipped', 0)} skipped")
    lines = [head]
    for g in doc.get("gates", []):
        lines.append(f"  {g['status']:7} {g['id']:26} {g['message']}")
        if g["status"] in ("fail", "warn") and g.get("fix_hint"):
            lines.append(f"  {'':7} {'':26} fix: {g['fix_hint']}")
    return "\n".join(lines)


__all__ = ["gate_result", "skipped", "build", "schema", "validate_report", "summary_text", "SCHEMA_PATH"]
