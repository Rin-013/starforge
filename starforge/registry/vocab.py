"""Vocabulary layers: engine defaults, then show extras, then renderer truth.

* engine layer   ``starforge/registry/vocab/*.json`` (generic, show-agnostic)
* show layer     ``shows/<show_id>/vocab.json`` (or the registry entry's ``vocab`` path), optional
* renderer layer ``production/v3/studio_vocab.json`` (``starforge.vocab/1``, exported by the renderer), optional

Nothing here imports a component. Every loader returns plain dicts and appends Issue-shaped
warnings to a caller-supplied list instead of raising.
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent
VOCAB = DATA / "vocab"
STUDIO_VOCAB_REL = "production/v3/studio_vocab.json"


def issue(code: str, path: str, message: str, *, severity: str = "warning", **extra) -> dict:
    """One machine-readable issue (same shape as starforge.validate Issues)."""
    out = {"code": code, "severity": severity, "path": path, "message": message}
    out.update({k: v for k, v in extra.items() if v is not None})
    out.setdefault("auto_fixable", bool(out.get("fix")) and severity != "error")
    return out


def load_data(name: str) -> dict:
    """Load a packaged data file by name (``gestures`` -> vocab/gestures.json, ``components`` -> components.json)."""
    for p in (VOCAB / f"{name}.json", DATA / f"{name}.json"):
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"starforge registry data {name!r} not found")


def read_json(path: Path, issues: list, pointer: str) -> dict | None:
    """Read optional JSON; a broken file becomes an issue, never an exception."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        issues.append(issue("W_DATA_UNREADABLE", pointer, f"could not read {path}: {exc}", got=str(path)))
        return None
    if not isinstance(doc, dict):
        issues.append(issue("W_DATA_UNREADABLE", pointer, f"{path} is not a JSON object", got=str(path)))
        return None
    return doc


def _named(table: dict | list | None) -> list[dict]:
    """{id: {...}} or [{id, ...}] -> [{id, ...}] sorted by id."""
    if not table:
        return []
    if isinstance(table, list):
        return [dict(x) for x in table if isinstance(x, dict) and "id" in x]
    out = []
    for k, v in table.items():
        rec = dict(v) if isinstance(v, dict) else {"value": v}
        rec["id"] = k
        out.append(rec)
    return sorted(out, key=lambda r: r["id"])


def generic_gestures() -> dict[str, dict]:
    doc = load_data("gestures")
    return {gid: {**g, "id": gid, "source": "engine"} for gid, g in doc["gestures"].items()}


def merge_gestures(base: dict[str, dict], extra: dict | None, source: str, *, show_id: str | None = None,
                   issues: list | None = None) -> dict[str, dict]:
    """Merge a show or renderer gesture table into the generic one.

    Show layers may add gestures and refine fields of generic ones. A show's gesture with the
    same id as a generic one keeps the generic id (``shows`` lists who extends it)."""
    out = {k: dict(v) for k, v in base.items()}
    for gid, g in (extra or {}).items():
        if not isinstance(g, dict):
            continue
        cur = out.get(gid)
        if cur is None:
            rec = {"desc": g.get("desc", ""), "layer": g.get("layer", "upper_body"), **g, "id": gid, "source": source}
            if show_id:
                rec["shows"] = [show_id]
            out[gid] = rec
        else:
            for k, v in g.items():
                if k == "backends" and isinstance(v, dict):
                    cur["backends"] = {**cur.get("backends", {}), **v}
                elif k not in ("id", "source"):
                    cur.setdefault(k, v)
            if show_id:
                cur["shows"] = sorted(set(cur.get("shows", [])) | {show_id})
    return out


def apply_renderer_gestures(gestures: dict[str, dict], studio: dict | None) -> dict[str, dict]:
    """Overlay renderer truth (``starforge.vocab/1`` gestures {id: {desc, implemented}})."""
    if not studio:
        return gestures
    renderer = studio.get("renderer", "renderer")
    out = {k: dict(v) for k, v in gestures.items()}
    for gid, g in (studio.get("gestures") or {}).items():
        g = g if isinstance(g, dict) else {}
        status = g.get("status") or ("implemented" if g.get("implemented") else "unimplemented")
        if gid not in out:
            # renderer-only gestures stay visible so validation can say exactly what exists
            out[gid] = {"id": gid, "desc": g.get("desc", ""), "layer": g.get("layer", "upper_body"),
                        "source": f"renderer:{renderer}"}
            if g.get("show"):
                out[gid]["shows"] = [g["show"]]
        out[gid]["backends"] = {**out[gid].get("backends", {}), renderer: status}
        out[gid]["backends_source"] = f"renderer:{renderer}"
    return out


def gesture_list(gestures: dict[str, dict], *, show_id: str | None = None) -> list[dict]:
    """Sorted gesture records. A show-only gesture (a show or renderer layer tagged with ``shows``) is
    listed only for one of its shows: never for another show, and never without a show (review 46)."""
    out = []
    for gid in sorted(gestures):
        g = gestures[gid]
        shows = g.get("shows")
        if shows and g.get("source") != "engine" and (not show_id or show_id not in shows):
            continue
        rec = {"id": gid, "desc": g.get("desc", ""), "layer": g.get("layer", "upper_body"),
               "source": g.get("source", "engine")}
        for k in ("targets", "aliases", "params", "backends", "backend_notes", "shows", "backends_source"):
            if g.get(k) is not None:
                rec[k] = g[k]
        out.append(rec)
    return out


def named(table) -> list[dict]:
    return _named(table)


def show_vocab_path(root: Path, show_id: str, reg_entry: dict | None) -> Path:
    rel = (reg_entry or {}).get("vocab") or f"shows/{show_id}/vocab.json"
    return root / rel
