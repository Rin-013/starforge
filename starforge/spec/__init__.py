"""Scene spec ``starforge.scene/1``: the one document an agent writes (interface I1).

    from starforge import spec
    scene = spec.load_scene("scene.json")          # -> spec.Scene (raises SpecError with Issues)
    doc = spec.dump(scene)                          # -> canonical, JSON-ready dict
    issues = spec.check(doc)                        # -> [starforge.issue dicts]; [] when valid
    spec.export_schemas("starforge/schemas")        # scene / issue / visemes / avatar JSON Schemas

Submodules: ``models`` (pydantic v2), ``timeref`` (time-ref grammar + resolver), ``importers``
(script v3, timeline v3, replay program), ``compile`` (to_v3_script, to_render_doc), ``check``.
Importing this package never imports a renderer, numpy-heavy component, warp, torch or bpy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .check import check, consistency_issues, schema_issues
from .models import (AVATAR_SCHEMA, ISSUE_SCHEMA, MODELS, SCENE_SCHEMA, SCHEMA_IDS, VISEMES_SCHEMA, AvatarSidecar,
                     Issue, Scene, Visemes)

from starforge.project import ENGINE, ROOT
SCHEMA_DIR = ENGINE / "schemas"
SCHEMA_FILES = {name: f"{name}.schema.json" for name in MODELS}


class SpecError(ValueError):
    """A document failed validation. ``issues`` holds ``starforge.issue`` dicts (JSON Pointer paths)."""

    def __init__(self, issues: list[dict], where: str = ""):
        self.issues = issues
        head = "; ".join(f"{i['path'] or '/'}: {i['message']}" for i in issues[:5])
        more = f" (+{len(issues) - 5} more)" if len(issues) > 5 else ""
        super().__init__(f"{where + ': ' if where else ''}{len(issues)} issue(s): {head}{more}")


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, UTF-8 text: the equality used for lossless round trips."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def parse_scene(doc: Any, where: str = "") -> Scene:
    """Validate a scene dict. Raises :class:`SpecError` carrying every schema issue."""
    issues = schema_issues(doc)
    if issues:
        raise SpecError(issues, where)
    return Scene.model_validate(doc)


def load_scene(path: str | Path) -> Scene:
    """Read and validate a scene JSON file."""
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SpecError([{"code": "E_JSON", "severity": "error", "path": "", "auto_fixable": False,
                          "message": f"invalid JSON at line {e.lineno} column {e.colno}: {e.msg}"}], str(p)) from None
    return parse_scene(doc, str(p))


def dump(scene: Scene | dict) -> dict:
    """JSON-ready dict of a scene: aliases ('schema', 'from'), defaults omitted, x_legacy verbatim."""
    if isinstance(scene, dict):
        scene = parse_scene(scene)
    out = scene.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    return {"schema": SCENE_SCHEMA, **out}


def json_schema(name: str) -> dict:
    """JSON Schema (draft 2020-12) for ``scene``, ``issue``, ``visemes`` or ``avatar``."""
    if name not in MODELS:
        raise KeyError(f"unknown schema {name!r}; known: {sorted(MODELS)}")
    body = MODELS[name].model_json_schema(by_alias=True, mode="validation")
    head = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"starforge://schema/{name}",
            "title": SCHEMA_IDS[name]}
    body.pop("title", None)
    return {**head, **body}


def export_schemas(out_dir: str | Path = SCHEMA_DIR) -> list[Path]:
    """Write ``<name>.schema.json`` for every spec-owned schema; returns the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in MODELS:
        p = out / SCHEMA_FILES[name]
        text = json.dumps(json_schema(name), indent=1, ensure_ascii=False, sort_keys=False) + "\n"
        if not p.is_file() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8")
        written.append(p)
    return written


__all__ = ["Scene", "Issue", "Visemes", "AvatarSidecar", "SpecError", "SCENE_SCHEMA", "ISSUE_SCHEMA",
           "VISEMES_SCHEMA", "AVATAR_SCHEMA", "load_scene", "parse_scene", "dump", "check", "schema_issues",
           "consistency_issues", "canonical_json", "json_schema", "export_schemas"]
