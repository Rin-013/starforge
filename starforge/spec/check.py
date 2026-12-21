"""Schema-level and internal-consistency checks for scene documents, as ``starforge.issue`` dicts.

``schema_issues(doc)``      pydantic errors -> Issues with JSON Pointer paths, stable codes and, for
                            misspelled keys or enum values, ``did_you_mean`` plus a JSON Patch fix.
``consistency_issues(doc)`` what the schema alone cannot see: duplicate ids, unknown speakers/actors,
                            time refs to missing lines or markers, marker cycles.
``check(doc)``              both (consistency only runs when the schema passes).

Registry-level checks (gesture names, avatars, licences) belong to ``starforge.validate``.
"""
from __future__ import annotations

import dataclasses
import difflib
from typing import Any, Mapping

from pydantic import ValidationError

from . import timeref as _tr
from .models import ACTOR_GROUPS, Scene

SOURCE = "starforge.spec"


def _esc(s: Any) -> str:
    return str(s).replace("~", "~0").replace("/", "~1")


def pointer(parts) -> str:
    return "".join("/" + _esc(p) for p in parts)


def _issue(code: str, path: str, message: str, *, severity: str = "error", got: Any = None,
           did_you_mean: list[str] | None = None, fix: list[dict] | None = None, auto_fixable: bool = False) -> dict:
    out = {"code": code, "severity": severity, "path": path, "message": message, "auto_fixable": auto_fixable,
           "source": SOURCE}
    if got is not None:
        out["got"] = got
    if did_you_mean:
        out["did_you_mean"] = did_you_mean
    if fix:
        out["fix"] = fix
    return out


def _doc_path(doc: Any, loc: tuple, missing: bool) -> list:
    """Map a pydantic ``loc`` onto real keys of ``doc``, dropping union/discriminator tags."""
    parts, node = [], doc
    for i, seg in enumerate(loc):
        if seg == "[key]":
            continue
        if isinstance(node, Mapping) and isinstance(seg, str) and seg in node:
            parts.append(seg)
            node = node[seg]
        elif isinstance(node, list) and isinstance(seg, int) and 0 <= seg < len(node):
            parts.append(seg)
            node = node[seg]
        elif missing and i == len(loc) - 1 and isinstance(seg, str):
            parts.append(seg)
    return parts


_SCHEMA_CACHE: dict = {}


def _scene_schema() -> dict:
    if "scene" not in _SCHEMA_CACHE:
        _SCHEMA_CACHE["scene"] = Scene.model_json_schema(by_alias=True)
    return _SCHEMA_CACHE["scene"]


def _schema_at(parts: list) -> dict | None:
    """The JSON Schema node describing the object at ``parts`` (best effort)."""
    root = _scene_schema()
    defs = root.get("$defs", {})

    def deref(n):
        for _ in range(10):
            if isinstance(n, dict) and "$ref" in n:
                n = defs.get(n["$ref"].rsplit("/", 1)[-1], {})
            elif isinstance(n, dict) and ("anyOf" in n or "oneOf" in n):
                objs = [deref(o) for o in n.get("anyOf", n.get("oneOf")) if isinstance(o, dict) and o.get("type") != "null"]
                n = next((o for o in objs if "properties" in o or "items" in o or "additionalProperties" in o),
                         objs[0] if objs else {})
            else:
                return n
        return n

    node = deref(root)
    for p in parts:
        if isinstance(p, int):
            node = deref(node.get("items", {}))
        elif p in node.get("properties", {}):
            node = deref(node["properties"][p])
        elif isinstance(node.get("additionalProperties"), dict):
            node = deref(node["additionalProperties"])
        elif node.get("patternProperties"):
            node = deref(next(iter(node["patternProperties"].values())))
        else:
            return None
    return node


_CODES = {"missing": "E_SCHEMA_MISSING", "extra_forbidden": "E_SCHEMA_UNKNOWN_FIELD",
          "literal_error": "E_SCHEMA_ENUM", "enum": "E_SCHEMA_ENUM", "string_pattern_mismatch": "E_SCHEMA_PATTERN",
          "id_format": "E_SCHEMA_ID", "actor_format": "E_SCHEMA_ID", "time_ref": "E_TIME_REF",
          "target_format": "E_SCHEMA_TYPE", "gaze_source": "E_SCHEMA_ONE_OF", "motion_source": "E_SCHEMA_ONE_OF",
          "camera_lock": "E_SCHEMA_ONE_OF", "weights_shape": "E_SCHEMA_SHAPE"}


def _code(etype: str) -> str:
    if etype in _CODES:
        return _CODES[etype]
    if etype.endswith("_type") or etype.endswith("_parsing") or etype in ("model_attributes_type", "dict_type"):
        return "E_SCHEMA_TYPE"
    if etype.startswith(("greater", "less", "too_short", "too_long", "finite", "string_too")):
        return "E_SCHEMA_RANGE"
    return "E_SCHEMA"


def _node(doc: Any, parts: list) -> Any:
    node = doc
    for p in parts:
        if isinstance(node, Mapping) and p in node:
            node = node[p]
        elif isinstance(node, list) and isinstance(p, int) and 0 <= p < len(node):
            node = node[p]
        else:
            return None
    return node


def unknown_key_fix(container: Any, key: str, path: str, target: str, target_path: str,
                    *, trusted: bool = True) -> tuple[list[dict], bool, str]:
    """(fix, auto_fixable, note) for an unknown member ``key`` whose closest allowed name is ``target``.

    RFC 6902 ``move`` *replaces* an existing target, so it is only proposed when ``target`` is absent
    from ``container``. When it is present the stray key is removed instead and nothing is
    auto-fixable (which value the author meant cannot be known). ``trusted=False`` (the document is not
    the kind this check is for) never marks a fix auto-fixable.
    """
    if isinstance(container, Mapping) and target in container:
        return ([{"op": "remove", "path": path}], False,
                f"; {target!r} is already set, so the fix removes {key!r} (review which value you meant)")
    return [{"op": "move", "from": path, "path": target_path}], trusted, ""


def _ref_context(doc: Any) -> tuple[list, list]:
    lines = doc.get("lines") if isinstance(doc, Mapping) else None
    markers = doc.get("markers") if isinstance(doc, Mapping) else None
    line_ids = [ln.get("id") for ln in lines if isinstance(ln, Mapping)] if isinstance(lines, list) else []
    marker_ids = list(markers) if isinstance(markers, Mapping) else []
    return line_ids, marker_ids


def time_ref_issue(path: str, ref: Any, err: "_tr.TimeRefError", doc: Any) -> dict:
    """An E_TIME_REF* issue for ``ref`` at ``path``, with whole-ref fixes computed in the scene's context."""
    out = err.issue(path) | {"source": SOURCE, "got": ref}
    if isinstance(ref, str) and err.code == "E_TIME_REF":
        sug = _tr.suggest_ref(ref, *_ref_context(doc))
        if sug:
            out["did_you_mean"] = sug[:3]
            out["fix"] = [{"op": "replace", "path": path, "value": sug[0]}]
            out["auto_fixable"] = bool(err.auto) and err.fix_value == sug[0] and len(sug) == 1
    return out


def schema_issues(doc: Any, model=Scene) -> list[dict]:
    """Validate ``doc`` against ``model``; every pydantic error becomes one Issue dict."""
    try:
        model.model_validate(doc)
        return []
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
    is_scene = isinstance(doc, Mapping) and doc.get("schema") == "starforge.scene/1"
    out, seen = [], set()
    for e in errors:
        etype = e["type"]
        parts = _doc_path(doc, tuple(e["loc"]), etype == "missing")
        path = pointer(parts)
        if (etype, path) in seen:
            continue
        seen.add((etype, path))
        code = _code(etype)
        msg = e["msg"]
        got = e.get("input") if etype != "missing" else None
        if isinstance(got, (dict, list)) and len(str(got)) > 200:
            got = None
        dym, fix, auto = None, None, False
        if etype == "extra_forbidden" and parts and model is Scene:
            parent = _schema_at(parts[:-1]) or {}
            allowed = sorted(parent.get("properties", {}))
            dym = difflib.get_close_matches(str(parts[-1]), allowed, n=3, cutoff=0.6)
            msg = f"unknown field {parts[-1]!r}" + (f"; allowed: {', '.join(allowed)}" if allowed else "")
            got = parts[-1]
            if dym:
                fix, auto, note = unknown_key_fix(_node(doc, parts[:-1]), str(parts[-1]), path, dym[0],
                                                  pointer(parts[:-1] + [dym[0]]), trusted=is_scene)
                auto = auto and len(dym) == 1
                msg += note
        elif etype == "time_ref":
            ref = _node(doc, parts) if parts else got
            err = _tr.TimeRefError(msg, got=ref)
            try:
                _tr.parse(ref)
            except _tr.TimeRefError as te:
                err = te
            iss = time_ref_issue(path, ref, err, doc)
            out.append(iss)
            continue
        elif etype == "actor_format" and isinstance(got, str):
            cast = doc.get("cast") if isinstance(doc, Mapping) else None
            cast_ids = [c.get("id") for c in cast if isinstance(c, Mapping)] if isinstance(cast, list) else []
            dym = difflib.get_close_matches(got, list(ACTOR_GROUPS) + [c for c in cast_ids if isinstance(c, str)],
                                            n=3, cutoff=0.6)
            if dym:
                fix = [{"op": "replace", "path": path, "value": dym[0]}]
                auto = len(dym) == 1
        elif etype == "literal_error":
            expected = [x.strip().strip("'\"") for x in str(e.get("ctx", {}).get("expected", "")).replace(" or ", ",").split(",")]
            expected = [x for x in expected if x]
            if isinstance(got, str) and expected:
                dym = difflib.get_close_matches(got, expected, n=3, cutoff=0.5)
                if dym:
                    fix = [{"op": "replace", "path": path, "value": dym[0]}]
                    auto = len(dym) == 1
        elif etype == "missing":
            msg = f"required field {parts[-1]!r} is missing" if parts else msg
            if parts == ["schema"] and model is Scene:
                fix = [{"op": "add", "path": "/schema", "value": "starforge.scene/1"}]
        out.append(_issue(code, path, msg, got=got, did_you_mean=dym, fix=fix, auto_fixable=auto))
    return out


def consistency_issues(doc: Mapping) -> list[dict]:
    """Cross-reference checks on a schema-valid scene dict (ids, speakers, actors, time refs)."""
    out: list[dict] = []
    cast_ids = [c.get("id") for c in doc.get("cast", [])]
    line_ids = [ln.get("id") for ln in doc.get("lines", [])]
    prop_ids = [p.get("id") for p in doc.get("props", [])]
    markers = doc.get("markers", {}) or {}
    for kind, ids in (("cast", cast_ids), ("lines", line_ids), ("props", prop_ids)):
        seen: dict = {}
        for i, x in enumerate(ids):
            if x in seen:
                out.append(_issue("E_DUPLICATE_ID", f"/{kind}/{i}/id", f"duplicate {kind} id {x!r} "
                                  f"(first at /{kind}/{seen[x]})", got=x))
            seen.setdefault(x, i)
    for i, ln in enumerate(doc.get("lines", [])):
        if ln.get("speaker") not in cast_ids:
            sp = ln.get("speaker")
            dym = difflib.get_close_matches(str(sp), cast_ids, n=3)
            out.append(_issue("E_UNKNOWN_SPEAKER", f"/lines/{i}/speaker", f"speaker {sp!r} is not in cast "
                              f"{cast_ids}", got=sp, did_you_mean=dym,
                              fix=[{"op": "replace", "path": f"/lines/{i}/speaker", "value": dym[0]}] if dym else None,
                              auto_fixable=len(dym) == 1))
        if ln.get("interrupts") is not None and ln["interrupts"] not in line_ids:
            out.append(_issue("E_UNKNOWN_LINE", f"/lines/{i}/interrupts", f"unknown line {ln['interrupts']!r}",
                              got=ln["interrupts"], did_you_mean=difflib.get_close_matches(ln["interrupts"], line_ids, n=3)))
    tracks = doc.get("tracks", {}) or {}
    for name in ("gestures", "expressions", "gaze", "motion"):
        for i, ent in enumerate(tracks.get(name, []) or []):
            a = ent.get("actor")
            if a not in cast_ids and a not in ACTOR_GROUPS:
                if isinstance(a, str) and not _tr.ID_RE.match(a):
                    continue  # malformed actor: schema_issues already reports E_SCHEMA_ID with a fix
                dym = difflib.get_close_matches(str(a), cast_ids + list(ACTOR_GROUPS), n=3)
                p = f"/tracks/{name}/{i}/actor"
                out.append(_issue("E_UNKNOWN_ACTOR", p, f"actor {a!r} is not in cast {cast_ids}", got=a,
                                  did_you_mean=dym, fix=[{"op": "replace", "path": p, "value": dym[0]}] if dym else None,
                                  auto_fixable=len(dym) == 1))
    for i, ent in enumerate(tracks.get("props", []) or []):
        if ent.get("prop") not in prop_ids:
            dym = difflib.get_close_matches(str(ent.get("prop")), prop_ids, n=3)
            p = f"/tracks/props/{i}/prop"
            if dym:
                fix = [{"op": "replace", "path": p, "value": dym[0]}]
            elif isinstance(doc.get("props"), list):
                fix = [{"op": "add", "path": "/props/-", "value": {"id": ent.get("prop")}}]
            else:
                fix = [{"op": "add", "path": "/props", "value": [{"id": ent.get("prop")}]}]
            out.append(_issue("W_UNDECLARED_PROP", p, f"prop {ent.get('prop')!r} is not declared in /props "
                              f"(declared: {prop_ids}); declare it so the renderer can place it", severity="warning",
                              got=ent.get("prop"), did_you_mean=dym or None, fix=fix))
    targets = set(cast_ids) | set(prop_ids) | {"camera"}
    for name in ("gaze", "gestures"):
        for i, ent in enumerate(tracks.get(name, []) or []):
            t = ent.get("target")
            if isinstance(t, str) and t not in targets:
                p = f"/tracks/{name}/{i}/target"
                dym = difflib.get_close_matches(t, sorted(targets), n=3)
                out.append(_issue("W_UNKNOWN_TARGET", p, f"target {t!r} is not a cast id, a declared prop or "
                                  "'camera'; it must be a named set target", severity="warning", got=t,
                                  did_you_mean=dym or None,
                                  fix=[{"op": "replace", "path": p, "value": dym[0]}] if dym else None))
    table = {lid: {"start": 0.0, "end": 0.0, "words": []} for lid in line_ids}
    valid_lines = [x for x in line_ids if isinstance(x, str) and _tr.ID_RE.match(x)]
    for path, ref in _tr.iter_time_refs(doc):
        try:
            r = _tr.parse(ref)
        except _tr.TimeRefError as e:
            out.append(time_ref_issue(path, ref, e, doc))
            continue
        if r.kind == "line" and r.line not in table:
            out.append(_unknown_line_issue(path, ref, r, valid_lines, list(markers)))
        elif r.kind == "marker":
            try:
                _tr.resolve(r, table, markers)
            except _tr.TimeRefError as e:
                if e.code != "E_TIME_REF_UNRESOLVED" or r.marker not in markers:
                    out.append(_unknown_marker_issue(path, ref, r, e, list(markers)))
    return out


def _unknown_line_issue(path: str, ref: Any, r: "_tr.Ref", line_ids: list, marker_ids: list) -> dict:
    from starforge.validate.issues import suggest  # lazy: keeps spec importable on its own
    dym = suggest(r.line, line_ids, cutoff=0.5)
    fix, msg_extra = None, ""
    if isinstance(ref, Mapping):
        if dym:
            fix = [{"op": "replace", "path": path + "/cue", "value": dym[0]}]
    elif dym:
        try:
            fix = [{"op": "replace", "path": path, "value": dataclasses.replace(r, line=dym[0]).text()}]
        except _tr.TimeRefError:
            fix = None
    if not dym and r.edge and r.line in marker_ids:
        msg_extra = f"; {r.line!r} is a marker: use 'marker:{r.line}'"
        fix = [{"op": "replace", "path": path, "value": f"marker:{r.line}"}]
    return _issue("E_UNKNOWN_LINE", path, f"time ref {ref!r} names unknown line {r.line!r}; lines: {line_ids}"
                  + msg_extra, got=ref, did_you_mean=dym or None, fix=fix,
                  auto_fixable=bool(fix) and bool(dym) and dym[0].lower() == r.line.lower())


def _unknown_marker_issue(path: str, ref: Any, r: "_tr.Ref", e: "_tr.TimeRefError", marker_ids: list) -> dict:
    iss = e.issue(path) | {"source": SOURCE, "got": ref}
    if e.code == "E_TIME_REF_UNRESOLVED" and e.did_you_mean:
        new = _tr.Ref("marker", marker=e.did_you_mean[0], offset=r.offset)
        if isinstance(ref, Mapping):
            iss["fix"] = [{"op": "replace", "path": path + "/marker", "value": new.marker}]
        else:
            iss["fix"] = [{"op": "replace", "path": path, "value": new.text()}]
        iss["auto_fixable"] = False
        iss["message"] = f"{e.message}; markers: {sorted(marker_ids)}"
    return iss


def check(doc: Any) -> list[dict]:
    """Schema issues; when there are none, consistency issues as well."""
    issues = schema_issues(doc)
    if issues:
        return issues
    return consistency_issues(doc)
