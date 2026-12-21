"""Rules of the performance planner: the defaults, overrides, their check and the density setting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

RULES_PATH = Path(__file__).with_name("performance_rules.json")
RULES_SCHEMA = "starforge.performance_rules/1"
RULES_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "performance_rules.schema.json"
SOURCE = "starforge.plan.performance"
CAPS = "starforge://capabilities#/"
TRACKS = ("gestures", "gaze", "expressions")


class PlanError(ValueError):
    """A caller mistake that stops planning (bad argument, unreadable rules). ``issue`` is an Issue dict."""

    def __init__(self, code: str, message: str, path: str = "", **kw):
        super().__init__(message)
        self.code = code
        self.issue = _issue(code, path, message, **kw)


def _issue(code: str, path: str, message: str, **kw) -> dict:
    sev = {"E": "error", "W": "warning", "I": "info"}[code[0]]
    out = {"code": code, "severity": sev, "path": path, "message": message}
    for k in ("got", "allowed_ref", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = bool(kw.get("auto_fixable") and out.get("fix"))
    out["source"] = SOURCE
    return out


# ------------------------------------------------------------------------------------------- rules
def _deep_merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_rules(overrides: Mapping | None = None) -> dict:
    """``performance_rules.json`` deep-merged with ``overrides`` (same shape). Raises :class:`PlanError`."""
    try:
        rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlanError("E_PLAN_RULES_INVALID", f"cannot read {RULES_PATH.name}: {e}") from None
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise PlanError("E_PLAN_RULES_INVALID", "rules overrides must be an object shaped like "
                            "performance_rules.json", "/rules", got=type(overrides).__name__)
        unknown = [k for k in overrides if k not in rules]
        if unknown:
            from starforge.validate.issues import suggest
            dym = suggest(unknown[0], list(rules), cutoff=0.5)
            raise PlanError("E_PLAN_RULES_INVALID", f"unknown rules section {unknown[0]!r}; sections: "
                            f"{sorted(k for k in rules if k not in ('schema', 'description'))}",
                            f"/rules/{unknown[0]}", got=unknown[0], did_you_mean=dym or None)
        defaults = rules
        rules = _deep_merge(rules, overrides)
        check_rules(rules, defaults)
    if rules.get("schema") != RULES_SCHEMA:
        raise PlanError("E_PLAN_RULES_INVALID", f"rules schema must be {RULES_SCHEMA!r}", "/rules/schema",
                        got=rules.get("schema"))
    return rules


def _ptr_get(doc: Any, parts: list) -> tuple[bool, Any]:
    node = doc
    for k in parts:
        if isinstance(node, Mapping) and k in node:
            node = node[k]
        elif isinstance(node, list) and isinstance(k, int) and 0 <= k < len(node):
            node = node[k]
        else:
            return False, None
    return True, node


def _esc(k: Any) -> str:
    return str(k).replace("~", "~0").replace("/", "~1")


def check_rules(rules: Mapping, defaults: Mapping | None = None) -> None:
    """Raise :class:`PlanError` ``E_PLAN_RULES_INVALID`` (pointer under ``/rules``) when merged rules break
    ``starforge/schemas/performance_rules.schema.json`` (types and ranges) or a range is reversed. The
    fix puts the default value back (or removes an unknown key)."""
    import jsonschema
    schema = json.loads(RULES_SCHEMA_PATH.read_text(encoding="utf-8"))
    errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(dict(rules)),
                  key=lambda e: (len(e.absolute_path), list(map(str, e.absolute_path))))
    problems = []
    for e in errs:
        parts = list(e.absolute_path)
        if e.validator == "additionalProperties":   # name the unknown key itself
            extra = [k for k in (e.instance or {}) if k not in (e.schema.get("properties") or {})]
            if extra:
                parts = parts + [extra[0]]
        sub = e.schema.get("type") or e.schema.get("enum") or e.schema.get("const")
        expected = (f"expected {sub}" if sub else "") + "".join(
            f", {k} {e.schema[k]}" for k in ("minimum", "exclusiveMinimum", "maximum") if k in e.schema)
        problems.append((parts, f"{e.message}" + (f" ({expected.lstrip(', ')})" if expected else "")))
    for sec, key in (("blinks", "interval_s"), ("blinks", "first_s")):
        ok, v = _ptr_get(rules, [sec, key])
        if ok and isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[0] > v[1]:
            problems.append(([sec, key], f"{sec}.{key} is [min, max] seconds; min {v[0]} > max {v[1]}"))
    ok_lo, lo = _ptr_get(rules, ["beats", "min_per_min"])
    ok_hi, hi = _ptr_get(rules, ["beats", "max_per_min"])
    if ok_lo and ok_hi and isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo > hi:
        problems.append((["beats", "min_per_min"], f"beats.min_per_min {lo} > beats.max_per_min {hi}"))
    if not problems:
        return
    parts, msg = problems[0]
    ptr = "/rules" + "".join("/" + _esc(k) for k in parts)
    has_default, default = _ptr_get(defaults, parts) if defaults is not None else (False, None)
    _found, got = _ptr_get(rules, parts)
    fix = ([{"op": "replace", "path": ptr, "value": default}] if has_default else
           [{"op": "remove", "path": ptr}] if _found else None)
    more = f" (+{len(problems) - 1} more problem(s))" if len(problems) > 1 else ""
    raise PlanError("E_PLAN_RULES_INVALID", f"rules {ptr[7:] or '/'}: {msg}{more}. The rules shape is "
                    "get_schema name=performance_rules; the fix restores the default", ptr,
                    got=got if isinstance(got, (str, int, float, bool)) or got is None else type(got).__name__,
                    fix=fix, allowed_ref="starforge://schema/performance_rules")


def resolve_density(density: Any, rules: Mapping) -> float:
    presets = {k: v for k, v in (rules.get("density_presets") or {}).items() if isinstance(v, (int, float))}
    if isinstance(density, str):
        if density in presets:
            return float(presets[density])
        try:
            density = float(density)
        except ValueError:
            from starforge.validate.issues import suggest
            dym = suggest(density, list(presets), cutoff=0.4)
            raise PlanError("E_BAD_ARGUMENT", f"density must be a number in (0, 3] or one of {sorted(presets)}",
                            "/density", got=density, did_you_mean=dym or None,
                            fix=[{"op": "replace", "path": "/density", "value": dym[0]}] if dym else None,
                            auto_fixable=len(dym) == 1) from None
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not 0 < density <= 3:
        raise PlanError("E_BAD_ARGUMENT", f"density must be a number in (0, 3] or one of {sorted(presets)}",
                        "/density", got=density, fix=[{"op": "replace", "path": "/density", "value": 1.0}])
    return float(density)
