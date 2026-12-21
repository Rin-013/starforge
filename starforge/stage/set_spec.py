"""Stage set specification (``starforge.stage_set/1``): validation, normalization and anchors.

Pure module (stdlib only). A set is data: typed, parametric modules (floor, cyclorama, led_wall, desk,
signage, ...) plus presenter marks, named screens, prop anchors and a camera zone. ``bpy_set.build_set``
turns a normalized spec into Blender geometry; everything else (framing, lighting, performance) reads
``set_anchors(spec)`` and never touches geometry.

World conventions (CONTRACT.md): Z up, metres, floor z=0, cameras on +Y, back wall at -Y, presenters
face +Y. Module ``rotation_deg`` is a Blender XYZ Euler in degrees (a bare number means yaw about Z).
Unless a type says otherwise a module's origin is its bottom centre on the floor and its "front" is
local +Y.

    spec = load_set("shows/<show>/stage/set.json", root=project_root)   # raises SetSpecError
    anchors = set_anchors(spec)
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

from .set_vocab import (
    _ALL_TYPES, COMMON_KEYS, COMMON_MATERIAL_KEYS, DEFAULT_ZONE, MATERIAL_PRESETS, MIN_MARK_SPACING, MODULE_TYPES, P,
    PRACTICAL_TYPES, SCHEMA, SCREEN_PARAMS, SCREEN_TYPES, SEATS, SOURCE, TOP_KEYS, TYPE_ALIASES)


class SetSpecError(ValueError):
    """Raised by ``load_set`` with every error found. ``issues`` are starforge.issue/1 dicts."""

    def __init__(self, issues: list[dict]):
        self.issues = issues
        errs = [i for i in issues if i["severity"] == "error"]
        first = errs[0] if errs else (issues[0] if issues else {"path": "", "message": "invalid set"})
        more = f" (+{len(errs) - 1} more)" if len(errs) > 1 else ""
        super().__init__(f"{first['path'] or '/'}: {first['message']}{more}")


# ----------------------------------------------------------------------------------- helpers
def _issue(code: str, path: str, message: str, *, got: Any = None, did_you_mean: list | None = None,
           fix: list | None = None, has_got: bool = False) -> dict:
    sev = {"E": "error", "W": "warning", "I": "info"}[code[0]]
    out = {"code": code, "severity": sev, "path": path, "message": message}
    if got is not None or has_got:
        out["got"] = got
    if did_you_mean:
        out["did_you_mean"] = list(did_you_mean)
        if fix is None:
            fix = [{"op": "replace", "path": path, "value": did_you_mean[0]}]
    if fix:
        out["fix"] = fix
    out["auto_fixable"] = bool(fix) and bool(did_you_mean) and len(did_you_mean) == 1
    out["source"] = SOURCE
    return out


def _suggest(got: Any, options, n: int = 3, cutoff: float = .55) -> list[str]:
    opts = [o for o in dict.fromkeys(options) if isinstance(o, str)]
    low = {o.lower(): o for o in opts}
    return [low[h] for h in difflib.get_close_matches(str(got).lower(), list(low), n=n, cutoff=cutoff)]


def _esc(key: str) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _vec(v, n: int) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == n and all(_num(x) for x in v)


def kelvin_to_rgb(k: float) -> list[float]:
    """Approximate black-body colour (Tanner Helland fit), normalised so max channel = 1, linear-ish."""
    t = max(1000.0, min(40000.0, float(k))) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    srgb = [max(0.0, min(255.0, c)) / 255.0 for c in (r, g, b)]
    lin = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in srgb]
    m = max(lin) or 1.0
    return [round(c / m, 5) for c in lin]


def _color(v) -> list[float] | None:
    if isinstance(v, dict) and set(v) == {"kelvin"} and _num(v["kelvin"]):
        return kelvin_to_rgb(v["kelvin"])
    if _vec(v, 3) and all(x >= 0 for x in v):
        return [float(x) for x in v]
    if _vec(v, 4) and all(x >= 0 for x in v):
        return [float(x) for x in v[:3]]
    return None


def _png_size(path: Path) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", head[16:24])
    except OSError:
        pass
    return None


def project_root() -> Path:
    from starforge.project import ROOT
    return ROOT


# ------------------------------------------------------------------------------------ geometry
def rotation_matrix(rot_deg) -> list[list[float]]:
    """Blender XYZ Euler (degrees) -> 3x3 rotation matrix R = Rz @ Ry @ Rx."""
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx]]


def _mul(m, v):
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


def to_world(module: dict, local) -> list[float]:
    """A module-local point in world space."""
    r = _mul(rotation_matrix(module["rotation_deg"]), local)
    return [round(module["position"][i] + r[i], 6) for i in range(3)]


def dir_to_world(module: dict, local) -> list[float]:
    r = _mul(rotation_matrix(module["rotation_deg"]), local)
    n = math.sqrt(sum(c * c for c in r)) or 1.0
    return [round(c / n, 6) for c in r]


def _to_local_xy(module: dict, p) -> tuple[float, float]:
    """World point -> module-local XY, using the yaw only (footprint tests)."""
    yaw = math.radians(module["rotation_deg"][2])
    dx, dy = p[0] - module["position"][0], p[1] - module["position"][1]
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def screen_geometry(module: dict) -> dict:
    """centre/size/normal of a screen-capable module (world)."""
    p, t = module["params"], module["type"]
    w, h = p["size"]
    if t == "led_wall":
        local = [0.0, 0.0, h / 2]
    elif t == "logo_plane":
        local = [0.0, 0.0, 0.0]
        h = h or w
    else:
        local = [0.0, 0.0, 0.0]
    return {"module": module["id"], "center": to_world(module, local), "size": [float(w), float(h)],
            "normal": dir_to_world(module, [0.0, 1.0, 0.0])}


def desk_geometry(module: dict) -> dict:
    p = module["params"]
    top = module["position"][2] + p["height"]
    front = to_world(module, [0.0, p["depth"] / 2, 0.0])
    back = to_world(module, [0.0, -p["depth"] / 2, 0.0])
    out = {"module": module["id"], "top_z": round(top, 6), "front_y": front[1], "back_y": back[1],
           "center": to_world(module, [0.0, 0.0, p["height"]]), "depth": p["depth"],
           "normal": dir_to_world(module, [0.0, 1.0, 0.0])}
    if module["type"] == "desk" and p["shape"] == "curved" and p["radius"]:
        r = p["radius"]
        out["arc"] = {"center": to_world(module, [0.0, r, 0.0]), "radius_front": abs(r) - p["depth"] / 2,
                      "radius_back": abs(r) + p["depth"] / 2, "arc_deg": p["arc_deg"],
                      "concave_toward_camera": r > 0}
        out["width"] = round(2 * abs(r) * math.sin(math.radians(p["arc_deg"] / 2)), 4)
    else:
        out["width"] = p["width"]
    return out


def _footprint_hit(module: dict, pt) -> bool:
    """Is the world XY point inside a desk/bench/riser footprint?"""
    p, t = module["params"], module["type"]
    x, y = _to_local_xy(module, pt)
    if t == "riser":
        if p["shape"] == "round":
            return math.hypot(x, y) <= p["radius"]
        return abs(x) <= p["size"][0] / 2 and abs(y) <= p["size"][1] / 2
    if t == "bench" or (t == "desk" and p["shape"] == "straight"):
        return abs(x) <= p["width"] / 2 and abs(y) <= p["depth"] / 2
    if t == "desk":
        r = p["radius"]
        d = math.hypot(x, y - r)
        ang = math.degrees(math.atan2(x, -(y - r) if r > 0 else (y - r)))
        return abs(d - abs(r)) <= p["depth"] / 2 and abs(ang) <= p["arc_deg"] / 2
    return False


# ---------------------------------------------------------------------------------- validation
def _check_param(name: str, spec: P, v, path: str, issues: list) -> Any:
    k = spec.kind
    bad = None
    if k == "num":
        bad = None if _num(v) else "a number"
    elif k == "int":
        bad = None if isinstance(v, int) and not isinstance(v, bool) else "an integer"
    elif k == "bool":
        bad = None if isinstance(v, bool) else "true or false"
    elif k == "str":
        bad = None if isinstance(v, str) else "a string"
    elif k == "vec2":
        bad = None if _vec(v, 2) else "[a, b] numbers"
    elif k == "vec3":
        bad = None if _vec(v, 3) else "[x, y, z] numbers"
    elif k == "color":
        c = _color(v)
        if c is None:
            bad = "[r, g, b] (linear, >= 0) or {\"kelvin\": K}"
        else:
            return c
    elif k == "colors":
        cs = [_color(c) for c in v] if isinstance(v, list) and v else [None]
        if any(c is None for c in cs):
            bad = "a non-empty list of colours"
        else:
            return cs
    elif k == "enum":
        if v not in spec.choices:
            issues.append(_issue("E_SET_BAD_VALUE", path, f"{name} must be one of {list(spec.choices)}", got=v,
                                 did_you_mean=_suggest(v, spec.choices)))
            return spec.default
        return v
    elif k == "path":
        bad = None if v is None or isinstance(v, str) else "a project-relative path"
    elif k == "points":
        bad = None if v is None or (isinstance(v, list) and len(v) >= 2 and all(_vec(q, 3) for q in v)) \
            else "a list of 2+ [x,y,z] points"
    elif k == "list":
        bad = None if isinstance(v, list) else "a list"
    if bad:
        issues.append(_issue("E_SET_BAD_VALUE", path, f"{name} must be {bad}", got=v, has_got=True))
        return copy.deepcopy(spec.default)
    return copy.deepcopy(v)


def _check_path(v: str, path: str, root: Path | None, issues: list) -> None:
    if not isinstance(v, str) or not v:
        return
    pp = Path(v)
    if pp.is_absolute() or v.startswith(("/", "\\")) or ".." in pp.parts or re.match(r"^[A-Za-z]:", v):
        issues.append(_issue("E_SET_BAD_PATH", path, "image paths must be project-relative, inside the project", got=v))
        return
    if root is not None and not (Path(root) / v).is_file():
        issues.append(_issue("W_SET_IMAGE_MISSING", path, f"image {v!r} does not exist under the project root", got=v))


def _norm_position(v, path: str, issues: list, n_ok=(2, 3)) -> list[float]:
    if _vec(v, 3):
        return [float(x) for x in v]
    if 2 in n_ok and _vec(v, 2):
        return [float(v[0]), float(v[1]), 0.0]
    issues.append(_issue("E_SET_BAD_VALUE", path, "position must be [x, y, z] metres", got=v, has_got=True))
    return [0.0, 0.0, 0.0]


def _norm_rotation(v, path: str, issues: list) -> list[float]:
    if v is None:
        return [0.0, 0.0, 0.0]
    if _num(v):
        return [0.0, 0.0, float(v)]
    if _vec(v, 3):
        return [float(x) for x in v]
    issues.append(_issue("E_SET_BAD_VALUE", path, "rotation_deg must be [rx, ry, rz] degrees or a yaw number",
                         got=v, has_got=True))
    return [0.0, 0.0, 0.0]


def _norm_materials(raw, issues: list, root) -> dict:
    out = {}
    if raw is None:
        return out
    if not isinstance(raw, dict):
        issues.append(_issue("E_SET_BAD_VALUE", "/materials", "materials must be an object {name: {preset,...}}"))
        return out
    for name, m in raw.items():
        path = f"/materials/{_esc(name)}"
        if not isinstance(m, dict):
            issues.append(_issue("E_SET_BAD_VALUE", path, "a material is {preset, ...overrides}", got=m, has_got=True))
            continue
        preset = m.get("preset")
        if preset not in MATERIAL_PRESETS:
            issues.append(_issue("E_SET_UNKNOWN_MATERIAL", path + "/preset",
                                 f"unknown material preset {preset!r}; presets: {sorted(MATERIAL_PRESETS)}",
                                 got=preset, did_you_mean=_suggest(preset, MATERIAL_PRESETS)))
            continue
        res = {"preset": preset, **copy.deepcopy(MATERIAL_PRESETS[preset])}
        for k, v in m.items():
            if k in COMMON_MATERIAL_KEYS:
                continue
            kp = f"{path}/{_esc(k)}"
            allowed = set(MATERIAL_PRESETS[preset]) | {"image", "strength", "metallic", "emission", "coat",
                                                         "alpha", "color", "roughness"}
            if k not in allowed:
                issues.append(_issue("W_SET_UNKNOWN_PARAM", kp, f"{preset} material ignores {k!r}", got=k,
                                     did_you_mean=_suggest(k, allowed), fix=[{"op": "remove", "path": kp}]))
                continue
            if k in ("color", "color2", "emission"):
                c = _color(v)
                if c is None:
                    issues.append(_issue("E_SET_BAD_VALUE", kp, "colour must be [r,g,b] or {kelvin}", got=v, has_got=True))
                    continue
                v = c
            elif k == "image":
                _check_path(v, kp, root, issues)
            elif not _num(v):
                issues.append(_issue("E_SET_BAD_VALUE", kp, f"{k} must be a number", got=v, has_got=True))
                continue
            res[k] = v
        out[name] = res
    return out


def _resolve_type(t, path: str, issues: list):
    if t in MODULE_TYPES:
        return t, {}
    if t in TYPE_ALIASES:
        return TYPE_ALIASES[t]
    issues.append(_issue("E_SET_UNKNOWN_MODULE", path, f"unknown module type {t!r}; types: {_ALL_TYPES}", got=t,
                         did_you_mean=_suggest(t, _ALL_TYPES)))
    return None, {}


def _norm_module(i: int, raw, materials: dict, issues: list, root) -> dict | None:
    path = f"/modules/{i}"
    if not isinstance(raw, dict):
        issues.append(_issue("E_SET_BAD_VALUE", path, "a module must be an object", got=raw, has_got=True))
        return None
    t, alias_params = _resolve_type(raw.get("type"), path + "/type", issues)
    if t is None:
        return None
    table = MODULE_TYPES[t]
    mid = raw.get("id")
    if not isinstance(mid, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", mid):
        issues.append(_issue("E_SET_BAD_VALUE", path + "/id", "module id must be a non-empty identifier", got=mid,
                             has_got=True))
        mid = f"{t}_{i}"
    mod = {"type": t, "id": mid, "source_type": raw.get("type"),
           "position": _norm_position(raw.get("position", [0, 0, 0]), path + "/position", issues),
           "rotation_deg": _norm_rotation(raw.get("rotation_deg"), path + "/rotation_deg", issues),
           "visible": raw.get("visible", True) is not False, "tags": list(raw.get("tags", []) or [])}
    given = dict(raw.get("params") or {}) if isinstance(raw.get("params"), dict) else {}
    given.update({k: v for k, v in raw.items() if k not in COMMON_KEYS})
    params = {}
    for k, v in given.items():
        if k not in table["params"]:
            kp = f"{path}/{_esc(k)}" if k in raw else f"{path}/params/{_esc(k)}"
            issues.append(_issue("W_SET_UNKNOWN_PARAM", kp, f"{t} has no parameter {k!r}", got=k,
                                 did_you_mean=_suggest(k, list(table["params"]) + list(COMMON_KEYS)),
                                 fix=[{"op": "remove", "path": kp}]))
    for k, spec in table["params"].items():
        v = alias_params[k] if k in alias_params and k not in given else given.get(k, spec.default)
        kp = f"{path}/{_esc(k)}" if k in raw else f"{path}/params/{_esc(k)}"
        params[k] = _check_param(k, spec, v, kp, issues) if k in given or k in alias_params else _default(spec)
        if spec.kind == "path" and params[k] is not None:
            _check_path(params[k], kp, root, issues)
    mod["params"] = params
    # materials: defaults per part <- "material" (main part) <- "materials" {part: name}
    parts = dict(table["parts"])
    main = next(iter(parts))
    mats = raw.get("materials") or {}
    if raw.get("material") is not None:
        parts[main] = raw["material"]
    if not isinstance(mats, dict):
        issues.append(_issue("E_SET_BAD_VALUE", path + "/materials", "materials must be {part: material}", got=mats,
                             has_got=True))
        mats = {}
    for part, name in mats.items():
        if part not in parts:
            issues.append(_issue("W_SET_UNKNOWN_PARAM", f"{path}/materials/{_esc(part)}",
                                 f"{t} has no part {part!r}; parts: {list(parts)}", got=part,
                                 did_you_mean=_suggest(part, parts)))
            continue
        parts[part] = name
    known = set(materials) | set(MATERIAL_PRESETS)
    for part, name in parts.items():
        if name not in known:
            src = "/material" if part == main and raw.get("material") == name and part not in mats else f"/materials/{_esc(part)}"
            issues.append(_issue("E_SET_UNKNOWN_MATERIAL", path + src,
                                 f"material {name!r} is neither defined in /materials nor a preset", got=name,
                                 did_you_mean=_suggest(name, known)))
            parts[part] = table["parts"][part]
    mod["materials"] = parts
    if t == "logo_plane" and not params.get("image"):
        issues.append(_issue("E_SET_BAD_VALUE", path + "/image", "logo_plane needs an image"))
    if t == "logo_plane" and params["size"][1] == 0 and params.get("image") and root is not None:
        wh = _png_size(Path(root) / params["image"])
        if wh:
            params["size"] = [params["size"][0], round(params["size"][0] * wh[1] / wh[0], 4)]
    for k in ("size",):
        if k in params and isinstance(params[k], list) and any(x < 0 for x in params[k]):
            issues.append(_issue("E_SET_BAD_VALUE", f"{path}/{k}", "sizes must be >= 0", got=params[k]))
    return mod


def _default(spec: P):
    if spec.kind == "color":
        return _color(spec.default)
    if spec.kind == "colors":
        return [_color(c) for c in spec.default]
    return copy.deepcopy(spec.default)


def _norm_marks(raw, modules: list, issues: list) -> dict:
    if not isinstance(raw, dict) or not raw:
        issues.append(_issue("E_SET_NO_MARKS", "/marks", "a set needs at least one presenter mark "
                             "{name: {position, facing_deg, seat}}"))
        return {}
    out = {}
    for name, m in raw.items():
        path = f"/marks/{_esc(name)}"
        if not isinstance(m, dict):
            issues.append(_issue("E_SET_BAD_VALUE", path, "a mark is {position, facing_deg, seat}", got=m, has_got=True))
            continue
        pos = _norm_position(m.get("position"), path + "/position", issues)
        facing = m.get("facing_deg", 0.0)
        if not _num(facing):
            issues.append(_issue("E_SET_BAD_VALUE", path + "/facing_deg", "facing_deg must be a number", got=facing,
                                 has_got=True))
            facing = 0.0
        seat = m.get("seat", "stand")
        if seat not in SEATS:
            issues.append(_issue("E_SET_BAD_VALUE", path + "/seat", f"seat must be one of {list(SEATS)}", got=seat,
                                 did_you_mean=_suggest(seat, SEATS)))
            seat = "stand"
        for k in m:
            if k not in ("position", "facing_deg", "seat", "notes"):
                issues.append(_issue("W_SET_UNKNOWN_PARAM", f"{path}/{_esc(k)}", f"marks have no field {k!r}", got=k,
                                     did_you_mean=_suggest(k, ("position", "facing_deg", "seat"))))
        out[name] = {"position": pos, "facing_deg": float(facing), "seat": seat}
    names = list(out)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pa, pb = out[names[a]]["position"], out[names[b]]["position"]
            d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if d < MIN_MARK_SPACING:
                issues.append(_issue("E_SET_MARKS_OVERLAP", f"/marks/{_esc(names[b])}/position",
                                     f"marks {names[a]!r} and {names[b]!r} are {d:.2f} m apart (minimum "
                                     f"{MIN_MARK_SPACING} m)", got=out[names[b]]["position"]))
    for name, m in out.items():
        for mod in modules:
            if not mod["visible"] or mod["type"] not in ("desk", "bench", "riser"):
                continue
            hit = _footprint_hit(mod, m["position"])
            if hit and mod["type"] != "riser":
                issues.append(_issue("W_SET_MARK_BLOCKED", f"/marks/{_esc(name)}/position",
                                     f"mark {name!r} stands inside {mod['type']} {mod['id']!r}", got=m["position"]))
            if mod["type"] == "riser":
                top = round(mod["position"][2] + mod["params"]["height"], 4)
                if hit and abs(m["position"][2] - top) > .02:
                    p = f"/marks/{_esc(name)}/position/2"
                    issues.append(_issue("W_SET_MARK_HEIGHT", p, f"mark {name!r} is on riser {mod['id']!r} whose top is "
                                         f"z={top}", got=m["position"][2],
                                         fix=[{"op": "replace", "path": p, "value": top}]))
    return out


def load_set(path_or_dict, *, root=None) -> dict:
    """Validate and normalize a set (a dict, or a path to set JSON). Raises ``SetSpecError`` when any error
    Issue is found; warnings are kept in ``spec["issues"]``."""
    root = Path(root) if root is not None else None
    source = None
    if isinstance(path_or_dict, (str, Path)):
        p = Path(path_or_dict)
        if not p.is_absolute():
            p = (root or project_root()) / p
        source = str(path_or_dict)
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SetSpecError([_issue("E_SET_FILE", "", f"set file not found: {path_or_dict}", got=str(path_or_dict))])
        except (OSError, ValueError) as exc:
            raise SetSpecError([_issue("E_SET_FILE", "", f"cannot read set JSON: {exc}", got=str(path_or_dict))])
        if root is None:
            root = project_root()
    elif isinstance(path_or_dict, dict):
        raw = path_or_dict
    else:
        raise SetSpecError([_issue("E_SET_BAD_VALUE", "", "load_set takes a dict or a path")])
    if raw.get("_normalized") == SCHEMA:
        return raw
    issues: list[dict] = []
    if raw.get("schema") != SCHEMA:
        issues.append(_issue("E_SET_SCHEMA", "/schema", f"schema must be {SCHEMA!r}", got=raw.get("schema"),
                             has_got=True, did_you_mean=[SCHEMA]))
    for k in raw:
        if k not in TOP_KEYS and not k.startswith("_"):
            issues.append(_issue("W_SET_UNKNOWN_PARAM", f"/{_esc(k)}", f"unknown set field {k!r}", got=k,
                                 did_you_mean=_suggest(k, TOP_KEYS), fix=[{"op": "remove", "path": f"/{_esc(k)}"}]))
    sid = raw.get("id")
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", sid or ""):
        issues.append(_issue("E_SET_BAD_VALUE", "/id", "set id must be an identifier", got=sid, has_got=True))
        sid = "set"
    materials = _norm_materials(raw.get("materials"), issues, root)
    modules, seen = [], {}
    raw_mods = raw.get("modules")
    if not isinstance(raw_mods, list):
        issues.append(_issue("E_SET_BAD_VALUE", "/modules", "modules must be a list"))
        raw_mods = []
    for i, m in enumerate(raw_mods):
        mod = _norm_module(i, m, materials, issues, root)
        if mod is None:
            continue
        if mod["id"] in seen:
            issues.append(_issue("E_SET_DUPLICATE_ID", f"/modules/{i}/id",
                                 f"module id {mod['id']!r} is already used by /modules/{seen[mod['id']]}", got=mod["id"]))
            continue
        seen[mod["id"]] = i
        modules.append(mod)
    by_id = {m["id"]: m for m in modules}
    marks = _norm_marks(raw.get("marks"), modules, issues)
    screens = {}
    raw_screens = raw.get("screens") or {}
    if not isinstance(raw_screens, dict):
        issues.append(_issue("E_SET_BAD_VALUE", "/screens", "screens must be {name: {module, ...}}"))
        raw_screens = {}
    screen_ids = [m["id"] for m in modules if m["type"] in SCREEN_TYPES]
    for name, s in raw_screens.items():
        path = f"/screens/{_esc(name)}"
        if isinstance(s, str):
            s = {"module": s}
        if not isinstance(s, dict):
            issues.append(_issue("E_SET_BAD_VALUE", path, "a screen is {module, ...}", got=s, has_got=True))
            continue
        mid = s.get("module")
        if mid not in by_id or by_id[mid]["type"] not in SCREEN_TYPES:
            issues.append(_issue("E_SET_UNKNOWN_SCREEN_MODULE", path + "/module",
                                 f"screen {name!r} must name a {'/'.join(SCREEN_TYPES)} module", got=mid, has_got=True,
                                 did_you_mean=_suggest(mid, screen_ids)))
            continue
        entry = {"module": mid, "primary": bool(s.get("primary", False))}
        for k, v in s.items():
            if k in ("module", "primary", "notes"):
                continue
            if k not in SCREEN_PARAMS:
                issues.append(_issue("W_SET_UNKNOWN_PARAM", f"{path}/{_esc(k)}", f"screens have no field {k!r}", got=k,
                                     did_you_mean=_suggest(k, list(SCREEN_PARAMS) + ["module", "primary"])))
                continue
            entry[k] = _check_param(k, SCREEN_PARAMS[k], v, f"{path}/{_esc(k)}", issues)
            if k == "image":
                _check_path(v, f"{path}/image", root, issues)
        screens[name] = entry
    if screens and not any(s["primary"] for s in screens.values()):
        next(iter(screens.values()))["primary"] = True
    practicals = raw.get("practicals")
    if practicals is None:
        practicals = [m["id"] for m in modules if m["type"] in PRACTICAL_TYPES and m["visible"]]
    elif not isinstance(practicals, list):
        issues.append(_issue("E_SET_BAD_VALUE", "/practicals", "practicals must be a list of module ids"))
        practicals = []
    else:
        for j, mid in enumerate(practicals):
            if mid not in by_id:
                issues.append(_issue("E_SET_BAD_VALUE", f"/practicals/{j}", f"no module {mid!r}", got=mid,
                                     did_you_mean=_suggest(mid, by_id)))
        practicals = [mid for mid in practicals if mid in by_id]
    zone = raw.get("camera_zone", DEFAULT_ZONE)
    if not (isinstance(zone, dict) and _vec(zone.get("min"), 3) and _vec(zone.get("max"), 3)
            and all(zone["min"][i] < zone["max"][i] for i in range(3))):
        issues.append(_issue("E_SET_BAD_VALUE", "/camera_zone", "camera_zone must be {min:[x,y,z], max:[x,y,z]} with "
                             "min < max", got=zone, has_got=True))
        zone = DEFAULT_ZONE
    zone = {"min": [float(x) for x in zone["min"]], "max": [float(x) for x in zone["max"]]}
    if zone["max"][1] <= 0:
        issues.append(_issue("W_SET_CAMERA_ZONE", "/camera_zone", "the camera zone should reach the audience side "
                             "(+Y) of the line of action"))
    anchors = {}
    for name, a in (raw.get("anchors") or {}).items():
        path = f"/anchors/{_esc(name)}"
        if isinstance(a, list):
            a = {"position": a}
        if not isinstance(a, dict):
            issues.append(_issue("E_SET_BAD_VALUE", path, "an anchor is {position, surface?}", got=a, has_got=True))
            continue
        ent = {"position": _norm_position(a.get("position"), path + "/position", issues)}
        if a.get("surface") is not None:
            if a["surface"] not in by_id:
                issues.append(_issue("E_SET_BAD_VALUE", path + "/surface", f"no module {a['surface']!r}",
                                     got=a["surface"], did_you_mean=_suggest(a["surface"], by_id)))
            ent["surface"] = a["surface"]
        anchors[name] = ent
    look = {}
    for name, v in (raw.get("look_targets") or {}).items():
        look[name] = _norm_position(v, f"/look_targets/{_esc(name)}", issues, n_ok=(3,))
    cam_main = raw.get("camera_main")
    if cam_main is not None:
        cam_main = _norm_position(cam_main, "/camera_main", issues, n_ok=(3,))
    preset = raw.get("lighting_preset", "broadcast_neutral")
    if not isinstance(preset, str):
        issues.append(_issue("E_SET_BAD_VALUE", "/lighting_preset", "lighting_preset must be a string", got=preset,
                             has_got=True))
        preset = "broadcast_neutral"
    if any(i["severity"] == "error" for i in issues):
        raise SetSpecError(issues)
    return {"_normalized": SCHEMA, "schema": SCHEMA, "id": sid, "title": raw.get("title") or sid,
            "description": raw.get("description", ""), "source": source, "modules": modules, "marks": marks,
            "screens": screens, "practicals": practicals, "camera_zone": zone, "camera_main": cam_main,
            "lighting_preset": preset, "materials": materials, "anchors": anchors, "look_targets": look,
            "issues": issues}


def validate_set(path_or_dict, *, root=None) -> list[dict]:
    """All Issues (errors and warnings) without raising."""
    try:
        return load_set(path_or_dict, root=root)["issues"]
    except SetSpecError as exc:
        return exc.issues


# -------------------------------------------------------------------------------------- anchors
def _practical_info(mod: dict) -> dict:
    p, t = mod["params"], mod["type"]
    if t == "pendant":
        pos = to_world(mod, [0.0, 0.0, -p["drop"] - p["shade_size"] * .45])
        kind, size, direction = "POINT", p["shade_size"] * .3, [0.0, 0.0, -1.0]
    elif t == "light_panel":
        pos = to_world(mod, [0.0, 0.0, 0.0])
        kind, size, direction = "AREA", list(p["size"]), dir_to_world(mod, [0.0, 1.0, 0.0])
    else:
        pts = p["points"] or [[0.0, 0.0, 0.0], [p["length"], 0.0, 0.0]]
        mid = [sum(q[i] for q in pts) / len(pts) for i in range(3)]
        pos = to_world(mod, mid)
        length = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        axis = {"y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0], "-z": [0.0, 0.0, -1.0], "-y": [0.0, -1.0, 0.0]}[p["facing"]]
        kind, size, direction = "AREA", [length, p["width"]], dir_to_world(mod, axis)
    return {"module": mod["id"], "type": t, "light_type": kind, "position": pos, "direction": direction,
            "size": size, "color": p.get("color"), "strength": p.get("strength")}


def set_anchors(spec) -> dict:
    """marks / screens / desk / camera_zone / look_targets (+ props, practicals) of a normalized set."""
    spec = spec if isinstance(spec, dict) and spec.get("_normalized") == SCHEMA else load_set(spec)
    by_id = {m["id"]: m for m in spec["modules"]}
    marks = {n: copy.deepcopy(m) for n, m in spec["marks"].items()}
    screens = {}
    for name, s in spec["screens"].items():
        g = screen_geometry(by_id[s["module"]])
        g["primary"] = s["primary"]
        screens[name] = g
    desk_mod = next((m for m in spec["modules"] if m["type"] == "desk" and m["visible"]), None) or \
        next((m for m in spec["modules"] if m["type"] == "bench" and m["visible"]), None)
    desk = desk_geometry(desk_mod) if desk_mod else None
    look = {}
    for name, g in screens.items():
        look[name] = list(g["center"])
    primary = next((n for n, g in screens.items() if g["primary"]), None)
    if primary:
        look.setdefault("monitor", list(screens[primary]["center"]))
    if desk:
        look["desk"] = list(desk["center"])
    zone = spec["camera_zone"]
    if spec.get("camera_main"):
        cam = list(spec["camera_main"])
    else:
        eyes = [m["position"][2] + 1.65 for m in marks.values()] or [1.6]
        cam = [round((zone["min"][0] + zone["max"][0]) / 2, 4), round(zone["min"][1] + (zone["max"][1] - zone["min"][1]) * .45, 4),
               round(min(max(sum(eyes) / len(eyes), zone["min"][2]), zone["max"][2]), 4)]
    look["camera_main"] = cam
    props = {}
    for name, a in spec["anchors"].items():
        props[name] = copy.deepcopy(a)
        look.setdefault(name, list(a["position"]))
    for name, v in spec["look_targets"].items():
        look[name] = list(v)
    return {"set_id": spec["id"], "marks": marks, "screens": screens, "desk": desk,
            "camera_zone": copy.deepcopy(zone), "look_targets": look, "props": props,
            "practicals": [_practical_info(by_id[mid]) for mid in spec["practicals"]
                           if by_id[mid]["type"] in PRACTICAL_TYPES],
            "lighting_preset": spec["lighting_preset"]}


# ------------------------------------------------------------------------------------ JSON schema
def _param_schema(spec: P) -> dict:
    num = {"type": "number"}
    k = spec.kind
    color = {"oneOf": [{"type": "array", "items": num, "minItems": 3, "maxItems": 4},
                       {"type": "object", "properties": {"kelvin": num}, "required": ["kelvin"],
                        "additionalProperties": False}]}
    s = {"num": dict(num), "int": {"type": "integer"}, "bool": {"type": "boolean"}, "str": {"type": "string"},
         "vec2": {"type": "array", "items": num, "minItems": 2, "maxItems": 2},
         "vec3": {"type": "array", "items": num, "minItems": 3, "maxItems": 3},
         "color": color, "colors": {"type": "array", "items": color, "minItems": 1},
         "enum": {"enum": list(spec.choices)}, "path": {"type": ["string", "null"]},
         "points": {"type": ["array", "null"], "items": {"type": "array", "items": num, "minItems": 3, "maxItems": 3}},
         "list": {"type": "array"}}[k]
    s = dict(s)
    s["description"] = spec.doc
    s["default"] = copy.deepcopy(spec.default)
    return s


def json_schema() -> dict:
    """The published ``stage_set`` JSON Schema (committed as starforge/schemas/stage_set.schema.json)."""
    vec3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    common = {
        "type": {"description": COMMON_KEYS["type"], "enum": _ALL_TYPES},
        "id": {"description": COMMON_KEYS["id"], "type": "string", "pattern": r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$"},
        "position": {"description": COMMON_KEYS["position"], "type": "array", "items": {"type": "number"},
                     "minItems": 2, "maxItems": 3},
        "rotation_deg": {"description": COMMON_KEYS["rotation_deg"], "oneOf": [{"type": "number"}, vec3]},
        "material": {"description": COMMON_KEYS["material"], "type": "string"},
        "materials": {"description": COMMON_KEYS["materials"], "type": "object",
                      "additionalProperties": {"type": "string"}},
        "visible": {"description": COMMON_KEYS["visible"], "type": "boolean"},
        "tags": {"description": COMMON_KEYS["tags"], "type": "array", "items": {"type": "string"}},
        "notes": {"description": COMMON_KEYS["notes"], "type": "string"},
        "params": {"description": COMMON_KEYS["params"], "type": "object"},
    }
    defs, variants = {}, []
    for t, table in MODULE_TYPES.items():
        props = {k: _param_schema(v) for k, v in table["params"].items()}
        defs[f"module_{t}"] = {"description": table["doc"] + f" Parts: {list(table['parts'])}.", "type": "object",
                               "properties": props}
    for t in _ALL_TYPES:
        real = TYPE_ALIASES[t][0] if t in TYPE_ALIASES else t
        variants.append({"if": {"properties": {"type": {"const": t}}},
                         "then": {"$ref": f"#/$defs/module_{real}"}})
    material = {"description": "A named material: a preset plus overrides.", "type": "object",
                "properties": {"preset": {"description": "Procedural preset.", "enum": sorted(MATERIAL_PRESETS)},
                               "notes": {"description": "Free text.", "type": "string"}},
                "required": ["preset"]}
    for name, d in MATERIAL_PRESETS.items():
        material["properties"].update({k: {"description": f"Override ({name}: default {v!r})."}
                                       for k, v in d.items() if k not in material["properties"]})
    for k in ("image", "strength", "metallic", "emission", "coat", "alpha", "color", "roughness"):
        material["properties"].setdefault(k, {"description": "Override."})
    defs["material"] = material
    defs["module"] = {"description": "A typed parametric building block.", "type": "object",
                      "properties": common, "required": ["type", "id"], "allOf": variants}
    mark = {"description": "A presenter mark.", "type": "object", "required": ["position"],
            "properties": {"position": {"description": "[x,y,z] feet position (z = floor or riser top).",
                                        "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 3},
                           "facing_deg": {"description": "0 faces +Y; positive turns toward -X.", "type": "number"},
                           "seat": {"description": "Stance.", "enum": list(SEATS)},
                           "notes": {"description": "Free text.", "type": "string"}},
            "additionalProperties": False}
    screen = {"description": "A named, swappable screen on a module.", "type": "object", "required": ["module"],
              "properties": {"module": {"description": "Module id.", "type": "string"},
                             "primary": {"description": "The 'monitor' look target.", "type": "boolean"},
                             "notes": {"description": "Free text.", "type": "string"},
                             **{k: _param_schema(v) for k, v in SCREEN_PARAMS.items()}}}
    props = {
        "schema": {"description": TOP_KEYS["schema"], "const": SCHEMA},
        "id": {"description": TOP_KEYS["id"], "type": "string"},
        "title": {"description": TOP_KEYS["title"], "type": "string"},
        "description": {"description": TOP_KEYS["description"], "type": "string"},
        "modules": {"description": TOP_KEYS["modules"], "type": "array", "items": {"$ref": "#/$defs/module"}},
        "marks": {"description": TOP_KEYS["marks"], "type": "object", "minProperties": 1,
                  "additionalProperties": mark},
        "screens": {"description": TOP_KEYS["screens"], "type": "object", "additionalProperties": screen},
        "practicals": {"description": TOP_KEYS["practicals"], "type": "array", "items": {"type": "string"}},
        "camera_zone": {"description": TOP_KEYS["camera_zone"], "type": "object", "required": ["min", "max"],
                        "properties": {"min": {**vec3, "description": "Lower corner."},
                                       "max": {**vec3, "description": "Upper corner."}}},
        "camera_main": {**vec3, "description": TOP_KEYS["camera_main"]},
        "lighting_preset": {"description": TOP_KEYS["lighting_preset"], "type": "string"},
        "materials": {"description": TOP_KEYS["materials"], "type": "object",
                      "additionalProperties": {"$ref": "#/$defs/material"}},
        "anchors": {"description": TOP_KEYS["anchors"], "type": "object"},
        "look_targets": {"description": TOP_KEYS["look_targets"], "type": "object",
                         "additionalProperties": vec3},
        "notes": {"description": TOP_KEYS["notes"], "type": "string"},
    }
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "starforge://schema/stage_set",
            "title": SCHEMA,
            "description": "A Starforge stage set: typed parametric modules, presenter marks, named screens, prop "
                           "anchors and a camera zone. Z up, metres, floor z=0, cameras on +Y, presenters face +Y. "
                           "Validated by starforge.stage.set_spec.load_set (Issue codes E_SET_*/W_SET_*).",
            "type": "object", "required": ["schema", "id", "modules", "marks"], "properties": props,
            "$defs": defs}
