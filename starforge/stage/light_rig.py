"""Stage lighting planner (pure: stdlib only, no bpy).

``plan_lights`` turns a named preset (``data/light_presets.json``) plus the subjects' head positions and the
main camera into a renderer-agnostic, *motivated* light plan:

* a three-point rig per subject: a soft key 30-45 deg off the subject->camera axis on the camera side and
  above the eye line, a large fill on the opposite side of the camera axis ``fill.stops`` under the key,
  a rim/back light from behind and above (never placed behind the backdrop), and an optional kicker;
* backdrop washes (scalloped spot pools on the back wall / cyclorama plus an optional ground row) for
  subject/background separation;
* LED-wall / monitor bounce from the set's screens;
* practical fixture lights from the set's practicals;
* a low-strength HDRI world and EEVEE Next render settings (AgX look, glare, haze, motion blur, quality
  tiers) consumed by ``bpy_lighting.apply_render_settings``.

``mood_at`` evaluates timed light cues (``[{time, preset, blend_s}]``) by blending preset parameters and
re-planning, so every light moves/fades continuously and the result is a pure function of ``t``.

Conventions (CONTRACT.md): Z up, metres, the camera/audience side is +Y, presenters face +Y at
``facing_deg`` 0 and positive ``facing_deg`` turns toward -X. Azimuths in this module are measured at the
subject's head *from the subject->camera axis*, positive counter-clockwise seen from above; ``side`` +1
puts a light on camera-right (frame right), -1 on camera-left.

``kelvin_to_rgb`` is ported from starforge.core.lighting.kelvin_to_linear_rgb (Apache-2.0).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable

PLAN_SCHEMA = "starforge.stage_light_plan/1"
PRESETS_PATH = Path(__file__).resolve().parent / "data" / "light_presets.json"
HDRI_PATH = "shared_assets/studio/studio_small_08_1k.hdr"   # project-relative (CC0)

LIGHT_ROLES = ("key", "fill", "rim", "kicker", "background", "practical", "wash", "bounce")
LIGHT_TYPES = ("AREA", "SPOT", "POINT", "SUN")

# Hard design limits the planner enforces whatever a preset says.
KEY_AZIMUTH_RANGE = (30.0, 45.0)
KEY_ELEVATION_RANGE = (8.0, 40.0)
FILL_STOPS_RANGE = (0.25, 5.0)
RIM_MIN_BEHIND_DEG = 110.0        # rim azimuth from the camera axis is at least this (i.e. behind the head)
BACKDROP_MARGIN_M = 0.4           # lights stay at least this far in front of the backdrop plane
TIE_DEG = 5.0                     # |face - camera| below this counts as "facing camera"


class LightPlanError(ValueError):
    """Bad preset name/params or bad plan inputs."""


# ----------------------------------------------------------------------------------- colour
def kelvin_to_rgb(kelvin: float) -> list[float]:
    """Approximate blackbody colour (1900-12000 K) as linear Rec.709, normalized so max channel = 1."""
    t = min(max(float(kelvin), 1900.0), 12000.0) / 100.0
    if t <= 66.0:
        r = 1.0
        g = (99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661) / 255.0
        b = 0.0 if t <= 19.0 else (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592) / 255.0
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492) / 255.0
        b = 1.0
    srgb = [min(max(c, 0.0), 1.0) for c in (r, g, b)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    peak = max(lin)
    return [c / peak for c in lin] if peak > 1e-6 else [1.0, 1.0, 1.0]


def _is_color(v: Any) -> bool:
    if isinstance(v, dict):
        return "kelvin" in v
    return isinstance(v, (list, tuple)) and len(v) in (3, 4) and all(
        isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)


def resolve_color(value: Any, default: Any = (1.0, 1.0, 1.0)) -> list[float]:
    """``[r,g,b]`` / ``[r,g,b,a]`` / ``{"kelvin": K, "scale"?: s}`` -> linear ``[r, g, b]``."""
    if value is None:
        value = default
    if isinstance(value, dict):
        if "kelvin" not in value:
            raise LightPlanError(f"colour dict needs 'kelvin': {value!r}")
        rgb = kelvin_to_rgb(float(value["kelvin"]))
        s = float(value.get("scale", 1.0))
        return [c * s for c in rgb]
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return [float(value[0]), float(value[1]), float(value[2])]
    raise LightPlanError(f"bad colour: {value!r}")


# ----------------------------------------------------------------------------------- presets
_CACHE: dict[str, dict] = {}


def _deep_merge(base: Any, over: Any) -> Any:
    if isinstance(base, dict) and isinstance(over, dict):
        out = {k: copy.deepcopy(v) for k, v in base.items()}
        for k, v in over.items():
            out[k] = _deep_merge(base[k], v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def load_presets(path: str | Path | None = None) -> dict:
    """Return the raw presets document (cached per path)."""
    p = Path(path) if path else PRESETS_PATH
    key = str(p.resolve())
    if key not in _CACHE:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or "presets" not in doc or "defaults" not in doc:
            raise LightPlanError(f"{p}: not a stage light presets document")
        _CACHE[key] = doc
    return _CACHE[key]


def list_presets(path: str | Path | None = None) -> list[str]:
    return sorted(load_presets(path)["presets"])


def get_preset(preset: str | dict, path: str | Path | None = None) -> dict:
    """Fully resolved preset parameters (defaults <- extends chain <- preset). Dicts are merged over the
    defaults too (a dict may also name ``extends``), so callers can pass partial overrides."""
    doc = load_presets(path)
    presets = doc["presets"]

    def resolve(name: str, seen: tuple = ()) -> dict:
        if name not in presets:
            raise LightPlanError(f"unknown light preset {name!r}; known: {', '.join(sorted(presets))}")
        if name in seen:
            raise LightPlanError(f"light preset 'extends' cycle: {' -> '.join(seen + (name,))}")
        raw = presets[name]
        parent = resolve(raw["extends"], seen + (name,)) if raw.get("extends") else doc["defaults"]
        out = _deep_merge(parent, {k: v for k, v in raw.items() if k != "extends"})
        out["name"] = name
        return out

    if isinstance(preset, str):
        return resolve(preset)
    if isinstance(preset, dict):
        if preset.get("_resolved"):
            return copy.deepcopy(preset)
        parent = resolve(preset["extends"]) if preset.get("extends") else (
            resolve(preset["name"]) if preset.get("name") in presets else doc["defaults"])
        out = _deep_merge(parent, {k: v for k, v in preset.items() if k != "extends"})
        out.setdefault("name", "custom")
        return out
    raise LightPlanError(f"preset must be a name or dict, got {type(preset).__name__}")


def calibration(path: str | Path | None = None) -> dict:
    return dict(load_presets(path).get("calibration", {}))


# ----------------------------------------------------------------------------------- blending
def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def _blend(a: Any, b: Any, u: float) -> Any:
    if isinstance(a, bool) or isinstance(b, bool):
        return b if u >= 0.5 else a
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _lerp(float(a), float(b), u)
    # a colour is a triple or {"kelvin", "scale"?}; a light's parameter dict that happens to carry a
    # "kelvin" key is NOT a colour (it is blended key by key below)
    def colourish(v):
        return _is_color(v) and (not isinstance(v, dict) or set(v) <= {"kelvin", "scale"})

    if colourish(a) and colourish(b):
        if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
            return {k: _blend(a[k], b[k], u) for k in a}
        ca, cb = resolve_color(a), resolve_color(b)
        return [_lerp(x, y, u) for x, y in zip(ca, cb)]
    if isinstance(a, dict) and isinstance(b, dict):
        out = {}
        for k in list(a) + [k for k in b if k not in a]:
            out[k] = _blend(a[k], b[k], u) if (k in a and k in b) else copy.deepcopy(a.get(k, b.get(k)))
        return out
    if isinstance(a, list) and isinstance(b, list) and a and b:
        n = max(len(a), len(b))
        return [_blend(a[i % len(a)], b[i % len(b)], u) for i in range(n)]
    return copy.deepcopy(b if u >= 0.5 else a)


def blend_presets(a: str | dict, b: str | dict, u: float) -> dict:
    """Parameter-wise blend of two presets (numbers and colours lerp, discrete values switch at 0.5)."""
    pa, pb = get_preset(a), get_preset(b)
    u = min(max(float(u), 0.0), 1.0)
    out = _blend(pa, pb, u)
    out["name"] = pa["name"] if u <= 0.0 else pb["name"] if u >= 1.0 else f"{pa['name']}>{pb['name']}@{u:.3f}"
    out["blend"] = {"from": pa["name"], "to": pb["name"], "u": round(u, 6)}
    out["_resolved"] = True
    return out


def _smootherstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _mood_params(base: str | dict, moods: Iterable[dict], t: float) -> dict:
    cues = sorted(((float(m.get("time", 0.0)), i, m) for i, m in enumerate(moods or ())), key=lambda c: (c[0], c[1]))
    state = get_preset(base)
    state["_resolved"] = True
    for j, (start, _, cue) in enumerate(cues):
        if start > t:
            break
        nxt = cues[j + 1][0] if j + 1 < len(cues) else None
        end = nxt if (nxt is not None and nxt <= t) else t
        blend_s = float(cue.get("blend_s", cue.get("transition", 0.35)) or 0.0)
        u = 1.0 if blend_s <= 0 else _smootherstep((end - start) / blend_s)
        state = blend_presets(state, cue.get("preset") or cue.get("lighting") or state["name"], u)
    return state


def mood_at(preset_or_plan: str | dict, moods: Iterable[dict], t: float, *, subjects=None, camera=None,
            set_lights=None, backdrop=None) -> dict:
    """Timed light cues: blend presets over ``blend_s`` (smootherstep) starting at each cue's ``time``.

    * ``preset_or_plan`` is a plan from :func:`plan_lights` -> returns a re-planned plan (same subjects,
      camera, set lights) at time ``t``;
    * it is a preset name/dict and ``subjects``+``camera`` are given -> returns a plan;
    * otherwise -> returns the blended preset parameters (feed them to ``plan_lights``).
    """
    if isinstance(preset_or_plan, dict) and "lights" in preset_or_plan and "inputs" in preset_or_plan:
        inputs = preset_or_plan["inputs"]
        params = _mood_params(preset_or_plan.get("preset_params") or preset_or_plan["preset"], moods, t)
        return plan_lights(params, subjects=inputs["subjects"], camera=inputs["camera"],
                           set_lights=inputs.get("set_lights", ()), backdrop=inputs.get("backdrop"),
                           camera_track=inputs.get("camera_track"), props=inputs.get("props"))
    params = _mood_params(preset_or_plan, moods, t)
    if subjects is not None and camera is not None:
        return plan_lights(params, subjects=subjects, camera=camera, set_lights=set_lights or (), backdrop=backdrop)
    return params


def mood_contrast(plan_a: dict, plan_b: dict) -> dict:
    """How far a mood cue moves the rig, in stops (log2 b/a, negative = darker), per light role plus the
    set levels (screens, practicals, world) and the exposure; ``set_stops`` is the mean over what lights
    the set behind a close-up (background washes, stage wash, screens, practicals, world)."""
    def by_role(p):
        out: dict = {}
        for l in p.get("lights", []):
            out[l["role"]] = out.get(l["role"], 0.0) + float(l["energy_w"])
        return out
    ra, rb = by_role(plan_a), by_role(plan_b)
    st = {r: math.log2(max(rb.get(r, 0.0), 1e-6) / max(ra[r], 1e-6)) for r in ra if ra[r] > 0}
    la, lb = plan_a.get("set_levels") or {}, plan_b.get("set_levels") or {}
    for k in la:
        if la[k] > 0:
            st[f"set.{k}"] = math.log2(max(lb.get(k, 0.0), 1e-6) / la[k])
    exp = float(plan_b["render"].get("exposure", 0.0)) - float(plan_a["render"].get("exposure", 0.0))
    keys = [k for k in ("background", "wash", "set.screens", "set.practicals", "set.world") if k in st]
    set_stops = sum(st[k] for k in keys) / len(keys) + exp if keys else exp
    fill_key = None
    if "fill" in st and "key" in st:
        fill_key = st["fill"] - st["key"]
    return {"stops": {k: round(v, 3) for k, v in st.items()}, "exposure": round(exp, 3),
            "set_stops": round(set_stops, 3), "fill_vs_key_stops": None if fill_key is None else round(fill_key, 3)}


# ----------------------------------------------------------------------------------- geometry
def _v(p: Any, what: str) -> tuple[float, float, float]:
    try:
        x, y, z = (float(c) for c in list(p)[:3])
    except (TypeError, ValueError) as e:
        raise LightPlanError(f"{what}: expected [x, y, z], got {p!r}") from e
    return x, y, z


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _place(head, cam_az: float, rel_az: float, el: float, dist: float) -> list[float]:
    a, e = math.radians(cam_az + rel_az), math.radians(el)
    return [head[0] + dist * math.cos(e) * math.cos(a),
            head[1] + dist * math.cos(e) * math.sin(a),
            head[2] + dist * math.sin(e)]


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(float(x), lo), hi)


def light_angles(light_pos, head, camera) -> dict:
    """Diagnostics used by tests and QA: azimuth of the light from the subject->camera axis (deg, signed,
    + = camera-right), elevation above the head (deg) and distance."""
    h, l, c = _v(head, "head"), _v(light_pos, "light"), _v(camera, "camera")
    cam_az = math.degrees(math.atan2(c[1] - h[1], c[0] - h[0]))
    dx, dy, dz = l[0] - h[0], l[1] - h[1], l[2] - h[2]
    horiz = math.hypot(dx, dy)
    return {"azimuth_deg": _wrap(math.degrees(math.atan2(dy, dx)) - cam_az),
            "elevation_deg": math.degrees(math.atan2(dz, horiz)),
            "distance_m": math.sqrt(dx * dx + dy * dy + dz * dz)}


# ----------------------------------------------------------------------------------- set lights
_BACKDROP_KINDS = {"backdrop", "back_wall", "cyclorama", "cyc", "wall"}
_SCREEN_KINDS = {"screen", "led_wall", "monitor", "bounce", "video_wall"}


def _pos_of(e: dict) -> Any:
    for k in ("position", "center", "location"):
        if k in e:
            return e[k]
    return None


def normalize_set_lights(set_lights: Iterable[dict] = (), backdrop: dict | None = None) -> dict:
    """Split set light inputs into ``{"backdrop": {...}|None, "screens": [...], "practicals": [...]}``.

    Accepted entries (tolerant of set-module naming): ``kind``/``type``/``role`` in backdrop kinds
    (backdrop/back_wall/cyclorama/wall: ``center``, ``size`` [w,h], ``normal``), screen kinds
    (screen/led_wall/monitor: ``center``, ``size`` [w,h], ``normal``, optional ``color``/``level``) and
    anything else as a practical (``position``, optional ``color``/``kelvin``, ``energy_w`` or
    ``intensity``, ``light_type``, ``radius``, ``size``, ``normal``, ``use_shadow``)."""
    out = {"backdrop": None, "screens": [], "practicals": []}
    if backdrop:
        out["backdrop"] = dict(backdrop)
    for i, raw in enumerate(set_lights or ()):
        if not isinstance(raw, dict):
            raise LightPlanError(f"set_lights[{i}] must be a dict")
        e = dict(raw)
        kind = str(e.get("kind") or e.get("role") or e.get("type") or "practical").lower()
        name = str(e.get("name") or e.get("id") or e.get("module") or f"{kind}_{i}")
        e["name"] = name
        if kind in _BACKDROP_KINDS:
            if out["backdrop"] is None:
                out["backdrop"] = e
        elif kind in _SCREEN_KINDS:
            out["screens"].append(e)
        else:
            out["practicals"].append(e)
    return out


def set_lights_from_anchors(anchors: dict, practicals: Iterable[dict] = (), *, backdrop: dict | None = None) -> list:
    """Convenience: ``set_anchors()`` screens (+ the set's practical list) -> ``set_lights`` entries."""
    out = []
    for name, s in sorted((anchors or {}).get("screens", {}).items()):
        out.append({"kind": "screen", "name": name, **s})
    if backdrop:
        out.append({"kind": "backdrop", **backdrop})
    for p in practicals or ():
        out.append({"kind": "practical", **p})
    return out


def _backdrop_plane(bd: dict | None, heads: list) -> dict:
    """Backdrop as ``{center, size, normal}`` (normal faces the stage). Defaults to a wall 3 m behind
    the rearmost subject spanning the group +-3 m."""
    if bd and _pos_of(bd) is not None:
        c = _v(_pos_of(bd), "backdrop.center")
        size = bd.get("size") or [8.0, 4.5]
        n = _v(bd.get("normal") or [0.0, 1.0, 0.0], "backdrop.normal")
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        return {"center": list(c), "size": [float(size[0]), float(size[1])], "normal": [x / ln for x in n]}
    xs = [h[0] for h in heads] or [0.0]
    y = min(h[1] for h in heads) - 3.0 if heads else -3.0
    w = max(8.0, (max(xs) - min(xs)) + 6.0)
    return {"center": [(max(xs) + min(xs)) / 2.0, y, 2.25], "size": [w, 4.5], "normal": [0.0, 1.0, 0.0]}


def _front_of(p, plane) -> float:
    c, n = plane["center"], plane["normal"]
    return (p[0] - c[0]) * n[0] + (p[1] - c[1]) * n[1] + (p[2] - c[2]) * n[2]


# ----------------------------------------------------------------------------------- planning
def _r(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 5) + 0.0
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    return x


def _light(name, role, ltype, location, target, energy, color, *, size=0.0, size_y=0.0, shape="RECTANGLE",
           spot_size_deg=0.0, spot_blend=0.0, shadow_soft_size=0.0, use_shadow=True, subject=None,
           spread_deg=180.0) -> dict:
    return {"name": name, "role": role, "type": ltype, "location": list(location), "target": list(target),
            "energy_w": max(0.0, float(energy)), "color": list(color), "size": float(size),
            "size_y": float(size_y or size), "shape": shape, "spot_size_deg": float(spot_size_deg),
            "spot_blend": float(spot_blend), "shadow_soft_size": float(shadow_soft_size),
            "use_shadow": bool(use_shadow), "subject": subject, "spread_deg": float(spread_deg)}


def _cone(L: dict, grow: float, dist: float) -> dict:
    """Spot cone for a key/fill given as ``type: SPOT`` (a soft, diffused fresnel): the cone covers the
    subject's head (plus how far it moves over the shot) and stops short of the neighbours, so with one rig
    and no light linking each presenter's key does not flatten the next presenter's modelling. EEVEE
    ignores an area light's ``spread``, so a cone is the way to control spill."""
    if L.get("type") != "SPOT":
        return {}
    extra = math.degrees(2.0 * math.atan2(max(0.0, grow) * 0.5, max(dist, 0.1)))
    # a cone that grows with every head movement ends up flooding the desk below the presenter: the
    # growth is capped (cone_grow_max_deg) so the lower edge stays at the chest line
    extra = min(extra, float(L.get("cone_grow_max_deg", 90.0)))
    return {"spot_size_deg": float(L.get("spot_size_deg", 40.0)) + extra,
            "spot_blend": float(L.get("spot_blend", 0.6))}


def _fit_in_front(head, cam_az: float, rel_az: float, el: float, dist: float, plane: dict, *, el_max: float):
    """First (position, distance, elevation) at or above ``el`` and at or under ``dist`` that keeps the light
    ``BACKDROP_MARGIN_M`` in front of the backdrop; None when nothing fits."""
    for k in range(0, 12):
        el_try = min(el + 4.0 * k, el_max)
        for f in (1.0, 0.85, 0.7, 0.55, 0.45):
            p = _place(head, cam_az, rel_az, el_try, dist * f)
            if _front_of(p, plane) >= BACKDROP_MARGIN_M:
                return p, dist * f, el_try
        if el_try >= el_max:
            break
    return None


def _key_side(mode: str, rel_face: float, subj_x_rel: float, default_side: float, tie_deg: float = 5.0) -> float:
    mode = (mode or "short").lower()
    if mode in ("camera_right", "right"):
        return 1.0
    if mode in ("camera_left", "left"):
        return -1.0
    if abs(rel_face) >= tie_deg and mode in ("short", "broad"):
        s = 1.0 if rel_face > 0 else -1.0
        return s if mode == "short" else -s
    # facing the camera: key from the inside of the group (toward its centre) so two-shots bookend;
    # a lone/central subject uses the preset default side.
    if abs(subj_x_rel) > 0.2:
        return -1.0 if subj_x_rel > 0 else 1.0
    return 1.0 if default_side >= 0 else -1.0


def _subject_track(s: dict, i: int) -> tuple[tuple[float, float, float], float]:
    """(mean head, horizontal extent) of a subject; ``head_track`` (animated head positions over the
    program/shot) wins over the static ``head``."""
    track = s.get("head_track")
    if track:
        pts = [_v(p, f"subjects[{i}].head_track") for p in track]
        mean = tuple(sum(p[k] for p in pts) / len(pts) for k in range(3))
        ext = max(math.hypot(p[0] - mean[0], p[1] - mean[1]) for p in pts)
        return mean, ext
    return _v(s["head"], f"subjects[{i}].head"), float(s.get("extent_m", 0.0) or 0.0)


def _camera_for(head, cam, camera_track, sid: str):
    """The camera position a subject is lit for. With a camera track (``[{position, weight?, subjects?}]``
    or plain ``[x,y,z]`` per frame) the unit directions head->camera are averaged, frames that frame this
    subject counting ``framed_weight`` times; the result keeps the mean distance. Without, ``cam``."""
    if not camera_track:
        return cam
    sx = sy = sz = dist = wsum = 0.0
    for j, e in enumerate(camera_track):
        if isinstance(e, dict):
            pos = _v(e.get("position"), f"camera_track[{j}].position")
            w = float(e.get("weight", 1.0))
            if sid in [str(x) for x in (e.get("subjects") or ())]:
                w *= float(e.get("framed_weight", 2.0))
        else:
            pos, w = _v(e, f"camera_track[{j}]"), 1.0
        d = [pos[k] - head[k] for k in range(3)]
        ln = math.sqrt(sum(c * c for c in d))
        if ln < 1e-6 or w <= 0:
            continue
        sx, sy, sz = sx + w * d[0] / ln, sy + w * d[1] / ln, sz + w * d[2] / ln
        dist += w * ln
        wsum += w
    n = math.sqrt(sx * sx + sy * sy + sz * sz)
    if wsum <= 0 or n < 1e-6:
        return cam
    dist /= wsum
    return (head[0] + sx / n * dist, head[1] + sy / n * dist, head[2] + sz / n * dist)


def albedo_gain(key: dict, albedo: float | None, albedo_hi: float | None = None) -> float:
    """Key/fill multiplier for a face of linear ``albedo`` (mean of its base colour): ``(albedo_ref /
    albedo) ** albedo_exponent`` within ``albedo_gain_range``; 1 when either is unknown.

    ``albedo_hi`` (the bright end of the face's albedo, e.g. its 90th percentile): with the key's
    ``albedo_highlight_max``, the gain is also capped at ``albedo_highlight_max / albedo_hi`` (never under
    the range's low end), so the brightest paint on a face (a white-painted cheek beside black brows and
    moustache, whose mean albedo looks moderate) stays under the display shoulder where the key hits it."""
    ref = float(key.get("albedo_ref", 0.0) or 0.0)
    if not albedo or albedo <= 0 or ref <= 0:
        return 1.0
    lo, hi = (float(v) for v in (key.get("albedo_gain_range") or [0.45, 1.5]))
    gain = _clamp((ref / float(albedo)) ** float(key.get("albedo_exponent", 1.0)), lo, hi)
    cap = float(key.get("albedo_highlight_max", 0.0) or 0.0)
    if cap > 0 and albedo_hi and albedo_hi > 0:
        gain = max(lo, min(gain, cap / float(albedo_hi)))
    return gain


def plan_lights(preset: str | dict, *, subjects: Iterable[dict], camera, set_lights: Iterable[dict] = (),
                backdrop: dict | None = None, camera_track: Iterable | None = None,
                props: Iterable[dict] | None = None) -> dict:
    """Plan the motivated light rig. See module docstring and CONTRACT.md for the shapes.

    Subjects may carry ``head_track`` (animated head positions over the shot/program, e.g. sampled after
    the animation pass) instead of / besides ``head``: the rig is planned on the mean head and the key and
    fill softboxes grow with the horizontal extent so a moving head stays inside the soft source.
    ``camera_track`` (the planned camera positions, optionally ``{position, weight, subjects}``) puts each
    subject's key on the side of the cameras that actually frame it; ``camera`` stays the fallback and
    the reference for the stage wash."""
    P = get_preset(preset)
    cal = calibration()
    area_k = float(cal.get("area_w_per_level_m2", 10.0))
    spot_k = float(cal.get("spot_w_per_level_m2", 60.0))
    bounce_k = float(cal.get("bounce_w_per_level_m2", 8.0))
    practical_w = float(cal.get("practical_w", 12.0))

    subs = []
    for i, s in enumerate(subjects or ()):
        if not isinstance(s, dict):
            raise LightPlanError(f"subjects[{i}] needs 'head'")
        if "head" not in s and not s.get("head_track"):
            raise LightPlanError(f"subjects[{i}] needs 'head'")
        head, extent = _subject_track(s, i)
        alb, alb_hi = s.get("face_albedo"), s.get("face_albedo_hi")
        ok = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0  # noqa: E731
        subs.append({"id": str(s.get("id", f"s{i}")), "head": head, "extent": extent,
                     "facing_deg": float(s.get("facing_deg", 0.0) or 0.0),
                     "albedo": float(alb) if ok(alb) else None,
                     "albedo_hi": float(alb_hi) if ok(alb_hi) else None})
    ids = [s["id"] for s in subs]
    if len(set(ids)) != len(ids):
        raise LightPlanError(f"duplicate subject ids: {ids}")
    cam = _v(camera, "camera")
    cam_track = list(camera_track or ())
    sl = normalize_set_lights(set_lights, backdrop)
    heads = [s["head"] for s in subs]
    plane = _backdrop_plane(sl["backdrop"], heads)
    centroid_x = sum(h[0] for h in heads) / len(heads) if heads else 0.0

    K, F, R, KK = P["key"], P["fill"], P["rim"], P["kicker"]
    key_az = _clamp(K.get("azimuth_deg", 38), *KEY_AZIMUTH_RANGE)
    key_el = _clamp(K.get("elevation_deg", 24), *KEY_ELEVATION_RANGE)
    stops = _clamp(F.get("stops", 1.5), *FILL_STOPS_RANGE)
    key_rgb, fill_rgb = resolve_color(K.get("color") or {"kelvin": K.get("kelvin", 5600)}), \
        resolve_color(F.get("color") or {"kelvin": F.get("kelvin", 5600)})
    # an ND gel on the fill (nd_stops): the fill fixture keeps its level/stops and the gel takes the extra
    # stops off, so a mood can push the shadow side 4+ stops under the key while the rig blends smoothly
    nd = 2.0 ** -max(0.0, float(F.get("nd_stops", 0.0) or 0.0))
    fill_rgb = [c * nd for c in fill_rgb]
    rim_rgb = resolve_color(R.get("color") or {"kelvin": R.get("kelvin", 4600)})
    kick_rgb = resolve_color(KK.get("color") or {"kelvin": KK.get("kelvin", 6500)})

    lights: list[dict] = []
    flags: list[dict] = []
    for s in subs:
        h, sid = s["head"], s["id"]
        scam = _camera_for(h, cam, cam_track, sid)
        grow = min(1.2, 2.0 * s["extent"])        # a moving head stays inside the soft source
        cam_az = math.degrees(math.atan2(scam[1] - h[1], scam[0] - h[0]))
        face_az = 90.0 + s["facing_deg"]
        rel_face = _wrap(face_az - cam_az)
        # "subj_x_rel": signed offset of the subject from the group centre measured along camera-right
        right = (math.cos(math.radians(cam_az + 90.0)), math.sin(math.radians(cam_az + 90.0)))
        subj_x_rel = (h[0] - centroid_x) * right[0]
        side = _key_side(K.get("side", "short"), rel_face, subj_x_rel if len(subs) > 1 else 0.0,
                         float(K.get("default_side", 1)), float(K.get("tie_deg", TIE_DEG)))

        kd = float(K.get("distance_m", 2.6))
        # a face's own albedo sets how hard it is keyed: a white-painted face at the level that models a
        # mid-tone face clips flat, a dark one starves (key/fill/kicker scale together, the ratios stay)
        gain = albedo_gain(K, s["albedo"], s["albedo_hi"])
        s["albedo_gain"] = gain
        key_level = float(K.get("level", 1.0)) * gain
        # the highlight cap protects the bright paint from the KEY (the plane facing it plateaus at the
        # display shoulder); the soft fill keeps the mean-albedo level, so the rest of the face (and its
        # darker paint) does not sink with it
        fill_level = float(K.get("level", 1.0)) * max(gain, albedo_gain(K, s["albedo"]))
        # the key must model the FACE: when the cameras that frame this subject sit off its facing (e.g. a
        # two-shot from one side), key_az from the camera axis can land almost on the face normal and light
        # a flat-fronted face like a ring light. Within the 30-45 deg camera window, keep the key at least
        # min_face_deg off the facing (or as far off it as that window allows).
        min_face = float(K.get("min_face_deg", 0.0) or 0.0)
        if min_face > 0 and abs(_wrap(cam_az + side * key_az - face_az)) < min_face:
            def face_angle(c):
                return abs(_wrap(cam_az + c[0] * c[1] - face_az))
            # same side only (short/broad intent is kept): the widest allowed angle on that side
            cands = [(side, az) for az in sorted({key_az, *KEY_AZIMUTH_RANGE}, key=lambda a: abs(a - key_az))]
            ok = [c for c in cands if face_angle(c) >= min_face]
            side, key_az = ok[0] if ok else max(cands, key=face_angle)
        key_rel = side * key_az
        key_pos = _place(h, cam_az, key_rel, key_el, kd)
        key_w = key_level * (spot_k if K.get("type") == "SPOT" else area_k) * kd * kd
        lights.append(_light(f"{sid}.key", "key", K.get("type", "AREA"), key_pos, h, key_w, key_rgb,
                             size=K.get("size", 1.1) + grow, size_y=K.get("size_y", 1.4), shape=K.get("shape", "RECTANGLE"),
                             use_shadow=K.get("use_shadow", True), subject=sid, spread_deg=K.get("spread_deg", 110),
                             shadow_soft_size=float(K.get("radius", K.get("size", 1.1) * 0.5)),
                             **_cone(K, grow, kd)))

        fd = float(F.get("distance_m", 3.0))
        fill_az = _clamp(F.get("azimuth_deg", 24), 0.0, 60.0)
        fill_el = _clamp(F.get("elevation_deg", 6), -5.0, 25.0)
        fill_pos = _place(h, cam_az, -side * fill_az, fill_el, fd)
        fill_w = fill_level * (2.0 ** -stops) * (spot_k if F.get("type") == "SPOT" else area_k) * fd * fd
        lights.append(_light(f"{sid}.fill", "fill", F.get("type", "AREA"), fill_pos, h, fill_w, fill_rgb,
                             size=F.get("size", 2.0) + grow, size_y=F.get("size_y", 1.4), shape=F.get("shape", "RECTANGLE"),
                             use_shadow=F.get("use_shadow", True), subject=sid, spread_deg=F.get("spread_deg", 150),
                             shadow_soft_size=float(F.get("radius", F.get("size", 2.0) * 0.5)),
                             **_cone(F, grow, fd)))

        # rim: behind + above, offset toward the fill side so it outlines the shadow side of the face
        rd = float(R.get("distance_m", 2.3))
        rim_az = 180.0 - _clamp(R.get("azimuth_deg", 25), 0.0, 180.0 - RIM_MIN_BEHIND_DEG)
        rim_el = _clamp(R.get("elevation_deg", 50), 20.0, 75.0)
        fit = _fit_in_front(h, cam_az, -side * rim_az, rim_el, rd, plane, el_max=80.0)
        if fit is None:          # backdrop right behind the head: hang it almost overhead, just behind
            fit = (_place(h, cam_az, -side * rim_az, 84.0, rd * 0.6), rd * 0.6, 84.0)
        rim_pos, rd_used, _ = fit
        rim_ratio = max(0.0, float(R.get("ratio", 1.3)))
        if rim_ratio > 0:
            # a SPOT rim/kicker casts the presenter's shadow forward onto the desk instead of washing the
            # whole desk top from behind (an area rim with no shadow lit the desk more than the downlight)
            rk = spot_k if R.get("type") == "SPOT" else area_k
            lights.append(_light(f"{sid}.rim", "rim", R.get("type", "AREA"), rim_pos, h,
                                 float(K.get("level", 1.0)) * rim_ratio * rk * rd_used * rd_used, rim_rgb,
                                 size=R.get("size", 0.9), size_y=R.get("size_y", 0.3), shape=R.get("shape", "RECTANGLE"),
                                 use_shadow=R.get("use_shadow", True), subject=sid, spread_deg=R.get("spread_deg", 80),
                                 shadow_soft_size=float(R.get("radius", 0.2)), **_cone(R, grow, rd_used)))

        # kicker: low, behind, on the key side (edges the lit cheek/jaw against the backdrop)
        kick_ratio = max(0.0, float(KK.get("ratio", 0.0)))
        kfit = None
        if kick_ratio > 0:
            kick_az = 180.0 - _clamp(KK.get("azimuth_deg", 55), 20.0, 80.0)
            kfit = _fit_in_front(h, cam_az, side * kick_az, _clamp(KK.get("elevation_deg", 12), 0.0, 40.0),
                                 float(KK.get("distance_m", 2.4)), plane, el_max=45.0)
        if kfit is not None:      # None: no room behind the subject, so no kicker
            kpos, kd2, _ = kfit
            kk = spot_k if KK.get("type") == "SPOT" else area_k
            lights.append(_light(f"{sid}.kicker", "kicker", KK.get("type", "AREA"), kpos, h,
                                 key_level * kick_ratio * kk * kd2 * kd2, kick_rgb,
                                 size=KK.get("size", 0.35), size_y=KK.get("size_y", 1.2), shape=KK.get("shape", "RECTANGLE"),
                                 use_shadow=KK.get("use_shadow", False), subject=sid, spread_deg=KK.get("spread_deg", 70),
                                 shadow_soft_size=float(KK.get("radius", 0.15)), **_cone(KK, grow, kd2)))

        # top light: a high, slightly upstage shadow-casting spot aimed through the head at the surface in
        # front of the subject, so the presenter throws a shadow pool onto the desk/floor the camera sees
        TP = P.get("top") or {}
        if float(TP.get("level", 0.0)) > 0:
            td = float(TP.get("distance_m", 2.3))
            tfit = _fit_in_front(h, cam_az, _clamp(TP.get("azimuth_deg", 165), 0.0, 180.0) * -side,
                                 _clamp(TP.get("elevation_deg", 70), 45.0, 85.0), td, plane, el_max=86.0)
            if tfit is not None:
                tpos, td_used, _ = tfit
                fwd = (math.cos(math.radians(cam_az)), math.sin(math.radians(cam_az)))
                aim = [h[0] + fwd[0] * float(TP.get("aim_forward_m", 0.45)),
                       h[1] + fwd[1] * float(TP.get("aim_forward_m", 0.45)), h[2] - float(TP.get("aim_drop_m", 0.75))]
                dist = math.dist(tpos, aim)
                lights.append(_light(f"{sid}.top", "wash", "SPOT", tpos, aim,
                                     float(TP["level"]) * spot_k * dist * dist,
                                     resolve_color(TP.get("color") or {"kelvin": TP.get("kelvin", 4800)}),
                                     spot_size_deg=float(TP.get("spot_size_deg", 38)),
                                     spot_blend=float(TP.get("spot_blend", 0.55)),
                                     shadow_soft_size=float(TP.get("radius", 0.06)),
                                     use_shadow=bool(TP.get("use_shadow", True)), subject=sid))
        # negative fill: a black flag beside the head on the fill side
        FL = P.get("flag") or {}
        if FL.get("enabled"):
            fpos = _place(h, cam_az, -side * _clamp(FL.get("azimuth_deg", 88), 60.0, 120.0),
                          float(FL.get("elevation_deg", 0.0)), float(FL.get("distance_m", 0.95)))
            fsize = FL.get("size") or [0.8, 1.5]
            flags.append({"name": f"{sid}.flag", "subject": sid, "location": fpos, "target": list(h),
                          "size": [float(fsize[0]), float(fsize[1])]})

    lights += _plan_stage_wash(P.get("stage_wash", {}), heads, cam, area_k)
    lights += _plan_backdrop(P["background"], plane, spot_k, area_k)
    lights += _plan_bounce(P["bounce"], sl["screens"], bounce_k)
    lights += _plan_practicals(P["practical"], sl["practicals"], practical_w)
    prop_list = [dict(p) for p in (props or ()) if isinstance(p, dict) and p.get("center") is not None]
    lights += _plan_prop_specials(P.get("prop_special") or {}, prop_list, cam, spot_k)

    vf = P["render"].get("volume_factors", {})
    for l in lights:
        l["volume_factor"] = float(vf.get(l["role"], 1.0))

    W = P["world"]
    world = {"hdri": W.get("hdri", HDRI_PATH), "strength": float(W.get("strength", 0.07)),
             "rotation_deg": float(W.get("rotation_deg", 0.0)), "color": resolve_color(W.get("color", [1, 1, 1]))}
    render = copy.deepcopy(P["render"])
    render["haze"] = dict(render.get("haze", {}))
    if "color" in render["haze"]:
        render["haze"]["color"] = resolve_color(render["haze"]["color"])
    params = {k: v for k, v in P.items() if k != "_resolved"}
    plan = {
        "schema": PLAN_SCHEMA,
        "preset": P.get("name", "custom"),
        "mood": P.get("mood", ""),
        "lights": lights,
        "world": world,
        "render": render,
        "backdrop": plane,
        "flags": flags,
        "set_levels": {"screens": float((P.get("screens") or {}).get("level", 1.0)),
                       "practicals": float((P.get("practical") or {}).get("level", 1.0)),
                       "background": float((P.get("background") or {}).get("level", 0.35)),
                       "world": float(P["world"].get("strength", 0.07))},
        "albedo_gain": {s["id"]: round(float(s.get("albedo_gain", 1.0)), 4) for s in subs},
        "inputs": {"subjects": [{"id": s["id"], "head": list(s["head"]), "facing_deg": s["facing_deg"],
                                 **({"extent_m": s["extent"]} if s["extent"] else {}),
                                 **({"face_albedo": s["albedo"]} if s["albedo"] else {}),
                                 **({"face_albedo_hi": s["albedo_hi"]} if s["albedo_hi"] else {})} for s in subs],
                   "camera": list(cam), "set_lights": [dict(e) for e in (set_lights or ())],
                   **({"props": prop_list} if prop_list else {}),
                   "backdrop": dict(backdrop) if backdrop else None,
                   **({"camera_track": [dict(e) if isinstance(e, dict) else list(e) for e in cam_track]}
                      if cam_track else {})},
        "preset_params": {**params, "_resolved": True},
    }
    return _r(plan)


def _plan_prop_specials(PS: dict, props: list, cam, spot_k: float) -> list[dict]:
    """Desk specials: a tight, shadow-casting spot from the camera side and above on each hero prop
    (``{id, center, size}``), so an insert of a prop on a desk that the presenters' keys no longer flood
    still reads, with the prop's own shadow on the desk."""
    level = max(0.0, float(PS.get("level", 0.0)))
    out = []
    if level <= 0:
        return out
    el = math.radians(_clamp(PS.get("elevation_deg", 42), 10.0, 80.0))
    dist = float(PS.get("distance_m", 2.0))
    for p in props:
        c = _v(p["center"], f"props.{p.get('id')}.center")
        dx, dy = cam[0] - c[0], cam[1] - c[1]
        a = math.atan2(dy, dx) + math.radians(float(PS.get("azimuth_deg", 25.0)))
        loc = [c[0] + dist * math.cos(el) * math.cos(a), c[1] + dist * math.cos(el) * math.sin(a),
               c[2] + dist * math.sin(el)]
        size = p.get("size") or [0.4, 0.4]
        r = 0.5 * math.hypot(float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else 0.5 * float(size)
        cone = math.degrees(2.0 * math.atan2(r * float(PS.get("cover", 1.3)), dist))
        out.append(_light(f"prop.{p.get('id', 'prop')}", "wash", "SPOT", loc, list(c), level * spot_k * dist * dist,
                          resolve_color(PS.get("color") or {"kelvin": PS.get("kelvin", 4800)}),
                          spot_size_deg=cone, spot_blend=float(PS.get("spot_blend", 0.45)),
                          shadow_soft_size=float(PS.get("radius", 0.12)), use_shadow=True, subject=None))
    return out


def _plan_stage_wash(S: dict, heads: list, cam, area_k: float) -> list[dict]:
    """One big soft overhead front wash over the playing area. The per-subject key/fill are light-linked
    to their subject (flagged off the set), so this is what lights the desk/floor and grounds the
    presenters with a soft floor shadow. Its level is low so it barely changes the faces' key:fill."""
    level = max(0.0, float(S.get("level", 0.0)))
    if level <= 0 or not heads:
        return []
    cx = sum(h[0] for h in heads) / len(heads)
    cy = sum(h[1] for h in heads) / len(heads)
    dx, dy = cam[0] - cx, cam[1] - cy
    dl = math.hypot(dx, dy) or 1.0
    throw = float(S.get("throw_m", 3.0))
    loc = [cx + dx / dl * throw, cy + dy / dl * throw, float(S.get("height_m", 4.6))]
    aim = [cx, cy, float(S.get("aim_z", 0.6))]
    d = math.dist(loc, aim)
    return [_light("wash.stage", "wash", "AREA", loc, aim, level * area_k * d * d,
                   resolve_color(S.get("color") or {"kelvin": S.get("kelvin", 5000)}),
                   size=float(S.get("size", 4.0)), size_y=float(S.get("size_y", 2.0)), use_shadow=True,
                   spread_deg=float(S.get("spread_deg", 100)), shadow_soft_size=1.0)]


def _plan_backdrop(B: dict, plane: dict, spot_k: float, area_k: float) -> list[dict]:
    out = []
    level = max(0.0, float(B.get("level", 0.35)))
    c, (w, hgt), n = plane["center"], plane["size"], plane["normal"]
    # wall tangent (horizontal, perpendicular to the normal)
    tx, ty = -n[1], n[0]
    tl = math.hypot(tx, ty) or 1.0
    tx, ty = tx / tl, ty / tl
    base_z = c[2] - hgt / 2.0
    colors = [resolve_color(col) for col in (B.get("colors") or [[1, 1, 1]])]
    if level > 0:
        count = int(min(7, max(2, round(w / max(float(B.get("spacing_m", 2.6)), 0.5)))))
        throw = float(B.get("throw_m", 2.4))
        rig_z = float(B.get("rig_height_m", 4.6))
        aim_z = base_z + hgt * float(B.get("aim_height_frac", 0.42))
        for i in range(count):
            off = (i - (count - 1) / 2.0) * (w * 0.9 / count)
            aim = [c[0] + tx * off, c[1] + ty * off, aim_z]
            loc = [aim[0] + n[0] * throw, aim[1] + n[1] * throw, max(rig_z, aim_z + 1.0)]
            d = math.dist(loc, aim)
            out.append(_light(f"wash.{i}", "background", "SPOT", loc, aim, level * spot_k * d * d,
                              colors[i % len(colors)], spot_size_deg=float(B.get("spot_size_deg", 58)),
                              spot_blend=float(B.get("spot_blend", 0.9)), shadow_soft_size=0.15, use_shadow=True))
    gr = max(0.0, float(B.get("ground_row", 0.0)))
    if gr > 0:
        loc = [c[0] + n[0] * 0.45, c[1] + n[1] * 0.45, base_z + 0.08]
        aim = [c[0], c[1], base_z + hgt * 0.6]
        d = math.dist(loc, aim)
        out.append(_light("wash.ground_row", "wash", "AREA", loc, aim, gr * area_k * d * d * 0.5,
                          resolve_color(B.get("ground_row_color", [0.3, 0.4, 1.0])), size=w * 0.9, size_y=0.12,
                          use_shadow=False, spread_deg=120))
    return out


def _plan_bounce(BO: dict, screens: list, bounce_k: float) -> list[dict]:
    out = []
    level = max(0.0, float(BO.get("level", 0.5)))
    if level <= 0:
        return out
    for e in screens:
        pos = _pos_of(e)
        if pos is None:
            continue
        c = _v(pos, f"screen {e['name']}.center")
        size = e.get("size") or [1.6, 0.9]
        n = _v(e.get("normal") or [0.0, 1.0, 0.0], f"screen {e['name']}.normal")
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        n = [x / ln for x in n]
        area = float(size[0]) * float(size[1])
        col = resolve_color(e.get("color") or e.get("bounce_color") or BO.get("color") or {"kelvin": 7500})
        lvl = level * float(e.get("level", 1.0))
        out.append(_light(f"bounce.{e['name']}", "bounce", "AREA", [c[i] + n[i] * 0.05 for i in range(3)],
                          [c[i] + n[i] for i in range(3)], lvl * bounce_k * area, col,
                          size=float(size[0]), size_y=float(size[1]), use_shadow=bool(BO.get("use_shadow", True)),
                          spread_deg=160))
    return out


def _plan_practicals(PR: dict, practicals: list, practical_w: float) -> list[dict]:
    """Practical fixtures -> lights. Energy: ``energy_w`` if given; else from the fixture's emission
    ``strength`` (set modules) so the light matches how bright the fixture looks: AREA ``strength * area *
    pi``, POINT ``practical_w * strength / 15``; else ``practical_w * intensity``. Scaled by the preset's
    ``practical.level``."""
    out = []
    level = max(0.0, float(PR.get("level", 1.0)))
    for e in practicals:
        pos = _pos_of(e)
        if pos is None:
            continue
        loc = _v(pos, f"practical {e['name']}.position")
        col = e.get("color")
        if col is None and "kelvin" in e:
            col = {"kelvin": e["kelvin"]}
        rgb = resolve_color(col if col is not None else PR.get("color") or {"kelvin": 3000})
        size = e.get("size")
        ltype = str(e.get("light_type") or ("AREA" if isinstance(size, (list, tuple)) else "POINT")).upper()
        if ltype not in LIGHT_TYPES:
            ltype = "POINT"
        sx, sy = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else (0.3, 0.3)
        if "energy_w" in e:
            energy = float(e["energy_w"])
        elif e.get("strength") is not None:
            st = float(e["strength"])
            energy = st * sx * sy * math.pi if ltype == "AREA" else practical_w * st / 15.0
        else:
            energy = practical_w * float(e.get("intensity", 1.0))
        energy *= level
        n = _v(e.get("normal") or e.get("direction") or [0.0, 0.0, -1.0], f"practical {e['name']}.normal")
        tgt = [loc[i] + n[i] for i in range(3)]
        if ltype == "AREA":
            out.append(_light(f"practical.{e['name']}", "practical", "AREA", loc, tgt, energy, rgb, size=sx,
                              size_y=sy, use_shadow=bool(e.get("use_shadow", False)), spread_deg=180))
        else:
            radius = float(e.get("radius", size if isinstance(size, (int, float)) else 0.08))
            out.append(_light(f"practical.{e['name']}", "practical", ltype, loc, tgt, energy, rgb,
                              shadow_soft_size=radius, use_shadow=bool(e.get("use_shadow", False)),
                              spot_size_deg=float(e.get("spot_size_deg", 70.0)), spot_blend=float(e.get("spot_blend", 0.6))))
    return out


def set_lights_for(spec) -> list[dict]:
    """``set_lights`` for a stage set (path, raw dict or ``set_spec.load_set`` result): its backdrop
    (cyclorama, else the rearmost back_wall), its screens (bounce) and its practical fixtures."""
    from starforge.stage import set_spec as S          # pure; imported lazily to keep this module standalone
    spec = spec if isinstance(spec, dict) and spec.get("_normalized") == S.SCHEMA else S.load_set(spec)
    anchors = S.set_anchors(spec)
    backdrop = None
    mods = [m for m in spec["modules"] if m.get("visible", True)]
    cyc = next((m for m in mods if m["type"] == "cyclorama"), None)
    if cyc is not None:
        r, h = float(cyc["params"]["radius"]), float(cyc["params"]["height"])
        arc = math.radians(float(cyc["params"].get("arc_deg", 140.0)))
        backdrop = {"center": S.to_world(cyc, [0.0, -r, h / 2.0]), "size": [2 * r * math.sin(min(arc, math.pi) / 2), h],
                    "normal": S.dir_to_world(cyc, [0.0, 1.0, 0.0]), "module": cyc["id"]}
    else:
        walls = [m for m in mods if m["type"] == "back_wall"]
        if walls:
            w = min(walls, key=lambda m: (S.to_world(m, [0, 0, 0])[1], -float(m["params"]["size"][0])))
            sw, sh = (float(v) for v in w["params"]["size"])
            backdrop = {"center": S.to_world(w, [0.0, 0.0, sh / 2.0]), "size": [sw, sh],
                        "normal": S.dir_to_world(w, [0.0, 1.0, 0.0]), "module": w["id"]}
    practicals = [{**p, "name": p.get("module")} for p in anchors.get("practicals", [])]
    out = set_lights_from_anchors(anchors, practicals, backdrop=backdrop)
    # a screen showing procedural content bounces its own average colour (a teal LED wall puts a cool
    # edge on the presenters in front of it); image screens keep the preset's bounce colour
    by_id = {m["id"]: m for m in mods}
    for e in out:
        if e.get("kind") != "screen":
            continue
        mod = by_id.get(((spec.get("screens") or {}).get(e["name"]) or {}).get("module"))
        if mod is None or (mod.get("params") or {}).get("image"):
            continue
        cols = [c for c in (mod.get("params") or {}).get("colors") or () if _is_color(c)]
        if cols:
            rgb = [sum(resolve_color(c)[i] for c in cols) / len(cols) for i in range(3)]
            peak = max(rgb)
            if peak > 1e-4:
                e["color"] = [round(c / peak, 4) for c in rgb]
    return out


def render_settings(plan_or_render: dict, quality: str = "preview") -> dict:
    """Flatten the plan's render block for one quality tier (``preview`` | ``final``)."""
    render = plan_or_render.get("render", plan_or_render)
    tiers = render.get("tiers", {})
    if quality not in tiers:
        raise LightPlanError(f"unknown render quality {quality!r}; tiers: {', '.join(sorted(tiers))}")
    tier = tiers[quality]
    out = {k: copy.deepcopy(v) for k, v in render.items() if k != "tiers"}
    out["quality"] = quality
    out["samples"] = int(tier.get("samples", 16))
    for k in ("shadow_rays", "shadow_steps", "resolution_scale", "volumetric_samples"):
        if k in tier:
            out[k] = tier[k]
    out["haze"] = {**out.get("haze", {}), "enabled": bool(out.get("haze", {}).get("enabled", True) and tier.get("haze", True))}
    out["motion_blur"] = {**out.get("motion_blur", {}),
                          "enabled": bool(out.get("motion_blur", {}).get("enabled", True) and tier.get("motion_blur", True))}
    if "glare_quality" in tier:
        out["glare"] = {**out.get("glare", {}), "quality": tier["glare_quality"]}
    return out
