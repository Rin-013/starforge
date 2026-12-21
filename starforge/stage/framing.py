"""Eye-height-aware shot framing: a pinhole framing solver driven by ``data/shot_grammar.json``.

``frame_shot(shot_type, subjects, aspect=...)`` turns measured avatar landmarks into a camera spec
(``CamSpec``): position, aim target, lens, sensor, focus distance, f-stop and roll.

Model
-----
Pinhole camera, 36x24 mm sensor with **vertical** fit (``sensor_height_mm`` = 24), so the vertical
half field of view is ``tan_v = 12 / lens_mm`` and the horizontal one ``tan_h = tan_v * aspect``. A
world point ``P`` projects to normalized device coordinates ``x, y`` in -1..1 (``y`` up, see
:func:`project`). "Fractions" are measured from the frame **top**: ``frac = (1 - y) / 2``.

Solver (per shot)
-----------------
1. **Vertical targets.** The grammar gives a headroom fraction above the measured head top, an eye
   line (about 1/3) and a bottom cut at a named body landmark (never a joint). With the frame's top
   height ``A`` and height ``F`` in the subject plane, each wish ``(A - z) / F = frac`` is linear in
   ``(A, F)``; a weighted least-squares fit balances them, then headroom is clamped to
   ``[headroom_min, headroom_max]`` so a close-up can never crop the head (except ``allow_head_crop``
   shots such as the ECU). Head top comes from the measurement, never from a fixed height.
2. **Exact solve.** Damped Newton on ``(distance, pitch, yaw)`` with the full 3-D projection places the
   head top and the bottom cut at those fractions and puts the eye (singles) at its look-room offset
   toward the gaze, or centres a group.
3. **Fit.** Every subject's shoulders plus ``edge_pad_m`` must sit inside ``1 - side_margin``; when they
   do not, the camera pulls back (width mode: head top + left/right edges) and the cut drops.
4. **Joints.** If the bottom edge crosses a subject within ``joint_tolerance`` (of frame height) of the
   neck, elbow, wrist, hip, knee or ankle, the cut moves off the joint and the shot is re-solved.
5. **Constraints.** The camera keeps to the +Y side of the line of action (``side="reverse"`` crosses
   it) and inside ``camera_zone``; when clamped, the lens (not the distance) is re-solved.
6. **Focus.** Focus is the depth of the nearest subject's eyes; f-stop comes from the grammar.

Pure Python + numpy; no ``bpy``.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .ik import cross

GRAMMAR_PATH = Path(__file__).resolve().parent / "data" / "shot_grammar.json"
SENSOR_W_MM = 36.0
SENSOR_H_MM = 24.0
UP = np.array([0.0, 0.0, 1.0])

FramingError = type("FramingError", (ValueError,), {"__doc__": "Bad shot type or subjects for frame_shot."})


# ------------------------------------------------------------------------------------------ grammar
def _merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_GRAMMAR_CACHE: dict | None = None


def load_grammar(overrides: Mapping | None = None) -> dict:
    """The shot grammar, deep-merged with ``overrides`` (same shape as the JSON file)."""
    global _GRAMMAR_CACHE
    if _GRAMMAR_CACHE is None:
        _GRAMMAR_CACHE = json.loads(GRAMMAR_PATH.read_text(encoding="utf-8"))
    g = copy.deepcopy(_GRAMMAR_CACHE)
    return _merge(g, overrides) if overrides else g


def shot_types(grammar: Mapping | None = None) -> list[str]:
    return sorted((grammar or load_grammar())["shots"])


def canonical_shot(name: str, grammar: Mapping | None = None) -> str | None:
    """A shot type name (or alias) -> grammar shot type, else None."""
    g = grammar or load_grammar()
    n = str(name or "").strip().lower()
    if n in g["shots"]:
        return n
    a = (g.get("aliases") or {}).get(n)
    return a if a in g["shots"] else None


def shot_rules(shot_type: str, grammar: Mapping | None = None, overrides: Mapping | None = None) -> dict:
    """Effective parameters of one shot type: grammar defaults < shot entry < ``overrides``."""
    g = grammar or load_grammar()
    st = canonical_shot(shot_type, g)
    if st is None:
        raise FramingError(f"unknown shot type {shot_type!r}; known: {', '.join(sorted(g['shots']))}")
    r = _merge(g.get("defaults") or {}, g["shots"][st])
    if overrides:
        r = _merge(r, overrides)
    r["shot_type"] = st
    return r


# ---------------------------------------------------------------------------------------- landmarks
def _v3(p: Any, name: str = "point") -> np.ndarray:
    try:
        a = [float(c) for c in p]
    except (TypeError, ValueError):
        raise FramingError(f"{name} must be [x, y, z], got {p!r}") from None
    if len(a) == 2:
        a.append(0.0)
    if len(a) != 3 or not all(map(math.isfinite, a)):
        raise FramingError(f"{name} must be a finite [x, y, z], got {p!r}")
    return np.array(a)


def facing_vector(facing_deg: float) -> np.ndarray:
    """World forward of an actor turned ``facing_deg`` (0 = +Y, positive = toward -X)."""
    t = math.radians(float(facing_deg or 0.0))
    return np.array([-math.sin(t), math.cos(t), 0.0])


def normalize_subject(s: Mapping) -> dict:
    """Fill missing landmarks of an actor subject with human proportions; returns numpy points."""
    if "eye" not in s:
        raise FramingError(f"subject {s.get('id')!r} needs 'eye' (or 'center' for an insert)")
    eye = _v3(s["eye"], "eye")
    head_top = _v3(s["head_top"], "head_top") if s.get("head_top") is not None else eye + [0, 0, 0.12]
    if head_top[2] <= eye[2]:
        raise FramingError(f"subject {s.get('id')!r}: head_top must be above the eye")
    span = head_top[2] - eye[2]
    chin = _v3(s["chin"], "chin") if s.get("chin") is not None else eye - [0, 0, 0.95 * span]
    hip = _v3(s["hip"], "hip") if s.get("hip") is not None else np.array([eye[0], eye[1], head_top[2] * 0.53])
    floor_z = float(s.get("floor_z", 0.0))
    if not (head_top[2] > eye[2] > chin[2] > hip[2] > floor_z - 1e-9):
        raise FramingError(f"subject {s.get('id')!r}: need head_top > eye > chin > hip > floor")
    gaze = None
    if s.get("gaze") is not None:
        g = _v3(s["gaze"], "gaze") - eye
        g[2] = 0.0
        if np.linalg.norm(g) > 1e-6:
            gaze = g / np.linalg.norm(g)
    if gaze is None:
        gaze = facing_vector(s.get("facing_deg", 0.0))
    return {"id": s.get("id"), "eye": eye, "head_top": head_top, "chin": chin, "hip": hip,
            "floor_z": floor_z, "shoulder_width": float(s.get("shoulder_width") or 0.42),
            "arm_half_width": float(s.get("arm_half_width") or 0.0),
            "facing": facing_vector(s.get("facing_deg", 0.0)), "gaze": gaze,
            "gaze_given": s.get("gaze") is not None}


def landmark_heights(subj: Mapping) -> dict:
    """Named heights (z, metres) of body landmarks and joints for one normalized subject.

    Cuts: ``head_top, eye, chin, under_chin, collar, upper_chest, chest, waist, mid_thigh, below_knee,
    floor``. Joints (never cut there): ``joint_neck, joint_shoulder, joint_elbow, joint_wrist, joint_hip,
    joint_knee, joint_ankle``. Torso = chin..hip, leg = hip..floor.
    """
    ht, ez, cz, hz = (float(subj[k][2]) for k in ("head_top", "eye", "chin", "hip"))
    fz = float(subj.get("floor_z", 0.0))
    head, torso, leg = ht - cz, cz - hz, hz - fz
    return {
        "head_top": ht, "eye": ez, "chin": cz,
        "under_chin": cz - 0.14 * head,
        "collar": cz - 0.2 * torso,
        "upper_chest": cz - 0.3 * torso,
        "chest": cz - 0.47 * torso,
        "waist": cz - 0.86 * torso,
        "mid_thigh": fz + 0.74 * leg,
        "below_knee": fz + 0.4 * leg,
        "floor": fz,
        "joint_neck": cz - 0.06 * torso,
        "joint_shoulder": cz - 0.15 * torso,
        "joint_elbow": cz - 0.64 * torso,
        "joint_wrist": hz - 0.04 * leg,
        "joint_hip": hz,
        "joint_knee": fz + 0.53 * leg,
        "joint_ankle": fz + 0.06 * leg,
    }


JOINTS = ("joint_neck", "joint_shoulder", "joint_elbow", "joint_wrist", "joint_hip", "joint_knee", "joint_ankle")


# --------------------------------------------------------------------------------------- projection
def _basis(yaw: float, pitch: float, roll_deg: float = 0.0):
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    fwd = np.array([cp * cy, cp * sy, sp])
    right = np.array([sy, -cy, 0.0])
    up = cross(right, fwd)
    if roll_deg:
        r = math.radians(roll_deg)
        right, up = math.cos(r) * right + math.sin(r) * up, -math.sin(r) * right + math.cos(r) * up
    return fwd, right, up


def look_basis(position: Sequence[float], target: Sequence[float], roll_deg: float = 0.0):
    """(forward, right, up) unit vectors of a camera at ``position`` aimed at ``target`` (Blender track,
    -Z forward / +Y up), then rolled ``roll_deg`` about the view axis."""
    d = _v3(target, "target") - _v3(position, "position")
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        raise FramingError("camera target coincides with its position")
    d /= n
    yaw = math.atan2(d[1], d[0])
    pitch = math.asin(max(-1.0, min(1.0, d[2])))
    return _basis(yaw, pitch, roll_deg)


def project(spec: Mapping, point: Sequence[float], aspect: float) -> tuple[float, float, float]:
    """Project a world point through a CamSpec -> ``(x, y, depth)``; x/y in -1..1 inside the frame
    (y up), depth along the view axis (negative = behind the camera)."""
    return _through(_view(spec), _v3(point), aspect)


def _view(spec: Mapping) -> tuple:
    """What every point projected through one CamSpec shares: position, axes and half the sensor's slope."""
    fwd, right, up = look_basis(spec["position"], spec["target"], float(spec.get("roll_deg", 0.0) or 0.0))
    return _v3(spec["position"]), fwd, right, up, \
        0.5 * float(spec.get("sensor_height_mm", SENSOR_H_MM)) / float(spec["lens_mm"])


def _through(view: tuple, p: np.ndarray, aspect: float) -> tuple[float, float, float]:
    pos, fwd, right, up, tv = view
    d = p - pos
    z = float(d @ fwd)
    if abs(z) < 1e-9:
        z = 1e-9
    return float(d @ right) / (z * tv * aspect), float(d @ up) / (z * tv), z


def frame_fraction(spec: Mapping, point: Sequence[float], aspect: float) -> tuple[float, float]:
    """``(from_left, from_top)`` fractions of the frame (0..1 inside) for a world point."""
    x, y, _ = project(spec, point, aspect)
    return (x + 1.0) / 2.0, (1.0 - y) / 2.0


# ----------------------------------------------------------------------------------------- solving
def _cam_proj(cam: dict, P: np.ndarray, aspect: float) -> tuple[float, float]:
    fwd, right, up = _basis(cam["yaw"], cam["pitch"])
    tv = 0.5 * SENSOR_H_MM / cam["lens"]
    d = P - cam["pos"]
    z = float(d @ fwd)
    z = z if abs(z) > 1e-6 else 1e-6
    return float(d @ right) / (z * tv * aspect), float(d @ up) / (z * tv)


def _newton(fun, x0: np.ndarray, *, iters: int = 60, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    x = np.array(x0, dtype=float)
    r = fun(x)
    err = float(r @ r)
    for _ in range(iters):
        if err < tol:
            break
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (fun(xp) - r) / h
        try:
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate geometry
            break
        lam = 1.0
        improved = False
        while lam > 1e-4:
            xn = x + lam * step
            rn = fun(xn)
            en = float(rn @ rn)
            if np.all(np.isfinite(rn)) and en < err:
                x, r, err, improved = xn, rn, en, True
                break
            lam *= 0.5
        if not improved:
            break
    return x, err


def _bisect(f, lo: float, hi: float, iters: int = 80) -> float:
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ls_fracs(rows: list[tuple[float, float, float]], hr_row: tuple[float, float] | None,
              hr_min: float, hr_max: float) -> tuple[float, float]:
    """Weighted LS for (A, F) from rows (z, target_frac, weight): A - frac*F = z. Then clamp headroom.
    ``hr_row`` = (head_top_z, weight) is part of rows already; returns (A, F)."""
    rows = [r for r in rows if r[2] > 0]
    M = np.array([[math.sqrt(w), -math.sqrt(w) * f] for _, f, w in rows])
    b = np.array([math.sqrt(w) * z for z, _, w in rows])
    A, F = np.linalg.lstsq(M, b, rcond=None)[0]
    if hr_row is not None and F > 1e-6:
        ht = hr_row[0]
        hr = (A - ht) / F
        if hr < hr_min or hr > hr_max:
            fix = hr_min if hr < hr_min else hr_max
            # A = ht + fix*F; minimise sum w (ht + fix F - f F - z)^2 over F
            num = sum(w * (f - fix) * (ht - z) for z, f, w in rows if not (z == ht and w == hr_row[1]))
            den = sum(w * (f - fix) ** 2 for z, f, w in rows if not (z == ht and w == hr_row[1]))
            if den > 1e-12:
                F = num / den
                A = ht + fix * F
    if F <= 1e-3:
        raise FramingError("shot grammar produced a degenerate frame height; check the landmark weights")
    return float(A), float(F)


def _line(line_of_action, subjects: list[dict]):
    if line_of_action is None:
        origin = np.mean([s["eye"] for s in subjects], axis=0)
        direction = np.array([1.0, 0.0, 0.0])
    elif isinstance(line_of_action, Mapping):
        origin = _v3(line_of_action.get("origin", [0, 0, 0]), "line_of_action.origin")
        direction = _v3(line_of_action.get("direction", [1, 0, 0]), "line_of_action.direction")
    else:
        a, b = (_v3(p, "line_of_action point") for p in line_of_action)
        origin, direction = a, b - a
    direction = np.array([direction[0], direction[1], 0.0])
    if np.linalg.norm(direction) < 1e-9:
        raise FramingError("line_of_action direction is zero")
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0], 0.0])
    if normal[1] < 0 or (abs(normal[1]) < 1e-9 and normal[0] < 0):
        normal = -normal  # the camera side is +Y
    return np.array([origin[0], origin[1], 0.0]), direction, normal


def _rot_z(v: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _edges(subjects: list[dict], cam: dict, rules: Mapping) -> list[np.ndarray]:
    """Shoulder/head edge points of every subject, offset along the camera's horizontal right."""
    _, right, _ = _basis(cam["yaw"], 0.0)
    pad = float(rules.get("edge_pad_m", 0.12))
    pts = []
    for s in subjects:
        lm = landmark_heights(s)
        # the widest of the shoulders and the (animated) elbows/hands, so a group shot keeps arms in frame
        half = max(0.5 * s["shoulder_width"], float(s.get("arm_half_width") or 0.0)) + pad
        for z in (lm["eye"], lm["joint_shoulder"]):
            c = np.array([s["eye"][0], s["eye"][1], z])
            pts += [c - right * half, c + right * half]
    mw = float(rules.get("min_width_m", 0.0) or 0.0)
    if mw > 0:
        c = np.mean([s["eye"] for s in subjects], axis=0)
        pts += [c - right * mw / 2, c + right * mw / 2]
    return pts


def _bottom_cut_z(cam: dict, subj: dict, aspect: float) -> float:
    """Height where the bottom frame edge crosses the subject's vertical line."""
    fwd, _, up = _basis(cam["yaw"], cam["pitch"])
    tv = 0.5 * SENSOR_H_MM / cam["lens"]
    w = up + tv * fwd
    p, q = cam["pos"], subj["eye"]
    if abs(w[2]) < 1e-9:
        return float("-inf")
    return float(p[2] - (w[0] * (q[0] - p[0]) + w[1] * (q[1] - p[1])) / w[2])


def _avoid_shapes(avoid: Iterable[Mapping] | None) -> list[dict]:
    """Things a shot must show whole or not at all: actor heads (``eye``/``head_top``/``chin`` -> a sphere
    around the skull) and props (``center`` + ``size`` -> a box)."""
    out = []
    for s in avoid or ():
        if not isinstance(s, Mapping):
            continue
        if s.get("eye") is not None and s.get("head_top") is not None:
            eye, top = _v3(s["eye"], "avoid.eye"), _v3(s["head_top"], "avoid.head_top")
            chin = _v3(s["chin"], "avoid.chin") if s.get("chin") is not None else eye - [0, 0, top[2] - eye[2]]
            c = np.array([0.5 * (eye[0] + top[0]), 0.5 * (eye[1] + top[1]), 0.5 * (top[2] + chin[2])])
            r = 0.55 * float(top[2] - chin[2])
            out.append({"id": s.get("id"), "kind": "head", "center": c, "half": np.array([r, r, r])})
        elif s.get("center") is not None:
            size = s.get("size", 0.3)
            w, h = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else (float(size), float(size))
            d = float(s.get("depth", w * 0.7))
            out.append({"id": s.get("id"), "kind": "prop", "center": _v3(s["center"], "avoid.center"),
                        "half": np.array([w / 2, d / 2, h / 2])})
    return out


_CORNERS = np.array([[dx, dy, dz] for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])


def _shape_inside(view: tuple, sh: Mapping, aspect: float) -> float | None:
    """Fraction (0..1) of a shape's projected bounding box inside the frame of ``view`` (:func:`_view`); None
    when it reaches behind the camera."""
    xs, ys = [], []
    for p in sh["center"] + sh["half"] * _CORNERS:
        x, y, z = _through(view, p, aspect)
        if z <= 0.05:
            return None
        xs.append(x)
        ys.append(y)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    area = max(1e-9, (x1 - x0) * (y1 - y0))
    ix = max(0.0, min(x1, 1.0) - max(x0, -1.0))
    iy = max(0.0, min(y1, 1.0) - max(y0, -1.0))
    return ix * iy / area


def inside_fraction(spec: Mapping, thing: Mapping, aspect: float) -> float:
    """How much of a prop (``{center, size}``) or an actor's head (``{eye, head_top, chin}``) a CamSpec shows:
    the fraction of its projected box inside the frame (0 = out, 1 = wholly in)."""
    shapes = _avoid_shapes([thing])
    if not shapes:
        return 0.0
    f = _shape_inside(_view(spec), shapes[0], aspect)
    return 0.0 if f is None else float(f)


def _frame_overlap(spec: Mapping, shapes: list[dict], aspect: float, *, behind_weight: float = 1.0) -> float:
    """Sum over shapes of how *partially* each one is in frame (0 = fully in or fully out; 0.5 = half cut
    by a frame edge), so a sliver at an edge and a half-cut box both cost. Shapes reaching behind the
    camera count as out. ``behind_weight`` scales the cost of shapes wholly behind the focus plane (a
    shallow-focus insert renders them soft: a blurred arm in the background reads, a sharp one entering
    from the foreground does not)."""
    total = 0.0
    fwd = None
    if behind_weight != 1.0 and spec.get("focus_distance"):
        fwd = _unit(np.asarray(spec["target"], dtype=float) - np.asarray(spec["position"], dtype=float))
    view = _view(spec) if shapes else None
    for sh in shapes:
        frac = _shape_inside(view, sh, aspect)
        if frac is None:
            continue
        if 0.0 < frac < 1.0:
            w = 1.0
            if fwd is not None:
                near = float(np.dot(sh["center"] - np.asarray(spec["position"], dtype=float), fwd)) - \
                    float(np.sum(np.abs(np.asarray(sh["half"], dtype=float) * fwd)))
                if near > float(spec["focus_distance"]):
                    w = behind_weight
            total += w * min(frac, 1.0 - frac)
    return total


def frame_shot(shot_type: str, subjects: Sequence[Mapping], *, aspect: float, rules: Mapping | None = None,
               lens_mm: float | None = None, side: str = "camera", line_of_action=None,
               camera_zone: Mapping | None = None, overrides: Mapping | None = None,
               avoid: Iterable[Mapping] | None = None) -> dict:
    """Solve a broadcast camera (see :func:`_frame_shot`).

    ``avoid`` (optional): other actors' heads (``{id, eye, head_top, chin}``) and props (``{id, center,
    size}``) that must be wholly in or wholly out of frame. When the solved shot cuts one with a frame
    edge, nearby variants (camera swung around the subject or raised; for inserts also tighter and lower)
    are tried and the cleanest one closest to the grammar wins. ``framing.avoid`` records the result."""
    spec = _frame_shot(shot_type, subjects, aspect=aspect, rules=rules, lens_mm=lens_mm, side=side,
                       line_of_action=line_of_action, camera_zone=camera_zone, overrides=overrides)
    framed = {s.get("id") for s in subjects}
    shapes = [sh for sh in _avoid_shapes(avoid) if sh["id"] is None or sh["id"] not in framed]
    if not shapes:
        return spec
    grammar = rules if (isinstance(rules, Mapping) and "shots" in rules) else load_grammar()
    R = shot_rules(shot_type, grammar, overrides)
    screen = R["shot_type"] == "insert" and _is_screen(subjects)
    if screen:
        R = screen_insert_rules(shot_type, grammar, overrides)
    bw = float(R.get("background_occluder_weight", 1.0))
    base = _frame_overlap(spec, shapes, aspect, behind_weight=bw)
    if base <= 1e-3:
        spec["framing"]["avoid"] = {"overlap": 0.0, "base_overlap": 0.0, "variant": None}
        return spec
    over0 = dict(overrides or {})
    if R["shot_type"] == "insert":
        el0, fill0 = float(R.get("elevation_deg", 15.0)), float(R.get("fill", 0.6))
        # a screen is never cropped (its picture is the subject): only wider, never tighter
        fills = (1.0, 0.94, 0.88, 0.8) if screen else (1.0, 1.15, 1.3, 1.45, 1.65, 1.85)
        variants = [{"azimuth_deg": a, "elevation_deg": el0 + e, "fill": fill0 * f}
                    for f in fills for e in (0.0, -6.0, 6.0, 12.0, -10.0, 18.0)
                    for a in (0.0, 8.0, -8.0, 16.0, -16.0, 24.0, -24.0, 32.0, -32.0)]

        def cost(v):
            return abs(v["azimuth_deg"]) / 16.0 + abs(v["elevation_deg"] - el0) / 10.0 + abs(v["fill"] / fill0 - 1.0) * 2.0
    else:
        # singles/groups: swing around the subject, tighten the bottom cut (a prop poking into a lower
        # corner leaves frame), and only then raise the camera (looking down on faces is the last resort)
        az0, h0 = float(R.get("azimuth_deg", 0.0) or 0.0), float(R.get("height_offset_m", 0.0) or 0.0)
        bf0 = float(R.get("bottom_frac", 1.0))
        variants = [{"azimuth_deg": az0 + a, "height_offset_m": h0 + h, "bottom_frac": bf0 + b}
                    for b in (0.0, 0.1, 0.2) for h in (0.0, 0.04, 0.08, 0.13)
                    for a in (0.0, 4.0, -4.0, 8.0, -8.0, 12.0, -12.0, 18.0, -18.0)]
        if not (R.get("group") or len(subjects) > 1):
            # a single may also pan: the subject slides off centre (a prop at one edge leaves the frame)
            variants += [{"azimuth_deg": az0 + a, "height_offset_m": h0, "bottom_frac": bf0, "frame_x_offset": x}
                         for x in (0.12, -0.12, 0.24, -0.24, 0.34, -0.34) for a in (0.0, 6.0, -6.0)]

        def cost(v):
            return abs(v["azimuth_deg"] - az0) / 12.0 + abs(v["height_offset_m"] - h0) / 0.06 + \
                abs(v["bottom_frac"] - bf0) / 0.12 + abs(v.get("frame_x_offset", 0.0)) / 0.12
    best_ov, best_v, best = base, None, spec
    for v in sorted(variants, key=cost):
        try:
            cand = _frame_shot(shot_type, subjects, aspect=aspect, rules=rules, lens_mm=lens_mm, side=side,
                               line_of_action=line_of_action, camera_zone=camera_zone, overrides={**over0, **v})
        except FramingError:
            continue
        ov = _frame_overlap(cand, shapes, aspect, behind_weight=bw)
        # a variant must clear the cut or at least halve it; small gains are not worth moving the camera
        if ov < best_ov - 0.02 and (ov <= 1e-3 or ov <= 0.5 * base):
            best_ov, best_v, best = ov, v, cand
        if ov <= 1e-3:
            break
    best["framing"]["avoid"] = {"overlap": round(best_ov, 4), "base_overlap": round(base, 4), "variant": best_v}
    if best_ov > 1e-3:      # what is still cut by a frame edge (QA)
        cut, view = {}, _view(best)
        for sh in shapes:
            fr = _shape_inside(view, sh, aspect)
            if fr is not None and 0.0 < fr < 1.0:
                cut[str(sh["id"])] = round(fr, 3)
        best["framing"]["avoid"]["cut"] = cut
    return best


def _frame_shot(shot_type: str, subjects: Sequence[Mapping], *, aspect: float, rules: Mapping | None = None,
                lens_mm: float | None = None, side: str = "camera", line_of_action=None,
                camera_zone: Mapping | None = None, overrides: Mapping | None = None) -> dict:
    """Solve a broadcast camera for ``shot_type`` on measured ``subjects``. Returns a CamSpec.

    ``rules``: a full grammar (``load_grammar()`` shape); default the packaged one. ``overrides``: per-call
    shot parameters (e.g. ``{"headroom": 0.1, "azimuth_deg": 10}``). ``side``: ``"camera"`` (default,
    +Y side of the line), ``"left"``/``"right"`` (camera swung ``side_angle_deg`` toward the audience's
    left = +X / right = -X), or ``"reverse"`` (explicitly cross the line). ``camera_zone``:
    ``{"min": [x,y,z], "max": [x,y,z]}`` the camera must stay in (also accepted inside ``overrides``).
    Extra CamSpec keys: ``shot``, ``subjects``, ``use_dof``, ``sensor_fit``, ``framing`` (predicted
    metrics).
    """
    if not (isinstance(aspect, (int, float)) and aspect > 0):
        raise FramingError("aspect must be a positive width/height ratio")
    grammar = rules if (isinstance(rules, Mapping) and "shots" in rules) else load_grammar()
    R = shot_rules(shot_type, grammar, overrides)
    st = R["shot_type"]
    if camera_zone is None:
        camera_zone = R.get("camera_zone")
    if not subjects:
        raise FramingError(f"{st} needs at least one subject")
    if st == "insert" or any("eye" not in s and "center" in s for s in subjects):
        if _is_screen(subjects):
            R = screen_insert_rules(shot_type, grammar, overrides)
        return _frame_insert(R, subjects, aspect, lens_mm, side, line_of_action, camera_zone)
    subs = [normalize_subject(s) for s in subjects]
    lens = float(lens_mm or R["lens_mm"])
    origin, ldir, normal = _line(line_of_action, subs)
    if side == "reverse":
        normal = -normal
    elif side not in ("camera", "center", "left", "right", None):
        raise FramingError(f"side must be camera, left, right or reverse, got {side!r}")
    group = bool(R.get("group")) or len(subs) > 1 and st not in ("ots",)
    primary = subs[0]
    framed = subs if st != "ots" else [primary]

    # ---- azimuth (direction from the framed subjects toward the camera)
    if st == "ots":
        fg = subs[1] if len(subs) > 1 else None
        if fg is None:
            raise FramingError("ots needs two subjects: [framed, foreground shoulder]")
        back = _unit(np.array([fg["eye"][0] - primary["eye"][0], fg["eye"][1] - primary["eye"][1], 0.0]))
        lat = np.array([-back[1], back[0], 0.0])
        if lat @ normal < 0:
            lat = -lat
        s0 = 0.5 * fg["shoulder_width"] + float(R.get("shoulder_offset_m", 0.1))
        dfg = float(np.linalg.norm((fg["eye"] - primary["eye"])[:2]))
        ots_base = primary["eye"] + back * (dfg + float(R.get("behind_m", 0.7)))
        az = _unit(back * (dfg + float(R.get("behind_m", 0.7))) + lat * s0)
    else:
        ff = float(R.get("follow_facing", 0.5))
        # singles follow where the face actually points (the animated gaze) when it is known, so the
        # camera goes to the side the subject looks toward and the face reads 3/4, never profile
        use_gaze = not group and ff > 0 and primary.get("gaze_given")
        face = primary["gaze"] if use_gaze else np.mean([s["facing"] for s in framed], axis=0)
        if face @ normal < 0:
            face = face - 2 * (face @ normal) * normal
        face = _unit(face)
        az = _unit(normal * (1 - ff) + face * ff)
        cap = float(R.get("max_face_angle_deg", 0.0) or 0.0)
        if not group and cap > 0 and float(np.linalg.norm(face)) > 0.5:
            ang = math.degrees(math.atan2(face[0] * az[1] - face[1] * az[0], float(face @ az)))
            if abs(ang) > cap:
                az = _rot_z(face, math.copysign(cap, ang))
    if side == "left":
        az = _rot_z(az, -float(R.get("side_angle_deg", 25.0)))
    elif side == "right":
        az = _rot_z(az, float(R.get("side_angle_deg", 25.0)))
    az = _rot_z(az, float(R.get("azimuth_deg", 0.0) or 0.0))
    if az @ normal < 0.3:  # keep well on the camera side of the line
        t = _unit(az - (az @ normal) * normal)
        az = _unit(t * math.sqrt(1 - 0.3 ** 2) + normal * 0.3)

    # ---- vertical targets (least squares in the subject plane)
    lms = [landmark_heights(s) for s in framed]
    top_i = int(np.argmax([lm["head_top"] for lm in lms]))
    bname = R.get("bottom", "waist")
    if bname not in lms[0]:
        raise FramingError(f"{st}: unknown bottom landmark {bname!r}")
    bot_i = int(np.argmin([lm[bname] for lm in lms]))
    ht = lms[top_i]["head_top"]
    ez = float(np.mean([lm["eye"] for lm in lms]))
    bz = lms[bot_i][bname]
    if R.get("bottom_z") is not None:          # an explicit cut height (e.g. under hands on a desk)
        bz = float(R["bottom_z"])
        if not bz < ez:
            raise FramingError(f"{st}: bottom_z must be under the eye line")
    W = R.get("weights") or {}
    rows = [(bz, float(R.get("bottom_frac", 1.0)), float(W.get("bottom", 1.0))),
            (ez, float(R.get("eye_line", 0.35)), float(W.get("eye", 1.0)))]
    hr_row = None
    if float(W.get("headroom", 1.0)) > 0:
        hr_row = (ht, float(W.get("headroom", 1.0)))
        rows.append((ht, float(R.get("headroom", 0.08)), hr_row[1]))
    allow_crop = bool(R.get("allow_head_crop"))
    hr_min = float(R.get("headroom_min", 0.04)) if not allow_crop else -10.0
    A, F = _ls_fracs(rows, hr_row if not allow_crop else None, hr_min, float(R.get("headroom_max", 0.3)))
    if hr_row is None and not allow_crop:
        hr = (A - ht) / F
        if hr < hr_min:
            A = ht + hr_min * F

    anchor_xy = np.mean([s["eye"] for s in framed], axis=0)
    h = ez + float(R.get("height_offset_m", 0.0))
    top_pt = np.array([framed[top_i]["eye"][0], framed[top_i]["eye"][1], ht])

    def bot_pt(z: float) -> np.ndarray:
        return np.array([framed[bot_i]["eye"][0], framed[bot_i]["eye"][1], z])

    # ---- look room (singles)
    look = float(R.get("look_room", 0.0) or 0.0)
    yaw0 = math.atan2(-az[1], -az[0])
    _, right0, _ = _basis(yaw0, 0.0)
    if not group:
        k = max(-1.0, min(1.0, float(primary["gaze"] @ right0) / math.sin(math.radians(35))))
        x_eye = -look * k + float(R.get("frame_x_offset", 0.0) or 0.0)
        if st == "ots":  # the foreground shoulder takes one side of the frame, the subject the other
            fx = float((subs[1]["eye"] - (primary["eye"] + az * 10.0)) @ right0)
            x_eye = look if fx < 0 else -look
    else:
        x_eye = 0.0
    margin = 1.0 - float(R.get("side_margin", 0.07))
    lens_lo, lens_hi = (float(v) for v in R.get("lens_range_mm", [12, 300]))

    def make_cam(D, pitch, yaw, L, pos=None):
        p = pos if pos is not None else np.array([anchor_xy[0] + az[0] * D, anchor_xy[1] + az[1] * D, h])
        return {"pos": p, "pitch": pitch, "yaw": yaw, "lens": L}

    def residuals(cam, mode, ft, fb, zb):
        yt = _cam_proj(cam, top_pt, aspect)[1] - (1 - 2 * ft)
        if mode == "width":
            xs = [_cam_proj(cam, p, aspect)[0] for p in _edges(framed, cam, R)]
            return np.array([yt, min(xs) + margin, max(xs) - margin])
        yb = _cam_proj(cam, bot_pt(zb), aspect)[1] - (1 - 2 * fb)
        if group:
            xs = [_cam_proj(cam, p, aspect)[0] for p in _edges(framed, cam, R)]
            xr = 0.5 * (min(xs) + max(xs))
        else:
            xr = _cam_proj(cam, primary["eye"], aspect)[0] - x_eye
        return np.array([yt, yb, xr])

    def solve_dist(mode, ft, fb, zb, guess=None):
        tv = 0.5 * SENSOR_H_MM / lens
        if guess is None:
            yt, yb = 1 - 2 * ft, 1 - 2 * fb
            span = math.atan(yt * tv) - math.atan(yb * tv)
            D = _bisect(lambda d: (math.atan2(ht - h, d) - math.atan2(zb - h, d)) - span, 0.05, 500.0)
            pitch = math.atan2(ht - h, D) - math.atan(yt * tv)
            guess = np.array([D, pitch, yaw0])
        x, err = _newton(lambda v: residuals(make_cam(max(v[0], 0.05), v[1], v[2], lens), mode, ft, fb, zb), guess)
        return make_cam(max(x[0], 0.05), x[1], x[2], lens), err, x

    def solve_lens(pos, mode, ft, fb, zb, L0):
        d = anchor_xy - pos
        yaw = math.atan2(d[1], d[0])
        pitch = math.atan2(0.5 * (ht + zb) - pos[2], math.hypot(d[0], d[1]))
        f = lambda v: residuals(make_cam(0, v[1], v[2], math.exp(v[0]), pos), mode, ft, fb, zb)
        x, err = _newton(f, np.array([math.log(L0), pitch, yaw]))
        L = math.exp(x[0])
        if not (lens_lo <= L <= lens_hi):
            L = min(lens_hi, max(lens_lo, L))
            g = lambda v: residuals(make_cam(0, v[0], v[1], L, pos), mode, ft, fb, zb)[[0, 2]]
            y, err = _newton(g, np.array([x[1], x[2]]))
            return make_cam(0, y[0], y[1], L, pos), err
        return make_cam(0, x[1], x[2], L, pos), err

    ft = (A - ht) / F
    fb = (A - bz) / F
    mode = "fit"
    cam, err, x = solve_dist("fit", ft, fb, bz)
    if st == "ots":
        # The camera stands behind the foreground subject; lens, pitch, yaw and the sideways offset are
        # solved so the framed subject keeps its headroom/cut/look room and the inner edge of the foreground
        # head sits at fg_edge_x (the shoulder/head fills the outer part of the frame, out of focus).
        fg_x = -math.copysign(float(R.get("fg_edge_x", 0.5)), x_eye)
        head_r = 0.42 * float(fg["head_top"][2] - fg["chin"][2])

        def ots_cam(v):
            p = np.array([ots_base[0] + lat[0] * v[3], ots_base[1] + lat[1] * v[3], h])
            return make_cam(0, v[1], v[2], math.exp(v[0]), p)

        def ots_res(v):
            c = ots_cam(v)
            _, rt, _ = _basis(c["yaw"], 0.0)
            hc = np.array([fg["head_top"][0], fg["head_top"][1], fg["eye"][2]])  # head centre, not the face front
            inner = hc + rt * math.copysign(head_r, -fg_x)  # the fg head's edge nearest the subject
            return np.append(residuals(c, "fit", ft, fb, bz), _cam_proj(c, inner, aspect)[0] - fg_x)

        p0 = np.array([ots_base[0] + lat[0] * s0, ots_base[1] + lat[1] * s0, h])
        d0 = primary["eye"] - p0
        v0 = np.array([math.log(lens), math.atan2(ez - h, math.hypot(d0[0], d0[1])), math.atan2(d0[1], d0[0]), s0])
        v, err = _newton(ots_res, v0)
        cam = ots_cam(v)
        if not (lens_lo <= cam["lens"] <= lens_hi):
            cam, err = solve_lens(cam["pos"], "fit", ft, fb, bz, min(lens_hi, max(lens_lo, cam["lens"])))
        mode = "ots"

    def too_wide(c):
        xs = [_cam_proj(c, p, aspect)[0] for p in _edges(framed, c, R)]
        return group and (min(xs) < -margin - 1e-6 or max(xs) > margin + 1e-6)

    if too_wide(cam):
        mode = "width"
        cam, err, x = solve_dist("width", ft, fb, bz, guess=x)

    # ---- keep the bottom edge off joints
    tol = float(R.get("joint_tolerance", 0.0) or 0.0)
    if tol > 0 and st != "ots":
        Fh = F
        for _ in range(3):
            moved = False
            for s in framed:
                lm = landmark_heights(s)
                zc = _bottom_cut_z(cam, s, aspect)
                if zc <= lm["floor"] - tol * Fh:
                    continue  # feet and some floor are in
                near = [lm[j] for j in JOINTS if abs(zc - lm[j]) < tol * Fh]
                if not near:
                    continue
                j = near[0]
                tighter, looser = j + tol * Fh * 1.15, j - tol * Fh * 1.15
                if j == lm["joint_ankle"]:  # feet reach toward the lens: show them with floor under them
                    looser = lm["floor"] - tol * Fh * 1.15
                options = [looser] if mode == "width" else sorted((tighter, looser), key=lambda z: abs(z - zc))
                for zb_new in options:
                    trial, e2, x2 = solve_dist("fit", ft, 1.0, zb_new)
                    if not too_wide(trial):
                        cam, err, x, mode, bz = trial, e2, x2, "fit", zb_new
                        fb = 1.0
                        moved = True
                        break
                if moved:
                    break
            if not moved:
                break

    # ---- camera side + zone constraints (re-solve the lens when the position is clamped)
    pos = cam["pos"].copy()
    min_off = float(R.get("min_line_offset_m", 0.4))
    off = float((pos - origin) @ normal)
    clamped = False
    if off < min_off:
        pos = pos + normal * (min_off - off)
        clamped = True
    if camera_zone:
        lo, hi = _v3(camera_zone["min"], "camera_zone.min"), _v3(camera_zone["max"], "camera_zone.max")
        q = np.minimum(np.maximum(pos, lo), hi)
        if np.any(np.abs(q - pos) > 1e-9):
            pos, clamped = q, True
    if clamped:
        cam, err = solve_lens(pos, mode, ft, fb, bz, lens)
        mode += "+clamped"

    # ---- assemble the spec
    fwd, _, _ = _basis(cam["yaw"], cam["pitch"])
    depths = [float((s["eye"] - cam["pos"]) @ fwd) for s in framed]
    near_i = int(np.argmin([d if d > 0 else 1e9 for d in depths]))
    focus = max(0.1, depths[near_i])
    target = cam["pos"] + fwd * focus
    spec = {
        "position": [round(float(v), 6) for v in cam["pos"]],
        "target": [round(float(v), 6) for v in target],
        "lens_mm": round(float(cam["lens"]), 4),
        "sensor_height_mm": SENSOR_H_MM,
        "sensor_width_mm": SENSOR_W_MM,
        "sensor_fit": "VERTICAL",
        "focus_distance": round(focus, 5),
        "fstop": float(R.get("fstop", 4.0)),
        "use_dof": True,
        "roll_deg": float(R.get("roll_deg", 0.0) or 0.0),
        "shot": st,
        "subjects": [s.get("id") for s in subs],
        "focus_subject": framed[near_i].get("id"),
    }
    spec["framing"] = framing_metrics(spec, subjects if st != "ots" else subjects[:1], aspect,
                                      bottom=R.get("bottom"))
    spec["framing"].update({"mode": mode, "residual": round(math.sqrt(max(err, 0.0)), 6),
                            "target_headroom": round(ft, 4), "target_bottom_frac": round(fb, 4)})
    return spec


def _is_screen(subjects: Sequence[Mapping]) -> bool:
    """An insert of a set screen (``{center, size, normal, screen: true}``): the stage marks screen subjects."""
    return bool(subjects) and bool(subjects[0].get("screen"))


def screen_insert_rules(shot_type: str, grammar: Mapping | None = None, overrides: Mapping | None = None) -> dict:
    """Insert parameters for a screen subject: the insert entry < its ``screen`` block < ``overrides``."""
    g = grammar or load_grammar()
    base = shot_rules(shot_type, g)
    return shot_rules(shot_type, g, {**(base.get("screen") or {}), **dict(overrides or {})})


def _frame_insert(R, subjects, aspect, lens_mm, side, line_of_action, camera_zone) -> dict:
    s = subjects[0]
    if "center" not in s:
        raise FramingError("insert needs a subject with 'center' (and optional 'size', 'normal')")
    c = _v3(s["center"], "center")
    size = s.get("size", 0.4)
    w, hgt = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else (float(size), float(size))
    lens = float(lens_mm or R["lens_mm"])
    tv = 0.5 * SENSOR_H_MM / lens
    fill = float(R.get("fill", 0.6))
    D = max(0.5 * hgt / fill / tv, 0.5 * w / fill / (tv * aspect))
    n = _unit(np.array([*(_v3(s["normal"], "normal")[:2] if s.get("normal") is not None else (0.0, 1.0)), 0.0]))
    if side == "reverse":
        n = -n
    n = _rot_z(n, float(R.get("azimuth_deg", 0.0) or 0.0))
    el = math.radians(float(R.get("elevation_deg", 15.0)))
    pos = c + np.array([n[0] * math.cos(el), n[1] * math.cos(el), math.sin(el)]) * D
    if camera_zone:
        lo, hi = _v3(camera_zone["min"]), _v3(camera_zone["max"])
        q = np.minimum(np.maximum(pos, lo), hi)
        if np.any(np.abs(q - pos) > 1e-9):
            dist = float(np.linalg.norm(c - q))
            lens = float(min(300.0, max(12.0, lens * dist / D)))
            pos, D = q, dist
    spec = {"position": [round(float(v), 6) for v in pos], "target": [round(float(v), 6) for v in c],
            "lens_mm": round(lens, 4), "sensor_height_mm": SENSOR_H_MM, "sensor_width_mm": SENSOR_W_MM,
            "sensor_fit": "VERTICAL", "focus_distance": round(float(np.linalg.norm(c - pos)), 5),
            "fstop": float(R.get("fstop", 5.6)), "use_dof": True, "roll_deg": float(R.get("roll_deg", 0.0) or 0.0),
            "shot": "insert", "subjects": [s.get("id")], "focus_subject": s.get("id")}
    spec["framing"] = {"mode": "insert", "fill": fill}
    return spec


def framing_metrics(spec: Mapping, subjects: Iterable[Mapping], aspect: float, *, bottom: str | None = None) -> dict:
    """Where each subject's landmarks land in a CamSpec's frame (fractions from the top/left).

    ``head_top`` / ``eye`` / ``chin``: from-top fractions; ``eye_x``: from-left; ``bottom_cut_z``: height
    where the bottom edge crosses the subject; ``shoulders_x``: from-left of the shoulder edges.
    """
    out: dict = {"subjects": {}}
    fwd, right, up = look_basis(spec["position"], spec["target"], float(spec.get("roll_deg", 0.0) or 0.0))
    tv = 0.5 * float(spec.get("sensor_height_mm", SENSOR_H_MM)) / float(spec["lens_mm"])
    pos = _v3(spec["position"])
    w = up + tv * fwd
    for s in subjects:
        if "eye" not in s:
            continue
        n = normalize_subject(s)
        m = {k: round(frame_fraction(spec, n[k], aspect)[1], 4) for k in ("head_top", "eye", "chin")}
        m["eye_x"] = round(frame_fraction(spec, n["eye"], aspect)[0], 4)
        q = n["eye"]
        m["bottom_cut_z"] = round(float(pos[2] - (w[0] * (q[0] - pos[0]) + w[1] * (q[1] - pos[1])) / w[2]), 4) \
            if abs(w[2]) > 1e-9 else None
        half = 0.5 * n["shoulder_width"]
        _, r_h, _ = look_basis(pos, n["eye"])
        sz = landmark_heights(n)["joint_shoulder"]
        m["shoulders_x"] = [round(frame_fraction(spec, [q[0] + r_h[0] * d, q[1] + r_h[1] * d, sz], aspect)[0], 4)
                            for d in (-half, half)]
        if bottom:
            m["bottom_landmark_z"] = round(landmark_heights(n).get(bottom, float("nan")), 4)
        out["subjects"][str(n["id"])] = m
    if out["subjects"]:
        vals = list(out["subjects"].values())
        out["head_top_min"] = min(v["head_top"] for v in vals)
        out["eye_mean"] = round(float(np.mean([v["eye"] for v in vals])), 4)
    return out


__all__ = ["frame_shot", "screen_insert_rules", "inside_fraction", "project", "frame_fraction", "framing_metrics", "look_basis", "load_grammar",
           "shot_rules", "shot_types", "canonical_shot", "landmark_heights", "normalize_subject",
           "facing_vector", "FramingError", "GRAMMAR_PATH", "SENSOR_H_MM", "SENSOR_W_MM", "JOINTS"]
