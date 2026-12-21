"""Camera side of the storyboard (pure): nominal subjects, the planned camera track and move classification.

The storyboard never invents camera moves. It reads them from the plan:

* :func:`planned_track` calls the stage planner read-only (``starforge.stage.moves.plan_camera_track`` with
  the set's marks and nominal - or previously measured - presenter landmarks) and returns, per cut, the CamSpec
  at the shot's first and last frame plus the move list the planner chose (the event's own ``move``, else the
  grammar's ``default_move`` / ``long_move``, with ``pan_wide`` / ``arc_wide`` fitted by ``fit_moves``).
* :func:`classify_move` compares two CamSpecs (start and end of a shot) and names what the camera does on
  screen: ``static``, ``float`` (sub-centimetre broadcast drift), ``push_in`` / ``pull_out``, ``truck_left`` /
  ``truck_right``, ``pan_left`` / ``pan_right``, ``arc_left`` / ``arc_right``, ``crane_up`` / ``crane_down``,
  ``zoom_in`` / ``zoom_out``, with magnitudes and an ``arrow`` the page composer draws.

When the Blender storyboard renderer has run, its ``panels.json`` carries the CamSpec of every panel taken from
the backend's own camera track (framed on the *animated* landmarks); those specs replace the nominal ones and
the classification is redone on them (``camera_source: "render"``).

World conventions follow ``starforge/stage/CONTRACT.md``: Z up, metres, the audience/camera side is +Y.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from starforge.project import ROOT
SENSOR_H_MM = 24.0

# nominal landmarks (metres above the mark's floor) by seat type, for presenters height-normalized to 1.85 m;
# replaced by measured landmarks (a previous storyboard render's ``measure``) whenever they are known
NOMINAL = {
    "stand": {"eye": 1.60, "head_top": 1.80, "chin": 1.45, "hip": 1.00, "shoulder_width": 0.50},
    "desk": {"eye": 1.60, "head_top": 1.80, "chin": 1.45, "hip": 1.00, "shoulder_width": 0.50},
    "stool": {"eye": 1.30, "head_top": 1.50, "chin": 1.15, "hip": 0.78, "shoulder_width": 0.50},
}

# classification thresholds: below these a change is drift, not a move
POS_EPS_M = 0.03          # camera travel (truck / crane) in metres
PUSH_EPS = 0.025          # dolly travel as a fraction of the aim distance
TURN_EPS_DEG = 1.0        # view direction change (pan / arc)
ZOOM_EPS = 0.03           # lens change ratio


# ------------------------------------------------------------------------------------------ geometry
def _v(p) -> np.ndarray:
    return np.asarray([float(c) for c in p], dtype=float)


def look_basis(position, target, roll_deg: float = 0.0):
    """(forward, right, up) of a camera at ``position`` aimed at ``target`` (Z up)."""
    d = _v(target) - _v(position)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        d, n = np.array([0.0, -1.0, 0.0]), 1.0
    f = d / n
    r = np.cross(f, [0.0, 0.0, 1.0])
    if float(np.linalg.norm(r)) < 1e-9:
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    if roll_deg:
        a = math.radians(roll_deg)
        r, u = math.cos(a) * r + math.sin(a) * u, -math.sin(a) * r + math.cos(a) * u
    return f, r, u


def project(spec: Mapping, point, aspect: float) -> tuple[float, float, float]:
    """World point -> ``(x, y, depth)`` with x/y in -1..1 inside the frame (y up)."""
    f, r, u = look_basis(spec["position"], spec["target"], float(spec.get("roll_deg") or 0.0))
    tv = 0.5 * float(spec.get("sensor_height_mm") or SENSOR_H_MM) / float(spec.get("lens_mm") or 35.0)
    d = _v(point) - _v(spec["position"])
    z = float(d @ f)
    zz = z if abs(z) > 1e-9 else 1e-9
    return float(d @ r) / (zz * tv * aspect), float(d @ u) / (zz * tv), z


def to_frame(spec: Mapping, point, aspect: float) -> tuple[float, float, float]:
    """World point -> ``(from_left, from_top, depth)`` fractions of the frame (0..1 inside)."""
    x, y, z = project(spec, point, aspect)
    return (x + 1.0) / 2.0, (1.0 - y) / 2.0, z


def cam_entry(spec: Mapping, size: tuple[int, int], *, near: float = 0.05, far: float = 200.0) -> dict:
    """A ``cameras.json``-style entry (Blender convention: row-major ``matrix_world`` with the camera looking down
    its local -Z, ``projection_matrix`` with a vertical sensor fit, ``resolution``) for a CamSpec, so the
    broadcast face-safe helpers (``starforge.broadcast.face_safe``) can project heads through a planned camera."""
    W, H = int(size[0]), int(size[1])
    f, r, u = look_basis(spec["position"], spec["target"], float(spec.get("roll_deg") or 0.0))
    pos = _v(spec["position"])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, pos
    tv = 0.5 * float(spec.get("sensor_height_mm") or SENSOR_H_MM) / float(spec.get("lens_mm") or 35.0)
    aspect = W / H
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = 1.0 / (tv * aspect), 1.0 / tv
    p[2, 2], p[2, 3] = -(far + near) / (far - near), -2.0 * far * near / (far - near)
    p[3, 2] = -1.0
    return {"matrix_world": [float(v) for v in m.reshape(-1)], "projection_matrix": [float(v) for v in p.reshape(-1)],
            "resolution": [W, H]}


def spec_from_matrix(matrix_world: Sequence[float], lens_mm: float, sensor_mm: float,
                     distance: float = 3.0) -> dict:
    """A CamSpec from a Blender camera's row-major 4x4 ``matrix_world`` (camera looks down its local -Z)."""
    m = np.asarray([float(v) for v in matrix_world], dtype=float).reshape(4, 4)
    pos = m[:3, 3]
    fwd = -m[:3, 2]
    fwd /= (np.linalg.norm(fwd) or 1.0)
    return {"position": [round(float(c), 5) for c in pos],
            "target": [round(float(c), 5) for c in pos + fwd * distance],
            "lens_mm": float(lens_mm), "sensor_height_mm": float(sensor_mm or SENSOR_H_MM)}


# ------------------------------------------------------------------------------------------ subjects
def resolve_set_path(doc: Mapping, *, root: Path = ROOT) -> Path | None:
    """The set JSON a render doc plays on: ``stage.set`` (a project-relative path, or a set id resolved under
    ``shows/*/stage/``), else the show config's ``stage.set``."""
    st = (doc.get("stage") or {}).get("set")
    cands: list[Path] = []
    if isinstance(st, str) and st.strip():
        p = Path(st)
        cands.append(p if p.is_absolute() else root / p)
        if not st.endswith(".json"):
            cands += sorted(root.glob(f"shows/*/stage/{st}.json")) + sorted(root.glob(f"shows/*/stage/sets/{st}.json"))
    show = doc.get("show")
    if isinstance(show, str) and show:
        try:
            reg = json.loads((root / "shows" / "registry.json").read_text(encoding="utf-8"))["shows"]
            cfg = json.loads((root / reg[show]["config"]).read_text(encoding="utf-8"))
            s = (cfg.get("stage") or {}).get("set")
            if isinstance(s, str):
                cands.append(root / s)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return next((c for c in cands if c.is_file()), None)


def load_anchors(doc: Mapping, *, root: Path = ROOT) -> tuple[dict | None, Path | None, str | None]:
    """``(anchors, set_path, error)`` for the doc's set through ``starforge.stage.set_spec`` (read-only)."""
    path = resolve_set_path(doc, root=root)
    if path is None:
        return None, None, "no stage set: the render doc has no stage.set and the show config names none"
    try:
        from starforge.stage import set_spec
        spec = set_spec.load_set(str(path), root=root)
        return set_spec.set_anchors(spec), path, None
    except Exception as exc:          # a set the stage loader refuses: the storyboard still has its table
        return None, path, f"{type(exc).__name__}: {exc}"


def assign_marks(cast: Sequence[Mapping], marks: Mapping) -> dict:
    """``{actor_id: mark_name}``: a cast entry's own ``mark`` when the set has it, else the free marks in order."""
    names = list(marks)
    out, used = {}, set()
    for c in cast:
        m = c.get("mark")
        if isinstance(m, str) and m in marks and m not in used:
            out[str(c["id"]).lower()] = m
            used.add(m)
    free = [n for n in names if n not in used]
    for c in cast:
        cid = str(c["id"]).lower()
        if cid not in out and free:
            out[cid] = free.pop(0)
    return out


def nominal_subjects(doc: Mapping, anchors: Mapping, measure: Mapping | None = None) -> tuple[dict, dict]:
    """``(subjects_by_id, mark_of)`` for ``plan_camera_track``: presenters on their marks with measured landmarks
    when ``measure`` has them (a previous storyboard render), else nominal proportions; plus the set's screens
    (as insert subjects) and the doc's props that carry a ``center``."""
    cast = [c for c in (doc.get("stage") or {}).get("cast") or [] if isinstance(c, Mapping) and c.get("id")]
    marks = anchors.get("marks") or {}
    mark_of = assign_marks(cast, marks)
    subjects: dict = {}
    for c in cast:
        aid = str(c["id"]).lower()
        m = marks.get(mark_of.get(aid) or "")
        if m is None:
            continue
        meas = (measure or {}).get(aid)
        if isinstance(meas, Mapping) and all(isinstance(meas.get(k), (list, tuple)) for k in ("eye", "head_top",
                                                                                            "chin", "hip")):
            subjects[aid] = {"id": aid, **{k: [float(x) for x in meas[k]] for k in ("eye", "head_top", "chin", "hip")},
                             "shoulder_width": float(meas.get("shoulder_width") or 0.5),
                             "facing_deg": float(m.get("facing_deg", 0.0))}
            continue
        n = NOMINAL.get(str(m.get("seat") or "stand"), NOMINAL["stand"])
        x, y, z = (float(v) for v in m["position"])
        a = math.radians(float(m.get("facing_deg", 0.0)))
        fx, fy = -math.sin(a), math.cos(a)
        eye = [x + 0.09 * fx, y + 0.09 * fy, z + n["eye"]]
        subjects[aid] = {"id": aid, "eye": eye, "head_top": [x, y, z + n["head_top"]],
                         "chin": [x + 0.06 * fx, y + 0.06 * fy, z + n["chin"]], "hip": [x, y, z + n["hip"]],
                         "shoulder_width": n["shoulder_width"], "facing_deg": float(m.get("facing_deg", 0.0))}
    for name, s in (anchors.get("screens") or {}).items():
        subjects.setdefault(name, {"center": list(s["center"]), "size": list(s["size"]), "normal": list(s["normal"]),
                                   "screen": True})
    primary = next((n for n, s in (anchors.get("screens") or {}).items() if s.get("primary")),
                   next(iter(anchors.get("screens") or {}), None))
    if primary:
        s = anchors["screens"][primary]
        subjects.setdefault("photo", {"center": list(s["center"]), "size": list(s["size"]),
                                      "normal": list(s["normal"])})
    for p in (doc.get("stage") or {}).get("props") or []:
        if isinstance(p, Mapping) and p.get("id") and isinstance(p.get("center"), (list, tuple)):
            subjects.setdefault(str(p["id"]), {"center": list(p["center"]), "size": list(p.get("size") or [0.3, 0.3])})
    return subjects, mark_of


def line_of_action(anchors: Mapping) -> dict | None:
    marks = anchors.get("marks") or {}
    if not marks:
        return None
    xs = [float(m["position"][0]) for m in marks.values()]
    ys = [float(m["position"][1]) for m in marks.values()]
    return {"origin": [sum(xs) / len(xs), sum(ys) / len(ys), 0.0], "direction": [1.0, 0.0, 0.0]}


def _plain_spec(spec: Mapping) -> dict:
    out = {}
    for k in ("position", "target", "lens_mm", "sensor_height_mm", "focus_distance", "fstop", "roll_deg"):
        v = spec.get(k)
        if v is None:
            continue
        out[k] = [round(float(c), 5) for c in v] if isinstance(v, (list, tuple, np.ndarray)) else (
            round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v)
    return out


def planned_track(doc: Mapping, *, measure: Mapping | None = None, root: Path = ROOT) -> dict:
    """The planner's camera per cut, from ``starforge.stage.moves.plan_camera_track`` (called read-only).

    Returns ``{ok, error?, set, anchors, subjects, mark_of, cuts: [{index, start, end, camera_id, shot,
    subjects, resolved, move: [types], start_spec, end_spec}]}``. Framing uses rest landmarks (nominal or
    ``measure``); the Blender storyboard renderer re-frames on the animated performance, exactly like the
    final render, and its specs replace these.
    """
    anchors, set_path, err = load_anchors(doc, root=root)
    out: dict = {"ok": False, "set": _rel(set_path, root) if set_path else None, "cuts": []}
    if anchors is None:
        out["error"] = err
        return out
    subjects, mark_of = nominal_subjects(doc, anchors, measure)
    out.update(anchors=anchors, subjects=subjects, mark_of=mark_of,
               landmarks="measured" if measure else "nominal")
    fps = float(doc.get("fps") or 24)
    duration = float(doc.get("duration") or 0)
    if duration <= 0 or not any("eye" in s for s in subjects.values()):
        out["error"] = "no duration or no presenter on a mark"
        return out
    aspect = float(doc.get("width") or 16) / float(doc.get("height") or 9)
    events = [e for e in doc.get("events") or [] if isinstance(e, Mapping) and e.get("type") == "camera"]
    try:
        from starforge.stage import moves
        track = moves.plan_camera_track(events, subjects, fps=fps, duration=duration, aspect=aspect,
                                        line_of_action=line_of_action(anchors),
                                        camera_zone=anchors.get("camera_zone"),
                                        occluders=[k for k, s in subjects.items() if "eye" in s])
    except Exception as exc:          # the planner refuses this doc: the table still lists the cuts
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    cuts: list[dict] = []
    # per-frame camera (the face trace for face-safe graphics placement reads it)
    out["frames"] = [{"frame": int(e["frame"]), "camera_id": e.get("camera_id"), "shot": e.get("shot"),
                      "spec": e["spec"]} for e in track]
    for e in track:
        if e.get("cut"):
            cuts.append({"index": len(cuts), "start_frame": e["frame"], "end_frame": e["frame"],
                         "camera_id": e["camera_id"], "shot": e["shot"], "subjects": list(e["subjects"]),
                         "resolved": bool(e.get("resolved", True)), "move": list(e.get("move") or []),
                         "start_spec": _plain_spec(e["spec"]), "end_spec": _plain_spec(e["spec"])})
        elif cuts:
            cuts[-1]["end_frame"] = e["frame"]
            cuts[-1]["end_spec"] = e["spec"]
    for c in cuts:
        c["end_spec"] = _plain_spec(c["end_spec"])
        c["start"] = round(c["start_frame"] / fps, 6)
        c["end"] = round((c["end_frame"] + 1) / fps, 6)
    out.update(ok=True, cuts=cuts, aspect=aspect)
    return out


def _rel(p: Path | None, root: Path) -> str | None:
    if p is None:
        return None
    try:
        return Path(p).resolve().relative_to(root).as_posix()
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------ moves
def _yaw_pitch(f: np.ndarray) -> tuple[float, float]:
    return math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(max(-1.0, min(1.0, float(f[2])))))


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def classify_move(a: Mapping | None, b: Mapping | None, planned: Sequence[str] = ()) -> dict:
    """What the camera does between CamSpec ``a`` (shot start) and ``b`` (shot end).

    ``kind`` is the dominant move (``static``, ``float``, ``push_in``, ``pull_out``, ``truck_left``,
    ``truck_right``, ``crane_up``, ``crane_down``, ``pan_left``, ``pan_right``, ``tilt_up``, ``tilt_down``,
    ``arc_left``, ``arc_right``, ``zoom_in``, ``zoom_out``); ``components`` lists every move above threshold.
    Left/right are screen directions of the *camera* (a truck right moves the camera to frame right; the
    picture slides left). ``arrow`` = ``{style: straight|push|pull|curve|none, dx, dy}`` in frame units (x right,
    y down). ``planned`` (the planner's move types) is echoed and used when the specs are missing.
    """
    planned = [str(p) for p in planned or ()]
    if not a or not b:
        kind = next((p for p in planned if p not in ("static", "broadcast_float", "handheld")), None)
        kind = kind or ("float" if any(p in ("broadcast_float", "handheld") for p in planned) else "static")
        return {"kind": kind, "label": label_of(kind), "planned": planned, "components": [kind], "moving": kind
                not in ("static", "float"), "arrow": _arrow_for(kind, 0.0), "measured": False}
    pa, pb = _v(a["position"]), _v(b["position"])
    ta, tb = _v(a["target"]), _v(b["target"])
    f, r, u = look_basis(pa, ta)
    fb, _, _ = look_basis(pb, tb)
    dist = float(np.linalg.norm(ta - pa)) or 1.0
    dp = pb - pa
    fwd, side, vert = float(dp @ f), float(dp @ r), float(dp @ u)
    ya, pa_ = _yaw_pitch(f)
    yb, pb_ = _yaw_pitch(fb)
    dyaw, dpitch = _wrap(yb - ya), pb_ - pa_
    la, lb = float(a.get("lens_mm") or 35.0), float(b.get("lens_mm") or 35.0)
    zoom = lb / la - 1.0
    # an orbit keeps the aim point: travel sideways while turning toward it
    aim_shift = float(np.linalg.norm(tb - ta))
    comps: list[tuple[str, float]] = []
    if abs(zoom) > ZOOM_EPS:
        comps.append(("zoom_in" if zoom > 0 else "zoom_out", abs(zoom) / ZOOM_EPS))
    if abs(fwd) > PUSH_EPS * dist:
        comps.append(("push_in" if fwd > 0 else "pull_out", abs(fwd) / (PUSH_EPS * dist)))
    if abs(side) > POS_EPS_M:
        orbit = abs(dyaw) > TURN_EPS_DEG and aim_shift < 0.5 * abs(side)
        if orbit:
            # orbiting counter-clockwise from above (positive yaw change) swings the camera to its right
            comps.append(("arc_right" if side > 0 else "arc_left", abs(side) / POS_EPS_M))
        else:
            comps.append(("truck_right" if side > 0 else "truck_left", abs(side) / POS_EPS_M))
    if abs(vert) > POS_EPS_M:
        comps.append(("crane_up" if vert > 0 else "crane_down", abs(vert) / POS_EPS_M))
    if abs(side) <= POS_EPS_M and abs(dyaw) > TURN_EPS_DEG:
        comps.append(("pan_left" if dyaw > 0 else "pan_right", abs(dyaw) / TURN_EPS_DEG))
    if abs(vert) <= POS_EPS_M and abs(dpitch) > TURN_EPS_DEG:
        comps.append(("tilt_up" if dpitch > 0 else "tilt_down", abs(dpitch) / TURN_EPS_DEG))
    comps.sort(key=lambda c: -c[1])
    if comps:
        kind = comps[0][0]
    else:
        drift = any(p in ("broadcast_float", "handheld") for p in planned) or float(np.linalg.norm(dp)) > 1e-4
        kind = "float" if drift else "static"
    mag = {"travel_m": round(float(np.linalg.norm(dp)), 4), "forward_m": round(fwd, 4), "side_m": round(side, 4),
           "vertical_m": round(vert, 4), "yaw_deg": round(dyaw, 3), "pitch_deg": round(dpitch, 3),
           "lens_ratio": round(lb / la, 4), "aim_distance_m": round(dist, 3)}
    return {"kind": kind, "label": label_of(kind), "planned": planned, "components": [c[0] for c in comps] or [kind],
            "moving": kind not in ("static", "float"), "magnitude": mag, "arrow": _arrow_for(kind, side or dyaw),
            "measured": True}


LABELS = {"static": "STATIC", "float": "STATIC (float)", "push_in": "PUSH IN", "pull_out": "PULL OUT",
          "truck_left": "TRUCK L", "truck_right": "TRUCK R", "crane_up": "CRANE UP", "crane_down": "CRANE DOWN",
          "pan_left": "PAN L", "pan_right": "PAN R", "tilt_up": "TILT UP", "tilt_down": "TILT DOWN",
          "arc_left": "ARC L", "arc_right": "ARC R", "zoom_in": "ZOOM IN", "zoom_out": "ZOOM OUT",
          "pan_wide": "PAN WIDE", "arc_wide": "ARC WIDE", "dolly_left": "TRUCK L", "dolly_right": "TRUCK R",
          "pan_follow": "PAN", "rack_focus": "RACK FOCUS", "zoom": "ZOOM", "arc": "ARC", "handheld": "HANDHELD"}


def label_of(kind: str) -> str:
    return LABELS.get(kind, str(kind).replace("_", " ").upper())


def _arrow_for(kind: str, sign: float) -> dict:
    straight = {"truck_left": (-1, 0), "truck_right": (1, 0), "pan_left": (-1, 0), "pan_right": (1, 0),
                "crane_up": (0, -1), "crane_down": (0, 1), "tilt_up": (0, -1), "tilt_down": (0, 1),
                "dolly_left": (-1, 0), "dolly_right": (1, 0)}
    if kind in straight:
        dx, dy = straight[kind]
        return {"style": "straight", "dx": dx, "dy": dy}
    if kind in ("push_in", "zoom_in", "zoom"):
        return {"style": "push", "dx": 0, "dy": 0}
    if kind in ("pull_out", "zoom_out"):
        return {"style": "pull", "dx": 0, "dy": 0}
    if kind in ("arc_left", "arc_right", "arc", "arc_wide"):
        d = -1 if kind == "arc_left" or (kind != "arc_right" and sign < 0) else 1
        return {"style": "curve", "dx": d, "dy": 0}
    if kind == "pan_wide":
        return {"style": "straight", "dx": -1 if sign < 0 else 1, "dy": 0}
    return {"style": "none", "dx": 0, "dy": 0}


__all__ = ["planned_track", "classify_move", "nominal_subjects", "assign_marks", "load_anchors", "resolve_set_path",
           "project", "to_frame", "look_basis", "spec_from_matrix", "cam_entry", "label_of", "LABELS", "NOMINAL"]
