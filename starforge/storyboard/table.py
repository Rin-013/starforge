"""The storyboard shot table (pure): one row per shot of a compiled render doc (``starforge.storyboard/1``).

Inputs are the outputs of the plan, read and never changed:

* the render doc (``plan_shots`` -> ``starforge.render/1``): camera events (authored locks and the shot
  policy's cuts), lines with times, gesture cues, ``overlays.graphics`` / ``replay`` / ``broll``;
* the cut list of the stage camera planner (``starforge.stage.moves.plan_cuts`` - min-shot-length rule) and
  its shot resolution (``resolve_shot``), both called read-only;
* the planned camera per cut (:func:`starforge.storyboard.camera.planned_track`), whose start/end CamSpecs
  name the move;
* the graphics' measured screen rectangles (:mod:`starforge.storyboard.graphics_plan`);
* optionally the resolved scene, to point each shot at the ``tracks.camera.locks[i]`` it came from.

Each shot gets one panel (``key``, mid-shot) or, when the camera really moves, two (``start`` = its first
frame, ``end`` = its last). Panel times are exact frame times, so a renderer's ``round(t * fps)`` lands on the
intended frame.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "starforge.storyboard/1"
EXCERPT_CHARS = 90
MIN_MOVING_PANELS_S = 0.75        # shorter moving shots keep one panel


def timecode(t: float, fps: float) -> str:
    """``HH:MM:SS:FF`` program timecode."""
    fps_i = max(1, int(round(fps)))
    f = int(math.floor(max(0.0, t) * fps_i + 1e-6))
    s, ff = divmod(f, fps_i)
    m, ss = divmod(s, 60)
    hh, mm = divmod(m, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def excerpt(text: str, n: int = EXCERPT_CHARS) -> str:
    t = " ".join(str(text or "").split())
    if len(t) <= n:
        return t
    cut = t[: n - 1].rsplit(" ", 1)[0] if " " in t[: n - 1] else t[: n - 1]
    return cut.rstrip(",;:.… -—") + "…"


def program_label(program) -> str | None:
    """A short name for a replay program (inline programs are whole documents: name their clip)."""
    if isinstance(program, Mapping):
        clip = program.get("clip") if isinstance(program.get("clip"), Mapping) else {}
        return str(program.get("id") or clip.get("id") or Path(str(clip.get("path") or "inline")).parent.name
                   or "inline program")
    if isinstance(program, str) and program:
        return Path(program).stem
    return None


def _overlaps(a0: float, a1: float, b0: float, b1: float, eps: float = 1e-9) -> bool:
    """The spans share more than ``eps`` seconds (a graphic starting on a cut's last sub-frame is not on it)."""
    return a0 < b1 - eps and b0 < a1 - eps


def _ids(v) -> list[str]:
    if v is None:
        return []
    return [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])]


def _subject_stub(doc: Mapping, anchors: Mapping | None) -> dict:
    """Subjects for shot *resolution* only (which ids a camera name means): presenters, screens, props."""
    subs: dict = {}
    for c in (doc.get("stage") or {}).get("cast") or []:
        if isinstance(c, Mapping) and c.get("id"):
            subs[str(c["id"]).lower()] = {"eye": [0.0, 0.0, 1.6]}
    if not subs:
        for cid in (doc.get("cast") or {}):
            subs[str(cid).lower()] = {"eye": [0.0, 0.0, 1.6]}
    for name, s in ((anchors or {}).get("screens") or {}).items():
        subs.setdefault(name, {"center": list(s["center"]), "size": list(s["size"]), "screen": True})
    if (anchors or {}).get("screens"):
        subs.setdefault("photo", {"center": [0, 0, 1], "size": [1, 1]})
    for p in (doc.get("stage") or {}).get("props") or []:
        if isinstance(p, Mapping) and p.get("id"):
            subs.setdefault(str(p["id"]), {"center": [0, 0, 1], "size": [0.3, 0.3]})
    return subs


def _cuts(doc: Mapping, track: Mapping | None) -> list[dict]:
    """``[{start, end, event}]``: the planner's frame-accurate cuts when the track exists, else plan_cuts."""
    duration = float(doc.get("duration") or 0)
    events = [e for e in doc.get("events") or [] if isinstance(e, Mapping) and e.get("type") == "camera"]
    try:
        from starforge.stage import moves
        cuts = moves.plan_cuts(events, duration=duration)
    except Exception:
        cuts = [{"time": 0.0, "until": duration, "event": {"type": "camera", "shot": "ext_wide", "time": 0.0}}]
    fps = float(doc.get("fps") or 24)
    out = []
    for c in cuts:
        o = {"start": float(c["time"]), "end": float(c["until"]), "event": dict(c["event"])}
        o["start_frame"], o["end_frame"] = _panel_frames(o["start"], o["end"], fps)
        out.append(o)
    tc = (track or {}).get("cuts") or []
    if len(tc) == len(out):
        # the planner's own frame-accurate cuts (a frame shows the last cut at or before it)
        for o, c in zip(out, tc):
            o["start"], o["end"] = float(c["start"]), min(float(c["end"]), duration)
            o["start_frame"], o["end_frame"] = int(c["start_frame"]), int(c["end_frame"])
    return [o for o in out if o["end"] - o["start"] > 1e-6 and o["end_frame"] >= o["start_frame"]]


def _lock_index(event: Mapping, locks: Sequence[Mapping], used: set) -> int | None:
    """The ``tracks.camera.locks`` entry a compiled camera event came from (best effort, see module doc)."""
    subj = sorted(s.lower() for s in _ids(event.get("subject")))
    t = event.get("time")
    cands = []
    for i, lk in enumerate(locks):
        if i in used or not isinstance(lk, Mapping):
            continue
        xl = lk.get("x_legacy") or {}
        shot = lk.get("shot") if lk.get("shot") is not None else lk.get("camera")
        if str(shot or "") != str(event.get("shot") or "") and str(lk.get("camera") or "") != str(
                event.get("camera") or event.get("shot") or ""):
            continue
        if sorted(s.lower() for s in _ids(lk.get("subject"))) != subj:
            continue
        if bool(xl.get("auto")) != bool(event.get("auto")) or xl.get("reason") != event.get("reason"):
            continue
        cands.append((i, lk))
    for i, lk in cands:
        if isinstance(lk.get("at"), (int, float)) and t is not None and abs(float(lk["at"]) - float(t)) < 1e-3:
            return i
    rest = [i for i, lk in cands if not isinstance(lk.get("at"), (int, float))]
    return rest[0] if rest else None


def _panel_frames(start: float, end: float, fps: float) -> tuple[int, int]:
    """First and last frame of a cut window: frame f shows the cut when ``start <= f / fps < end``
    (times are rounded to 1e-6 s, hence the tolerance)."""
    f0 = int(math.ceil(start * fps - 1e-3))
    f1 = max(f0, int(math.ceil(end * fps - 1e-3)) - 1)
    return f0, f1


def build_table(doc: Mapping, *, track: Mapping | None = None, graphics: Sequence[Mapping] | None = None,
                scene: Mapping | None = None, render_doc: str | None = None, plan_job: str | None = None,
                excerpt_chars: int = EXCERPT_CHARS) -> dict:
    """The ``starforge.storyboard/1`` document for a render doc (see module doc).

    ``track``: :func:`starforge.storyboard.camera.planned_track` output (computed here when None; pass
    ``{}`` to skip the camera). ``graphics``: :func:`graphic_rects` output (computed when None). ``scene``: the
    (resolved) scene, for ``scene_lock`` pointers.
    """
    from . import camera as cam
    fps = float(doc.get("fps") or 24)
    duration = float(doc.get("duration") or 0)
    issues: list[dict] = []
    if track is None:
        track = cam.planned_track(doc)
    if track and not track.get("ok") and track.get("error"):
        issues.append({"code": "W_STORYBOARD_CAMERA", "severity": "warning", "path": "/events",
                       "message": f"the planned camera track could not be computed ({track['error']}); moves come "
                                  "from the plan's move names only", "auto_fixable": False})
    if graphics is None:
        from .graphics_plan import graphic_rects
        try:
            graphics = graphic_rects(doc)
        except Exception as exc:
            graphics = []
            issues.append({"code": "W_STORYBOARD_GRAPHICS", "severity": "warning", "path": "/overlays/graphics",
                           "message": f"graphics rectangles could not be measured: {type(exc).__name__}: {exc}",
                           "auto_fixable": False})
    anchors = (track or {}).get("anchors")
    stub = _subject_stub(doc, anchors)
    try:
        from starforge.stage import moves
        resolve = lambda e: moves.resolve_shot(e, stub)  # noqa: E731
    except Exception:
        resolve = lambda e: {"shot_type": str(e.get("shot") or "ext_wide"), "subjects": _ids(e.get("subject")),  # noqa: E731
                             "camera_id": str(e.get("camera") or e.get("shot") or ""), "resolved": False,
                             "reason": "stage planner unavailable"}
    cuts = _cuts(doc, track)
    tcuts = (track or {}).get("cuts") or []
    locks = (((scene or {}).get("tracks") or {}).get("camera") or {}).get("locks") or []
    used_locks: set = set()
    lines = sorted((ln for ln in doc.get("lines") or [] if isinstance(ln, Mapping)), key=lambda ln: float(
        ln.get("start") or 0))
    perf = [p for p in doc.get("performance") or [] if isinstance(p, Mapping)]
    overlays = doc.get("overlays") or {}
    shots = []
    for i, c in enumerate(cuts):
        e, t0, t1 = c["event"], c["start"], c["end"]
        r = resolve(e)
        tc = tcuts[i] if i < len(tcuts) and len(tcuts) == len(cuts) else None
        planned_moves = list(tc["move"]) if tc else _planned_moves(e, r["shot_type"], t1 - t0)
        move = cam.classify_move(tc and tc.get("start_spec"), tc and tc.get("end_spec"), planned_moves)
        f0, f1 = c["start_frame"], c["end_frame"]
        n = i + 1
        sid = f"S{n:02d}"
        # dialogue
        sl = []
        for ln in lines:
            a = float(ln.get("start") or 0)
            b = a + float(ln.get("duration") or 0)
            if _overlaps(a, b, t0, t1, 0.5 / fps):
                sl.append({"id": ln.get("id"), "speaker": str(ln.get("speaker") or "").lower(),
                           "text": ln.get("text") or "", "excerpt": excerpt(ln.get("text") or "", excerpt_chars),
                           "start": round(a, 6), "end": round(b, 6), "continued": a < t0 - 1e-6,
                           "continues": b > t1 + 1e-6})
        speakers = []
        for x in sl:
            if x["speaker"] and x["speaker"] not in speakers:
                speakers.append(x["speaker"])
        # gestures: authored/planned cues plus a line's own gesture at its start
        gs = []
        for p in perf:
            t = float(p.get("time") or 0)
            if t0 - 1e-6 <= t < t1:
                g = {"actor": str(p.get("actor") or "").lower(), "gesture": p.get("gesture"), "time": round(t, 6),
                     "source": "auto" if p.get("auto") else "cue"}
                if p.get("target") is not None:
                    g["target"] = p["target"]
                gs.append(g)
        for ln in lines:
            t = float(ln.get("start") or 0)
            if ln.get("gesture") and t0 - 1e-6 <= t < t1:
                g = {"actor": str(ln.get("speaker") or "").lower(), "gesture": ln["gesture"], "time": round(t, 6),
                     "source": "line", "line": ln.get("id")}
                if not any(x["actor"] == g["actor"] and x["gesture"] == g["gesture"] and abs(x["time"] - t) < 0.05
                           for x in gs):
                    gs.append(g)
        gs.sort(key=lambda g: g["time"])
        # graphics on screen during the shot
        gr = []
        for g in graphics or []:
            if not _overlaps(g["start"], g["end"], t0, t1, 0.5 / fps):
                continue
            x = {k: g[k] for k in ("index", "type", "start", "end", "label", "rect", "full_frame", "measured",
                                   "anchor", "face_safe") if k in g}
            # face-safe placement chosen per shot: this shot's camera's rectangle and anchor
            cid = str(r.get("camera_id") or e.get("camera") or "")
            if g.get("rects_by_camera") and cid in g["rects_by_camera"]:
                x["rect"] = g["rects_by_camera"][cid]
                x["anchor"] = (g.get("anchors_by_camera") or {}).get(cid)
            gr.append(x)
        # replay inserts and other cutaway material
        rp = []
        if str(e.get("reason") or "").startswith("replay insert"):
            rp.append({"kind": "insert", "screen": _ids(e.get("subject"))[0] if e.get("subject") else None,
                       "reason": e.get("reason"), "start": round(t0, 6), "end": round(t1, 6)})
        for k, x in enumerate(overlays.get("replay") or []):
            if not isinstance(x, Mapping) or x.get("time") is None:
                continue
            a = float(x.get("start", x["time"]))
            b = float(x["end"]) if x.get("end") is not None else max(a, t1)
            if _overlaps(a, b, t0, t1) or (x.get("end") is None and t0 - 1e-6 <= a < t1):
                rp.append({"kind": "program", "index": k, "program": program_label(x.get("program")),
                           "layout": x.get("layout"),
                           "screen": x.get("screen"), "start": round(a, 6),
                           "end": round(b, 6) if x.get("end") is not None else None})
        for k, x in enumerate(overlays.get("broll") or []):
            if isinstance(x, Mapping) and x.get("time") is not None:
                a = float(x["time"])
                b = float(x["until"]) if x.get("until") is not None else a + 4.0
                if _overlaps(a, b, t0, t1):
                    rp.append({"kind": "broll", "index": k, "path": x.get("path"), "start": round(a, 6),
                               "end": round(b, 6)})
        lock = _lock_index(e, locks, used_locks) if locks else None
        if lock is not None:
            used_locks.add(lock)
        two = move["moving"] and (t1 - t0) >= MIN_MOVING_PANELS_S and f1 > f0
        panels = []
        if two:
            panels.append(_panel(f"{sid}a", "start", f0, fps, tc and tc.get("start_spec")))
            panels.append(_panel(f"{sid}b", "end", f1, fps, tc and tc.get("end_spec")))
        else:
            fk = (f0 + f1) // 2
            # a static / floating shot: its first-frame camera (the float drifts by millimetres)
            panels.append(_panel(f"{sid}a", "key", fk, fps, tc.get("start_spec") if tc else None))
        for p in panels:
            p["speaker"] = next((x["speaker"] for x in sl if x["start"] <= p["time"] < x["end"]), None)
        src = "default" if e.get("x_default") else ("policy" if e.get("auto") else "lock")
        shots.append({
            "n": n, "id": sid, "start": round(t0, 6), "end": round(t1, 6), "duration": round(t1 - t0, 6),
            "start_frame": f0, "end_frame": f1, "tc_in": timecode(t0, fps), "tc_out": timecode(t1, fps),
            "shot_type": r["shot_type"], "camera_id": r["camera_id"], "subjects": list(r["subjects"]),
            "resolved": bool(r.get("resolved", True)), "event": {k: v for k, v in e.items() if k in (
                "shot", "camera", "subject", "time", "move", "framing", "reason", "source", "auto", "lens_mm")},
            "source": src, "reason": e.get("reason"), "scene_lock": lock, "move": move, "lines": sl,
            "speakers": speakers, "gestures": gs, "graphics": gr, "replay": rp, "panels": panels})
    out = {"schema": SCHEMA, "scene_id": doc.get("scene_id"), "scene_rev": doc.get("scene_rev"),
           "title": doc.get("title"), "render_doc": render_doc, "plan_job": plan_job, "fps": fps,
           "duration": duration, "width": int(doc.get("width") or 1920), "height": int(doc.get("height") or 1080),
           "set": (track or {}).get("set"), "cast": list(_subject_ids(doc)), "mix": doc.get("mix") or (
               doc.get("audio") or {}).get("mix"),
           "camera_source": "planned" if (track or {}).get("ok") else "none",
           "landmarks": (track or {}).get("landmarks"), "shots": shots,
           "counts": {"shots": len(shots), "panels": sum(len(s["panels"]) for s in shots),
                      "moving_shots": sum(1 for s in shots if s["move"]["moving"]),
                      "graphics": len(graphics or []),
                      "replay_inserts": sum(1 for s in shots if any(x["kind"] == "insert" for x in s["replay"]))},
           "issues": issues}
    return out


def _subject_ids(doc: Mapping) -> Iterable[str]:
    for c in (doc.get("stage") or {}).get("cast") or []:
        if isinstance(c, Mapping) and c.get("id"):
            yield str(c["id"]).lower()


def _panel(pid: str, role: str, frame: int, fps: float, spec: Mapping | None) -> dict:
    p: dict[str, Any] = {"id": pid, "role": role, "frame": int(frame), "time": round(frame / fps, 6),
                         "tc": timecode(frame / fps, fps)}
    if spec:
        p["camera"] = dict(spec)
    return p


def _planned_moves(event: Mapping, shot_type: str, length: float) -> list[str]:
    """The planner's move choice without a track: the event's move, else the grammar default for the shot."""
    def types(m) -> list[str]:
        items = m if isinstance(m, list) else [m] if m else []
        return [str(x.get("type") if isinstance(x, Mapping) else x) for x in items]
    if "move" in event:
        return types(event["move"])
    try:
        from starforge.stage import framing
        tr = framing.load_grammar().get("track") or {}
    except Exception:
        return []
    if length >= float(tr.get("long_shot_s", 4.0)) and shot_type in (tr.get("long_move") or {}):
        return types(tr["long_move"][shot_type])
    return types((tr.get("default_move") or {}).get(shot_type, []))


def apply_render_cameras(table: dict, cameras: Mapping[str, Mapping]) -> dict:
    """Replace the planned CamSpecs with the ones a storyboard render used (``{panel_id: spec}``) and redo the
    move classification of shots with both a start and an end panel (in place; returns ``table``)."""
    from . import camera as cam
    got = 0
    for s in table.get("shots") or []:
        for p in s["panels"]:
            spec = cameras.get(p["id"])
            if spec:
                p["camera"] = dict(spec)
                got += 1
        if len(s["panels"]) == 2 and all(p.get("camera") for p in s["panels"]):
            s["move"] = cam.classify_move(s["panels"][0]["camera"], s["panels"][1]["camera"],
                                          s["move"].get("planned") or [])
            s["move"]["source"] = "render"
    if got:
        table["camera_source"] = "render"
    return table


def find_shot(table: Mapping, shot: Any) -> dict | None:
    """A shot by number (1-based), id (``S03``) or panel id (``S03b``)."""
    for s in table.get("shots") or []:
        if shot == s["n"] or str(shot).upper() == s["id"] or str(shot) == str(s["n"]):
            return s
        if any(str(shot) == p["id"] for p in s["panels"]):
            return s
    return None


__all__ = ["build_table", "apply_render_cameras", "find_shot", "timecode", "excerpt", "program_label", "SCHEMA"]
