"""Where the broadcast graphics will sit on screen (pure; Pillow + numpy).

The rectangles are *measured*, not assumed: each graphic of ``overlays.graphics`` is drawn alone, fully faded
in, by the same compositing stage every render uses (``starforge.broadcast.composite.Compositor`` and its
``starforge.broadcast.graphics.Graphics`` sprites, called read-only) onto two blank plates (black and white);
the pixels that changed on either plate are the graphic's footprint. So when the graphics package moves a
lower third, the storyboard boxes move with it.

``graphic_rects(doc)`` -> ``[{index, type, start, end, label, rect: [x, y, w, h] (0..1 of the frame),
full_frame, measured}]``. A graphic the compositor cannot draw falls back to a nominal rectangle
(``measured: false``) and says why (``note``).

Face-safe placement: with ``faces`` (a face trace, ``{frame: {camera_id, shot, resolution, boxes}}`` as
``starforge.broadcast.face_safe.face_trace`` returns; :func:`face_trace_from_track` builds one from the planned
camera and the presenters' landmarks) the compositor chooses each lower third / title card's anchor exactly as
it does over a render (first allowed anchor clear of every head box for the graphic's whole time, else one per
shot), and the rectangle is measured at that anchor: ``anchor`` (or None when it changes per shot),
``rects_by_camera`` / ``anchors_by_camera`` for per-shot choices, and ``face_issues`` (the compositor's
``W_GRAPHIC_OVER_FACE`` when no anchor is clear).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

MEASURE_SIZE = (960, 540)
# fallbacks only (fractions of the frame) for a graphic the compositor cannot draw here
NOMINAL_RECTS = {"lower_third": [0.05, 0.72, 0.42, 0.16], "title_card": [0.05, 0.13, 0.45, 0.16],
                 "score_card": [0.21, 0.14, 0.58, 0.72], "rankings": [0.25, 0.12, 0.5, 0.76]}
DEFAULT_DURATION = {"lower_third": 4.0, "title_card": 3.0, "score_card": 8.0, "rankings": 6.0}


def _label(g: Mapping, presenters: Mapping | None) -> str:
    p = g.get("params") or {}
    typ = g.get("type")
    if typ == "lower_third":
        who = g.get("presenter") or p.get("presenter")
        name = p.get("name") or ((presenters or {}).get(who) or {}).get("name") or who or ""
        return f"LOWER THIRD: {name}".strip()
    if typ == "title_card":
        return f"TITLE: {p.get('title', '')}".strip()
    if typ == "score_card":
        data = p.get("data") or p
        return f"SCORE CARD: {data.get('title', '')}".strip()
    if typ == "rankings":
        return f"RANKINGS: {p.get('title', '')}".strip()
    return str(typ or "graphic").upper()


def _span(g: Mapping) -> tuple[float, float]:
    t0 = float(g.get("time") or 0.0)
    dur = g.get("duration")
    if dur is None and g.get("until") is not None:
        dur = float(g["until"]) - t0
    if dur is None:
        dur = DEFAULT_DURATION.get(str(g.get("type")), 4.0)
    return t0, t0 + float(dur)


def _bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    return [round(x0 / w, 4), round(y0 / h, 4), round((x1 - x0) / w, 4), round((y1 - y0) / h, 4)]


def face_trace_from_track(frames, heads: Mapping[str, Mapping], size: tuple[int, int], *,
                          windows=None, pad: float | None = None) -> dict[int, dict]:
    """A face trace on the planned camera: ``frames`` (``planned_track(...)["frames"]``: per-frame ``{frame,
    camera_id, shot, spec}``), ``heads`` (presenter id -> world ``eye`` / ``head_top`` / ``chin``: the rest
    landmarks, so the boxes take the face-safe stage's wider rest pad), ``windows`` (``[(first, last)]`` frame
    ranges to trace; default all)."""
    from starforge.broadcast import face_safe as fs
    from .camera import cam_entry
    pad = fs.REST_PAD if pad is None else pad
    heads = {k: v for k, v in heads.items() if isinstance(v, Mapping) and all(x in v for x in ("eye", "head_top",
                                                                                              "chin"))}
    out: dict[int, dict] = {}
    for e in frames or []:
        f = int(e["frame"])
        if windows is not None and not any(a <= f <= b for a, b in windows):
            continue
        cam = cam_entry(e["spec"], size)
        out[f] = {"camera_id": e.get("camera_id"), "shot": e.get("shot"), "resolution": list(size),
                  "boxes": [{**b, "source": "rest"} for b in fs.subjects_2d(cam, heads, pad=pad)]}
    return out


def graphic_rects(doc: Mapping, *, show: str | None = None, size: tuple[int, int] = MEASURE_SIZE,
                  theme: Mapping | None = None, presenters: Mapping | None = None,
                  faces: Mapping | None = None) -> list[dict]:
    """Every ``overlays.graphics`` entry with its planned screen rectangle (see module doc)."""
    graphics = [g for g in ((doc.get("overlays") or {}).get("graphics") or []) if isinstance(g, Mapping)]
    if not graphics:
        return []
    comp, why = None, None
    try:
        from starforge.broadcast import composite
        comp = composite.Compositor(doc, show=show or doc.get("show"), theme=theme, presenters=presenters,
                                    faces=faces or None, fps=float(doc.get("fps") or 24))
        full_types = set(getattr(composite, "FULL_FRAME", {"score_card", "rankings"}))
    except Exception as exc:          # the compositing stage is unavailable: nominal boxes, said so
        why = f"compositor unavailable ({type(exc).__name__}: {exc})"
        full_types = {"score_card", "rankings"}
    out = []
    w, h = size
    for i, g in enumerate(graphics):
        t0, t1 = _span(g)
        typ = str(g.get("type") or "")
        rec: dict[str, Any] = {"index": i, "type": typ, "start": round(t0, 6), "end": round(t1, 6),
                               "label": _label(g, getattr(comp, "presenters", presenters)),
                               "full_frame": typ in full_types, "rect": None, "measured": False}
        rect, note = None, why
        if comp is not None:
            try:
                from starforge.broadcast import composite
                evs = composite.graphic_events({"overlays": {"graphics": [g]}})
                if evs:
                    ev = {**evs[0], "index": i}
                    length = float(ev["duration"])
                    # fully in: past the fade-in, before the fade-out; full-frame cards (score card bars, rankings
                    # rows) build up over their first seconds, so they are measured at their middle
                    local = (length / 2 if typ in full_types else min(0.5, max(0.0, length - 0.35)))

                    def measure(e):
                        planes = []
                        for bg in (0, 255):
                            rgb = np.full((h, w, 3), bg, np.uint8)
                            comp.gfx(w, h).draw_frame(rgb, playback=None, graphics=[(e, local, length)],
                                                      presenters=comp.presenters)
                            planes.append(np.any(rgb != bg, axis=2))
                        return _bbox(planes[0] | planes[1])
                    safe = getattr(composite, "SAFE_ANCHORS", {})
                    if faces and typ in safe and hasattr(comp, "_plan"):
                        # the compositor's own face-safe choice over the trace (read-only use of its planner)
                        n0 = len(comp.issues)
                        plan = comp._plan(ev, w, h)
                        if plan.get("anchor") is not None:
                            rec["anchor"] = plan["anchor"]
                            rect = measure({**ev, "anchor": plan["anchor"]})
                        else:
                            rec["anchor"] = None
                            by_cam = {str(c): a for c, a in (plan.get("shots") or {}).items()}
                            rec["anchors_by_camera"] = by_cam
                            rects = {a: measure({**ev, "anchor": a}) for a in sorted(set(by_cam.values()))}
                            rec["rects_by_camera"] = {c: rects[a] for c, a in by_cam.items() if rects.get(a)}
                            first = next(iter(by_cam.values()), None)
                            rect = rects.get(first) if first else measure(ev)
                        rec["face_safe"] = True
                        rec["face_frames"] = int(plan.get("frames") or 0)
                        issues = [dict(x) for x in comp.issues[n0:]]
                        if issues:
                            rec["face_issues"] = issues
                    else:
                        rect = measure(ev)
                    note = None if rect else "the compositor drew nothing for it"
                else:
                    note = "not a graphic type the compositing stage draws"
            except Exception as exc:
                note = f"could not be measured ({type(exc).__name__}: {exc})"
        if rect is not None:
            rec.update(rect=rect, measured=True)
        else:
            rec["rect"] = list(NOMINAL_RECTS.get(typ, [0.05, 0.05, 0.3, 0.12]))
            if note:
                rec["note"] = note
        out.append(rec)
    return out


__all__ = ["graphic_rects", "face_trace_from_track", "NOMINAL_RECTS"]
