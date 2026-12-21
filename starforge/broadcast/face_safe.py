"""Face-safe placement for broadcast graphics: per-frame head boxes and anchor choice (pure: numpy only).

A render's ``cameras.json`` (stage renderer) carries, per frame, the camera's ``matrix_world`` and
``projection_matrix`` and - since the face-safe pass - ``subjects_2d``: every presenter's head box projected from
the *posed* landmarks of that frame (eye, head top, chin). Older renders have no ``subjects_2d``; their boxes are
rebuilt from the report's rest landmarks (``measure``) through the per-frame camera, shifted per shot so the eye
lands where the report's ``framing`` metrics put it (the animated head), with a wider pad (``source: "rest"``).

Boxes are fractions of the frame ``[x0, y0, x1, y1]`` from the top-left. :func:`choose_anchor` picks the first
allowed anchor of a graphic whose rectangle (grown by a margin) touches no head box in any of the given frames.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

HEAD_WIDTH_RATIO = 0.66      # head width / (head top - chin) vertical height, hair included
PAD = 0.04                   # box growth (fraction of head height) for posed landmarks
REST_PAD = 0.12              # ... for landmarks rebuilt from the rest pose (older renders)
FACE_MARGIN = 0.02           # gap (fraction of frame height) a graphic keeps from a head box
ANCHORS = ("lower_left", "lower_right", "upper_left", "upper_right")
PROBE_FILE = "face_probe.json"        # stage renderer: traced (unrendered) frames of face-safe graphics
_CHUNK_RE = re.compile(r"^chunk-(\d+)-(\d+)-(\d+)$")


def _mat(v) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(4, 4)


def project(point: Sequence[float], cam: Mapping) -> tuple[float, float, float]:
    """``(from_left, from_top, depth)`` of a world point through a ``cameras.json`` entry (Blender camera:
    ``matrix_world`` and ``projection_matrix``, row-major 16 floats). Depth <= 0: behind the camera."""
    view = np.linalg.inv(_mat(cam["matrix_world"])) @ np.array([*map(float, point[:3]), 1.0])
    clip = _mat(cam["projection_matrix"]) @ view
    w = clip[3] if abs(clip[3]) > 1e-12 else 1e-12
    return float((clip[0] / w + 1) / 2), float((1 - clip[1] / w) / 2), float(-view[2])


def head_box(landmarks: Mapping, cam: Mapping, *, pad: float = PAD,
             width_ratio: float = HEAD_WIDTH_RATIO) -> dict | None:
    """The projected head of one presenter: ``{box: [x0, y0, x1, y1], eye: [x, y], depth}`` (fractions), or
    None when it is behind the camera or wholly outside the frame. ``landmarks``: world ``eye``, ``head_top``,
    ``chin``. The head is a camera-facing slab ``width_ratio`` x its vertical height wide around the mean of the
    three points (holding the eye with room), grown by ``pad`` x height."""
    try:
        top, chin, eye = (np.asarray(landmarks[k], dtype=float) for k in ("head_top", "chin", "eye"))
    except (KeyError, TypeError, ValueError):
        return None
    m = _mat(cam["matrix_world"])
    right, up = m[:3, 0] / (np.linalg.norm(m[:3, 0]) or 1.0), m[:3, 1] / (np.linalg.norm(m[:3, 1]) or 1.0)
    h = abs(float(top[2] - chin[2])) or 0.2
    hw, g = 0.5 * width_ratio * h + pad * h, pad * h
    # a camera-facing slab around the head's centre (mean of eye, head top and chin: a turned head's eye
    # swings sideways while the skull stays over the neck), from above the head top to below the chin, and
    # always holding the eye with some room
    c = (eye + top + chin) / 3.0
    pts = []
    for z, dz in ((top[2], g), (chin[2], -g)):
        for s in (-1.0, 1.0):
            pts.append(np.array([c[0], c[1], z]) + right * hw * s + up * dz)
            pts.append(np.array([eye[0], eye[1], z]) + right * 0.35 * hw * s + up * dz)
    proj = [project(p, cam) for p in pts]
    if any(d <= 1e-6 for _x, _y, d in proj):
        return None
    xs, ys = [p[0] for p in proj], [p[1] for p in proj]
    box = [min(xs), min(ys), max(xs), max(ys)]
    if box[2] <= 0 or box[0] >= 1 or box[3] <= 0 or box[1] >= 1:
        return None
    ex, ey, depth = project(eye, cam)
    return {"box": [round(max(0.0, box[0]), 4), round(max(0.0, box[1]), 4), round(min(1.0, box[2]), 4),
                    round(min(1.0, box[3]), 4)], "eye": [round(ex, 4), round(ey, 4)], "depth": round(depth, 4)}


def subjects_2d(cam: Mapping, heads: Mapping[str, Mapping], *, pad: float = PAD) -> list[dict]:
    """``[{id, box, eye, depth}]`` of every head visible through one camera entry (``heads``: id -> landmarks)."""
    out = []
    for aid in sorted(heads):
        b = head_box(heads[aid], cam, pad=pad)
        if b is not None:
            out.append({"id": aid, **b})
    return out


# ------------------------------------------------------------------------------------- render folders
def _render_dirs(out_dir: Path) -> list[Path]:
    """The folder itself and its chunk folders (``*/cameras.json``)."""
    dirs = [out_dir] + (sorted(d for d in out_dir.iterdir() if d.is_dir()) if out_dir.is_dir() else [])
    return [d for d in dirs if (d / "cameras.json").is_file()]


def _rest_faces(d: Path, cams: list) -> dict:
    """Head boxes rebuilt from the report's rest landmarks (older renders without ``subjects_2d``)."""
    try:
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    measure = {k: v for k, v in (rep.get("measure") or {}).items() if isinstance(v, Mapping) and "eye" in v}
    if not measure:
        return {}
    framing = rep.get("framing") or {}
    cut_frames = sorted(int(k) for k in framing if str(k).isdigit())
    out: dict = {}
    for c in cams:
        f = int(c.get("frame", 0))
        # the shot on screen: where the framing solver put each subject's eye (the animated head) at its cut
        k = max((g for g in cut_frames if g <= f), default=None)
        fm = ((framing.get(str(k)) or {}).get("subjects") or {}) if k is not None else {}
        boxes = []
        for aid in sorted(measure):
            b = head_box(measure[aid], c, pad=REST_PAD)
            if b is None:
                continue
            m = fm.get(aid) or {}
            dx = dy = 0.0
            if m.get("eye_x") is not None and m.get("eye") is not None:
                ex, ey, _d = project(measure[aid]["eye"], c)
                # the eye's offset mixes the head's move (all of it) and its turn (the skull moves less)
                dx, dy = 0.5 * (float(m["eye_x"]) - ex), float(m["eye"]) - ey
            b["box"] = [round(min(1.0, max(0.0, v + (dx if i % 2 == 0 else dy))), 4) for i, v in enumerate(b["box"])]
            boxes.append({"id": aid, **b, "source": "rest"})
        out[f] = boxes
    return out


def face_trace(out_dir: str | Path) -> dict[int, dict]:
    """``{frame: {camera_id, shot, resolution, boxes: [{id, box, ...}]}}`` for a render folder (or a chunked
    render's chunk folders): ``subjects_2d`` when the renderer wrote it, else rebuilt from the rest pose.
    Frames the renderer traced but did not render (``face_probe.json``: the rest of a lower third's or title
    card's time on screen, so stills and chunks place it as a full render does) are added with ``probe: true``;
    a rendered frame wins. Empty when the folder has no ``cameras.json``."""
    out: dict[int, dict] = {}
    for d in _render_dirs(Path(out_dir)):
        try:
            cams = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cams = [c for c in cams if isinstance(c, Mapping) and "frame" in c]
        rest = None
        for c in cams:
            f = int(c["frame"])
            boxes = c.get("subjects_2d")
            if boxes is None:
                if rest is None:
                    rest = _rest_faces(d, cams)
                boxes = rest.get(f, [])
            out[f] = {"camera_id": c.get("camera_id"), "shot": c.get("shot"),
                      "resolution": c.get("resolution"), "boxes": list(boxes or [])}
        try:      # traced, not rendered: the rest of a graphic's time on screen (stage renderer face probe)
            probe = json.loads((d / PROBE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            probe = []
        for c in probe if isinstance(probe, list) else []:
            if isinstance(c, Mapping) and "frame" in c and isinstance(c.get("subjects_2d"), list):
                out.setdefault(int(c["frame"]), {"camera_id": c.get("camera_id"), "shot": c.get("shot"),
                                                 "resolution": c.get("resolution"),
                                                 "boxes": list(c["subjects_2d"]), "probe": True})
    return out


# ------------------------------------------------------------------------------------------ geometry
def overlap(rect: Sequence[float], box: Sequence[float]) -> float:
    """Area of the intersection of two ``[x0, y0, x1, y1]`` rectangles (same units)."""
    w = min(rect[2], box[2]) - max(rect[0], box[0])
    h = min(rect[3], box[3]) - max(rect[1], box[1])
    return max(0.0, w) * max(0.0, h)


def face_overlap(rect_px: Sequence[float], frames: Iterable[Mapping], size: tuple[int, int], *,
                 margin: float = FACE_MARGIN) -> tuple[float, list]:
    """Worst share of a head box a graphic rectangle (pixels, grown by ``margin`` x frame height) covers over
    ``frames`` (face-trace entries), and the ``[(id, share)]`` of that worst frame."""
    W, H = size
    m = margin * H
    r = [rect_px[0] - m, rect_px[1] - m, rect_px[2] + m, rect_px[3] + m]
    worst, who = 0.0, []
    for fr in frames:
        hits = []
        for b in fr.get("boxes") or []:
            bx = b["box"]
            px = [bx[0] * W, bx[1] * H, bx[2] * W, bx[3] * H]
            area = max(1e-9, (px[2] - px[0]) * (px[3] - px[1]))
            ov = overlap(r, px) / area
            if ov > 0:
                hits.append((b.get("id"), round(ov, 4)))
        s = max([h[1] for h in hits], default=0.0)
        if s > worst:
            worst, who = s, hits
    return worst, who


def choose_anchor(rects: Mapping[str, Sequence[float]], order: Sequence[str], frames: list, size: tuple[int, int],
                  *, margin: float = FACE_MARGIN) -> tuple[str, float, list]:
    """``(anchor, worst covered share, hits)``: the first anchor in ``order`` whose rectangle (``rects``: anchor
    -> pixel rect) is clear of every head box in ``frames``; else the one covering the least."""
    best = None
    for a in order:
        if a not in rects:
            continue
        s, who = face_overlap(rects[a], frames, size, margin=margin)
        if s <= 0.0:
            return a, 0.0, []
        if best is None or s < best[1] - 1e-9:
            best = (a, s, who)
    return best if best is not None else (order[0], 0.0, [])


def prior_layouts(out_dir: str | Path) -> list[dict]:
    """``graphics_layout.json`` of the earlier chunks of a chunked render (folders ``chunk-NNN-<first>-<last>``
    next to ``out_dir``), oldest first; empty for any other folder."""
    out_dir = Path(out_dir)
    m = _CHUNK_RE.match(out_dir.name)
    if not m or not out_dir.parent.is_dir():
        return []
    first = int(m.group(2))
    rows = []
    for d in out_dir.parent.iterdir():
        mm = _CHUNK_RE.match(d.name)
        if not mm or d == out_dir or int(mm.group(3)) >= first:
            continue
        try:
            rows.append((int(mm.group(2)), json.loads((d / "graphics_layout.json").read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return [r for _k, r in sorted(rows, key=lambda r: r[0])]


__all__ = ["project", "head_box", "subjects_2d", "face_trace", "overlap", "face_overlap", "choose_anchor",
           "prior_layouts", "ANCHORS", "PROBE_FILE", "FACE_MARGIN", "PAD", "REST_PAD", "HEAD_WIDTH_RATIO"]
