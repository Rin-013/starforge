"""Broadcast graphics compositing stage: a render doc's ``overlays.graphics`` drawn over rendered frames.

Neither 3D renderer draws scene graphics (lower thirds, title cards, score cards, rankings tables). After a
render, :func:`composite_dir` draws every graphic active at each frame's time onto the frame PNGs with the
broadcast graphics package (``starforge.broadcast.graphics``, the same sprites the replay renderer uses), so a
preview or final render shows the program picture. The untouched renders are kept in ``clean_frames/`` next to
``frames/`` (the clean plate for re-compositing); nothing outside the render folder is written.

Graphic entries (``to_render_doc``): ``{type, time, duration?, presenter?, params?}``. Payloads:

* ``lower_third``: ``presenter`` (cast id) or ``params.name`` / ``params.role`` / ``params.tag``. The name and
  role default to the presenter profile's ``name`` and the show's ``presenters[].role``; ``tag`` defaults to the
  theme's ``short_name`` (``""`` = no tag box).
* ``title_card``: ``params.title``, ``params.subtitle``.
* ``score_card``: ``params.data`` (see ``starforge.broadcast.graphics``).
* ``rankings``: ``params.title``, ``params.rows``.

``score_card`` and ``rankings`` are full-frame cards: the studio picture behind them is dimmed to the theme's
navy (``FULL_FRAME_DIM``) so the card reads as its own shot. Default durations: :data:`DEFAULT_DURATION`.

Face-safe placement: a lower third or title card never sits on a presenter's face. With the render's head boxes
(``starforge.broadcast.face_safe.face_trace``: the stage renderer's per-frame ``subjects_2d`` in ``cameras.json``,
else rebuilt from the rest landmarks) each graphic takes the first of its allowed anchors (:data:`SAFE_ANCHORS`;
the theme's ``graphics_anchors`` overrides per type) that stays clear of every head box (plus
``face_safe.FACE_MARGIN``) for its whole time on screen; when none is clear for the whole graphic, each shot it
spans gets its own clear anchor; when a shot has none, the least-covering anchor is used and the render gets a
``W_GRAPHIC_OVER_FACE`` warning (the shot policy's ``graphic_safe`` rule plans framings that avoid this). The
choices are written to ``graphics_layout.json`` in the render folder; a later chunk of a chunked render starts
from its predecessors' choices so a graphic does not jump at a chunk seam. Full-frame cards are exempt.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from starforge.project import ROOT
DEFAULT_DURATION = {"lower_third": 4.0, "title_card": 3.0, "score_card": 8.0, "rankings": 6.0}
FULL_FRAME = {"score_card", "rankings"}
FULL_FRAME_DIM = 0.86
GRAPHIC_TYPES = set(DEFAULT_DURATION)
SAFE_ANCHORS = {"lower_third": ["lower_left", "lower_right"],
                "title_card": ["upper_left", "upper_right", "lower_left", "lower_right"]}
LAYOUT_FILE = "graphics_layout.json"
PNG_COMPRESS_LEVEL = 1          # composited frame PNGs: fast zlib level, same pixels


def presenters_for(show: str | None, cast_ids) -> dict:
    """``{id: {name, role}}`` from presenters/<id>/profile.json (``name``) and the show's presenters (``role``)."""
    from starforge.render import _show_config
    cfg = _show_config(show) if isinstance(show, str) and show else {}
    roles = {p.get("id"): p.get("role") for p in cfg.get("presenters") or [] if isinstance(p, Mapping)}
    out = {}
    for pid in cast_ids or ():
        name = None
        try:
            prof = json.loads((ROOT / "presenters" / str(pid) / "profile.json").read_text(encoding="utf-8"))
            name = prof.get("name") if isinstance(prof, Mapping) else None
        except (OSError, ValueError):
            pass
        out[pid] = {"name": name or str(pid).capitalize(), "role": roles.get(pid) or ""}
    return out


def theme_for(show: str | None) -> dict:
    """The show's broadcast theme (branding < theme, plus its short name), as the replay renderer reads it."""
    from starforge.render import _show_config
    cfg = _show_config(show) if isinstance(show, str) and show else {}
    return {**(cfg.get("branding") or {}), **(cfg.get("theme") or {}), "short_name": str(cfg.get("short_name") or "")}


def graphic_events(doc: Mapping) -> list[dict]:
    """The doc's graphics as replay-graphics events ``{type, at, duration, index, ...payload}`` (unknown types
    skipped; ``index``: the entry's position in ``overlays.graphics``)."""
    out = []
    for n, g in enumerate(((doc.get("overlays") or {}).get("graphics")) or []):
        if not isinstance(g, Mapping) or g.get("type") not in GRAPHIC_TYPES or g.get("time") is None:
            continue
        p = dict(g.get("params") or {})
        typ = g["type"]
        dur = g.get("duration")
        if dur is None and g.get("until") is not None:
            dur = float(g["until"]) - float(g["time"])
        ev = {"type": typ, "at": float(g["time"]), "duration": float(dur or DEFAULT_DURATION[typ]), "index": n}
        if typ == "lower_third":
            ev.update({k: p[k] for k in ("name", "role", "tag") if k in p})
            ev["presenter"] = g.get("presenter") or p.get("presenter")
        elif typ == "title_card":
            ev.update(title=str(p.get("title", "")), subtitle=str(p.get("subtitle", "")))
        elif typ == "score_card":
            ev["data"] = p.get("data") or p
        elif typ == "rankings":
            ev.update(title=str(p.get("title", "Rankings")), rows=list(p.get("rows") or []))
        out.append(ev)
    return out


def active(events, t: float) -> list[tuple[dict, float, float]]:
    """``[(event, local seconds, length)]`` of the graphics on screen at ``t``."""
    return [(e, t - e["at"], e["duration"]) for e in events if e["at"] <= t < e["at"] + e["duration"]]


class Compositor:
    """Draws a doc's graphics over frames: ``Compositor(doc, show=...).frame(rgb, t)`` (in place).

    ``faces``: a face trace (``face_safe.face_trace``) for face-safe anchors; ``fps`` maps ``t`` to its frames.
    ``prior``: earlier chunks' layouts (``graphics_layout.json``) to continue from."""

    def __init__(self, doc: Mapping, *, show: str | None = None, theme: Mapping | None = None,
                 presenters: Mapping | None = None, faces: Mapping | None = None, fps: float | None = None,
                 prior: list | None = None):
        from starforge.broadcast.graphics import Graphics
        show = show or doc.get("show")
        self.events = graphic_events(doc)
        self.theme = dict(theme) if theme is not None else theme_for(show)
        cast = [c.get("id") for c in (doc.get("stage") or {}).get("cast") or [] if isinstance(c, Mapping)]
        self.presenters = dict(presenters) if presenters is not None else presenters_for(show, cast)
        self._gfx: dict = {}
        self._Graphics = Graphics
        self.faces = {int(k): v for k, v in (faces or {}).items()}
        self.fps = float(fps or doc.get("fps") or 24)
        self.anchors = {**SAFE_ANCHORS, **{k: list(v) for k, v in (self.theme.get("graphics_anchors") or {}).items()
                                           if k in SAFE_ANCHORS and isinstance(v, list) and v}}
        self.prior = {}
        for lay in prior or []:
            for k, v in ((lay or {}).get("graphics") or {}).items():
                self.prior[str(k)] = v
        self.layout: dict = {}          # str(index) -> {anchor | None, shots: {camera_id: anchor}, ...}
        self.issues: list = []

    def gfx(self, w: int, h: int):
        k = (w, h)
        if k not in self._gfx:
            self._gfx[k] = self._Graphics(self.theme, ui_scale=min(w / 1920, h / 1080))
        return self._gfx[k]

    def _frames_of(self, ev: dict) -> list[tuple[int, dict]]:
        a = int(round(ev["at"] * self.fps))
        b = int(round((ev["at"] + ev["duration"]) * self.fps))
        return [(f, self.faces[f]) for f in range(a, b + 1) if f in self.faces and ev["at"] <= f / self.fps
                < ev["at"] + ev["duration"]]

    def _plan(self, ev: dict, W: int, H: int) -> dict:
        """Face-safe anchors of one lower third / title card (cached per graphic)."""
        from starforge.broadcast import face_safe as fs
        key = str(ev["index"])
        if key in self.layout:
            return self.layout[key]
        g = self.gfx(W, H)
        spr = g.graphic_sprite(ev, self.presenters, None)
        h, w = spr.shape[:2]
        order = list(self.anchors.get(ev["type"]) or [g.DEFAULT_ANCHOR[ev["type"]]])
        before = self.prior.get(key) or {}
        if before.get("anchor") in order:          # continue the earlier chunk's choice when it is still clear
            order.remove(before["anchor"])
            order.insert(0, before["anchor"])
        rects = {}
        for an in order:
            x, y = g.anchor_xy(ev["type"], an, w, h, W, H)
            rects[an] = (x, y, x + w, y + h)
        frames = self._frames_of(ev)
        plan = {"type": ev["type"], "at": round(ev["at"], 3), "duration": round(ev["duration"], 3),
                "anchor": order[0], "shots": {}, "frames": len(frames)}
        if frames:
            an, worst, _who = fs.choose_anchor(rects, order, [fr for _f, fr in frames], (W, H))
            if worst <= 0.0:
                plan["anchor"] = an
            else:                                   # no corner is clear for the whole graphic: per shot
                plan["anchor"] = None
                shots: dict = {}
                for f, fr in frames:
                    shots.setdefault(str(fr.get("camera_id")), []).append((f, fr))
                for cam, rows in shots.items():
                    prev = (before.get("shots") or {}).get(cam)
                    o = ([prev] if prev in order else []) + [x for x in order if x != prev]
                    an, worst, who = fs.choose_anchor(rects, o, [fr for _f, fr in rows], (W, H))
                    plan["shots"][cam] = an
                    if worst > 0.0:
                        f0 = rows[0][0]
                        self.issues.append({
                            "code": "W_GRAPHIC_OVER_FACE", "severity": "warning", "path": f"/overlays/graphics/{key}",
                            "message": f"The {ev['type']} at {ev['at']:.2f} s covers {worst:.0%} of a presenter's head "
                                       f"box on {cam} (frames {f0}-{rows[-1][0]}) at its least-covering anchor "
                                       f"{an!r}; no allowed anchor is clear. Frame it wider (shot rule graphic_safe) "
                                       "or move the graphic.",
                            "got": {"camera": cam, "anchor": an, "covered": round(worst, 3),
                                    "heads": [h_[0] for h_ in who]}, "auto_fixable": False})
        self.layout[key] = plan
        return plan

    def anchor_at(self, ev: dict, t: float, W: int, H: int) -> str | None:
        """The anchor of a lower third / title card at ``t`` (None for other graphics)."""
        if ev["type"] not in SAFE_ANCHORS or "index" not in ev:
            return None
        plan = self._plan(ev, W, H)
        if plan["anchor"] is not None:
            return plan["anchor"]
        fr = self.faces.get(int(round(t * self.fps))) or {}
        return plan["shots"].get(str(fr.get("camera_id"))) or (self.anchors.get(ev["type"]) or [None])[0]

    def frame(self, rgb: np.ndarray, t: float) -> bool:
        """Composite the graphics active at ``t`` onto ``rgb`` (H x W x 3 uint8, in place); True if any."""
        on = active(self.events, t)
        if not on:
            return False
        h, w = rgb.shape[:2]
        full = [(e, loc, ln) for e, loc, ln in on if e["type"] in FULL_FRAME]
        if full:
            from starforge.broadcast.graphics import _ease
            a = max(min(_ease(loc / 0.35), _ease((ln - loc) / 0.3)) for _e, loc, ln in full) * FULL_FRAME_DIM
            navy = np.array([int(self.theme.get("navy", "#101B2C")[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
            rgb[:] = np.clip(rgb.astype(np.float32) * (1 - a) + navy * a + 0.5, 0, 255).astype(np.uint8)
        placed = []
        for e, loc, ln in on:
            an = self.anchor_at(e, t, w, h) if self.faces else None
            placed.append(({**e, "anchor": an} if an else e, loc, ln))
        self.gfx(w, h).draw_frame(rgb, playback=None, graphics=placed, presenters=self.presenters)
        return True


def check_faces(out_dir: str | Path, doc: Mapping, *, show: str | None = None, theme: Mapping | None = None,
                anchors: str = "safe") -> list[dict]:
    """QA: ``W_GRAPHIC_OVER_FACE`` issues for a render folder's lower thirds / title cards. ``anchors``:
    ``"safe"`` (the face-safe choice this stage makes) or ``"default"`` (the classic fixed spots, i.e. what a
    render composited before face-safe placement shows). Reads only; draws nothing."""
    from starforge.broadcast import face_safe as fs
    out_dir = Path(out_dir)
    faces = fs.face_trace(out_dir)
    comp = Compositor(doc, show=show, theme=theme, faces=faces, fps=float(doc.get("fps") or 24))
    if not faces:
        return []
    W, H = next((tuple(v["resolution"]) for v in faces.values() if v.get("resolution")), (1920, 1080))
    if anchors == "default":
        comp.anchors = {k: [comp.gfx(W, H).DEFAULT_ANCHOR[k]] for k in SAFE_ANCHORS}
    for ev in comp.events:
        if ev["type"] in SAFE_ANCHORS:
            comp._plan(ev, W, H)
    return comp.issues


def composite_dir(out_dir: str | Path, doc: Mapping, *, show: str | None = None,
                  theme: Mapping | None = None, compress_level: int = PNG_COMPRESS_LEVEL) -> dict:
    """Composite every frame PNG of a render folder (``frames/``, chunked ``*/frames/``) with the doc's graphics.
    Frames that get a graphic are first copied to ``clean_frames/`` (same name). Returns ``{graphics,
    composited, frames: [names]}``. ``compress_level``: zlib level of the rewritten PNGs (lossless at any level:
    the decoded pixels are identical; 1 is several times faster to write than Pillow's default 6)."""
    from PIL import Image
    from starforge import render as _render
    from starforge.broadcast import face_safe as fs
    out_dir = Path(out_dir)
    fps = float(doc.get("fps") or 24)
    probe = graphic_events(doc)
    faces = fs.face_trace(out_dir) if any(e["type"] in SAFE_ANCHORS for e in probe) else {}
    comp = Compositor(doc, show=show, theme=theme, faces=faces, fps=fps, prior=fs.prior_layouts(out_dir))
    res = {"graphics": len(comp.events), "composited": 0, "frames": [], "issues": [], "face_safe": bool(faces)}
    if not comp.events:
        return res
    for p in _render.frame_files(out_dir):
        m = _render._FRAME_RE.match(p.name)
        if not m:
            continue
        t = int(m.group(1)) / fps
        if not active(comp.events, t):
            continue
        with Image.open(p) as im:
            mode = im.mode
            arr = np.asarray(im.convert("RGB")).copy()
            alpha = im.getchannel("A") if "A" in im.getbands() else None
        if not comp.frame(arr, t):
            continue
        clean = p.parent.parent / "clean_frames" / p.name
        clean.parent.mkdir(parents=True, exist_ok=True)
        if not clean.exists():
            shutil.copy2(p, clean)
        img = Image.fromarray(arr)
        if alpha is not None and mode == "RGBA":
            img.putalpha(alpha)
        img.save(p, compress_level=compress_level)
        res["composited"] += 1
        res["frames"].append(p.name)
    res["issues"] = list(comp.issues)
    if comp.layout:
        res["layout"] = {k: {kk: vv for kk, vv in v.items() if kk != "frames"} for k, v in comp.layout.items()}
        (out_dir / LAYOUT_FILE).write_text(json.dumps({"schema": "starforge.graphics_layout/1", "face_safe": bool(faces),
                                                       "graphics": comp.layout, "issues": comp.issues}, indent=2),
                                           encoding="utf-8")
    return res


class CompositeWorker:
    """One background thread that runs :func:`composite_dir` jobs one at a time, in submission order (FIFO).

    A chunked render composites chunk N while Blender renders chunk N+1. Order matters: a chunk continues its
    predecessors' face-safe anchors (``face_safe.prior_layouts`` reads their ``graphics_layout.json``), so chunk N
    must be finished before chunk N+1 starts - one worker, one queue, never parallel.

        w = CompositeWorker()
        w.submit(tag, out_dir, doc, show=...)        # returns at once
        for tag, result, error in w.collect(): ...   # finished jobs, in order, stopping at the first unfinished
        for tag, result, error in w.drain(): ...     # wait for everything, stop the thread

    ``error`` is the exception a job raised (``result`` is then None); a failing job never stops later ones."""

    def __init__(self, fn=None):
        import queue
        import threading
        self._fn = fn or composite_dir
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._order: list = []
        self._done: dict = {}
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="starforge-composite", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                tag, args, kw = item
                res, err = None, None
                try:
                    res = self._fn(*args, **kw)
                except BaseException as e:      # recorded; the caller turns it into a warning
                    err = e
                with self._lock:
                    self._done[tag] = (res, err)
            finally:
                self._q.task_done()

    def submit(self, tag, out_dir: str | Path, doc: Mapping, **kw) -> None:
        if self._closed:
            raise RuntimeError("CompositeWorker is closed")
        with self._lock:
            if tag in self._order:
                raise ValueError(f"tag {tag!r} was already submitted")
            self._order.append(tag)
        self._q.put((tag, (out_dir, doc), kw))

    @property
    def pending(self) -> list:
        """Submitted tags not yet collected, in order."""
        with self._lock:
            return list(self._order)

    def collect(self) -> list[tuple]:
        """``[(tag, result, error)]`` of the finished jobs, in submission order, up to the first unfinished one."""
        out = []
        with self._lock:
            while self._order and self._order[0] in self._done:
                tag = self._order.pop(0)
                out.append((tag, *self._done.pop(tag)))
        return out

    def drain(self) -> list[tuple]:
        """Wait for every submitted job, stop the thread and return the uncollected results in order."""
        if not self._closed:
            self._closed = True
            self._q.put(None)
        self._thread.join()
        return self.collect()


__all__ = ["Compositor", "composite_dir", "check_faces", "graphic_events", "active", "presenters_for", "theme_for",
           "CompositeWorker", "DEFAULT_DURATION", "FULL_FRAME", "SAFE_ANCHORS", "LAYOUT_FILE", "PNG_COMPRESS_LEVEL"]
