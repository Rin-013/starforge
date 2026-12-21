"""Storyboard orchestration (pure apart from the injected render callback): table -> panels -> pages -> animatic.

:func:`make_storyboard` is what ``api.storyboard`` runs inside its job:

1. the shot table (:func:`starforge.storyboard.table.build_table`) on the planned camera, using presenter
   landmarks measured by an earlier storyboard render of the same set and cast when the cache has them;
2. a content hash per panel (:func:`panel_key`): everything its render depends on - the set file, the cast,
   seed, the shot's camera event and cut window, the panel frame, every performance / gaze / expression / line
   entry near the shot, the look and size, and the code of the stage backend and storyboard renderer. Panels
   are cached under ``output/.starforge/cache/storyboard/<key>/`` (``starforge.cache``, never deleted), so after
   a note changes one shot only that shot's panels miss;
3. the misses go to ``render_fn(request_path, out_dir) -> manifest`` (Blender ``stage_storyboard.py`` under the
   GPU lock, provided by the api); without a renderer, or when it fails, panels are drawn schematically;
4. overlays, pages (PNG + PDF), the animatic (MP4 + voice mix) and ``storyboard.json``.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from PIL import Image

from . import animatic as _anim
from . import camera as _cam
from . import compose as _compose
from .graphics_plan import face_trace_from_track, graphic_rects
from .table import build_table, apply_render_cameras

from starforge.project import ENGINE, ROOT
RENDER_VERSION = 2          # 2: panels carry the posed head boxes (subjects_2d)
CACHE_STAGE = "storyboard"
WINDOW_BEFORE_S = 2.0
WINDOW_AFTER_S = 0.5
CODE_FILES = ("starforge/render/stage_blender.py", "starforge/render/stage_storyboard.py")
CODE_GLOBS = ("starforge/stage/*.py", "starforge/stage/data/*.json")


def _sha_file(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def code_hash(root: Path = ENGINE.parent) -> str:
    """One hash over the stage backend, the storyboard renderer and the stage modules/data they use."""
    h = hashlib.sha256()
    files = [root / f for f in CODE_FILES] + sorted(p for g in CODE_GLOBS for p in root.glob(g))
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        h.update((_sha_file(p) or "missing").encode())
    return h.hexdigest()


def _rel(p: Path | str | None, root: Path = ROOT) -> str | None:
    if p is None:
        return None
    try:
        return Path(p).resolve().relative_to(root).as_posix()
    except ValueError:
        return str(p)


def _near(items, a: float, b: float) -> list:
    out = []
    for x in items or []:
        if not isinstance(x, Mapping):
            continue
        t = x.get("time", x.get("start"))
        if t is None:                        # untimed rules (e.g. "*listeners" gaze) apply everywhere
            out.append(x)
            continue
        until = x.get("until")
        end = float(until) if until is not None else float(t) + float(x.get("duration") or x.get("hold") or 0)
        if float(t) <= b and end >= a:
            out.append(x)
    return out


def panel_key(doc: Mapping, shot: Mapping, panel: Mapping, *, set_sha: str | None, code: str, look: str,
              size: tuple[int, int]) -> str:
    """The cache key of one panel's render (see module doc)."""
    from starforge import cache
    a, b = float(shot["start"]) - WINDOW_BEFORE_S, float(shot["end"]) + WINDOW_AFTER_S
    lines = [{k: ln.get(k) for k in ("id", "speaker", "start", "duration", "gesture", "look_at", "expression",
                                    "audio_path", "visemes", "emphasis")} for ln in _near(doc.get("lines"), a, b)]
    stage = doc.get("stage") or {}
    inputs = {"set": set_sha, "cast": stage.get("cast"), "props": stage.get("props"), "seed": doc.get("seed"),
              "fps": doc.get("fps"), "width": doc.get("width"), "height": doc.get("height"),
              "event": shot.get("event"), "cut": [shot["start"], shot["end"]], "frame": panel["frame"],
              "performance": _near(doc.get("performance"), a, b), "gaze": _near(doc.get("gaze"), a, b),
              "expressions": _near(doc.get("expressions"), a, b), "lines": lines,
              "replay": _near((doc.get("overlays") or {}).get("replay"), a, b),
              "events": [e for e in _near(doc.get("events"), a, b) if e.get("type") != "camera"]}
    return cache.make_key(CACHE_STAGE, inputs, versions={"render": RENDER_VERSION, "code": code, "look": look,
                                                         "size": list(size)})


def measure_key(set_sha: str | None, cast) -> str:
    from starforge import cache
    return cache.make_key(CACHE_STAGE, {"measure": set_sha, "cast": cast}, versions={"render": RENDER_VERSION})


def cached_measure(doc: Mapping, set_path: Path | None) -> dict | None:
    from starforge import cache
    if set_path is None:
        return None
    e = cache.lookup(CACHE_STAGE, measure_key(_sha_file(set_path), (doc.get("stage") or {}).get("cast")))
    return (e.outputs or {}).get("measure") if e else None


def _graphics_faces(doc: Mapping, track: Mapping) -> dict | None:
    """The face trace (planned camera, rest landmarks) over every face-safe graphic's frames, or None."""
    from starforge.broadcast import composite
    safe = set(getattr(composite, "SAFE_ANCHORS", {}))
    evs = [e for e in composite.graphic_events(doc) if e["type"] in safe]
    if not evs or not track.get("frames"):
        return None
    fps = float(doc.get("fps") or 24)
    wins = [(int(e["at"] * fps) - 1, int((e["at"] + e["duration"]) * fps) + 1) for e in evs]
    heads = {k: v for k, v in (track.get("subjects") or {}).items() if "eye" in v}
    w, h = int(doc.get("width") or 1920), int(doc.get("height") or 1080)
    return face_trace_from_track(track["frames"], heads, (w, h), windows=wins)


def check_faces(table: dict, track: Mapping, size: tuple[int, int]) -> list[str]:
    """Panel check: each lower third / title card on screen at a panel's time (its rectangle as the panel
    overlay draws it, grown by the compositor's face margin) against that panel's head boxes - posed boxes from
    the Blender render (``heads``, ``source: posed``), else rebuilt from the rest landmarks through the panel's
    camera (``source: rest``, wider pad). Writes ``panel["graphics_over_face"]`` and
    ``counts.graphics_over_faces``; returns the ids of the panels that fail."""
    from starforge.broadcast import face_safe as fs
    from starforge.broadcast.composite import SAFE_ANCHORS
    heads_rest = {k: v for k, v in (track.get("subjects") or {}).items() if "eye" in v}
    W, H = size
    bad, checked = [], 0
    for s in table.get("shots") or []:
        for p in s.get("panels") or []:
            if p.get("heads") is None and p.get("camera") and heads_rest:
                cam = _cam.cam_entry(p["camera"], size)
                p["heads"] = [dict(b, source="rest") for b in fs.subjects_2d(cam, heads_rest, pad=fs.REST_PAD)]
            hits = []
            for g in s.get("graphics") or []:
                if g.get("type") not in SAFE_ANCHORS or not (g["start"] <= p["time"] + 1e-6 < g["end"]):
                    continue
                checked += 1
                x, y, w, h = g["rect"]
                share, who = fs.face_overlap([x * W, y * H, (x + w) * W, (y + h) * H], [{"boxes": p.get("heads")
                                                                                          or []}], (W, H))
                if share > 0:
                    hits.append({"index": g.get("index"), "type": g["type"], "anchor": g.get("anchor"),
                                 "covered": round(share, 3), "heads": [h_[0] for h_ in who]})
            p["graphics_over_face"] = hits
            if hits:
                bad.append(p["id"])
    table["counts"]["graphics_over_faces"] = len(bad)
    table["counts"]["graphic_panel_checks"] = checked
    return bad


def make_storyboard(doc: Mapping, out_dir: Path, *, render_doc: str | None = None, plan_job: str | None = None,
                    scene: Mapping | None = None, scene_path: str | None = None,
                    render_fn: Callable[[Path, Path], Mapping | None] | None = None, panels: str = "render",
                    pages: bool = True, animatic: bool = True, look: str = "clay",
                    size: tuple[int, int] = (768, 432), show: str | None = None, progress: Callable | None = None,
                    previous: Mapping | None = None, root: Path = ROOT) -> dict:
    """Build a storyboard into the NEW folder ``out_dir`` and return ``{ok, table, outputs, issues, stats}``."""
    from starforge import cache
    t_all = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "panels").mkdir()
    issues: list[dict] = []
    stats: dict[str, Any] = {}

    def stage(name, t0, **extra):
        rep = {"name": name, "seconds": round(time.monotonic() - t0, 3), **extra}
        stats[name] = rep
        if progress:
            progress(rep)

    # 1. table on the planned camera
    t0 = time.monotonic()
    set_path = _cam.resolve_set_path(doc, root=root)
    measure = cached_measure(doc, set_path)
    track = _cam.planned_track(doc, measure=measure, root=root)
    try:
        faces = _graphics_faces(doc, track)
        grects = graphic_rects(doc, show=show, faces=faces)
        for g in grects:
            for x in g.get("face_issues") or []:
                issues.append({**{k: x[k] for k in ("code", "severity", "path", "message", "got") if k in x},
                               "source": "starforge.broadcast.composite (storyboard, planned camera)",
                               "auto_fixable": False})
    except Exception as exc:
        grects = []
        issues.append({"code": "W_STORYBOARD_GRAPHICS", "severity": "warning", "path": "/overlays/graphics",
                       "message": f"graphics rectangles could not be measured: {type(exc).__name__}: {exc}",
                       "auto_fixable": False})
    table = build_table(doc, track=track, graphics=grects, scene=scene, render_doc=render_doc, plan_job=plan_job)
    table["scene_path"] = scene_path
    issues.extend(table.pop("issues", []))
    stage("table", t0, shots=len(table["shots"]), camera=table["camera_source"], landmarks=track.get("landmarks"))

    # 2. panel hashes + cache
    t0 = time.monotonic()
    set_sha = _sha_file(set_path) if set_path else None
    code = code_hash(root)
    cells = [(s, p) for s in table["shots"] for p in s["panels"]]
    hits, misses = {}, []
    for s, p in cells:
        p["hash"] = panel_key(doc, s, p, set_sha=set_sha, code=code, look=look, size=size)
        e = cache.lookup(CACHE_STAGE, p["hash"]) if panels == "render" else None
        if e is not None and "panel.png" in e.files:
            hits[p["id"]] = e
        else:
            misses.append((s, p))
    stage("cache", t0, hits=len(hits), misses=len(misses))

    # 3. render the misses
    rendered: dict[str, dict] = {}
    if panels == "render" and misses:
        t0 = time.monotonic()
        if render_fn is None:
            issues.append({"code": "W_STORYBOARD_NO_RENDER", "severity": "warning", "path": "/panels",
                           "message": "no panel renderer available; missing panels are drawn schematically",
                           "auto_fixable": False})
        else:
            req = out_dir / "render_request.json"
            req.write_text(json.dumps({"panels": [{"id": p["id"], "frame": p["frame"]} for _s, p in misses]},
                                      indent=1), encoding="utf-8")
            rdir = out_dir / "render"
            man = None
            try:
                man = render_fn(req, rdir)
            except Exception as exc:
                issues.append({"code": "W_STORYBOARD_RENDER", "severity": "warning", "path": "/panels",
                               "message": f"storyboard render failed ({type(exc).__name__}: {exc}); missing panels "
                                          "are drawn schematically", "auto_fixable": False})
            if man is not None and not man.get("ok"):
                err = (man.get("errors") or [{}])[0]
                issues.append({"code": "W_STORYBOARD_RENDER", "severity": "warning", "path": "/panels",
                               "message": f"storyboard render failed: {err.get('code')}: {err.get('message')}; "
                                          "missing panels are drawn schematically", "auto_fixable": False})
            for w in (man or {}).get("warnings") or []:
                if isinstance(w, Mapping) and w.get("code"):
                    issues.append({k: w[k] for k in ("code", "severity", "path", "message") if k in w}
                                  | {"source": "starforge.render.stage_storyboard", "auto_fixable": False})
            if man and man.get("ok"):
                by_id = {p["id"]: p for _s, p in misses}
                shot_of = {p["id"]: s for s, p in misses}
                for rp in man.get("panels") or []:
                    src = rdir / str(rp.get("image") or "")
                    pan = by_id.get(rp.get("id"))
                    if pan is None or not src.is_file():
                        continue
                    sh = shot_of[pan["id"]]
                    if rp.get("shot") and (rp.get("shot") != sh["shot_type"] or sorted(rp.get("subjects") or [])
                                           != sorted(sh["subjects"])):
                        issues.append({"code": "W_STORYBOARD_CUT_MISMATCH", "severity": "warning",
                                       "path": f"/shots/{sh['n'] - 1}/panels",
                                       "message": f"panel {pan['id']} (frame {pan['frame']}) rendered "
                                                  f"{rp.get('shot')} {rp.get('subjects')} but the table plans "
                                                  f"{sh['shot_type']} {sh['subjects']}; the renderer's cut list "
                                                  "differs from the planner's", "auto_fixable": False})
                    outputs = {k: rp.get(k) for k in ("frame", "time", "camera_id", "shot", "subjects", "camera",
                                                      "seconds", "subjects_2d")}
                    try:
                        e = cache.put(CACHE_STAGE, pan["hash"], outputs, files={"panel.png": str(src)},
                                      inputs={"panel": pan["id"], "render_doc": render_doc})
                        hits[pan["id"]] = e
                        rendered[pan["id"]] = rp
                    except Exception as exc:
                        issues.append({"code": "W_STORYBOARD_CACHE", "severity": "warning", "path": "/panels",
                                       "message": f"panel {pan['id']} not cached: {exc}", "auto_fixable": False})
                if man.get("measure") and set_path is not None:
                    try:
                        cache.put(CACHE_STAGE, measure_key(set_sha, (doc.get("stage") or {}).get("cast")),
                                  {"measure": man["measure"], "set": _rel(set_path, root)})
                    except Exception:
                        pass
                stats["render_manifest"] = {k: man.get(k) for k in ("seconds", "seconds_per_panel", "passes",
                                                                    "engine", "look", "size")}
        stage("render", t0, rendered=len(rendered), requested=len(misses))

    # 4. panel images (clean) + cameras
    t0 = time.monotonic()
    clean: dict[str, Image.Image] = {}
    cams: dict[str, dict] = {}
    schematic_ids = []
    for s, p in cells:
        e = hits.get(p["id"])
        dst = out_dir / "panels" / f"{p['id']}.png"
        if e is not None:
            shutil.copyfile(e.file("panel.png"), dst)
            p["cached"] = p["id"] not in rendered
            if (e.outputs or {}).get("camera"):
                cams[p["id"]] = e.outputs["camera"]
            if (e.outputs or {}).get("subjects_2d") is not None:
                p["heads"] = [dict(b, source="posed") for b in e.outputs["subjects_2d"]]
            with Image.open(dst) as im:
                clean[p["id"]] = im.convert("RGB")
        else:
            im = _compose.schematic_panel(size, p.get("camera"), track.get("subjects") or {}, track.get("anchors"),
                                          aspect=table["width"] / table["height"], highlight=s["subjects"])
            im.save(dst)
            clean[p["id"]] = im
            schematic_ids.append(p["id"])
            p["cached"] = False
        p["image"] = _rel(dst, root)
    if cams:
        apply_render_cameras(table, cams)
    face_hits = check_faces(table, track, size)
    if face_hits:
        issues.append({"code": "W_GRAPHIC_OVER_FACE", "severity": "warning", "path": "/shots",
                       "message": f"{len(face_hits)} panel(s) show a lower third / title card over a presenter's "
                                  f"head box: {', '.join(face_hits[:8])}", "auto_fixable": False,
                       "source": "starforge.storyboard"})
    table["panel_source"] = ("render" if not schematic_ids else "schematic" if len(schematic_ids) == len(cells)
                             else "mixed")
    if schematic_ids and len(schematic_ids) != len(cells):
        issues.append({"code": "W_STORYBOARD_SCHEMATIC", "severity": "warning", "path": "/panels",
                       "message": f"{len(schematic_ids)} panel(s) are schematic (not rendered): "
                                  f"{', '.join(schematic_ids[:8])}", "auto_fixable": False})
    overlaid: dict[str, Image.Image] = {}
    for s, p in cells:
        ov = _compose.overlay_panel(clean[p["id"]], s, p, schematic=p["id"] in schematic_ids)
        dst = out_dir / "panels" / f"{p['id']}_overlay.png"
        ov.save(dst)
        p["overlay"] = _rel(dst, root)
        overlaid[p["id"]] = ov
    stage("panels", t0, schematic=len(schematic_ids))

    outputs: dict[str, Any] = {"dir": _rel(out_dir, root), "panels_dir": _rel(out_dir / "panels", root)}
    # 5. pages + pdf
    if pages:
        t0 = time.monotonic()
        imgs = _compose.compose_pages(table, overlaid)
        (out_dir / "pages").mkdir()
        paths = []
        for i, im in enumerate(imgs):
            p = out_dir / "pages" / f"page_{i + 1:02d}.png"
            im.save(p)
            paths.append(_rel(p, root))
        pdf = _compose.write_pdf(imgs, out_dir / "storyboard.pdf", title=str(table.get("title") or "Storyboard"))
        outputs.update(pages=paths, pdf=_rel(pdf, root))
        stage("pages", t0, pages=len(paths))
    # 6. animatic
    if animatic:
        t0 = time.monotonic()
        audio = None
        mix = table.get("mix")
        if mix:
            mp = Path(mix) if Path(mix).is_absolute() else root / mix
            audio = mp if mp.is_file() else None
        if audio is None:
            audio = _anim.mix_lines(doc, out_dir / "voice_mix.wav", root=root)
        if audio is None:
            issues.append({"code": "W_STORYBOARD_NO_AUDIO", "severity": "warning", "path": "/mix",
                           "message": "no voice mix or line audio found; the animatic is silent",
                           "auto_fixable": False})
        try:
            frames = {p["id"]: _compose.overlay_panel(clean[p["id"]], s, p, safe=False, tag=False,
                                                       schematic=p["id"] in schematic_ids) for s, p in cells}
            res = _anim.write_animatic(table, frames, out_dir / "animatic.mp4", audio=audio)
            outputs["animatic"] = _rel(res["path"], root)
            outputs["animatic_audio"] = _rel(audio, root) if audio else None
            stage("animatic", t0, frames=res["frames"], audio=res["audio"])
        except Exception as exc:
            issues.append({"code": "W_STORYBOARD_ANIMATIC", "severity": "warning", "path": "/animatic",
                           "message": f"animatic not written: {type(exc).__name__}: {exc}", "auto_fixable": False})
    # 7. table file
    table["outputs"] = outputs
    table["issues"] = issues
    table["counts"]["cached_panels"] = sum(1 for _s, p in cells if p.get("cached"))
    table["counts"]["rendered_panels"] = len(rendered)
    table["counts"]["schematic_panels"] = len(schematic_ids)
    if previous:
        before = {p["id"]: p.get("hash") for s in previous.get("shots") or [] for p in s.get("panels") or []}
        table["changed_panels"] = sorted(p["id"] for _s, p in cells if before.get(p["id"]) != p["hash"])
    path = out_dir / "storyboard.json"
    outputs["table"] = _rel(path, root)
    path.write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    stats["total_seconds"] = round(time.monotonic() - t_all, 3)
    return {"ok": True, "table": table, "outputs": outputs, "issues": issues, "stats": stats}


__all__ = ["make_storyboard", "panel_key", "code_hash", "cached_measure", "check_faces", "RENDER_VERSION",
           "CACHE_STAGE"]
