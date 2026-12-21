"""Render jobs and render inspection.

A renderer is a Blender script called only through its CLI (here a project's own legacy one)::

    blender --factory-startup --background --disable-autoexec --python production/v3/studio_scene.py --
            --render-doc <doc> --profile preview|final (--stills t1,t2 | --frames A-B) [--strict] --out <new dir>

It writes ``<out>/render_manifest.json`` (``starforge.render_result/1``), ``frames/<global frame>.png``,
``cameras.json`` and ``expression_trace.json``. Every Blender run holds the GPU lock
(``starforge.jobs.gpu``). Blender is found at env ``STARFORGE_BLENDER``, else the project-local
``tools/starforge-blender/**/blender.exe``, else ``blender`` on PATH.

:func:`contact_sheet` builds a labelled PNG grid (time, frame, camera, speaker) and per-frame
metadata from the render folder (cameras.json, expression_trace.json) and the render doc.

Backends: ``legacy`` is the studio renderer above; ``stage`` is ``starforge/render/stage_blender.py`` (Stage v2:
modular set, lit actors, framing solver, motivated lighting; same CLI and outputs plus
``performance_trace.json``). :func:`resolve_backend` / :func:`renderer_for` pick one: an explicit argument, else
env ``STARFORGE_RENDERER``, else the show config's ``stage.renderer``, else ``legacy``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping

from starforge.project import ENGINE, ROOT
STUDIO_SCENE = ROOT / "production" / "v3" / "studio_scene.py"
STAGE_RENDERER = ENGINE / "render" / "stage_blender.py"
BLENDER_ENV = "STARFORGE_BLENDER"
RENDERER_ENV = "STARFORGE_RENDERER"
BACKENDS = ("legacy", "stage")
RENDERERS = {"legacy": STUDIO_SCENE, "stage": STAGE_RENDERER}
RENDERER_SOURCES = {"legacy": "production.v3.studio_scene", "stage": "starforge.render.stage_blender"}
_FRAME_RE = re.compile(r"^(\d{5,})(?:_([A-Za-z0-9_]+))?\.png$")


def rel(p: Path | str) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def find_blender() -> Path | None:
    env = os.environ.get(BLENDER_ENV, "").strip()
    if env:
        p = Path(env)
        p = p if p.is_absolute() else ROOT / p
        return p if p.is_file() else None
    base = ROOT / "tools" / "starforge-blender"
    if base.is_dir():
        found = sorted(base.rglob("blender.exe")) or sorted(base.rglob("blender"))
        found = [f for f in found if f.is_file()]
        if found:
            return found[0]
    w = shutil.which("blender")
    return Path(w) if w else None


def _show_config(show_id: str) -> dict:
    try:
        reg = json.loads((ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))["shows"]
        cfg = json.loads((ROOT / reg[show_id]["config"]).read_text(encoding="utf-8"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def show_backend(doc_or_show: Any) -> str | None:
    """The backend a show config asks for (``stage.renderer``), or None. ``doc_or_show``: a show id, a show
    config (has ``show_id``), or a scene / render doc carrying ``show``."""
    cfg: Any = None
    if isinstance(doc_or_show, str) and doc_or_show:
        cfg = _show_config(doc_or_show)
    elif isinstance(doc_or_show, Mapping):
        if "show_id" in doc_or_show and isinstance(doc_or_show.get("stage"), Mapping):
            cfg = doc_or_show
        elif isinstance(doc_or_show.get("show"), str):
            cfg = _show_config(doc_or_show["show"])
    stage = (cfg or {}).get("stage") if isinstance(cfg, Mapping) else None
    r = stage.get("renderer") if isinstance(stage, Mapping) else None
    return r if r in BACKENDS else None


def resolve_backend(doc_or_show: Any = None, backend: str | None = None) -> str:
    """``legacy`` | ``stage``: the ``backend`` argument, else env ``STARFORGE_RENDERER``, else the show's
    ``stage.renderer``, else ``legacy`` when the project has that renderer, else ``stage``. Raises ValueError for an unknown backend name."""
    for value, what in ((backend, "backend"), (os.environ.get(RENDERER_ENV, "").strip() or None, RENDERER_ENV)):
        if value is None:
            continue
        v = str(value).strip().lower()
        if v not in BACKENDS:
            raise ValueError(f"{what} must be one of {', '.join(BACKENDS)} (got {value!r})")
        return v
    return show_backend(doc_or_show) or ("legacy" if STUDIO_SCENE.is_file() else "stage")


def renderer_for(doc_or_show: Any = None, *, backend: str | None = None) -> Path:
    """The renderer script for a show / scene / render doc: :data:`STAGE_RENDERER` when the arg, the env or
    the show config asks for ``stage``, else the legacy :data:`STUDIO_SCENE`."""
    return RENDERERS[resolve_backend(doc_or_show, backend)]


def blender_command(blender: Path | str, *, render_doc: str, out: str, profile: str, stills: list | None = None,
                    frames: list | None = None, strict: bool = True, renderer: Path | None = None) -> list[str]:
    cmd = [str(blender), "--factory-startup", "--background", "--disable-autoexec", "--python",
           str(renderer or STUDIO_SCENE), "--", "--render-doc", render_doc, "--profile", profile]
    if stills:
        cmd += ["--stills", ",".join(_num(t) for t in stills)]
    elif frames:
        cmd += ["--frames", f"{int(frames[0])}-{int(frames[1])}"]
    if strict:
        cmd.append("--strict")
    return cmd + ["--out", out]


def _num(t: float) -> str:
    s = f"{float(t):.6f}".rstrip("0").rstrip(".")
    return s or "0"


def read_manifest(out_dir: Path) -> dict | None:
    try:
        doc = json.loads((out_dir / "render_manifest.json").read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def frame_files(render_dir: Path) -> list[Path]:
    """PNG frames of a render folder (``frames/``) or of a chunked render (``*/frames/``), by frame."""
    dirs = [render_dir / "frames"] + sorted(d / "frames" for d in render_dir.iterdir() if d.is_dir()) \
        if render_dir.is_dir() else []
    out = []
    for d in dirs:
        if d.is_dir():
            out += [p for p in d.iterdir() if _FRAME_RE.match(p.name)]
    return sorted(out, key=lambda p: (int(_FRAME_RE.match(p.name).group(1)), p.name))


def manifest_file(out_dir: Path | str, value: Any) -> str | None:
    """A file field of ``render_manifest.json`` (``cameras``, ``expression_trace``, ``blend``,
    ``performance_trace``) as a project-relative path. Renderers write these relative to the manifest's own
    folder (``cameras.json``); an absolute path (older manifests) is kept as is. A relative value that only
    exists project-relative (``output/...``) is accepted too, so earlier manifests still resolve."""
    if not isinstance(value, (str, Path)) or not str(value):
        return None
    p = Path(value)
    if p.is_absolute():
        return rel(p)
    base = Path(out_dir)
    base = base if base.is_absolute() else ROOT / base
    here = base / p
    if not here.exists() and (ROOT / p).exists():
        here = ROOT / p
    return rel(here)


def manifest_summary(m: Mapping | None, out_dir: Path) -> dict:
    if not m:
        return {"ok": False, "manifest": None}
    pngs = [rel(p) for p in frame_files(out_dir)]
    return {"ok": bool(m.get("ok")), "manifest": rel(out_dir / "render_manifest.json"),
            "frames": m.get("frames"), "frame_range": m.get("frame_range"), "fps": m.get("fps"),
            "width": m.get("width"), "height": m.get("height"), "render_seconds": m.get("render_seconds"),
            "pngs": pngs, "cameras": manifest_file(out_dir, m.get("cameras")),
            "expression_trace": manifest_file(out_dir, m.get("expression_trace")),
            "blend": manifest_file(out_dir, m.get("blend")),
            **({"performance_trace": manifest_file(out_dir, m["performance_trace"])}
               if m.get("performance_trace") else {}),
            "warnings": m.get("warnings") or [], "errors": m.get("errors") or []}


# ------------------------------------------------------------------------------- contact sheet
def _load_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def frame_metadata(render_dir: Path, render_doc: Mapping | None) -> list[dict]:
    """``[{frame, time, png, camera, lens_mm, speakers, lines, expressions}]`` for every rendered PNG.
    ``expressions[actor].top`` uses the avatar's own shape names; ``canonical`` maps VRM 0.x names to the
    scene vocabulary (e.g. ``joy`` -> ``happy``) so an agent can match them to what it authored."""
    files = frame_files(render_dir)
    cams: dict = {}
    trace: list = []
    roots = [render_dir] + ([d for d in sorted(render_dir.iterdir()) if d.is_dir()] if render_dir.is_dir() else [])
    for d in roots:
        for c in _load_json(d / "cameras.json") or []:
            if isinstance(c, dict) and "frame" in c:
                cams[int(c["frame"])] = c
        trace += [t for t in _load_json(d / "expression_trace.json") or [] if isinstance(t, dict)]
    fps = int((render_doc or {}).get("fps") or 24)
    lines = [ln for ln in (render_doc or {}).get("lines") or [] if isinstance(ln, dict)]
    by_time: dict = {}
    for t in trace:
        try:
            by_time.setdefault(round(float(t.get("time", -1)) * fps), []).append(t)
        except (TypeError, ValueError):
            continue
    try:
        from starforge.registry.vocab import load_data
        vrm0 = dict(load_data("expressions").get("vrm0_to_canonical") or {})
    except Exception:
        vrm0 = {}
    out = []
    for p in files:
        m = _FRAME_RE.match(p.name)
        f = int(m.group(1))
        t = f / fps
        cam = cams.get(f) or {}
        active = [ln for ln in lines if ln.get("start", 0) <= t < ln.get("start", 0) + ln.get("duration", 0)]
        expr = {}
        for e in by_time.get(f, []):
            w = e.get("weights") or {}
            top = sorted(((k, v) for k, v in w.items() if isinstance(v, (int, float)) and v > 0.05),
                         key=lambda kv: -kv[1])[:3]
            rec = {"source": e.get("source"), "line": e.get("line"), "top": {k: round(v, 3) for k, v in top}}
            canon = {k: vrm0[k] for k, _ in top if vrm0.get(k) and vrm0[k] != k}
            if canon:   # a VRM 0.x avatar reports its own shape names (joy = canonical happy)
                rec["canonical"] = canon
            expr[str(e.get("actor"))] = rec
        out.append({"frame": f, "time": round(t, 4), "png": rel(p), "camera": cam.get("camera_id") or m.group(2),
                    "lens_mm": cam.get("lens_mm"), "speakers": sorted({str(ln.get("speaker")) for ln in active}),
                    "lines": [ln.get("id") for ln in active],
                    "text": [str(ln.get("text"))[:80] for ln in active], "expressions": expr})
    return out


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def contact_sheet(render_dir: Path, render_doc: Mapping | None, out_path: Path, *, max_frames: int = 48,
                  columns: int = 4, thumb_width: int = 384) -> dict:
    """Write a labelled contact sheet PNG; returns ``{path, frames: [...metadata], shown, total}``."""
    from PIL import Image, ImageDraw
    meta = frame_metadata(render_dir, render_doc)
    if not meta:
        return {"path": None, "frames": [], "shown": 0, "total": 0}
    step = max(1, -(-len(meta) // max_frames))
    shown = meta[::step][:max_frames]
    with Image.open(ROOT / shown[0]["png"]) as im0:
        w0, h0 = im0.size
    tw = min(thumb_width, w0)
    th = max(1, round(h0 * tw / w0))
    label_h = 40
    cols = max(1, min(columns, len(shown)))
    rows = -(-len(shown) // cols)
    pad = 6
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + label_h + pad) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    f1, f2 = _font(14), _font(12)
    for i, m in enumerate(shown):
        x = pad + (i % cols) * (tw + pad)
        y = pad + (i // cols) * (th + label_h + pad)
        try:
            with Image.open(ROOT / m["png"]) as im:
                sheet.paste(im.convert("RGB").resize((tw, th)), (x, y))
        except OSError:
            draw.rectangle([x, y, x + tw, y + th], outline=(200, 60, 60))
        draw.text((x + 2, y + th + 3), f"{m['time']:.2f}s  f{m['frame']}  {m['camera'] or '?'}", fill=(235, 235, 235),
                  font=f1)
        who = ", ".join(m["speakers"]) or "-"
        draw.text((x + 2, y + th + 21), f"speaking: {who}"[:60], fill=(170, 200, 255), font=f2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {"path": rel(out_path), "frames": meta, "shown": len(shown), "total": len(meta),
            "thumb": [tw, th], "grid": [cols, rows]}


def new_path(p: Path) -> Path:
    """``p`` if free, else ``<stem>-1<suffix>``, ``-2`` ... (never overwrite)."""
    if not p.exists():
        return p
    n = 1
    while True:
        q = p.with_name(f"{p.stem}-{n}{p.suffix}")
        if not q.exists():
            return q
        n += 1


__all__ = ["find_blender", "blender_command", "read_manifest", "manifest_summary", "manifest_file", "frame_files", "frame_metadata",
           "contact_sheet", "new_path", "STUDIO_SCENE", "BLENDER_ENV", "STAGE_RENDERER", "RENDERER_ENV", "BACKENDS",
           "RENDERERS", "RENDERER_SOURCES", "show_backend", "resolve_backend", "renderer_for"]
