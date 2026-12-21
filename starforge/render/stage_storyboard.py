"""Starforge Storyboard panels in Blender: fast clay + outline stills of the stage backend's own shots.

Run (always under the GPU lock: ``api.storyboard`` launches it through the job system)::

    blender --factory-startup --background --disable-autoexec --python starforge/render/stage_storyboard.py --
            --render-doc <doc> --panels <panels.json> --out <new dir> [--look clay|texture] [--size 768x432]
            [--set <set json>] [--seed N]

``panels.json``: ``{"panels": [{"id": "S03a", "frame": 240}, ...]}`` (global frame indices of the render doc).

The scene is assembled by the stage backend itself (``starforge/render/stage_blender.py``, imported read-only):
``load_inputs`` -> ``pass_environment`` (set) -> ``pass_layout`` (actors on marks, measured) -> ``pass_animation``
(the performance controller's pose at every panel frame, visemes and expressions) -> ``pass_camera`` (the camera
track framed on the animated landmarks: the exact CamSpec the final render uses). Look-dev and lighting are
skipped (a storyboard needs neither); the frames are then rendered with the **Workbench** engine: flat studio
light, one tint per presenter, cavity and object outlines on a paper-white world, so a panel reads as a clean
sketch and costs well under a second at 768x432.

Outputs in ``--out`` (a new directory under ``output/``): ``panels/<id>.png``, ``panels.json`` (per panel:
frame, time, camera_id, shot, subjects, the CamSpec and render seconds) and ``storyboard_render.json``
(``starforge.storyboard_render/1``: ok, panels, measure (presenter landmarks for the planner), passes,
warnings, errors). Everything above :func:`main`'s bpy work is pure, so argument handling is testable without
Blender; without bpy the script writes a failure manifest like the backend does.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Blender runs this file by path
from starforge.project import ROOT  # noqa: E402

SCRIPT = Path(__file__).resolve()
MANIFEST_SCHEMA = "starforge.storyboard_render/1"
DEFAULT_OUT_ROOT = "output/.starforge/storyboard-dev"
DEFAULT_SIZE = (768, 432)
MAX_PANELS = 400
LOOKS = ("clay", "texture")
# Workbench look (data, applied by apply_look)
LOOK = {
    "paper": [0.93, 0.92, 0.89],        # world / background (linear)
    "set": [0.80, 0.80, 0.80],          # set geometry tint
    "screen": [0.62, 0.64, 0.68],       # screens read darker than the walls
    "outline": [0.06, 0.06, 0.07],
    "actors": [[0.93, 0.70, 0.58], [0.60, 0.76, 0.93], [0.70, 0.88, 0.66], [0.95, 0.85, 0.55],
               [0.84, 0.70, 0.92], [0.92, 0.66, 0.74]],
    "cavity_ridge": 1.4, "cavity_valley": 1.6, "curvature_ridge": 0.8, "curvature_valley": 0.9,
    "aa": "FXAA",
}


class StoryboardInputError(ValueError):
    def __init__(self, code: str, path: str, message: str, got=None):
        super().__init__(message)
        self.issue = {"code": code, "severity": "error", "path": path, "message": message, "auto_fixable": False}
        if got is not None:
            self.issue["got"] = got


# ============================================================================================ pure helpers
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stage_storyboard", description=__doc__.split("\n\n")[0])
    ap.add_argument("--render-doc", required=True, help="Project-relative starforge.render/1 document")
    ap.add_argument("--panels", required=True, help="Project-relative panels.json ({panels: [{id, frame}]})")
    ap.add_argument("--out", help="New project-relative output directory under output/")
    ap.add_argument("--look", choices=LOOKS, default="clay", help="clay (tinted clay + outline) or texture")
    ap.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}", help="WxH panel size")
    ap.add_argument("--set", dest="set_path", help="Project-relative stage set JSON (overrides the doc/show)")
    ap.add_argument("--seed", type=int, default=None, help="Performance seed (default: doc seed or 0)")
    return ap


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in str(text).lower().split("x"))
    except ValueError:
        raise StoryboardInputError("E_BAD_ARGUMENT", "/size", "size must be WxH, e.g. 768x432", text) from None
    if not (64 <= w <= 1920 and 64 <= h <= 1080):
        raise StoryboardInputError("E_BAD_ARGUMENT", "/size", "size must be within 64x64..1920x1080", text)
    return w, h


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    elif argv and argv[0].endswith(".py"):
        argv = argv[1:]
    return build_parser().parse_args(argv)


def resolve_out(out: str | None, *, root: Path = ROOT, now: datetime | None = None) -> Path:
    """A NEW directory under ``output/`` (refuses an existing or escaping path)."""
    stamp = (now or datetime.now(timezone.utc)).strftime("storyboard-%Y%m%d-%H%M%S-%f")
    rel = out or f"{DEFAULT_OUT_ROOT}/{stamp}"
    p = Path(rel)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        first = p.relative_to(root.resolve()).parts[0]
    except (ValueError, IndexError):
        raise StoryboardInputError("E_PATH_OUTSIDE_STUDIO", "/out", "out must be under output/", out) from None
    if first != "output":
        raise StoryboardInputError("E_PATH_OUTSIDE_STUDIO", "/out", "out must be under output/", out)
    if p.exists():
        raise StoryboardInputError("E_OUTPUT_EXISTS", "/out", "Output already exists; choose a new directory", out)
    return p


def load_panels(path: str | Path, *, root: Path = ROOT) -> list[dict]:
    """``[{id, frame}]`` from a panels request file (ids unique, frames non-negative ints, sorted by frame)."""
    p = Path(path)
    p = p if p.is_absolute() else root / p
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoryboardInputError("E_FILE_NOT_FOUND", "/panels", f"panels file unreadable: {exc}", str(path)) from None
    items = doc.get("panels") if isinstance(doc, dict) else doc
    if not isinstance(items, list) or not items:
        raise StoryboardInputError("E_BAD_ARGUMENT", "/panels", "panels must be a non-empty list", None)
    if len(items) > MAX_PANELS:
        raise StoryboardInputError("E_BAD_ARGUMENT", "/panels", f"at most {MAX_PANELS} panels per run", len(items))
    out, seen = [], set()
    for i, it in enumerate(items):
        pid, f = (it or {}).get("id") if isinstance(it, dict) else None, (it or {}).get("frame") if isinstance(
            it, dict) else None
        if not isinstance(pid, str) or not pid or pid in seen or "/" in pid or "\\" in pid:
            raise StoryboardInputError("E_BAD_ARGUMENT", f"/panels/{i}/id", "panel ids must be unique plain names", pid)
        if isinstance(f, bool) or not isinstance(f, int) or f < 0:
            raise StoryboardInputError("E_BAD_ARGUMENT", f"/panels/{i}/frame", "frame must be a non-negative int", f)
        seen.add(pid)
        out.append({"id": pid, "frame": f})
    return sorted(out, key=lambda x: (x["frame"], x["id"]))


def stills_arg(panels: list[dict], fps: int) -> str:
    """Comma-separated exact frame times (the backend's ``round(t * fps)`` lands on each frame)."""
    return ",".join(f"{f / fps:.9f}".rstrip("0").rstrip(".") or "0" for f in sorted({p["frame"] for p in panels}))


def command(blender: Path | str, *, render_doc: str, panels: str, out: str, look: str = "clay",
            size: tuple[int, int] = DEFAULT_SIZE, set_path: str | None = None, seed: int | None = None) -> list[str]:
    """The Blender command line for this script."""
    cmd = [str(blender), "--factory-startup", "--background", "--disable-autoexec", "--python", str(SCRIPT), "--",
           "--render-doc", render_doc, "--panels", panels, "--out", out, "--look", look, "--size",
           f"{int(size[0])}x{int(size[1])}"]
    if set_path:
        cmd += ["--set", set_path]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    return cmd


def actor_tint(index: int) -> list[float]:
    pal = LOOK["actors"]
    return list(pal[index % len(pal)])


def failure_manifest(errors: list, warnings: list, *, passes: dict | None = None) -> dict:
    return {"schema": MANIFEST_SCHEMA, "ok": False, "status": "failed", "panels": [], "errors": errors,
            "warnings": warnings, "passes": passes or {}}


def write_manifest(out: Path, doc: dict) -> None:
    (out / "storyboard_render.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


# ============================================================================================ bpy
def apply_look(scene, st, look: str, size: tuple[int, int]) -> dict:
    """Workbench storyboard look: flat studio light, per-object tints (presenters / set / screens), cavity,
    outline, paper world; FXAA. Returns the tint table for the manifest."""
    import bpy
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except (TypeError, AttributeError):
        pass
    scene.display.render_aa = LOOK["aa"]
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE" if look == "texture" else "OBJECT"
    sh.show_object_outline = True
    sh.object_outline_color = LOOK["outline"]
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor, sh.cavity_valley_factor = LOOK["cavity_ridge"], LOOK["cavity_valley"]
    sh.curvature_ridge_factor, sh.curvature_valley_factor = LOOK["curvature_ridge"], LOOK["curvature_valley"]
    sh.show_shadows = False
    sh.show_specular_highlight = False
    sh.background_type = "WORLD"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Storyboard paper")
    scene.world.color = LOOK["paper"]
    tints = {}
    actor_objs = set()
    for i, a in enumerate(getattr(st, "actors", []) or []):
        col = actor_tint(i)
        tints[a.id] = col
        for m in a.meshes:
            m.color = (*col, 1.0)
            actor_objs.add(m.name)
    screens = set()
    for mat in (getattr(st, "screen_materials", {}) or {}).values():
        screens.add(mat.name)
    for o in scene.objects:
        if o.type != "MESH" and o.type not in ("CURVE", "FONT", "SURFACE", "META"):
            continue
        if o.name in actor_objs:
            continue
        mats = {s.material.name for s in getattr(o, "material_slots", []) if s.material is not None}
        col = LOOK["screen"] if mats & screens else LOOK["set"]
        o.color = (*col, 1.0)
    for o in scene.objects:          # the storyboard has no lights: Workbench lights from the studio matcap
        if o.type == "LIGHT":
            o.hide_render = True
    return tints


def panel_heads(st, sb, cam, rec: dict) -> list | None:
    """Every presenter's posed head box in this panel (fractions of the frame; the stage backend's own
    ``subjects_2d`` trace, ``starforge.broadcast.face_safe``), for the storyboard's graphics-over-face check.
    None when it cannot be traced (the storyboard then rebuilds boxes from the rest landmarks)."""
    import bpy
    try:
        scene = st.scene
        entry = {"matrix_world": rec["matrix_world"],
                 "projection_matrix": [float(v) for row in cam.calc_matrix_camera(
                     bpy.context.evaluated_depsgraph_get(), x=scene.render.resolution_x,
                     y=scene.render.resolution_y, scale_x=scene.render.pixel_aspect_x,
                     scale_y=scene.render.pixel_aspect_y) for v in row],
                 "resolution": [scene.render.resolution_x, scene.render.resolution_y]}
        fn = getattr(sb, "_frame_subjects_2d", None)
        return list(fn(st, entry)) if fn is not None else None
    except Exception as exc:          # QA data only: never fail a storyboard over it
        print(f"SF_STORYBOARD_HEADS_FAILED {rec.get('id')} {type(exc).__name__}: {exc}", flush=True)
        return None


def render_panels(st, panels: list[dict], out: Path, sb=None) -> list[dict]:
    import bpy
    if sb is None:
        from starforge.render import stage_blender as sb
    scene = st.scene
    scene.camera = st.camera
    done = []
    for p in panels:
        f = p["frame"]
        t0 = time.monotonic()
        scene.frame_set(f)
        entry = st.track[min(f, len(st.track) - 1)]
        scene.render.filepath = str(out / "panels" / f"{p['id']}.png")
        bpy.ops.render.render(write_still=True)
        spec = {k: v for k, v in (entry.get("spec") or {}).items() if k in (
            "position", "target", "lens_mm", "sensor_height_mm", "focus_distance", "fstop", "roll_deg")}
        spec = {k: ([round(float(c), 5) for c in v] if isinstance(v, (list, tuple)) else
                    (round(float(v), 5) if isinstance(v, (int, float)) else v)) for k, v in spec.items()}
        cam = scene.camera
        rec = {"id": p["id"], "frame": f, "time": round(f / st.fps, 6), "image": f"panels/{p['id']}.png",
               "camera_id": entry.get("camera_id"), "shot": entry.get("shot"),
               "subjects": list(entry.get("subjects") or []), "camera": spec,
               "matrix_world": [float(v) for row in cam.matrix_world for v in row],
               "lens_mm": float(cam.data.lens)}
        rec["subjects_2d"] = panel_heads(st, sb, cam, rec)
        rec["seconds"] = round(time.monotonic() - t0, 3)
        done.append(rec)
        print(f"SF_STORYBOARD_PANEL {p['id']} {f} {done[-1]['seconds']:.2f}s", flush=True)
    return done


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        out = resolve_out(args.out)
    except StoryboardInputError as exc:
        build_parser().error(str(exc))
    (out / "panels").mkdir(parents=True)
    warnings: list = []
    passes: dict = {}
    try:
        size = parse_size(args.size)
        panels = load_panels(args.panels)
        from starforge.render import stage_blender as sb
        doc = json.loads((ROOT / args.render_doc).read_text(encoding="utf-8")) if not Path(
            args.render_doc).is_absolute() else json.loads(Path(args.render_doc).read_text(encoding="utf-8"))
        fps = int(doc.get("fps", 24))
        sargs = argparse.Namespace(render_doc=args.render_doc, profile="preview", stills=stills_arg(panels, fps),
                                   frames=None, strict=False, out=args.out, fps=fps if fps in (24, 30) else 24,
                                   set_path=args.set_path, light_qa=False, seed=args.seed)
        st = sb.Stage(sargs, out)
        t_all = time.monotonic()
        sb.load_inputs(st)
        # the backend's own passes, in its order, minus look-dev and lighting (Workbench needs neither)
        for name in ("pass_environment", "pass_layout", "pass_animation", "pass_camera"):
            sb._timed(st, name, getattr(sb, name))
        passes.update(st.timings)
        t0 = time.monotonic()
        tints = apply_look(st.scene, st, args.look, size)
        passes["apply_look"] = round(time.monotonic() - t0, 3)
        t0 = time.monotonic()
        done = render_panels(st, panels, out, sb)
        passes["render_panels"] = round(time.monotonic() - t0, 3)
        warnings.extend(st.warnings)
        measure = {k: {kk: ([round(float(c), 5) for c in vv] if isinstance(vv, (list, tuple)) else vv)
                       for kk, vv in v.items()} for k, v in (getattr(st, "measure", {}) or {}).items()}
        manifest = {"schema": MANIFEST_SCHEMA, "ok": True, "status": "done", "render_doc": args.render_doc,
                    "look": args.look, "size": list(size), "fps": st.fps, "engine": "BLENDER_WORKBENCH",
                    "set": {"id": st.set_spec.get("id"), "path": Path(st.set_path).resolve().relative_to(
                        ROOT).as_posix()}, "marks": getattr(st, "mark_of", {}), "tints": tints, "measure": measure,
                    "panels": done, "passes": passes, "seconds": round(time.monotonic() - t_all, 3),
                    "seconds_per_panel": round(passes["render_panels"] / max(1, len(done)), 3),
                    "warnings": warnings, "errors": []}
        (out / "panels.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
        write_manifest(out, manifest)
        print("SF_STORYBOARD_OUTPUT " + str(out), flush=True)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        issue = getattr(exc, "issue", None)
        errors = getattr(exc, "issues", None) or [issue or {
            "code": "E_RENDER_FAILED", "severity": "error", "path": "", "message": f"{type(exc).__name__}: {exc}",
            "auto_fixable": False}]
        write_manifest(out, failure_manifest(errors, warnings, passes=passes))
        print("SF_RENDER_ERROR " + json.dumps(errors[0]), flush=True)
        return 2


if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)
