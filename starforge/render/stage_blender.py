"""Starforge Stage v2 Blender backend (``starforge/stage/CONTRACT.md``).

Run like the legacy studio renderer, with the same CLI and output contract::

    blender --factory-startup --background --disable-autoexec --python starforge/render/stage_blender.py --
            --render-doc <doc> --profile preview|final (--stills t1,t2 | --frames A-B) [--strict] --out <new dir>
            [--set <project-relative set json>] [--light-qa] [--seed N]

Outputs in ``--out`` (a new project-relative directory under ``output/``): ``frames/<global frame>.png``,
``report.json`` and ``render_manifest.json`` (``starforge.render_result/1``), ``cameras.json``,
``expression_trace.json`` and ``performance_trace.json`` (plus ``qa/`` with ``--light-qa``, and
``face_probe.json``: camera and head boxes of the unrendered frames of a lower third / title card that is on
screen in a rendered frame, so face-safe placement sees its whole time on screen). On failure both
manifests carry ``ok: false`` and Issue-shaped ``errors``, exactly like the legacy renderer.

The scene is assembled in production pass order (CONTRACT.md "Pass order"), each a named function whose
wall time lands in ``report.json`` ``passes``:

1. :func:`pass_environment`   set geometry, materials, emissive practicals, props (no light objects)
2. :func:`pass_layout`        actors on their marks, height-normalized, measured; look targets
3. :func:`pass_actor_lookdev` unlit/emission VRM materials -> lit shading; actors cast/receive shadows
4. :func:`pass_animation`     controller + visemes per frame, baked to keys; animated landmarks sampled
5. :func:`pass_camera`        camera track framed on the *animated* landmarks, baked to keys
6. :func:`pass_lighting`      one rig (no light linking) planned from the animated heads, the set and the
                              camera track; timed moods keyed per frame
7. :func:`pass_render`        render settings, colour management, compositor glare, frames + traces

Everything above ``main()`` is pure (stdlib) so argument parsing and set/show resolution are testable
without Blender; ``bpy`` is imported only inside the passes.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Blender runs this file by path
from starforge.project import ROOT  # noqa: E402

RESULT_SCHEMA = "starforge.render_result/1"
DEFAULT_OUT_ROOT = "output/.starforge/stage-dev"
IMAGE_EXT = (".png", ".jpg", ".jpeg")
SOURCE = "starforge.render.stage_blender"


# ============================================================================================ pure helpers
class StageInputError(ValueError):
    """An input problem reported as one Issue (``.issue``) or several (``.issues``)."""

    def __init__(self, code: str, path: str, message: str, got=None, issues: list | None = None):
        super().__init__(message)
        self.issue = {"code": code, "severity": "error", "path": path, "message": message, "auto_fixable": False}
        if got is not None:
            self.issue["got"] = got
        if issues:
            self.issues = issues


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stage_blender", description=__doc__.split("\n\n")[0])
    ap.add_argument("--render-doc", required=True, help="Project-relative starforge.render/1 document")
    ap.add_argument("--profile", choices=["preview", "final"], default="preview")
    ap.add_argument("--stills", help="Comma-separated program timestamps in seconds")
    ap.add_argument("--frames", help="Inclusive global frame range A-B")
    ap.add_argument("--strict", action="store_true", help="Refuse unimplemented gestures/shots/events")
    ap.add_argument("--out", help="New project-relative output directory under output/")
    ap.add_argument("--fps", type=int, default=24, help="Fallback only: the render doc's fps wins")
    ap.add_argument("--set", dest="set_path", help="Project-relative stage set JSON (overrides the doc/show)")
    ap.add_argument("--light-qa", action="store_true",
                    help="With --profile preview: render one actor with stage lights on/off (report qa.light_response)")
    ap.add_argument("--seed", type=int, default=None, help="Performance seed (default: doc seed or 0)")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the arguments after ``--`` (Blender passes its own before it)."""
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    elif argv and argv[0].endswith(".py"):
        argv = argv[1:]
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.stills and args.frames:
        ap.error("Use --frames or --stills, not both")
    if args.fps not in (24, 30):
        ap.error("Use 24 or 30 fps")
    return args


def resolve_out(out: str | None, *, root: Path = ROOT, now: datetime | None = None) -> Path:
    """The output directory: a NEW directory under ``output/`` (raises when it exists or escapes)."""
    from starforge.stage.inputs import StudioInputError, output_path
    stamp = (now or datetime.now(timezone.utc)).strftime("stage-%Y%m%d-%H%M%S-%f")
    try:
        path = output_path(root, out) if out else output_path(root, f"{DEFAULT_OUT_ROOT}/{stamp}")
    except StudioInputError as exc:
        raise StageInputError(exc.issue["code"], "/out", str(exc), out) from exc
    if path.exists():
        raise StageInputError("E_OUTPUT_EXISTS", "/out", "Output already exists; choose a new directory", out)
    return path


def frame_list(args, fps: int, total: int | None = None) -> list[int]:
    """Global frame indices to render (sorted, unique), like the legacy renderer (neither --stills nor
    --frames: every frame of the program, ``total`` frames)."""
    if args.frames:
        bounds = args.frames.split("-")
        if len(bounds) != 2 or not all(b.strip().isdigit() for b in bounds):
            raise StageInputError("E_BAD_ARGUMENT", "/frames", "Use --frames A-B with nonnegative global indices",
                                  args.frames)
        a, b = (int(x) for x in bounds)
        if b < a:
            raise StageInputError("E_BAD_ARGUMENT", "/frames", "Frame range is reversed", args.frames)
        return list(range(a, b + 1))
    if args.stills:
        try:
            times = [float(t) for t in args.stills.split(",") if t.strip()]
        except ValueError as exc:
            raise StageInputError("E_BAD_ARGUMENT", "/stills", "Still timestamps must be numbers", args.stills) from exc
        if not times or any(not math.isfinite(t) or t < 0 for t in times):
            raise StageInputError("E_BAD_ARGUMENT", "/stills", "Still timestamps must be finite and nonnegative",
                                  args.stills)
        return sorted({round(t * fps) for t in times})
    return list(range(int(total or 1)))


def show_of(doc: dict, doc_path: Path | None = None) -> str | None:
    """The show a render doc belongs to: ``doc.show``, else the plan job's scene next to the doc."""
    show = doc.get("show")
    if isinstance(show, str) and show:
        return show
    if doc_path is not None:
        for name in ("scene.json", "scene.resolved.json"):
            p = Path(doc_path).parent / name
            try:
                s = json.loads(p.read_text(encoding="utf-8")).get("show")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(s, str) and s:
                return s
    return None


def show_config(show_id: str | None, *, root: Path = ROOT) -> dict:
    if not show_id:
        return {}
    try:
        reg = json.loads((root / "shows" / "registry.json").read_text(encoding="utf-8"))["shows"]
        return json.loads((root / reg[show_id]["config"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _set_files(root: Path) -> list[Path]:
    return sorted((root / "shows").glob("*/stage/*.json"))


def resolve_set(set_arg: str | None, doc: dict, show_id: str | None, *, root: Path = ROOT,
                warnings: list | None = None) -> tuple[Path, str]:
    """``(set json path, source)``: ``--set`` > render doc ``stage.set`` (path, or a set id / file stem found
    under ``shows/*/stage/``) > the show's ``stage.set`` > the show's ``shows/<show>/stage/set.json``."""
    from starforge.stage.inputs import StudioInputError, project_path
    warnings = warnings if warnings is not None else []
    if set_arg:
        try:
            return project_path(root, set_arg, "/set"), "arg"
        except StudioInputError as exc:
            raise StageInputError(exc.issue["code"], "/set", str(exc), set_arg) from exc
    want = (doc.get("stage") or {}).get("set")
    if isinstance(want, str) and want:
        if want.endswith(".json") or "/" in want or "\\" in want:
            try:
                return project_path(root, want, "/stage/set"), "doc"
            except StudioInputError as exc:
                raise StageInputError(exc.issue["code"], "/stage/set", str(exc), want) from exc
        for p in _set_files(root):
            try:
                sid = json.loads(p.read_text(encoding="utf-8")).get("id")
            except (OSError, ValueError, AttributeError):
                sid = None
            if want in (sid, p.stem) and (sid or p.stem != "set"):
                return p, "doc"
        warnings.append({"code": "W_STAGE_SET_FALLBACK", "severity": "warning", "path": "/stage/set",
                         "message": f"Stage set {want!r} is not a set id under shows/*/stage/; using the show's "
                                    "default set.", "got": want, "auto_fixable": False})
    cfg = show_config(show_id, root=root)
    stage = cfg.get("stage") if isinstance(cfg.get("stage"), dict) else {}
    if isinstance(stage.get("set"), str):
        p = root / stage["set"]
        if p.is_file():
            return p.resolve(), "show"
    if show_id and (root / "shows" / show_id / "stage" / "set.json").is_file():
        return (root / "shows" / show_id / "stage" / "set.json").resolve(), "show"
    raise StageInputError("E_UNKNOWN_SET", "/stage/set", "No stage set: pass --set, give the render doc stage.set, "
                          "or give the show a stage.set (shows/<show>/stage/set.json).", want)


def assign_marks(cast: list[dict], marks: dict) -> dict:
    """``{actor id: mark name}``. A cast entry's ``mark`` naming a set mark wins; the rest take the free
    marks nearest their legacy x position (so the left-to-right order of the cast is kept)."""
    if not marks:
        raise StageInputError("E_SET_NO_MARKS", "/marks", "The stage set has no presenter marks.")
    out, used = {}, set()
    for c in cast:
        m = c.get("mark")
        if isinstance(m, str) and m in marks and m not in used:
            out[c["id"]] = m
            used.add(m)
    for c in cast:
        if c["id"] in out:
            continue
        free = [m for m in marks if m not in used]
        if not free:
            raise StageInputError("E_STAGE_NO_MARK", "/stage/cast", f"The set has {len(marks)} marks for "
                                  f"{len(cast)} actors.", c["id"])
        x = float((c.get("position") or [0, 0, 0])[0])
        best = min(free, key=lambda m: (abs(float(marks[m]["position"][0]) - x), m))
        out[c["id"]] = best
        used.add(best)
    return out


def mood_cues(lighting: dict) -> list[dict]:
    """Render-doc ``lighting.moods`` (``{time, preset, transition?, intensity?}``) -> light_rig cues."""
    out = []
    for m in (lighting or {}).get("moods") or []:
        if not isinstance(m, dict) or not m.get("preset"):
            continue
        cue = {"time": float(m.get("time", 0.0) or 0.0), "preset": m["preset"]}
        tr = m.get("transition", m.get("blend_s"))
        if isinstance(tr, (int, float)) and not isinstance(tr, bool):
            cue["blend_s"] = float(tr)
        out.append(cue)
    return out


def preflight(doc: dict, actor_ids: set, *, strict: bool, props: set = frozenset(),
              screens: set = frozenset(), preset_names: set | None = None) -> list[dict]:
    """The stage backend's own pure preflight: what this renderer can and cannot play."""
    from starforge.stage.controller import implemented_gestures, load_gesture_library
    from starforge.stage import framing, moves
    out = []

    def issue(code, path, message, got=None, severity="error"):
        i = {"code": code, "severity": severity, "path": path, "message": message, "auto_fixable": False}
        if got is not None:
            i["got"] = got
        out.append(i)

    def unsupported(path, message, got):
        issue("E_BACKEND_UNSUPPORTED" if strict else "W_BACKEND_UNSUPPORTED", path, message, got,
              "error" if strict else "warning")

    actors = {str(a).lower() for a in actor_ids}
    gestures = implemented_gestures(load_gesture_library())
    for i, line in enumerate(doc.get("lines") or []):
        if str(line.get("speaker", "")).lower() not in actors:
            issue("E_UNKNOWN_SPEAKER", f"/lines/{i}/speaker", "Speaker is not in the cast.", line.get("speaker"))
        g = line.get("gesture")
        if g and g not in gestures:
            unsupported(f"/lines/{i}/gesture", "Gesture is not in the stage gesture library.", g)
    for i, cue in enumerate(doc.get("performance") or []):
        if str(cue.get("actor", "")).lower() not in actors:
            issue("E_UNKNOWN_ACTOR", f"/performance/{i}/actor", "Performance actor is not in the cast.",
                  cue.get("actor"))
        g = cue.get("gesture") or "idle"
        if g not in gestures:
            unsupported(f"/performance/{i}/gesture", "Gesture is not in the stage gesture library.", g)
    lighting = doc.get("lighting") or {}
    names = preset_names if preset_names is not None else set()
    for ptr, name in [("/lighting/preset", lighting.get("preset"))] + \
            [(f"/lighting/moods/{i}/preset", m.get("preset")) for i, m in enumerate(lighting.get("moods") or [])
             if isinstance(m, dict)]:
        if name and names and name not in names:
            issue("E_UNKNOWN_LIGHTING_PRESET", ptr, "Unknown stage light preset.", name)
    if lighting.get("rig"):
        unsupported("/lighting/rig", "Custom light rigs are not implemented; the stage plans its own rig.",
                    lighting["rig"])
    known_subjects = {a: {"eye": [0, 0, 1.6]} for a in actors}
    known_subjects.update({p: {"center": [0, 0, 1], "size": 0.4} for p in set(props) | set(screens)})
    grammar = framing.load_grammar()
    for i, e in enumerate(doc.get("events") or []):
        kind = e.get("type")
        if kind == "camera":
            r = moves.resolve_shot({**e, "shot": e.get("shot"), "camera": e.get("camera")}, known_subjects, grammar)
            if not r["resolved"]:
                unsupported(f"/events/{i}/shot", f"Camera shot cannot be framed on this stage ({r['reason']}); "
                            "it falls back to ext_wide.", e.get("camera") or e.get("shot"))
        elif kind == "fan":
            if fan_setting(e.get("setting", e.get("value"))) is None:
                unsupported(f"/events/{i}/setting", "Fan setting is not one of the dial positions (off, 1, 2, 3).",
                            e.get("setting"))
            else:
                issue("W_STAGE_PROP_STATIC", f"/events/{i}/type", "Fan events spin the rotor up/down and turn the "
                      "dial pointer; the dial's lit label stays on its initial setting.", kind, "warning")
        else:
            unsupported(f"/events/{i}/type", "Event type is not implemented by the stage renderer.", kind)
    from starforge.stage import motion
    for i, cue in enumerate(doc.get("motion_cues") or []):
        ref = cue.get("clip")
        try:
            motion.load_clip(motion.clip_path(ref)) if ref else motion.load_pose(cue["pose"])
        except (OSError, KeyError, ValueError, AssertionError, StopIteration) as exc:
            issue("E_MOTION_UNREADABLE", f"/motion_cues/{i}/{'clip' if ref else 'pose'}",
                  f"Motion does not load: {type(exc).__name__}: {exc}", ref or cue.get("pose"), "error")
    return out


def preflight_doc(doc: dict, *, strict: bool, show: str | None = None, set_path: str | None = None,
                  doc_path: Path | None = None) -> list[dict]:
    """The full pure preflight the backend runs before Blender starts (set resolution, props, screens,
    light presets, cast ids): what ``api.render_preview`` checks for ``backend='stage'``."""
    from starforge.stage import light_rig, set_spec
    warnings: list = []
    try:
        path, _ = resolve_set(set_path, doc, show or show_of(doc, doc_path), warnings=warnings)
        spec, placed = _spec_with_props(path, doc)
    except StageInputError as exc:
        return warnings + [exc.issue]
    except set_spec.SetSpecError as exc:
        found = [dict(i) for i in getattr(exc, "issues", []) or []]
        return warnings + (found or [{"code": "E_SET_SCHEMA", "severity": "error", "path": "/stage/set",
                                      "message": str(exc), "auto_fixable": False}])
    anchors = set_spec.set_anchors(spec)
    ids = {str(c.get("id")).lower() for c in (doc.get("stage") or {}).get("cast") or [] if isinstance(c, dict)}
    screens = set(anchors.get("screens") or {}) | ({"photo"} if anchors.get("screens") else set())
    _, feed_issues = replay_feeds(doc, set(anchors.get("screens") or {}))
    return warnings + feed_issues + preflight(doc, ids, strict=strict, props=set(placed), screens=screens,
                                              preset_names=set(light_rig.list_presets()))


def replay_feeds(doc: dict, screens: set, *, root: Path = ROOT) -> tuple[list, list]:
    """``overlays.replay`` frame bundles (``starforge.replay_frames/1``) validated against the set's screens:
    ``(feeds, issues)`` (see ``starforge.stage.replay_feed``)."""
    from starforge.stage import replay_feed
    feeds, issues = replay_feed.load_feeds(doc, root=root, screens=screens)
    for i in issues:
        i["source"] = SOURCE
    return feeds, issues


def failure_manifest(fps, resolution, warnings, errors) -> dict:
    return dict(schema=RESULT_SCHEMA, ok=False, frames_dir="frames", frame_range=[], fps=fps, width=resolution[0],
                height=resolution[1], blend=None, cameras=None, expression_trace=None, warnings=warnings,
                errors=errors, status="failed", renderer="stage")


def read_wav(path: Path, mono: bool = True):
    import numpy as np
    raw = path.read_bytes()
    p, fmt, data = 12, None, None
    while p + 8 <= len(raw):
        size = struct.unpack_from("<I", raw, p + 4)[0]
        chunk = raw[p + 8:p + 8 + size]
        if raw[p:p + 4] == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", chunk)
        elif raw[p:p + 4] == b"data":
            data = chunk
        p += 8 + size + size % 2
    enc, ch, sr, _, _, bits = fmt
    if enc == 3 and bits == 32:
        a = np.frombuffer(data, dtype="<f4")
    elif enc == 1 and bits == 16:
        a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    else:
        raise ValueError("Unsupported WAV format")
    a = a.reshape(-1, ch)
    return (a.mean(axis=1) if mono else a), sr


def _span(e: dict) -> tuple[float, float]:
    t0 = e.get("time", e.get("from", e.get("start", 0.0)))
    t1 = e.get("until", e.get("to", e.get("end")))
    t0 = float(t0) if isinstance(t0, (int, float)) else 0.0
    t1 = float(t1) if isinstance(t1, (int, float)) else t0 + float(e.get("duration", 4.0) or 4.0)
    return t0, t1


def screen_media(doc: dict, *, root: Path = ROOT) -> list[dict]:
    """Image cutaways (b-roll / replay programs that point at an image) for the set's primary screen."""
    out = []
    ov = doc.get("overlays") or {}
    for kind in ("replay", "broll"):
        for e in ov.get(kind) or []:
            if not isinstance(e, dict):
                continue
            path = e.get("path") or (e.get("program") if isinstance(e.get("program"), str) else None)
            if isinstance(e.get("program"), dict):
                path = e["program"].get("image") or e["program"].get("still")
            if not isinstance(path, str) or not path.lower().endswith(IMAGE_EXT):
                continue
            if not (root / path).is_file():
                continue
            t0, t1 = _span(e)
            out.append({"kind": kind, "path": path, "time": t0, "until": t1})
    return sorted(out, key=lambda m: m["time"])


# ============================================================================================ Blender passes
class Stage:
    """Mutable state handed from pass to pass."""

    def __init__(self, args, out: Path):
        self.args, self.out = args, out
        self.warnings: list[dict] = []
        self.timings: dict[str, float] = {}
        self.fps = 24
        self.resolution = (640, 360)
        self.doc: dict = {}


def _warn(st: Stage, code: str, path: str, message: str, **extra) -> None:
    w = {"code": code, "severity": "warning", "path": path, "message": message, "auto_fixable": False, **extra}
    if w not in st.warnings:
        st.warnings.append(w)


def _timed(st: Stage, name: str, fn) -> None:
    t0 = time.monotonic()
    fn(st)
    st.timings[name] = round(time.monotonic() - t0, 3)
    print(f"SF_STAGE_PASS {name} {st.timings[name]:.2f}s", flush=True)


def load_inputs(st: Stage) -> None:
    """Read the doc, resolve cast, set and frames; run the stage preflight (no bpy objects yet)."""
    from starforge.stage.inputs import StudioInputError, load_cast, project_path
    from starforge.lipsync.playback import load_visemes
    from starforge.stage import light_rig, set_spec
    args = st.args
    doc_path = project_path(ROOT, args.render_doc, "/render_doc")
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    if doc.get("schema") != "starforge.render/1":
        raise StudioInputError("E_UNKNOWN_SCHEMA", "/schema", "Expected starforge.render/1")
    st.doc, st.doc_path = doc, doc_path
    st.fps = int(doc.get("fps", args.fps))
    st.resolution = (int(doc.get("width", 640)), int(doc.get("height", 360)))
    st.duration = float(doc.get("duration") or 0)
    if st.fps not in (24, 30) or any(v <= 0 for v in st.resolution):
        raise StudioInputError("E_BAD_ARGUMENT", "/fps", "Invalid frame rate or dimensions")
    if not math.isfinite(st.duration) or st.duration <= 0:
        raise StudioInputError("E_BAD_ARGUMENT", "/duration", "Duration must be finite and positive")
    st.nframes = max(1, int(round(st.duration * st.fps)))
    st.frames = frame_list(args, st.fps, st.nframes)
    st.quality = args.profile
    st.show = show_of(doc, doc_path)
    set_path, st.set_source = resolve_set(args.set_path, doc, st.show, warnings=st.warnings)
    st.set_spec, st.props = _spec_with_props(set_path, doc)
    st.set_path = set_path
    st.anchors = set_spec.set_anchors(st.set_spec)
    cast_entries = (doc.get("stage") or {}).get("cast")
    if not cast_entries:
        raise StudioInputError("E_BAD_ARGUMENT", "/stage/cast", "The render doc has no stage.cast.")
    st.cast = load_cast(ROOT, cast_entries, {m: list(v["position"]) for m, v in (st.anchors.get("marks") or {}).items()})
    for ci, spec in enumerate(st.cast):
        for message in spec["metadata"]["warnings"]:
            _warn(st, "W_VRM_VALIDATION", f"/stage/cast/{ci}/vrm", message)
    st.actor_ids = [c["id"].lower() for c in st.cast]
    lighting = doc.get("lighting") or {}
    st.preset = lighting.get("preset") or st.set_spec.get("lighting_preset") or "broadcast_neutral"
    st.moods = mood_cues(lighting)
    issues = preflight(doc, set(st.actor_ids), strict=args.strict, props=set(st.props),
                       screens=set(st.anchors.get("screens") or {}) | ({"photo"} if st.anchors.get("screens") else set()),
                       preset_names=set(light_rig.list_presets()))
    st.warnings.extend(i for i in issues if i["severity"] != "error")
    errors = [i for i in issues if i["severity"] == "error"]
    if errors:
        raise StageInputError("E_BAD_ARGUMENT", "", "Renderer preflight failed", issues=errors)
    # dialogue audio (RMS fallback) and visemes, like the legacy renderer
    st.lines = []
    for i, line in enumerate(doc.get("lines") or []):
        if not math.isfinite(line["start"]) or line["start"] < 0 or not 0 < line["duration"] <= 600:
            raise StudioInputError("E_BAD_ARGUMENT", f"/lines/{i}", "Invalid line timing")
        ln = dict(line)
        ap = line.get("audio", line.get("audio_path"))
        if ap:
            path = project_path(ROOT, ap, f"/lines/{i}/audio_path")
            ln["_audio"], ln["_sr"] = read_wav(path)
            if line.get("visemes"):
                ln["_visemes"] = load_visemes(ROOT, line["visemes"], audio_path=path, text=line.get("text", ""),
                                              line_id=line.get("id"), pointer=f"/lines/{i}/visemes",
                                              warnings=st.warnings)
        st.lines.append(ln)
    st.media = screen_media(doc)
    st.feeds, feed_issues = replay_feeds(doc, set(st.anchors.get("screens") or {}))
    st.warnings.extend(i for i in feed_issues if i["severity"] != "error")
    feed_errors = [i for i in feed_issues if i["severity"] == "error"]
    if feed_errors:
        raise StageInputError(feed_errors[0]["code"], feed_errors[0]["path"], "Replay overlay preflight failed",
                              issues=feed_errors)
    if st.feeds:
        from starforge.stage import replay_feed
        shown = replay_feed.shown_frames(st.feeds, [(f["screen"], fr / st.fps) for fr in st.frames
                                                    for f in st.feeds])
        for f in st.feeds:
            for w in replay_feed.verify_frames(f, shown.get(f["entry"], ())):
                _warn(st, w["code"], w["path"], w["message"], got=w.get("got"))


def _desk_y(x: float, desk: dict, y: float) -> float:
    """The desk-top mid line at ``x`` for a curved desk (``desk.arc``), else ``y``."""
    arc = desk.get("arc") if isinstance(desk, dict) else None
    if not arc:
        return y
    cx, cy = float(arc["center"][0]), float(arc["center"][1])
    r = 0.5 * (float(arc["radius_front"]) + float(arc["radius_back"]))
    dx = x - cx
    if abs(dx) >= r:
        return y
    return cy - math.sqrt(r * r - dx * dx) if arc.get("concave_toward_camera", True) else cy + math.sqrt(r * r - dx * dx)


def prop_position(anchor, marks_x: list, desk: dict | None = None) -> tuple[float, float, float]:
    """Where a doc prop stands: the set's prop anchor, moved sideways to the gap between the two nearest
    presenter marks when it would stand right in front of a presenter (< 0.45 m in x), following a curved
    desk's arc."""
    x, y, z = (float(v) for v in anchor)
    if len(marks_x) > 1 and any(abs(x - mx) < 0.45 for mx in marks_x):
        mids = [(a + b) / 2 for a, b in zip(marks_x, marks_x[1:])]
        nx = min(mids, key=lambda m: (abs(m - x), m))
        y = _desk_y(nx, desk or {}, y)
        x = nx
    return x, y, z


def set_top(spec: dict, marks: dict) -> float | None:
    """Top (z) of the backdrop dressing behind the presenters - LED wall, header, signage - within the
    presenters' width + 3 m, so an establishing wide can keep the show's sign in frame."""
    xs = [float(m["position"][0]) for m in marks.values()] or [0.0]
    ys = [float(m["position"][1]) for m in marks.values()] or [0.0]
    x0, x1, ymax = min(xs) - 3.0, max(xs) + 3.0, max(ys) + 0.5
    top = None
    for m in spec.get("modules") or []:
        if not m.get("visible", True) or m["type"] not in ("signage", "led_wall", "back_wall", "logo_plane"):
            continue
        x, y, z = (float(v) for v in m["position"])
        if not (x0 <= x <= x1 and y <= ymax):
            continue
        size = m["params"].get("size")
        if m["type"] == "signage":
            t = z + 0.6 * float(size or 0.3)
        elif isinstance(size, (list, tuple)) and len(size) >= 2:
            t = z + float(size[1])
        else:
            continue
        top = t if top is None else max(top, t)
    return top


def wide_overrides(spec: dict, marks: dict, head_top: float) -> dict | None:
    """Framing overrides for ``ext_wide`` on a set: floor at the bottom of frame, the backdrop's sign/header
    inside the top (instead of the generic 'head to toe' wide that crops the set)."""
    top = set_top(spec, marks)
    if top is None or top <= head_top + 0.2:
        return None
    a = top + 0.25
    frac = 0.97
    hr = min(0.62, max(0.12, (a - head_top) / (a / frac)))
    return {"headroom": round(hr, 4), "headroom_max": round(hr + 0.05, 4), "headroom_min": 0.12,
            "bottom": "floor", "bottom_frac": frac, "weights": {"headroom": 2.0, "eye": 0.0, "bottom": 2.0}}


def desk_for_mark(desk: dict | None, mark: dict, *, max_distance: float = 0.9) -> dict | None:
    """The desk a presenter stands at: ``{top_z, near_dist, back_y}`` in the mark's frame (``near_dist`` =
    metres from the mark, along its facing, to the desk's near/back edge, following a curved desk's arc),
    or None when there is no desk within ``max_distance`` in front of the mark."""
    if not desk:
        return None
    x0, y0 = float(mark["position"][0]), float(mark["position"][1])
    f = math.radians(float(mark.get("facing_deg", 0.0)))
    fx, fy = -math.sin(f), math.cos(f)
    arc = desk.get("arc")

    def back_y(x):
        if arc:
            cx, cy, rb = float(arc["center"][0]), float(arc["center"][1]), float(arc["radius_back"])
            dx = x - cx
            if abs(dx) >= rb:
                return None
            s = math.sqrt(rb * rb - dx * dx)
            return cy - s if arc.get("concave_toward_camera", True) else cy + s
        return float(desk["back_y"])

    d = None
    for k in range(1, 401):                      # march along the facing until we cross the back edge
        t = k * 0.005
        by = back_y(x0 + fx * t)
        if by is not None and y0 + fy * t >= by:
            d = t
            break
    if d is None or d > max_distance:
        return None
    return {"top_z": float(desk["top_z"]), "near_dist": round(d, 4), "back_y": round(y0 + fy * d, 4)}


def desk_fit_shift(hip_z: float, top_z: float, fit: dict) -> float:
    """Vertical shift (m) that puts a desk top ``belt_above_hip_m`` above the hip joint - a trench for long
    legs (negative), an apple box for short ones (positive) - capped by ``max_lower_m``/``max_raise_m``."""
    want = float(top_z) - float(fit.get("belt_above_hip_m", 0.1)) - float(hip_z)
    return max(-float(fit.get("max_lower_m", 0.24)), min(float(fit.get("max_raise_m", 0.1)), want))


def level_lifts(head_tops: dict, tolerance: float, max_raise: float) -> dict:
    """``{actor id: lift (m)}``: an apple box for every presenter whose head top sits more than
    ``tolerance`` under the median head top of the presenters at the desk (up to ``max_raise``)."""
    if len(head_tops) < 2:
        return {}
    vals = sorted(head_tops.values())
    n = len(vals)
    med = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return {k: round(min(max_raise, med - tolerance - z), 4) for k, z in head_tops.items() if z < med - tolerance}


def cast_landmarks(set_path, *, root: Path = ROOT) -> dict:
    """Per-avatar landmark corrections shipped next to a set (``cast_landmarks.json``:
    ``{"actors": {actor id or presenter: {"eye_dz_m": f}}}``), e.g. when a stylized blink morph moves the
    brows with the lids and puts the measured eye line above the painted eyes."""
    p = Path(set_path).parent / "cast_landmarks.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    acts = doc.get("actors") if isinstance(doc, dict) else None
    return {str(k).lower(): v for k, v in (acts or {}).items() if isinstance(v, dict)}


def expression_fallback(weights: dict, groups, rules: dict) -> dict:
    """Map controller expressions onto what an avatar actually has: the expression itself, else its
    ``fallbacks`` (e.g. joy -> fun -> happy), else - for a positive mood - a light smile-shaped viseme
    (``smile_fallback``, which speech visemes override)."""
    have = {str(g).lower(): g for g in groups or ()}
    ex = rules.get("expressions") or {}
    fb = ex.get("fallbacks") or {}
    smile = ex.get("smile_fallback") or {}
    out: dict = {}
    for k, v in (weights or {}).items():
        if str(k).lower() in have:
            name = have[str(k).lower()]
            out[name] = max(out.get(name, 0.0), float(v))
            continue
        alt = next((have[a.lower()] for a in fb.get(k, []) if a.lower() in have), None)
        if alt is not None:
            out[alt] = max(out.get(alt, 0.0), float(v))
        elif k in (smile.get("moods") or []) and str(smile.get("viseme", "")).lower() in have:
            vis = have[str(smile["viseme"]).lower()]
            out[vis] = max(out.get(vis, 0.0), float(v) * float(smile.get("weight", 0.3)) / max(
                float(ex.get("weight", 0.55)), 1e-6))
    return out


FAN_SPEEDS_RPS = (0.0, 0.9, 1.5, 2.1)     # visual rotor speeds per dial setting (rev/s, alias-safe at 24 fps)
FAN_TAU_S = (0.6, 2.4)                    # spin-up / coast-down time constants


def fan_setting(value, labels=("OFF", "1", "2", "3")) -> int | None:
    """Dial index of a fan event ``setting`` ('off', '1', 2, 'three'...)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        i = int(value)
        return i if 0 <= i < len(labels) else None
    v = str(value or "").strip().lower()
    words = {"off": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "low": 1, "medium": 2, "high": 3, "max": 3}
    for i, lab in enumerate(labels):
        if v == str(lab).lower():
            return i
    return words.get(v)


def fan_schedule(events: list, initial: int) -> list[tuple[float, int]]:
    """``[(time, setting)]`` from render-doc ``fan`` events (sorted), starting at ``initial`` at t=0."""
    out = [(0.0, int(initial))]
    for e in sorted((e for e in events or () if isinstance(e, dict) and e.get("type") == "fan"),
                    key=lambda e: float(e.get("time", 0.0) or 0.0)):
        s = fan_setting(e.get("setting", e.get("value")))
        if s is not None:
            out.append((max(0.0, float(e.get("time", 0.0) or 0.0)), s))
    return out


def fan_rotor_state(schedule: list[tuple[float, int]], t: float, speeds=FAN_SPEEDS_RPS, tau=FAN_TAU_S):
    """``(angle_rad, speed_rps, setting)`` of the rotor at ``t``: first-order spin-up/coast-down toward each
    setting's speed, integrated exactly per segment (a pure function of t)."""
    ang, w, t0 = 0.0, float(speeds[schedule[0][1]]), 0.0      # already at speed when the show starts
    setting = schedule[0][1]
    for i, (ts, s) in enumerate(schedule):
        t_end = min(t, schedule[i + 1][0]) if i + 1 < len(schedule) else t
        if t_end <= ts:
            if ts > t:
                break
            setting = s
            continue
        target = float(speeds[min(max(s, 0), len(speeds) - 1)])
        k = tau[0] if target > w else tau[1]
        dt = t_end - max(ts, t0)
        e = math.exp(-dt / k)
        ang += 2 * math.pi * (target * dt + (w - target) * k * (1 - e))
        w = target + (w - target) * e
        t0 = t_end
        setting = s
    return ang, w, setting


def _spec_with_props(set_path: Path, doc: dict) -> tuple[dict, dict]:
    """Load the set and add the render doc's stage props as set modules at the set's prop anchors.
    Returns ``(normalized set, placed)`` where ``placed`` maps insert subjects (``fan``, ``dial``, other
    prop ids) to ``{center, size, normal}`` and ``fan_look`` to the fan's look-at point."""
    from starforge.stage import set_spec
    raw = json.loads(Path(set_path).read_text(encoding="utf-8"))
    base = set_spec.load_set(raw, root=ROOT)
    anchors = set_spec.set_anchors(base)
    prop_anchors = anchors.get("props") or {}
    props = [p for p in (doc.get("stage") or {}).get("props") or [] if isinstance(p, dict) and p.get("id")]
    placed: dict = {}
    if not props or not prop_anchors:
        return base, placed
    mats = {}
    for m in raw.get("modules", []):
        if m.get("type") == "set_dressing" and isinstance(m.get("materials"), dict) and \
                m.get("kind") in ("shelf", "fan", "wall_fan"):
            mats = {k: v for k, v in m["materials"].items() if k in ("body", "blade", "accent", "metal")}
            break
    names = list(prop_anchors)
    marks_x = sorted(float(m["position"][0]) for m in anchors["marks"].values())
    desk = anchors.get("desk") or {}
    raw = dict(raw)
    raw["modules"] = list(raw["modules"])
    for i, p in enumerate(props):
        pid = str(p["id"])
        an = prop_anchors.get(pid) or prop_anchors[names[i % len(names)]]
        x, y, z = prop_position(an["position"], marks_x, desk)
        if pid.lower() == "fan":
            H = float(p.get("size", 0.55))
            room_r = min([mx - x for mx in marks_x if mx > x] or [9.0])
            room_l = min([x - mx for mx in marks_x if mx < x] or [9.0])
            side = 1.0 if room_r >= room_l else -1.0
            # the dial sits in front of the fan base, a little to one side (not out toward the next
            # presenter, where it poked into that presenter's close-up)
            dx = x + side * 0.14
            dy = _desk_y(dx, desk, y) + 0.25
            raw["modules"].append({"type": "set_dressing", "id": "prop_fan", "position": [x, y, z],
                                   "kind": "fan", "fan_size": H, "size": [H, H * 0.5, H], "spin_deg": 20.0,
                                   **({"materials": mats} if mats else {})})
            raw["modules"].append({"type": "set_dressing", "id": "prop_fan_dial", "position": [dx, dy, z],
                                   "kind": "dial", "size": [0.26, 0.16, 0.2], "labels": ["OFF", "1", "2", "3"],
                                   "setting": 1,
                                   **({"materials": {k: v for k, v in mats.items() if k in ("body", "accent", "metal")}}
                                      if mats else {})})
            # the fan model spans z 0..0.95 H (cage top) and about 0.66 H wide
            placed["fan"] = {"center": [x, y + 0.03, z + 0.48 * H], "size": [0.8 * H, 1.02 * H],
                             "normal": [0.0, 1.0, 0.0]}
            placed["dial"] = {"center": [dx, dy + 0.06, z + 0.11], "size": [0.36, 0.2], "normal": [0.0, 1.0, 0.0]}
            placed["fan_look"] = [x, y, z + 0.34 * H]
        else:
            placed[pid] = {"center": [x, y, z + 0.15], "size": [0.4, 0.3], "normal": [0, 1, 0]}
    return set_spec.load_set(raw, root=ROOT), placed


def pass_environment(st: Stage) -> None:
    """1. Set geometry, procedural materials, emissive practicals and props. No light objects."""
    import bpy
    from starforge.stage import bpy_set
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Starforge stage"
    st.scene = scene
    built = bpy_set.build_set(scene, st.set_spec, ROOT, quality=st.quality)
    st.built = built
    for w in built.get("warnings") or []:
        _warn(st, "W_STAGE_SET_BUILD", "/stage/set", str(w))
    st.screen_materials = built.get("screen_materials") or {}
    st.primary_screen = next((n for n, s in st.anchors["screens"].items() if s.get("primary")),
                             next(iter(st.anchors["screens"]), None))
    # animatable desk props (fan rotor, dial pointer) and the set's emissive materials (dimmed by moods)
    objs = list((built.get("collection").all_objects if built.get("collection") is not None else []))
    st.rotor = next((o for o in objs if o.get("stage_rotor") and o.name.startswith("prop_fan.")), None)
    st.dial_pointer = next((o for o in objs if o.get("stage_dial_angles") and o.name.startswith("prop_fan_dial.")),
                           None)
    screen_mats = set(st.screen_materials.values())
    st.set_emission = []
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if mat is None or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            for n in mat.node_tree.nodes:
                if n.bl_idname == "ShaderNodeBsdfPrincipled" and n.inputs["Emission Strength"].default_value > 0:
                    st.set_emission.append({"mat": mat, "node": n.name,
                                            "kind": "screens" if mat in screen_mats else "practicals",
                                            "base": float(n.inputs["Emission Strength"].default_value)})
    st.screen_default = {}
    for name, mat in st.screen_materials.items():
        nodes = mat.node_tree.nodes
        tex, use = nodes.get("ScreenImage"), nodes.get("ScreenImageMix")
        mapping = nodes.get("ScreenMapping")
        st.screen_default[name] = (tex.image if tex else None, use.outputs[0].default_value if use else 0.0,
                                   tuple(mapping.inputs["Scale"].default_value) if mapping else None,
                                   tuple(mapping.inputs["Location"].default_value) if mapping else None)


def pass_layout(st: Stage) -> None:
    """2. Actors on marks (height-normalized), measured; skeletons and look targets registered."""
    import bpy
    from starforge.stage.bpy_actor import load_actor
    scene = st.scene
    marks = st.anchors["marks"]
    st.mark_of = {k.lower(): v for k, v in assign_marks(st.cast, marks).items()}
    coll = bpy.data.collections.new("Stage actors")
    scene.collection.children.link(coll)
    st.actors = []
    for c in st.cast:
        mark = dict(marks[st.mark_of[c["id"]]])
        sa = load_actor(scene, c, mark, collection=coll)
        sa.id = c["id"].lower()
        st.actors.append(sa)
    bpy.context.view_layer.update()
    # standing at a desk: desk stance (hands on the top) and a trench / apple box so the desk top cuts
    # every presenter at the belt line whatever their leg length (the desk front hides the feet)
    from starforge.stage.controller import load_rules
    fit = load_rules().get("desk_fit") or {}
    st.desk_of, st.layout_shift = {}, {}
    desk = st.anchors.get("desk")
    for a in st.actors:
        mark = marks[st.mark_of[a.id]]
        info = desk_for_mark(desk, mark, max_distance=float(fit.get("max_mark_distance_m", 0.9))) \
            if desk and mark.get("seat", "stand") in ("stand", "desk") else None
        if info is None:
            continue
        st.desk_of[a.id] = info
        hip = a.world_bone_head("hips").z if "hips" in a.bones else None
        if hip is None or not fit:
            continue
        dz = desk_fit_shift(hip, info["top_z"], fit)
        if abs(dz) > 0.005:
            a.position.z += dz
            a.root.location.z += dz
            st.layout_shift[a.id] = round(dz, 4)
    bpy.context.view_layer.update()
    # presenters at one desk read level: an apple box lifts anyone whose head top sits more than
    # level_head_tolerance_m under the others' median (a short-torso / small-head avatar cut at the belt
    # otherwise looks sunk into the desk), within max_raise_m of extra lift
    at_desk = [a for a in st.actors if a.id in st.desk_of]
    if fit and len(at_desk) >= 2 and fit.get("level_head_tolerance_m") is not None:
        tops = {a.id: a.measure()["head_top"][2] for a in at_desk}
        lift = level_lifts(tops, float(fit["level_head_tolerance_m"]), float(fit.get("level_max_raise_m", 0.15)))
        for a in at_desk:
            dz = lift.get(a.id, 0.0)
            if dz > 0.005:
                a.position.z += dz
                a.root.location.z += dz
                st.layout_shift[a.id] = round(st.layout_shift.get(a.id, 0.0) + dz, 4)
                st.desk_of[a.id]["level_lift_m"] = round(dz, 4)
        bpy.context.view_layer.update()
    st.measure = {a.id: a.measure() for a in st.actors}
    _apply_landmark_overrides(st)
    st.head_rest = {a.id: (a.rig.matrix_world @ a.rig.data.bones[a.bones["head"]].matrix_local).copy()
                    for a in st.actors}
    st.collar = {a.id: _collar_candidates(a, st.measure[a.id]) for a in st.actors}
    # the face's albedo is sampled at rest (the lighting pass runs after the animation, when the meshes are
    # posed) and feeds the light plan
    st.face_albedo, st.face_albedo_hi = {}, {}
    for a in st.actors:
        try:
            st.face_albedo[a.id], st.face_albedo_hi[a.id] = face_albedo_stats(a, st.measure[a.id])
        except Exception as exc:  # a texture we cannot read: plan at the preset's reference albedo
            st.face_albedo[a.id] = st.face_albedo_hi[a.id] = None
            _warn(st, "W_STAGE_LIGHT_QA", "/qa/face_albedo", f"Could not sample {a.id}'s face albedo: {exc}")
    st.skeleton = {a.id: a.skeleton() for a in st.actors}
    st.rest_joint = {a.id: {h: list(a.world_bone_head(h)) for h in ("head", "hips") if h in a.bones}
                     for a in st.actors}
    lt = dict(st.anchors.get("look_targets") or {})
    targets = {k: list(v) for k, v in lt.items()}
    targets.setdefault("camera", targets.get("camera_main", [0.0, 7.0, 1.7]))
    for pid, p in st.props.items():
        if pid == "fan_look":
            targets["fan"] = list(p)
        elif isinstance(p, dict) and "center" in p and pid not in targets:
            targets[pid] = list(p["center"])
    if "fan" not in targets and "demo" in targets:
        targets["fan"] = list(targets["demo"])
    st.targets = targets
    desk = st.anchors.get("desk")
    st.desk = {"top_z": desk["top_z"], "front_y": desk["front_y"], "depth": desk.get("depth", 0.7)} if desk else None


def _apply_landmark_overrides(st: Stage) -> None:
    """``cast_landmarks.json`` next to the set: shift the measured eye line per avatar."""
    over = cast_landmarks(st.set_path)
    st.landmark_overrides = {}
    for c in st.cast:
        o = over.get(str(c["id"]).lower()) or over.get(str(c.get("presenter") or "").lower())
        if not o:
            continue
        aid = str(c["id"]).lower()
        dz = float(o.get("eye_dz_m", 0.0) or 0.0)
        if aid in st.measure and dz:
            st.measure[aid]["eye"][2] += dz
            st.landmark_overrides[aid] = {"eye_dz_m": dz}


def _head_bones(a) -> set:
    out, stack = set(), [a.rig.data.bones[a.bones["head"]]]
    while stack:
        b = stack.pop()
        out.add(b.name)
        stack.extend(b.children)
    return out


def _collar_candidates(a, measure: dict, radius: float = 0.2) -> dict:
    """Vertices of the actor's own body/clothing (not head-weighted) near the chin at rest, and the rest
    chin clearance to them: what the posed chin must not dig into (a tall collar, the chest)."""
    import numpy as np
    from mathutils import Vector
    heads = _head_bones(a)
    chin = Vector(measure["chin"])
    dg = bpy_context().evaluated_depsgraph_get()
    out = {}
    best = None
    for m in a.meshes:
        if not m.vertex_groups:
            continue
        head_idx = {g.index for g in m.vertex_groups if g.name in heads}
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        idx = []
        for v in me.vertices:
            p = mw @ v.co
            if (p - chin).length > radius or p.z < chin.z - 0.18:
                continue
            w_head = sum(g.weight for g in v.groups if g.group in head_idx)
            if w_head < 0.3:
                idx.append(v.index)
                d = (p - chin).length
                best = d if best is None or d < best else best
        ev.to_mesh_clear()
        if idx:
            out[m.name] = np.array(idx, dtype=np.int64)
    return {"verts": out, "rest_clearance": best}


def bpy_context():
    import bpy
    return bpy.context


def _posed_landmarks(st: Stage, a) -> dict:
    """World eye/head_top/chin of the posed head (rest landmarks carried by the head bone's posed delta,
    so a turned or tilted head moves its face points, not only its joint)."""
    pb = a.rig.pose.bones[a.bones["head"]]
    delta = (a.rig.matrix_world @ pb.matrix) @ st.head_rest[a.id].inverted()
    m = st.measure[a.id]
    from mathutils import Vector
    return {k: list(delta @ Vector(m[k])) for k in ("eye", "head_top", "chin")}


def _collar_clearance(st: Stage, a, chin) -> float | None:
    """Distance (m) from the posed chin point to the nearest collar/torso candidate vertex (evaluated mesh)."""
    import numpy as np
    cand = (getattr(st, "collar", {}) or {}).get(a.id) or {}
    if not cand.get("verts"):
        return None
    dg = bpy_context().evaluated_depsgraph_get()
    best = None
    c = np.array(chin, dtype=np.float64)
    for m in a.meshes:
        idx = cand["verts"].get(m.name)
        if idx is None:
            continue
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3)[idx]
        M = np.array(ev.matrix_world, dtype=np.float64)
        p = co @ M[:3, :3].T + M[:3, 3]
        d = float(np.sqrt(((p - c) ** 2).sum(axis=1)).min())
        best = d if best is None or d < best else best
    return best


def face_albedo(a, measure: dict) -> float | None:
    """Mean linear luminance of the base-colour texture over the face (head-weighted polygons facing
    forward between the chin and just above the eyes, near the mid-line) - what the key must be scaled by
    so a white-painted face is not driven into clipping and a dark one is not starved."""
    return face_albedo_stats(a, measure)[0]


def face_albedo_stats(a, measure: dict) -> tuple:
    """``(mean, p90)`` linear luminance of the face's base colour (see :func:`face_albedo`); the 90th
    percentile (area-weighted) is the bright paint the key's highlight lands on."""
    import numpy as np
    from mathutils import Matrix, Vector
    heads = _head_bones(a)
    fwd = Matrix.Rotation(a.facing, 3, "Z") @ Vector((0, 1, 0))
    side = Matrix.Rotation(a.facing, 3, "Z") @ Vector((1, 0, 0))
    eye, chin = Vector(measure["eye"]), Vector(measure["chin"])
    z0, z1 = chin.z, eye.z + 0.25 * (eye.z - chin.z)
    half_w = 0.6 * max(0.04, eye.z - chin.z)
    dg = bpy_context().evaluated_depsgraph_get()
    cache: dict = {}
    total, wsum = 0.0, 0.0
    vals = []
    for m in a.meshes:
        if not m.vertex_groups:
            continue
        head_idx = {g.index for g in m.vertex_groups if g.name in heads}
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        uvl = me.uv_layers.active.data if me.uv_layers.active else None
        if uvl is None:
            ev.to_mesh_clear()
            continue
        for poly in me.polygons:
            c = mw @ poly.center
            if not (z0 <= c.z <= z1) or abs((c - eye).dot(side)) > half_w:
                continue
            n = (mw.to_3x3() @ poly.normal).normalized()
            if n.dot(fwd) < 0.45:
                continue
            vs = poly.vertices
            if sum(1 for vi in vs if any(g.group in head_idx and g.weight > 0.5 for g in me.vertices[vi].groups)) < len(vs) / 2:
                continue
            mat = m.material_slots[poly.material_index].material if poly.material_index < len(m.material_slots) else None
            tex = None
            if mat is not None and mat.use_nodes:
                tex = next((nd.image for nd in mat.node_tree.nodes if nd.bl_idname == "ShaderNodeTexImage" and nd.image), None)
            if tex is None:
                continue
            if tex.name not in cache:
                w, h = tex.size
                if not w or not h:
                    continue
                px = np.empty(w * h * tex.channels, dtype=np.float32)
                tex.pixels.foreach_get(px)
                cache[tex.name] = (px.reshape(h, w, -1), w, h,
                                   tex.colorspace_settings.name.lower().startswith("srgb") and not tex.is_float)
            px, w, h, srgb = cache[tex.name]
            # sample the texture at each corner and the centre of the polygon (UV)
            uvs = [uvl[li].uv for li in poly.loop_indices]
            uc = sum(u[0] for u in uvs) / len(uvs)
            vc = sum(u[1] for u in uvs) / len(uvs)
            samples = [(uc, vc)] + [(0.5 * (u[0] + uc), 0.5 * (u[1] + vc)) for u in uvs]
            texels = px[[int((sv % 1.0) * (h - 1)) for _, sv in samples],
                        [int((su % 1.0) * (w - 1)) for su, _ in samples], :3]
            if srgb:            # -> linear albedo, only where the face is sampled (a 2K texture is 4 million texels)
                texels = _srgb_to_linear(texels)
            for rgb in texels:
                lum = float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                total += lum * poly.area
                wsum += poly.area
                vals.append((lum, poly.area))
        ev.to_mesh_clear()
    if wsum <= 0:
        return None, None
    vals.sort()
    acc, p90 = 0.0, vals[-1][0]
    for lum, w in vals:
        acc += w
        if acc >= 0.9 * wsum:
            p90 = lum
            break
    return round(total / wsum, 4), round(p90, 4)


def pass_actor_lookdev(st: Stage) -> None:
    """3. Lit actor shading (unlit/emission VRM materials -> toon/Principled), shadows on."""
    from starforge.stage import bpy_lighting, light_rig
    shading = light_rig.get_preset(st.preset)["render"].get("avatar_shading") or {}
    st.lookdev = {"mode": shading.get("mode", "soft_toon"), "materials": 0}
    for a in st.actors:
        changed = bpy_lighting.prepare_avatar_materials(a.meshes, shading)
        st.lookdev["materials"] += len(changed)
        for m in a.meshes:
            if hasattr(m, "visible_shadow"):
                m.visible_shadow = True          # actors cast shadows onto desk/floor/set
            for slot in m.material_slots:
                mat = slot.material
                if mat is not None and hasattr(mat, "use_transparent_shadow"):
                    mat.use_transparent_shadow = True


def _viseme_weights(st: Stage, actor_id: str, t: float):
    import numpy as np
    from starforge.lipsync.playback import sample_visemes
    own = next((ln for ln in st.lines if str(ln["speaker"]).lower() == actor_id
                and ln["start"] <= t < ln["start"] + ln["duration"]), None)
    if own is None:
        return {}, "idle", None
    if "_visemes" in own:
        return sample_visemes(own["_visemes"], t, own["start"]), "visemes", own
    if "_audio" in own:
        sr = own["_sr"]
        pos = int((t - own["start"]) * sr)
        samples = own["_audio"][pos:pos + int(.04 * sr)]
        mouth = min(.9, float(np.sqrt(np.mean(samples ** 2))) * 8) if len(samples) else 0.0
        return {"a": mouth * .4, "o": mouth * .6}, "rms", own
    return {}, "idle", own


def pass_animation(st: Stage) -> None:
    """4. Controller + visemes per frame, baked into keys; animated head/hip landmarks sampled over the
    whole program (deterministic for any frame chunk)."""
    import bpy
    from starforge.stage.controller import PerformanceController
    scene = st.scene
    actors = []
    for a in st.actors:
        mark = _actor_mark(st, a.id)
        ent = {"id": a.id, "mark": mark, "skeleton": st.skeleton[a.id],
               "measure": {k: v for k, v in st.measure[a.id].items() if isinstance(v, list)}}
        if a.id in st.desk_of:              # the desk this presenter stands at, measured along their facing
            ent["desk"] = {"top_z": st.desk_of[a.id]["top_z"], "near_dist": st.desk_of[a.id]["near_dist"]}
        elif st.desk:
            ent["desk"] = st.desk
        actors.append(ent)
    seed = st.args.seed if st.args.seed is not None else int(st.doc.get("seed", 0) or 0)
    st.glance_hints = glance_hints(st)
    ctrl = PerformanceController(actors, st.doc, targets=st.targets, seed=seed, glance_hints=st.glance_hints)
    st.ctrl = ctrl
    for w in ctrl.warnings:
        if w not in st.warnings:
            st.warnings.append({**w, "auto_fixable": False})
    # expression support (legacy warning shape): an avatar without the mapped expression uses its fallbacks
    # (e.g. joy -> fun) or a smile-shaped viseme; only when nothing fits is it unsupported
    st.expression_fallbacks = {}
    for i, ln in enumerate(st.lines):
        mood = str(ln.get("expression") or "neutral").lower()
        mapped = ctrl.rules["expressions"]["map"].get(mood, mood)
        actor = next((a for a in st.actors if a.id == str(ln["speaker"]).lower()), None)
        if mapped and actor is not None and mapped not in actor.groups:
            got = expression_fallback({mapped: 1.0}, actor.groups, ctrl.rules)
            if got:
                st.expression_fallbacks.setdefault(actor.id, {})[mapped] = sorted(got)
            else:
                _warn(st, "W_BACKEND_UNSUPPORTED", f"/lines/{i}/expression", "Avatar does not implement requested "
                      "expression.", got={"actor": actor.id, "expression": mood})

    def posed(pose):
        """Controller pose with expressions mapped onto what each avatar has."""
        for a in st.actors:
            p = pose[a.id]
            if p.get("expressions"):
                p["expressions"] = expression_fallback(p["expressions"], a.groups, ctrl.rules)
        return pose

    # -- animated landmarks: sample the performance on a fixed program grid
    step = max(0.5, st.duration / 240.0)
    n = int(math.floor(st.duration / step)) + 1
    st.samples = []
    for k in range(n):
        t = min(st.duration, k * step)
        pose = ctrl.evaluate(t)
        for a in st.actors:
            a.apply(pose[a.id])
        bpy.context.view_layer.update()
        rec = {"t": t}
        for a in st.actors:
            rec[a.id] = {h: list(a.world_bone_head(h)) for h in ("head", "hips") if h in a.bones}
            rec[a.id]["yaw_deg"] = float((pose[a.id].get("root") or {}).get("yaw_deg", 0.0))
            rec[a.id]["head_dir"] = [float(v) for v in ctrl.head_direction(a.id, pose[a.id])]
            rec[a.id]["posed"] = _posed_landmarks(st, a)
            rec[a.id]["arms"] = [list(a.world_bone_head(b)) for b in ("leftLowerArm", "rightLowerArm", "leftHand",
                                                                      "rightHand") if b in a.bones]
            rec[a.id]["hands"] = _hand_point(a)
        st.samples.append(rec)

    # -- light-response QA frames: per actor, the sampled moment the face points most toward the lens
    st.qa_frames = {}
    if getattr(st.args, "light_qa", False) and st.quality == "preview":
        cam = st.targets.get("camera") or [0.0, 7.0, 1.7]
        for a in st.actors:
            def facing_score(rec, aid=a.id):
                e = [st.measure[aid]["eye"][i] + rec[aid]["head"][i] - st.rest_joint[aid]["head"][i] for i in range(3)]
                d = [cam[0] - e[0], cam[1] - e[1]]
                n = math.hypot(*d) or 1.0
                hd = rec[aid]["head_dir"]
                hn = math.hypot(hd[0], hd[1]) or 1.0
                return (hd[0] * d[0] + hd[1] * d[1]) / (n * hn)
            best = max(st.samples, key=facing_score)
            f = int(round(best["t"] * st.fps))
            if ctrl.blink_weight(a.id, f / st.fps) > 0.05:      # eyes open for the measurement
                f = next((g for g in (f + 3, f - 3, f + 6, f - 6) if 0 <= g < st.nframes
                          and ctrl.blink_weight(a.id, g / st.fps) <= 0.05), f)
            st.qa_frames[a.id] = f

    # -- bake the frames we render (plus neighbours for motion blur in final)
    mb = st.quality == "final"
    need = set(st.frames) | set(st.qa_frames.values())
    if mb:
        need |= {f + d for f in st.frames for d in (-1, 1) if f + d >= 0}
    st.baked = sorted(need)
    st.expr_by_frame, st.perf_by_frame, st.pose_by_frame = {}, {}, {}
    st.head_pitch, st.head_roll, st.collar_clear = {}, {}, {}
    channels = {a.id: _key_channels(a) for a in st.actors}
    keyed = {a.id: [] for a in st.actors}
    for f in st.baked:
        t = f / st.fps
        pose = posed(ctrl.evaluate(t))
        if f in st.frames:
            st.head_pitch[f] = {a.id: round(ctrl.head_pitch_deg(a.id, pose[a.id]), 2) for a in st.actors}
            st.head_roll[f] = {a.id: round(ctrl.head_roll_deg(a.id, pose[a.id]), 2) for a in st.actors}
        for a in st.actors:
            p = pose[a.id]
            a.apply(p)
            vis, source, own = _viseme_weights(st, a.id, t)
            eff = a.set_expressions(vis)
            keyed[a.id].append([tuple(v) if hasattr(v, "__len__") else (v,)
                                for v in (getattr(o, path) for o, path in channels[a.id])])
            if f == st.baked[0]:
                for o, path in channels[a.id]:
                    o.keyframe_insert(path, frame=f)
            if f in st.frames:   # one trace entry per actor per frame, like the legacy renderer
                st.expr_by_frame.setdefault(f, []).append(
                    dict(frame=f, time=t, actor=a.id, line=own.get("id") if own else None, source=source,
                         weights={k: round(float(v), 5) for k, v in eff.items()}))
        if f in st.frames:
            # chin-to-collar clearance on the posed, deformed meshes (QA)
            bpy.context.view_layer.update()
            st.collar_clear[f] = {}
            for a in st.actors:
                c = _collar_clearance(st, a, _posed_landmarks(st, a)["chin"])
                if c is not None:
                    st.collar_clear[f][a.id] = round(c, 4)
        if f in st.frames:
            desc = ctrl.describe(t)
            for a in st.actors:
                p = pose[a.id]
                desc[a.id].update(root=p.get("root"), eyes=p.get("eyes"), blink=round(float(p.get("blink", 0.0)), 4),
                                  mark=st.mark_of.get(a.id))
            st.perf_by_frame[f] = {"frame": f, "time": t, "actors": desc}
    for a in st.actors:
        _add_keys(channels[a.id], st.baked, keyed[a.id])
    _animate_props(st)
    _hand_props(st)
    scene.frame_start = min(st.baked)
    scene.frame_end = max(st.baked)


def _animate_props(st: Stage) -> None:
    """Desk-fan rotor and dial pointer keyed per baked frame from the doc's ``fan`` events (the dial's own
    setting is the state before the first event)."""
    st.prop_trace = {}
    if st.rotor is None and st.dial_pointer is None:
        return
    angs = list(st.dial_pointer["stage_dial_angles"]) if st.dial_pointer is not None else [0.0, 0.0, 0.0, 0.0]
    initial = 1
    for m in st.set_spec.get("modules") or []:
        if m.get("id") == "prop_fan_dial":
            initial = int(m["params"].get("setting", 1))
    sched = fan_schedule(st.doc.get("events") or [], initial)
    st.fan_schedule = sched
    for f in st.baked:
        ang, speed, setting = fan_rotor_state(sched, f / st.fps)
        if st.rotor is not None:
            st.rotor.rotation_euler = (0.0, -ang, 0.0)
            st.rotor.keyframe_insert("rotation_euler", frame=f)
        if st.dial_pointer is not None:
            st.dial_pointer.rotation_euler = (0.0, -angs[min(setting, len(angs) - 1)], 0.0)
            st.dial_pointer.keyframe_insert("rotation_euler", frame=f)
        if f in st.frames:
            st.prop_trace[f] = {"fan_setting": setting, "fan_speed_rps": round(speed, 3),
                                "fan_angle_deg": round(math.degrees(ang) % 360.0, 2)}
    for o in (st.rotor, st.dial_pointer):        # hard steps for the dial, linear for the rotor
        ad = getattr(o, "animation_data", None) if o is not None else None
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT" if o is st.dial_pointer else "LINEAR"


def _card_text_object(name: str, text: str, height: float, color):
    import bpy
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = text
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    cu.size = height
    cu.extrude = 0.0006
    obj = bpy.data.objects.new(name, cu)
    obj.data.materials.append(_flat_material(name + " ink", color, roughness=0.6))
    return obj


def _flat_material(name: str, color, *, roughness: float = 0.45):
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*[float(c) for c in color[:3]], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _box_mesh(name: str, sx: float, sy: float, sz: float, z0: float = 0.0):
    import bpy
    x, y = sx / 2, sy / 2
    vs = [(-x, -y, z0 - sz / 2), (x, -y, z0 - sz / 2), (x, y, z0 - sz / 2), (-x, y, z0 - sz / 2),
          (-x, -y, z0 + sz / 2), (x, -y, z0 + sz / 2), (x, y, z0 + sz / 2), (-x, y, z0 + sz / 2)]
    fs = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.update()
    return me


def _hand_props(st: Stage) -> None:
    """Props held in a hand while a gesture runs (gesture ``prop``; e.g. ``card_reveal``'s score card): built
    once per cue, parented to the hand bone so they follow the arm, posed upright and facing the main camera
    at the middle of the hold, and shown (scale keys) only while the gesture runs."""
    import re
    import bpy
    from mathutils import Vector
    st.hand_props = []
    ctrl = getattr(st, "ctrl", None)
    if ctrl is None:
        return
    perf = st.doc.get("performance") or []
    coll = None
    for a in st.actors:
        for n, cu in enumerate(ctrl.cues.get(a.id, [])):
            spec = cu.gdef.get("prop")
            if not isinstance(spec, dict) or spec.get("kind") != "card":
                continue
            side = cu.side if cu.side in ("left", "right") else "right"
            if f"{side}Hand" not in a.bones:
                _warn(st, "W_BACKEND_UNSUPPORTED", cu.source or "/performance", f"{a.id} has no {side} hand bone "
                      "to hold the card.", got=cu.name)
                continue
            m = re.match(r"/performance/(\d+)$", str(cu.source or ""))
            over = perf[int(m.group(1))].get("card") if m and int(m.group(1)) < len(perf) else None
            over = over if isinstance(over, dict) else {}
            text = str(over.get("text", spec.get("text", "10")))[:8]
            w, h = (float(v) for v in spec.get("size", [0.3, 0.22]))
            lift, fwd_m = float(spec.get("lift_m", 0.12)), float(spec.get("forward_m", 0.04))
            if coll is None:
                coll = bpy.data.collections.new("Stage hand props")
                st.scene.collection.children.link(coll)
            name = f"card.{a.id}.{n}"
            card = bpy.data.objects.new(name, _box_mesh(name, w, 0.006, h))
            card.data.materials.append(_flat_material(name + " face", over.get("color") or spec.get("color")
                                                      or [0.92, 0.92, 0.9]))
            handle = bpy.data.objects.new(name + ".handle", _box_mesh(name + ".handle", 0.022, 0.014, lift + 0.04,
                                                                      z0=-h / 2 - lift / 2 + 0.02))
            handle.data.materials.append(_flat_material(name + " handle", [0.03, 0.03, 0.035], roughness=0.5))
            label = _card_text_object(name + ".text", text, 0.62 * h, over.get("text_color") or spec.get("text_color")
                                      or [0.02, 0.02, 0.025])
            label.location = (0.0, 0.0036, 0.0)
            label.rotation_euler = (math.pi / 2, 0.0, math.pi)
            for o in (card, handle, label):
                coll.objects.link(o)
            handle.parent = label.parent = card
            # pose the actor at the middle of the hold, then hang the card on the hand bone there
            t_mid = 0.5 * (cu.t_peak + cu.t_hold_end)
            a.apply(ctrl.evaluate(t_mid)[a.id])
            bpy.context.view_layer.update()
            hp = Vector(_hand_point(a)["hand_" + side[0]])
            cam = Vector(st.targets.get("camera") or [0.0, 7.0, 1.7])
            d = cam - hp
            d.z = 0.0
            d = d.normalized() if d.length > 1e-6 else Vector((0.0, 1.0, 0.0))
            up = Vector((0.0, 0.0, 1.0))
            x = d.cross(up)
            centre = hp + up * (lift + h / 2) + d * fwd_m
            from mathutils import Matrix
            W = Matrix((
                (x.x, d.x, up.x, centre.x),
                (x.y, d.y, up.y, centre.y),
                (x.z, d.z, up.z, centre.z),
                (0.0, 0.0, 0.0, 1.0)))
            card.parent = a.rig
            card.parent_type = "BONE"
            card.parent_bone = a.bones[f"{side}Hand"]
            bpy.context.view_layer.update()
            card.matrix_world = W
            bpy.context.view_layer.update()
            base_scale = card.scale.copy()
            t_on, t_off = cu.t, cu.t_end - 0.15
            shown = []
            for f in st.baked:
                t = f / st.fps
                on = t_on <= t <= t_off
                card.scale = base_scale if on else base_scale * 0.0
                card.keyframe_insert("scale", frame=f)
                if on and f in st.frames:
                    shown.append(f)
            _constant_keys(card, lambda dp: dp == "scale")
            st.hand_props.append({"actor": a.id, "kind": "card", "gesture": cu.name, "side": side, "text": text,
                                  "cue": cu.source, "time": [round(t_on, 3), round(t_off, 3)], "frames": shown,
                                  "pose_time": round(t_mid, 3)})
    if st.hand_props:
        # the bake loop's last pose wins again (the cards were posed at their hold times)
        for f in st.baked[-1:]:
            st.scene.frame_set(f)


def _fcurves(action):
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def _actor_mark(st: Stage, actor_id: str) -> dict:
    """The mark as the controller sees it: layout shift (trench / apple box) applied, 'desk' stance when
    the presenter stands at a desk."""
    mark = dict(st.anchors["marks"][st.mark_of[actor_id]])
    dz = st.layout_shift.get(actor_id, 0.0)
    if dz:
        p = list(mark["position"])
        p[2] = float(p[2]) + dz
        mark["position"] = p
    if actor_id in st.desk_of and mark.get("seat", "stand") == "stand":
        mark["seat"] = "desk"
    return mark


def _key_channels(a) -> list:
    """Every animated property of an actor: ``[(owner, property)]``."""
    out = [(a.root, "location"), (a.root, "rotation_euler")]
    for bn in a.bones.values():
        pb = a.rig.pose.bones[bn]
        out += [(pb, "rotation_quaternion"), (pb, "location")]
    seen = set()
    for kb in a.morph_bindings.values():
        if id(kb) not in seen:
            seen.add(id(kb))
            out.append((kb, "value"))
    return out


def _add_keys(channels: list, frames: list, rows: list) -> None:
    """Key ``rows[i]`` (one tuple per channel) at ``frames[i]``. The first frame is already keyed, which made the
    curves; the others are added to each curve in one go, as copies of that first key: inserting them one by one
    has Blender search the action for every number of every frame."""
    import numpy as np
    if len(frames) < 2:
        return
    values = {(o.id_data.as_pointer(), o.path_from_id(path)): np.array(col, dtype=np.float32)
              for (o, path), col in zip(channels, zip(*rows))}
    owners = {o.id_data.as_pointer(): o.id_data for o, _ in channels}
    for ptr, owner in owners.items():
        for fc in _fcurves(owner.animation_data.action):
            col = values.get((ptr, fc.data_path))
            if col is None:
                continue
            kps = fc.keyframe_points
            kps.add(len(frames) - 1)
            co = np.empty((len(frames), 2), dtype=np.float32)
            co[:, 0], co[:, 1] = frames, col[:, fc.array_index]
            kps.foreach_set("co", co.ravel())
            for kind in ("interpolation", "easing", "handle_left_type", "handle_right_type"):
                ids = np.empty(len(frames), dtype=np.int32)
                kps.foreach_get(kind, ids)
                ids[:] = ids[0]
                kps.foreach_set(kind, ids)
            fc.update()


def _subject(st: Stage, a, delta_head, delta_hips, yaw: float) -> dict:
    m = st.measure[a.id]
    mark = st.anchors["marks"][st.mark_of[a.id]]
    add = lambda p, d: [p[i] + d[i] for i in range(3)]  # noqa: E731
    return {"id": a.id, "eye": add(m["eye"], delta_head), "head_top": add(m["head_top"], delta_head),
            "chin": add(m["chin"], delta_head), "hip": add(m["hip"], delta_hips),
            "shoulder_width": m["shoulder_width"], "facing_deg": float(mark.get("facing_deg", 0.0)) + yaw}


def _animated_subjects(st: Stage, t0: float, t1: float) -> dict:
    """Mean animated landmarks of every actor over the program samples in ``[t0, t1)``."""
    rows = [s for s in st.samples if t0 - 1e-9 <= s["t"] < t1] or \
        [min(st.samples, key=lambda s: abs(s["t"] - 0.5 * (t0 + t1)))]
    out = {}
    for a in st.actors:
        rest = st.rest_joint[a.id]
        dh = [sum(r[a.id]["head"][i] - rest["head"][i] for r in rows) / len(rows) for i in range(3)]
        dp = [sum(r[a.id]["hips"][i] - rest["hips"][i] for r in rows) / len(rows) for i in range(3)] \
            if "hips" in rest else [0.0, 0.0, 0.0]
        yaw = sum(r[a.id]["yaw_deg"] for r in rows) / len(rows)
        out[a.id] = _subject(st, a, dh, dp, yaw)
        if all("posed" in r[a.id] for r in rows):
            # the face points of the posed head (a turned head moves its eye sideways, a nod moves it down)
            for k in ("eye", "head_top", "chin"):
                out[a.id][k] = [sum(r[a.id]["posed"][k][i] for r in rows) / len(rows) for i in range(3)]
        for k in ("hand_l", "hand_r", "arm_l", "arm_r"):
            # everywhere the hand / forearm (elbow to hand) goes during the shot, not its mean position: a
            # gesturing arm must be wholly in or out of the frame for the whole shot
            seg = "seg_" + k[-1] if k.startswith("arm") else k
            pts = []
            for r in rows:
                h = r[a.id].get("hands") or {}
                if seg in h:
                    pts.extend(h[seg] if seg.startswith("seg") else [h[seg]])
                elif k in h:
                    pts.append(h[k])
            box = occluder_box(pts)
            if box:
                out[f"{a.id}.{k}"] = box
        arms = [p for r in rows for p in r[a.id].get("arms") or ()]
        if arms:
            # elbows and hands: how far they reach sideways of the head (a group shot keeps them in frame)
            f = math.radians(float(out[a.id]["facing_deg"]))
            sx, sy = math.cos(f), math.sin(f)
            e = out[a.id]["eye"]
            out[a.id]["arm_half_width"] = round(max(abs((p[0] - e[0]) * sx + (p[1] - e[1]) * sy) for p in arms), 4)
        hd = [sum(r[a.id].get("head_dir", [0, 1, 0])[i] for r in rows) / len(rows) for i in range(2)]
        n = math.hypot(hd[0], hd[1])
        if n > 1e-3:                       # where the face points over the shot (framing follows it)
            e = out[a.id]["eye"]
            out[a.id]["gaze"] = [e[0] + 3.0 * hd[0] / n, e[1] + 3.0 * hd[1] / n, e[2]]
    return out


HAND_BOX_M = 0.16          # a presenter's hand as a framing occluder box (m)


def _hand_point(a) -> dict:
    """Current world centre of each hand (wrist + half way to the middle finger root when it exists)."""
    out = {}
    for side, k in (("left", "hand_l"), ("right", "hand_r")):
        if f"{side}Hand" not in a.bones:
            continue
        w = a.world_bone_head(f"{side}Hand")
        tip = a.world_bone_head(f"{side}MiddleProximal") if f"{side}MiddleProximal" in a.bones else w
        out[k] = [float(0.5 * (w[i] + tip[i])) for i in range(3)]
        if f"{side}LowerArm" in a.bones:          # the forearm too (an arm poking in from a frame edge)
            e = a.world_bone_head(f"{side}LowerArm")
            out["arm_" + k[-1]] = [float(0.5 * (w[i] + e[i])) for i in range(3)]
            seg = [[float(v) for v in e], [float(v) for v in w], out[k]]
            if f"{side}UpperArm" in a.bones:      # the whole arm hangs off the shoulder: shoulder to hand
                seg.insert(0, [float(v) for v in a.world_bone_head(f"{side}UpperArm")])
            out["seg_" + k[-1]] = seg
    return out


def union_box(boxes) -> dict:
    """The box ``{center, size: [x, z], depth: y}`` around prop boxes (``depth`` defaults to 0.7 x width,
    as in ``framing``)."""
    pts = []
    for b in boxes:
        c, (w, h) = b["center"], b["size"]
        d = float(b.get("depth", 0.7 * float(w)))
        pts += [[c[0] - w / 2, c[1] - d / 2, c[2] - h / 2], [c[0] + w / 2, c[1] + d / 2, c[2] + h / 2]]
    return occluder_box(pts, pad=0.0)


def occluder_box(points, pad: float = HAND_BOX_M) -> dict | None:
    """A framing occluder covering ``points`` (e.g. a forearm's elbow, wrist and hand over a shot): the
    axis-aligned box around them grown by ``pad`` (``{center, size: [x, z], depth: y}``)."""
    pts = [p for p in points if p is not None]
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    return {"center": [round(0.5 * (lo[i] + hi[i]), 5) for i in range(3)],
            "size": [round(hi[0] - lo[0] + pad, 5), round(hi[2] - lo[2] + pad, 5)],
            "depth": round(hi[1] - lo[1] + pad, 5)}


def _rest_hand(st: Stage, a, k: str) -> list | None:
    """Mean hand/forearm position over the program samples (None when it was never sampled)."""
    pts = [s[a.id]["hands"][k] for s in getattr(st, "samples", []) if k in (s[a.id].get("hands") or {})]
    if pts:
        return [sum(p[i] for p in pts) / len(pts) for i in range(3)]
    return None


def _camera_setup(st: Stage) -> dict:
    """Camera events (with the set-aware wide and desk-medium framings), the rest subjects (actors, props,
    screens), the line of action, aspect and the occluder ids every shot must show whole or not at all."""
    rest = {a.id: _subject(st, a, [0, 0, 0], [0, 0, 0], 0.0) for a in st.actors}
    wide = wide_overrides(st.set_spec, st.anchors["marks"], max(s["head_top"][2] for s in rest.values()))
    events = []
    for e in st.doc.get("events") or []:
        if e.get("type") != "camera":
            continue
        name = str(e.get("shot") or e.get("camera") or "").lower()
        if wide and name in ("ext_wide", "wide"):
            e = {**e, "framing": {**wide, **(e.get("framing") or {})}}
        dm = desk_medium_overrides(e, st)
        if dm and not e.get("framing"):
            e = {**e, "framing": dm}
        events.append(e)
    st.wide_overrides = wide
    subjects = dict(rest)
    for pid, p in st.props.items():
        if isinstance(p, dict) and "center" in p:
            subjects[pid] = p
    for name, s in (st.anchors.get("screens") or {}).items():
        # screen: true -> an insert frames it square-on and whole (framing.screen_insert_rules)
        subjects.setdefault(name, {"center": s["center"], "size": s["size"], "normal": s["normal"], "screen": True})
    if st.primary_screen:
        s = st.anchors["screens"][st.primary_screen]
        subjects.setdefault("photo", {"center": s["center"], "size": s["size"], "normal": s["normal"]})
    marks = st.anchors["marks"]
    xs = [float(m["position"][0]) for m in marks.values()]
    ys = [float(m["position"][1]) for m in marks.values()]
    line = {"origin": [sum(xs) / len(xs), sum(ys) / len(ys), 0.0], "direction": [1.0, 0.0, 0.0]}
    occluders = [a.id for a in st.actors]
    if "fan" in subjects and "dial" in subjects:
        # one desk assembly: an insert of the fan frames its dial too (a dial cut by the frame edge, or a
        # tighter fan insert that slices it, reads as a mistake); each stays the other's occluder in every
        # other shot under a "<owner>.<part>" id, which a shot of the owner ignores
        fan, dial = subjects["fan"], subjects["dial"]
        subjects["fan.dial"], subjects["dial.fan"] = dict(dial), dict(fan)
        subjects["fan"] = {**union_box([fan, dial]), "normal": fan.get("normal", [0.0, 1.0, 0.0])}
        occluders += ["fan.dial", "dial.fan"]
    else:
        occluders += [p for p in ("fan", "dial") if p in subjects]
    return {"events": events, "subjects": subjects, "rest": rest, "line": line,
            "aspect": st.resolution[0] / st.resolution[1], "occluders": occluders}


def desk_medium_overrides(event: dict, st: Stage) -> dict | None:
    """A medium single of a presenter standing at a desk cuts low enough to hold both hands and the desk
    edge (instead of slicing the planted hands through the wrists at the waist line)."""
    from starforge.stage import framing, moves
    if framing.canonical_shot(str(event.get("shot") or "")) not in ("med_single", None):
        return None
    ids = {a.id: {"eye": [0, 0, 1.6]} for a in st.actors}
    r = moves.resolve_shot(event, ids)
    if r["shot_type"] != "med_single" or len(r["subjects"]) != 1:
        return None
    d = (getattr(st, "desk_of", {}) or {}).get(r["subjects"][0])
    if not d:
        return None
    return {"bottom_z": round(float(d["top_z"]) - 0.1, 4), "bottom_frac": 1.0}


def glance_hints(st: Stage) -> dict:
    """Which props each presenter's single shots show: ``{actor: [{t0, t1, shot, visible}]}`` for the
    controller (a prop glance in a single that does not show the prop becomes a subtle glance). Framed on
    the rest landmarks, before the animation exists (the final camera follows the animated heads, which
    the subtle glance hardly moves)."""
    from starforge.stage import framing, moves
    from starforge.stage.controller import load_rules
    sub = ((load_rules().get("gaze") or {}).get("prop_glance") or {}).get("subtle") or {}
    shots = set(sub.get("shots") or ("med_single", "mcu_single", "cu_single", "ecu_reaction"))
    need = float(sub.get("min_inside", 0.6))
    cs = _camera_setup(st)
    props = {k: v for k, v in cs["subjects"].items() if isinstance(v, dict) and "center" in v and k in st.props}
    out: dict = {}
    for c in moves.plan_cuts(cs["events"], duration=st.duration):
        r = moves.resolve_shot(c["event"], cs["subjects"])
        if r["shot_type"] not in shots or len(r["subjects"]) != 1 or r["subjects"][0] not in cs["rest"]:
            continue
        aid = r["subjects"][0]
        try:
            spec = framing.frame_shot(r["shot_type"], [dict(cs["rest"][aid], id=aid)], aspect=cs["aspect"],
                                      line_of_action=cs["line"], camera_zone=st.anchors.get("camera_zone"),
                                      overrides=c["event"].get("framing") or None)
        except framing.FramingError:
            continue
        vis = [pid for pid, p in props.items() if framing.inside_fraction(spec, p, cs["aspect"]) >= need]
        out.setdefault(aid, []).append({"t0": c["time"], "t1": c["until"], "shot": r["shot_type"], "visible": vis})
    return out


def pass_camera(st: Stage) -> None:
    """5. Camera track framed on the animated landmarks (per shot), baked to keys with hard cuts."""
    from starforge.stage import bpy_camera, moves
    cs = _camera_setup(st)
    events, subjects, line, aspect = cs["events"], cs["subjects"], cs["line"], cs["aspect"]
    occluders = list(cs["occluders"])
    # every presenter's hands are occluders too (a hand poking into an insert or another presenter's
    # single at the frame edge); a shot's own subject's hands are left to its bottom cut
    for a in st.actors:
        for k in ("hand_l", "hand_r", "arm_l", "arm_r"):
            c = _rest_hand(st, a, k)
            if c is None:
                continue
            subjects[f"{a.id}.{k}"] = {"center": c, "size": [HAND_BOX_M, HAND_BOX_M]}
            occluders.append(f"{a.id}.{k}")
    st.track = moves.plan_camera_track(events, subjects, fps=st.fps, duration=st.duration, aspect=aspect,
                                       line_of_action=line, camera_zone=st.anchors.get("camera_zone"),
                                       subjects_at=lambda t0, t1: _animated_subjects(st, t0, t1),
                                       occluders=occluders)
    for e in st.track:
        if not e["resolved"] and e["cut"]:
            _warn(st, "W_BACKEND_UNSUPPORTED", "/events", f"Camera {e['camera_id']!r} could not be framed; "
                  "showing ext_wide.", got=e["camera_id"])
    entries = [st.track[min(f, len(st.track) - 1)] for f in st.baked]
    entries = [dict(e, frame=f) for e, f in zip(entries, st.baked)]
    st.camera = bpy_camera.bake_track(st.scene, entries, name="Stage camera")
    st.perf_qa = performance_qa(st)


def _speaker_at(st: Stage, t: float) -> str | None:
    for ln in st.lines:
        if ln["start"] <= t < ln["start"] + ln["duration"]:
            return str(ln["speaker"]).lower()
    return None


def performance_qa(st: Stage) -> dict:
    """Head-pitch guard: a speaking presenter framed in a single (med/mcu/cu/ecu) must not point the face
    more than ``qa.head_pitch_down_max_deg`` below the horizontal (a broken-neck read)."""
    from starforge.stage.controller import load_rules
    q = load_rules().get("qa") or {}
    lim = float(q.get("head_pitch_down_max_deg", 25.0))
    rlim = float(q.get("head_roll_max_deg", 10.0))
    cmin = float(q.get("collar_clearance_min_m", 0.012))
    cfrac = float(q.get("collar_clearance_frac", 0.5))
    shots = set(q.get("shots") or ("med_single", "mcu_single", "cu_single", "ecu_reaction"))
    flagged, rolled, buried, worst, worst_roll, worst_clear = [], [], [], {}, {}, {}
    rest_clear = {k: (v or {}).get("rest_clearance") for k, v in (getattr(st, "collar", {}) or {}).items()}
    for f in st.frames:
        e = st.track[min(f, len(st.track) - 1)]
        spk = _speaker_at(st, f / st.fps)
        pitches = st.head_pitch.get(f, {})
        rolls = (getattr(st, "head_roll", {}) or {}).get(f, {})
        clear = (getattr(st, "collar_clear", {}) or {}).get(f, {})
        for aid, p in pitches.items():
            worst[aid] = min(worst.get(aid, 0.0), p)
        for aid, r in rolls.items():
            worst_roll[aid] = max(worst_roll.get(aid, 0.0), abs(r))
        for aid, c in clear.items():
            worst_clear[aid] = min(worst_clear.get(aid, 9.0), c)
        framed = set(e.get("subjects") or []) if e["shot"] in shots else set()
        if spk and spk in framed and pitches.get(spk, 0.0) < -lim:
            flagged.append({"frame": f, "actor": spk, "shot": e["shot"], "head_pitch_deg": pitches[spk]})
        for aid in framed:
            if abs(rolls.get(aid, 0.0)) > rlim:
                rolled.append({"frame": f, "actor": aid, "shot": e["shot"], "head_roll_deg": rolls[aid]})
            c, c0 = clear.get(aid), rest_clear.get(aid)
            if c is not None and c < cmin and (c0 is None or c < cfrac * c0):
                buried.append({"frame": f, "actor": aid, "shot": e["shot"], "chin_clearance_m": c,
                               "rest_clearance_m": None if c0 is None else round(c0, 4)})
    if flagged:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/head_pitch", f"A speaking presenter faces the floor (more than {lim:g} "
              f"deg down) in {len(flagged)} framed single(s).", got=flagged[:5])
    if rolled:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/head_roll", f"A framed presenter's head rolls more than {rlim:g} deg "
              f"onto a shoulder in {len(rolled)} frame(s).", got=rolled[:5])
    if buried:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/collar", f"A framed presenter's chin digs into the collar/chest "
              f"(under {cmin * 100:.1f} cm) in {len(buried)} frame(s).", got=buried[:5])
    bad = flagged or rolled or buried
    return {"limit_deg": lim, "roll_limit_deg": rlim, "collar_min_m": cmin, "flagged": flagged, "rolled": rolled,
            "collar": buried, "status": "fail" if bad else "pass",
            "min_head_pitch_deg": {k: round(v, 2) for k, v in worst.items()},
            "max_head_roll_deg": {k: round(v, 2) for k, v in worst_roll.items()},
            "min_chin_clearance_m": {k: round(v, 4) for k, v in worst_clear.items()},
            "rest_chin_clearance_m": {k: (None if v is None else round(v, 4)) for k, v in rest_clear.items()}}


def pass_lighting(st: Stage) -> None:
    """6. LIGHTING LAST: one rig for characters and set, planned from the animated heads (mean/extent over
    the program), the set (backdrop, screens, practicals) and the camera track; moods keyed per frame."""
    from starforge.stage import bpy_lighting, light_rig
    subjects = []
    for a in st.actors:
        rest = st.rest_joint[a.id]
        eye = st.measure[a.id]["eye"]
        track = [[eye[i] + s[a.id]["head"][i] - rest["head"][i] for i in range(3)] for s in st.samples]
        mark = st.anchors["marks"][st.mark_of[a.id]]
        subjects.append({"id": a.id, "head_track": track, "facing_deg": float(mark.get("facing_deg", 0.0))})
        alb = (getattr(st, "face_albedo", {}) or {}).get(a.id)
        if alb:
            subjects[-1]["face_albedo"] = alb
        alb_hi = (getattr(st, "face_albedo_hi", {}) or {}).get(a.id)
        if alb_hi:
            subjects[-1]["face_albedo_hi"] = alb_hi
    cam_main = st.anchors.get("look_targets", {}).get("camera_main") or [0.0, 7.0, 1.7]
    step = max(1, st.fps // 4)
    cam_track = [{"position": [round(v, 4) for v in e["spec"]["position"]], "subjects": list(e["subjects"])}
                 for e in st.track[::step]]
    set_lights = light_rig.set_lights_for(st.set_spec)
    props = [{"id": pid, "center": p["center"], "size": p.get("size")} for pid, p in (st.props or {}).items()
             if isinstance(p, dict) and "center" in p and pid != "dial"]
    st.light_plan = light_rig.plan_lights(st.preset, subjects=subjects, camera=cam_main, set_lights=set_lights,
                                          camera_track=cam_track, props=props)
    st.light_plan["render"]["light_linking"] = []          # one rig lights characters and set
    st.mood_qa = []
    if st.moods:
        base_levels = st.light_plan.get("set_levels") or {}
        for f in st.frames:
            plan = light_rig.mood_at(st.light_plan, st.moods, f / st.fps)
            plan["render"]["light_linking"] = []
            bpy_lighting.apply_lights(st.scene, plan, root=ROOT, frame=f)
            _key_set_emission(st, plan.get("set_levels") or {}, base_levels, f)
        # QA: every cue must move the set/background by a visible amount (a cue that only recolours the key
        # does not read on a close-up whose background is an emissive LED wall)
        for cue in st.moods:
            t_full = float(cue["time"]) + float(cue.get("blend_s", 0.35)) + 1e-3
            before = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] < cue["time"]],
                                       max(0.0, float(cue["time"]) - 1e-3))
            after = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] <= cue["time"]], t_full)
            mc = light_rig.mood_contrast(before, after)
            ok = abs(mc["set_stops"]) >= 1.0 or abs(mc["fill_vs_key_stops"] or 0.0) >= 0.75
            st.mood_qa.append({"time": cue["time"], "preset": cue["preset"], **mc, "pass": ok})
            if not ok:
                _warn(st, "W_STAGE_LIGHT_QA", "/lighting/moods", f"Mood cue {cue['preset']!r} at {cue['time']}s barely "
                      "changes the set or the face contrast; it will not read on screen.", got=mc)
    else:
        bpy_lighting.apply_lights(st.scene, st.light_plan, root=ROOT)
    _key_screen_feeds(st)
    st.render_settings = bpy_lighting.apply_render_settings(st.scene, st.light_plan["render"], st.quality)
    _key_camera_shading(st)
    (st.out / "light_plan.json").write_text(json.dumps({k: v for k, v in st.light_plan.items()
                                                         if k != "preset_params"}, indent=1), encoding="utf-8")


def _key_camera_shading(st: Stage) -> None:
    """Camera shading: a shot type's ``exposure_stops`` (shot grammar; e.g. the establishing wide, mostly
    dark set and floor with small faces, is opened up like a vision engineer opens that camera's iris) on
    top of the plan's (or mood's) exposure, keyed per baked frame with constant interpolation. Light-QA
    frames that are not program frames keep the plan exposure (the QA has its own cameras)."""
    from starforge.stage import framing, light_rig
    shots = framing.load_grammar().get("shots") or {}
    qa = set((getattr(st, "qa_frames", None) or {}).values()) - set(st.frames)
    offs = {}
    for f in st.baked:
        e = st.track[min(f, len(st.track) - 1)]
        offs[f] = 0.0 if f in qa else float((shots.get(e["shot"]) or {}).get("exposure_stops", 0.0) or 0.0)
    st.camera_shading = {f: o for f, o in offs.items() if o and f in st.frames}
    if not any(offs.values()):
        return
    vs = st.scene.view_settings
    base0 = float(st.light_plan["render"].get("exposure", vs.exposure))
    for f in st.baked:
        base = base0
        if st.moods:
            base = float(light_rig.mood_at(st.light_plan, st.moods, f / st.fps)["render"].get("exposure", base0))
        vs.exposure = base + offs[f]
        vs.keyframe_insert("exposure", frame=f)
    _constant_keys(st.scene, lambda dp: dp.endswith("view_settings.exposure"))
    vs.exposure = base0


def _key_set_emission(st: Stage, levels: dict, base: dict, frame: int) -> None:
    """Moods dim (or lift) the set's own emitters with the rig: screens/LED walls by the preset's
    ``screens`` level, every other emissive fixture by its ``practical`` level (relative to the base)."""
    for e in getattr(st, "set_emission", []):
        k = e["kind"]
        ratio = float(levels.get(k, 1.0)) / max(float(base.get(k, 1.0)), 1e-6)
        sock = e["mat"].node_tree.nodes[e["node"]].inputs["Emission Strength"]
        sock.default_value = e["base"] * ratio
        sock.keyframe_insert("default_value", frame=frame)


def _feed_image(st: Stage, path: Path):
    """A replay frame as a bpy image (cached; the cache keeps the last few frames only)."""
    import bpy
    cache = st.__dict__.setdefault("feed_images", {})
    key = str(path)
    if key not in cache:
        while len(cache) >= 8:
            img = cache.pop(next(iter(cache)))
            if img.users == 0:
                bpy.data.images.remove(img)
        cache[key] = bpy.data.images.load(key, check_existing=True)
    return cache[key]


def _feed_mean(st: Stage, feed: dict, k: int) -> list:
    """Mean linear RGB of replay frame ``k`` (an sRGB PNG: Blender's byte pixels are display values)."""
    import numpy as np
    from starforge.stage import replay_feed
    means = st.__dict__.setdefault("feed_means", {})
    key = (feed["entry"], k)
    if key not in means:
        img = _feed_image(st, replay_feed.frame_path(feed, k))
        w, h = img.size
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        means[key] = replay_feed.mean_linear_rgb(px.reshape(h, w, img.channels))
    return means[key]


def _constant_keys(owner, match) -> None:
    ad = getattr(owner, "animation_data", None)
    if ad and ad.action:
        for fc in _fcurves(ad.action):
            if match(fc.data_path):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"


def _key_screen_feeds(st: Stage) -> None:
    """Replay frame feeds (``overlays.replay`` bundles) light the stage. Per baked frame: the screen's emission
    strength (footage needs more than the set's dark brand loop to read on camera) and the rig's bounce light
    for that screen (colour and energy from the frame's mean colour, smoothed over neighbouring frames), keyed
    with constant interpolation; outside a replay window both return to the plan. Moods scale both like the
    rest of the set (the preset's screens level)."""
    from starforge.stage import light_rig, replay_feed
    st.feed_trace = {}
    feeds = getattr(st, "feeds", None) or []
    if not feeds:
        return
    coll = st.scene.collection.children.get("Stage lights")
    lights = {o.get("sf_light"): o for o in (coll.objects if coll else []) if o.type == "LIGHT"}
    base_levels = st.light_plan.get("set_levels") or {}
    radius = int(replay_feed.REPLAY_LOOK["smooth_frames"])
    for screen in sorted({f["screen"] for f in feeds}):
        mat = st.screen_materials.get(screen)
        em = next((e for e in getattr(st, "set_emission", []) if mat is not None and e["mat"] == mat), None)
        light = lights.get(f"bounce.{screen}")
        if em is None:
            _warn(st, "W_BACKEND_UNSUPPORTED", "/overlays/replay", f"Screen {screen!r} has no emissive screen "
                  "material; the replay cannot play on it.", got=screen)
            continue
        if light is None:
            _warn(st, "W_STAGE_LIGHT_QA", "/overlays/replay", f"The light plan has no bounce light for screen "
                  f"{screen!r} (preset bounce level 0); the replay does not light the presenters.", got=screen)
        sock = em["mat"].node_tree.nodes[em["node"]].inputs["Emission Strength"]
        for f in st.baked:
            t = f / st.fps
            plan = light_rig.mood_at(st.light_plan, st.moods, t) if st.moods else st.light_plan
            levels = plan.get("set_levels") or {}
            ratio = float(levels.get("screens", 1.0)) / max(float(base_levels.get("screens", 1.0)), 1e-6)
            hit = replay_feed.active_frame(feeds, screen, t)
            strength = replay_feed.screen_emission(hit[0], em["base"]) if hit else em["base"]
            sock.default_value = strength * ratio
            sock.keyframe_insert("default_value", frame=f)
            rec = {"screen": screen, "emission": round(strength * ratio, 4)}
            if hit:
                feed, k = hit
                means = {j: _feed_mean(st, feed, j) for j in range(max(0, k - radius),
                                                                   min(feed["frame_count"], k + radius + 1))}
                fl = replay_feed.feed_light(replay_feed.smooth_means(means, k, radius), feed)
                rec.update(entry=feed["entry"], bundle_frame=k, file=replay_feed.frame_path(feed, k).name,
                           bounce_gain=fl["gain"], bounce_color=fl["color"], luma=fl["luma"])
            spec = next((L for L in plan["lights"] if L["name"] == f"bounce.{screen}"), None)
            if light is not None and spec is not None:
                light.data.energy = float(spec["energy_w"]) * (rec["bounce_gain"] if hit else 1.0)
                light.data.color = rec["bounce_color"] if hit else list(spec["color"])
                light.data.keyframe_insert("energy", frame=f)
                light.data.keyframe_insert("color", frame=f)
                rec["bounce_w"] = round(float(light.data.energy), 3)
            st.feed_trace.setdefault(f, []).append(rec)
        _constant_keys(em["mat"].node_tree, lambda dp, n=em["node"]: n in dp and dp.endswith("default_value"))
        if light is not None:
            _constant_keys(light.data, lambda dp: dp in ("energy", "color"))


def _apply_screens(st: Stage, t: float) -> None:
    import bpy
    from starforge.stage import replay_feed
    from starforge.stage.bpy_materials import set_screen_image
    names = {f["screen"] for f in getattr(st, "feeds", None) or []}
    if st.primary_screen:
        names.add(st.primary_screen)
    for name in sorted(names):
        if name in st.screen_materials:
            _apply_screen(st, name, t, bpy, replay_feed, set_screen_image)


def _apply_screen(st: Stage, name: str, t: float, bpy, replay_feed, set_screen_image) -> None:
    """One screen at time ``t``: a replay frame feed, else (primary screen) an image cutaway, else the set
    default."""
    mat = st.screen_materials[name]
    hit = replay_feed.active_frame(getattr(st, "feeds", None) or [], name, t)
    if hit is not None:
        set_screen_image(mat, _feed_image(st, replay_feed.frame_path(*hit)), fit="cover")
        return
    media = next((m for m in st.media if m["time"] <= t < m["until"]), None) if name == st.primary_screen else None
    if media is not None:
        img = bpy.data.images.load(str(ROOT / media["path"]), check_existing=True)
        set_screen_image(mat, img, fit="cover")
        return
    img, mix, scale, loc = st.screen_default[name]
    nodes = mat.node_tree.nodes
    if nodes.get("ScreenImage") is not None:
        nodes["ScreenImage"].image = img
        nodes["ScreenImageMix"].outputs[0].default_value = mix
        if scale is not None:
            nodes["ScreenMapping"].inputs["Scale"].default_value = scale
            nodes["ScreenMapping"].inputs["Location"].default_value = loc


def pass_render(st: Stage) -> None:
    """7. Render frames (settings, colour management and compositor glare were applied with the plan)."""
    import bpy
    scene = st.scene
    scene.render.resolution_x, scene.render.resolution_y = st.resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = st.fps
    scene.render.image_settings.file_format = "PNG"
    # an opaque film's alpha is 255 everywhere: writing it only costs time and disk
    scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
    scene.camera = st.camera
    st.camera_trace, st.expression_trace, st.perf_trace = [], [], []
    for f in st.frames:
        scene.frame_set(f)
        _apply_screens(st, f / st.fps)
        entry = st.track[min(f, len(st.track) - 1)]
        scene.render.filepath = str(st.out / "frames" / f"{f:05}.png")
        bpy.ops.render.render(write_still=True)
        st.camera_trace.append(_camera_record(st, f, entry))
        st.camera_trace[-1]["subjects_2d"] = _frame_subjects_2d(st, st.camera_trace[-1])
        st.expression_trace.extend(st.expr_by_frame.get(f, []))
        st.perf_trace.append(st.perf_by_frame.get(f, {"frame": f, "time": f / st.fps}))
        print(f"SF_STAGE_FRAME {f}", flush=True)
    st.face_probe = face_probe(st)


def _camera_record(st: Stage, f: int, entry: dict) -> dict:
    """One ``cameras.json`` entry: the scene camera as it stands now, for frame ``f`` (track ``entry``)."""
    import bpy
    scene = st.scene
    cam = scene.camera
    return dict(
        frame=f, time=f / st.fps, camera_id=entry["camera_id"], shot=entry["shot"], subjects=entry["subjects"],
        cut=bool(entry["cut"]), matrix_world=[float(v) for row in cam.matrix_world for v in row],
        lens_mm=cam.data.lens, sensor_mm=cam.data.sensor_height if cam.data.sensor_fit == "VERTICAL"
        else cam.data.sensor_width, sensor_fit=cam.data.sensor_fit, sensor_width=cam.data.sensor_width,
        sensor_height=cam.data.sensor_height,
        projection_matrix=[float(v) for row in cam.calc_matrix_camera(
            bpy.context.evaluated_depsgraph_get(), x=st.resolution[0], y=st.resolution[1],
            scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y) for v in row],
        resolution=list(st.resolution), focus_distance=cam.data.dof.focus_distance,
        fstop=cam.data.dof.aperture_fstop if cam.data.dof.use_dof else None)


def face_probe_frames(doc: dict, fps: float, rendered, nframes: int) -> list[int]:
    """Frames to trace (not render) for face-safe graphics: every frame a lower third / title card is on
    screen, for each such graphic that is on screen in at least one rendered frame, minus the rendered ones.
    A still or a chunk then places the graphic from its whole time on screen, as a full render does
    (``starforge.broadcast.composite.Compositor`` reads these frames from ``face_probe.json``)."""
    from starforge.broadcast.composite import SAFE_ANCHORS, graphic_events
    done = set(int(f) for f in rendered)
    out: set = set()
    for ev in graphic_events(doc):
        if ev["type"] not in SAFE_ANCHORS:
            continue
        a, b = ev["at"], ev["at"] + ev["duration"]
        win = [f for f in range(int(round(a * fps)), int(round(b * fps)) + 1)
               if a <= f / fps < b and 0 <= f < nframes]
        if done.intersection(win):
            out.update(f for f in win if f not in done)
    return sorted(out)


def face_probe(st: Stage) -> list:
    """``face_probe.json`` entries (``cameras.json`` shape plus ``probe: true``, no frame rendered): the camera
    and posed head boxes of :func:`face_probe_frames`. The pose is the controller's at that time, the camera
    the planned track's; nothing is keyed, and the scene is put back on its last rendered frame."""
    import bpy
    from starforge.stage import bpy_camera
    frames = face_probe_frames(st.doc, st.fps, st.frames, st.nframes)
    if not frames or getattr(st, "ctrl", None) is None:
        return []
    out = []
    try:
        for f in frames:
            st.scene.frame_set(f)
            pose = st.ctrl.evaluate(f / st.fps)
            for a in st.actors:
                a.apply(pose[a.id])
            entry = st.track[min(f, len(st.track) - 1)]
            bpy_camera.apply_camera(st.scene.camera, entry["spec"])
            bpy.context.view_layer.update()
            rec = _camera_record(st, f, entry)
            rec["subjects_2d"] = _frame_subjects_2d(st, rec)
            rec["probe"] = True
            out.append(rec)
    except Exception as exc:     # QA data: never fail a render over it
        _warn(st, "W_STAGE_SUBJECTS_2D", "/overlays/graphics", f"Head boxes for the graphics' unrendered frames "
              f"were not traced ({type(exc).__name__}: {exc}); graphics are placed from the rendered frames only.")
        out = []
    finally:
        if st.frames:
            st.scene.frame_set(st.frames[-1])
    return out


def _frame_subjects_2d(st: Stage, cam_entry: dict) -> list:
    """Every presenter's head box in this frame (``cameras.json`` ``subjects_2d``): the posed eye / head top /
    chin projected through the frame's camera (``starforge.broadcast.face_safe``), for face-safe graphics."""
    from starforge.broadcast import face_safe
    try:
        import bpy
        bpy.context.view_layer.update()
        heads = {a.id: _posed_landmarks(st, a) for a in st.actors}
        return face_safe.subjects_2d(cam_entry, heads)
    except Exception as exc:   # the trace is QA data: never fail a render over it
        if not any(w.get("code") == "W_STAGE_SUBJECTS_2D" for w in st.warnings):
            _warn(st, "W_STAGE_SUBJECTS_2D", "/cameras", f"Per-frame head boxes were not traced "
                  f"({type(exc).__name__}: {exc}); graphics fall back to the rest landmarks.")
        return []


# ---------------------------------------------------------------------------------------- light-response QA
def _luma(px):
    return 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]


def _srgb_to_linear(px):
    import numpy as np
    rgb = np.clip(px[..., :3], 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _read_png(path: Path):
    import bpy
    import numpy as np
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]   # top row first
    bpy.data.images.remove(img)
    return px


# key_fill_ratio is measured on the CLAY pass (display-referred, AgX) inside the head silhouette in a 3/4
# view: the lit short side vs the broad side. The flat, high-key newsroom rig this replaced measured
# 1.08-1.11 there; a rig with visible cheek/jaw modelling measures about 1.25 and up. The same silhouette
# spans are measured on the shipped colour (beauty) frame too: a white-painted face can model in clay and
# still read flat in colour, so the beauty pass has its own key/fill floor, and its lit-side face exposure
# (mean / p95, 0..255) is reported against the broadcast range. The desk check renders the desk top in front
# of each presenter with their downlight on and off: the presenter's shadow pool must be the main thing on
# the desk there (the downlight changes it by at least desk_shadow_min).
LIGHT_QA_THRESHOLDS = {"on_off_ratio_min": 1.5, "key_fill_ratio_min": 1.2, "beauty_key_fill_ratio_min": 1.4,
                       "face_lit_mean_range": [140.0, 185.0], "face_lit_p95_max": 228.0, "desk_shadow_min": 0.15,
                       "mood_face_stops_min": 0.5}
QA_VIEW_DEG = 30.0          # light-response QA camera: 3/4 view from the fill side
QA_FACE_HALF_W = 0.055      # metres either side of the eye point (stays on the face in a 3/4 view)
QA_HEAD_SEARCH_M = 0.2      # silhouette search window either side of the eye point
QA_SIDE_FRAC = 0.4          # key/fill regions: this fraction of the head width on each side
QA_DESK_PATCH = (0.62, 0.42)   # desk patch in front of a presenter (width, depth in m) for the shadow check


def _silhouette_spans(alpha, y0: int, y1: int, x0: int, x1: int, x_eye: float, key_right: bool) -> dict:
    """Per pixel row of ``y0..y1``: the key-side and fill-side ``QA_SIDE_FRAC`` spans ``(y, a, b)`` of the
    silhouette run (``alpha > 0.5``) containing (or nearest) ``x_eye``."""
    import numpy as np
    H, W = alpha.shape[:2]
    y0, y1 = max(0, y0), min(H, max(y1, y0 + 1))
    x0, x1 = max(0, x0), min(W, max(x1, x0 + 1))
    ks, fs = [], []
    for y in range(y0, y1):
        row = alpha[y, x0:x1] > 0.5
        if not row.any():
            continue
        idx = np.flatnonzero(row)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        xe = x_eye - x0
        run = min(runs, key=lambda r: 0 if r[0] <= xe <= r[-1] else min(abs(r[0] - xe), abs(r[-1] - xe)))
        a, b = int(run[0]) + x0, int(run[-1]) + x0 + 1
        n = max(1, int(round((b - a) * QA_SIDE_FRAC)))
        left, right_ = (y, a, a + n), (y, b - n, b)
        (ks if not key_right else fs).append(left)
        (fs if not key_right else ks).append(right_)
    return {"key": ks, "fill": fs}


def _span_values(lum, spans) -> "np.ndarray":
    import numpy as np
    return np.concatenate([lum[y, a:b] for y, a, b in spans]) if spans else np.zeros(0)


def _silhouette_key_fill(px_rgba, y0: int, y1: int, x0: int, x1: int, x_eye: float, key_right: bool,
                         beauty=None) -> dict:
    """Mean luminance of the key-side and fill-side ``QA_SIDE_FRAC`` of the head silhouette (alpha of
    ``px_rgba``) over rows ``y0..y1``; for each row the silhouette run containing (or nearest) ``x_eye`` is
    used. ``beauty`` (optional, same size): measure that image inside the same silhouette spans instead."""
    sp = _silhouette_spans(px_rgba[..., 3], y0, y1, x0, x1, x_eye, key_right)
    if not sp["key"]:
        return {"key": 0.0, "fill": 0.0, "key_x": (max(0, x0), max(0, x0)), "fill_x": (x1, x1)}
    lum = _luma(px_rgba if beauty is None else beauty)
    span = lambda L: (min(p[1] for p in L), max(p[2] for p in L))  # noqa: E731
    return {"key": float(_span_values(lum, sp["key"]).mean()), "fill": float(_span_values(lum, sp["fill"]).mean()),
            "key_x": span(sp["key"]), "fill_x": span(sp["fill"]), "spans": sp}


def _qa_clay_material():
    import bpy
    mat = bpy.data.materials.get("SF QA clay")
    if mat is None:
        mat = bpy.data.materials.new("SF QA clay")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.42, 0.42, 0.42, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.7
        mat.use_backface_culling = True
    return mat


RENDERABLE = ("MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL")


def _holdout_all_but(scene, keep_names: set) -> list:
    """Hold out every renderable object that is not one of ``keep_names`` (set, props, LED strips, text,
    curves, collection instancers) so only the kept objects reach the alpha/clay measurement. Returns the
    previous states to restore."""
    held = []
    for o in scene.objects:
        if o.name in keep_names:
            continue
        if o.type in RENDERABLE or (o.type == "EMPTY" and getattr(o, "instance_collection", None) is not None):
            held.append((o, o.is_holdout))
            o.is_holdout = True
    return held


def light_response_qa(st: Stage) -> dict:
    """Render a medium single of EVERY actor with the stage lights on and off (same exposure), and a clay
    pass; measure face/body luminance and key-side vs fill-side face luminance on the clay AND the beauty
    pass, the lit-side face exposure, and the desk shadow pool (downlight on/off). The run fails (``main``)
    when any actor misses a threshold."""
    import bpy
    import numpy as np
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from starforge.stage import bpy_camera, framing
    scene = st.scene
    qa_dir = st.out / "qa"
    qa_dir.mkdir(exist_ok=True)
    # each actor is measured at the moment its face points most toward the lens (a profile or a turned
    # head would measure hair, not the key/fill modelling of the face), with the camera on its face side
    qa_frame = {a.id: (getattr(st, "qa_frames", {}) or {}).get(a.id, st.frames[0]) for a in st.actors}
    cams, specs, desk_cams, desk_patch = {}, {}, {}, {}
    aspect = st.resolution[0] / st.resolution[1]
    for a in st.actors:
        f = qa_frame[a.id]
        rows = [s for s in st.samples if abs(s["t"] * st.fps - f) < 0.5]
        t = rows[0]["t"] if rows else f / st.fps
        subj = dict(_animated_subjects(st, t, t + 1e-3)[a.id])
        specs[a.id] = {k: v for k, v in subj.items() if k != "gaze"}
        # a 3/4 portrait view from the fill side (the face turned toward the key): the angle at which a
        # short-side key must model cheek and jaw. A flat-fronted stylized face seen square-on shows the
        # same irradiance on both halves whatever the rig, so a frontal view cannot measure key/fill.
        key = next((l for l in st.light_plan["lights"] if l["role"] == "key" and l.get("subject") == a.id), None)
        best = None
        for sgn in (1.0, -1.0):
            sp = framing.frame_shot("med_single", [subj], aspect=aspect, camera_zone=st.anchors.get("camera_zone"),
                                    overrides={"azimuth_deg": sgn * QA_VIEW_DEG})
            d = math.dist(sp["position"], key["location"]) if key else 0.0
            if best is None or d > best[0]:
                best = (d, sp)
        cam = bpy_camera.ensure_camera(scene, f"QA camera {a.id}")
        bpy_camera.apply_camera(cam, best[1])
        cams[a.id] = cam
        # the desk top in front of the presenter, seen from the audience side and above
        dk = (getattr(st, "desk_of", {}) or {}).get(a.id)
        if dk:
            mark = st.anchors["marks"][st.mark_of[a.id]]
            fa = math.radians(float(mark.get("facing_deg", 0.0)))
            fwd = (-math.sin(fa), math.cos(fa))
            p0 = mark["position"]
            dn = float(dk["near_dist"]) + 0.5 * QA_DESK_PATCH[1]
            c = [p0[0] + fwd[0] * dn, p0[1] + fwd[1] * dn, float(dk["top_z"])]
            desk_patch[a.id] = {"center": c, "fwd": fwd}
            dspec = framing.frame_shot("insert", [{"id": "desk", "center": c, "size": [1.1, 0.62],
                                                   "normal": [fwd[0], fwd[1], 0.0]}],
                                       aspect=aspect, overrides={"elevation_deg": 38.0, "fill": 0.9, "fstop": 11.0})
            dcam = bpy_camera.ensure_camera(scene, f"QA desk camera {a.id}")
            bpy_camera.apply_camera(dcam, dspec)
            desk_cams[a.id] = dcam
    main_cam = scene.camera
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    paths = {a.id: {"on": qa_dir / f"light_on_{a.id}.png", "off": qa_dir / f"light_off_{a.id}.png",
                    "clay": qa_dir / f"light_clay_{a.id}.png", "desk_on": qa_dir / f"desk_top_on_{a.id}.png",
                    "desk_off": qa_dir / f"desk_top_off_{a.id}.png"} for a in st.actors}

    def shoot(aid, cam, which):
        scene.frame_set(qa_frame[aid])
        scene.camera = cam
        scene.render.filepath = str(paths[aid][which])
        bpy.ops.render.render(write_still=True)

    try:
        for a in st.actors:
            shoot(a.id, cams[a.id], "on")
        # the desk patch with the presenter's own downlight on and off, rendered scene-linear (Standard view,
        # no look) so the share is a share of light, not of AgX-compressed display values
        vs = scene.view_settings
        view = (vs.view_transform, vs.look)
        vs.view_transform, vs.look = "Standard", "None"
        try:
            for a in st.actors:
                if a.id not in desk_cams:
                    continue
                shoot(a.id, desk_cams[a.id], "desk_on")
                tops = [o for o in lights if o.get("sf_light") == f"{a.id}.top"]
                prev = [(o, o.hide_render) for o in tops]
                for o in tops:
                    o.hide_render = True
                try:
                    shoot(a.id, desk_cams[a.id], "desk_off")
                finally:
                    for o, h in prev:
                        o.hide_render = h
        finally:
            vs.view_transform, vs.look = view
        hidden = [(o, o.hide_render) for o in lights]
        for o in lights:
            o.hide_render = True
        try:
            for a in st.actors:
                shoot(a.id, cams[a.id], "off")
        finally:
            for o, h in hidden:
                o.hide_render = h
        # clay pass (lights on, the actors one neutral grey): key/fill modelling measured without the
        # avatars' albedo (white make-up, black hair, a pink beard) deciding which half is brighter
        # (EEVEE Next ignores the view-layer material override: swap the actors' slots instead).
        # Everything that is not an actor is held out (it still shadows and bounces) and the film is
        # transparent, so the alpha of the clay frame is the actor's silhouette.
        clay = _qa_clay_material()
        prev = [(slot, slot.material) for a in st.actors for m in a.meshes for slot in m.material_slots]
        actor_objs = {m.name for a in st.actors for m in a.meshes}
        film = (scene.render.film_transparent, scene.render.image_settings.color_mode)
        for slot, _ in prev:
            slot.material = clay
        held = _holdout_all_but(scene, actor_objs)
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        try:
            for a in st.actors:
                shoot(a.id, cams[a.id], "clay")
        finally:
            for slot, m in prev:
                slot.material = m
            for o, h in held:
                o.is_holdout = h
            scene.render.film_transparent, scene.render.image_settings.color_mode = film
    finally:
        scene.camera = main_cam
    bpy.context.view_layer.update()
    W, H = st.resolution
    th = dict(LIGHT_QA_THRESHOLDS)
    per = {}
    for a in st.actors:
        cam, subj, f = cams[a.id], specs[a.id], qa_frame[a.id]
        scene.frame_set(f)

        def px(p, c=cam):
            v = world_to_camera_view(scene, c, Vector(p))
            return v.x * W, (1.0 - v.y) * H

        right = (cam.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()
        eye = Vector(subj["eye"])
        xl, _ = px(eye - right * QA_FACE_HALF_W)
        xr, _ = px(eye + right * QA_FACE_HALF_W)
        _, ytop = px(Vector((eye.x, eye.y, (subj["eye"][2] + subj["head_top"][2]) / 2)))
        _, ybot = px(subj["chin"])
        sw = subj["shoulder_width"] * 0.4
        bxl, _ = px(Vector(subj["hip"]) + Vector((0, 0, 0.25)) - right * sw)
        bxr, _ = px(Vector(subj["hip"]) + Vector((0, 0, 0.25)) + right * sw)
        _, by0 = px(Vector(subj["chin"]) - Vector((0, 0, 0.12)))
        _, by1 = px(Vector(subj["hip"]) + Vector((0, 0, 0.15)))
        key = next((l for l in st.light_plan["lights"] if l["role"] == "key" and l.get("subject") == a.id), None)
        key_right = key is not None and (Vector(key["location"]) - eye).dot(right) > 0
        img = {k: _read_png(p) for k, p in paths[a.id].items() if p.is_file()}

        def box(arr, x0, x1, y0, y1):
            x0, x1 = sorted((int(round(x0)), int(round(x1))))
            y0, y1 = sorted((int(round(y0)), int(round(y1))))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
            return float(_luma(arr[y0:y1, x0:x1]).mean())

        face_on, face_off = box(img["on"], xl, xr, ytop, ybot), box(img["off"], xl, xr, ytop, ybot)
        body_on, body_off = box(img["on"], bxl, bxr, by0, by1), box(img["off"], bxl, bxr, by0, by1)
        # key/fill on the clay render, inside the actor's silhouette: per pixel row of the cheek band (eye
        # line to half-way to the chin) the head's width is split into the key-side and the fill-side
        # QA_SIDE_FRAC; the key side is the lit short side, the fill side the broad side toward the camera.
        # The same spans are measured on the beauty (colour) frame.
        _, cy0 = px(eye)
        _, cy1 = px(Vector(subj["eye"]) * 0.5 + Vector(subj["chin"]) * 0.5)
        wx0, _ = px(eye - right * QA_HEAD_SEARCH_M)
        wx1, _ = px(eye + right * QA_HEAD_SEARCH_M)
        args = (int(round(min(cy0, cy1))), int(round(max(cy0, cy1))), int(round(min(wx0, wx1))),
                int(round(max(wx0, wx1))), px(eye)[0], key_right)
        kf = _silhouette_key_fill(img["clay"], *args)
        kb = _silhouette_key_fill(img["clay"], *args, beauty=img["on"])
        key_l, fill_l = kf["key"], kf["fill"]
        kx0, kx1, fx0, fx1 = kf["key_x"][0], kf["key_x"][1], kf["fill_x"][0], kf["fill_x"][1]
        # lit-side face exposure on the beauty pass (display 0..255): key-side spans from brow to chin
        _, fy0 = px(Vector(subj["eye"]) + Vector((0, 0, 0.3 * (subj["head_top"][2] - subj["eye"][2]))))
        sp_face = _silhouette_spans(img["clay"][..., 3], int(round(min(fy0, ybot))), int(round(max(fy0, ybot))),
                                    args[2], args[3], args[4], key_right)
        lit = _span_values(_luma(img["on"]), sp_face["key"]) * 255.0
        lit_mean = float(lit.mean()) if lit.size else 0.0
        lit_p95 = float(np.percentile(lit, 95)) if lit.size else 0.0
        res = {
            "actor": a.id, "frame": f, "shot": "med_single", "view_deg": QA_VIEW_DEG,
            "exposure": scene.view_settings.exposure,
            "images": {k: str(p.relative_to(ROOT).as_posix()) for k, p in paths[a.id].items() if p.is_file()},
            "boxes_px": {"face": [round(xl), round(ytop), round(xr), round(ybot)],
                         "body": [round(bxl), round(by0), round(bxr), round(by1)],
                         "key": [round(min(kx0, kx1)), round(min(cy0, cy1)), round(max(kx0, kx1)), round(max(cy0, cy1))],
                         "fill": [round(min(fx0, fx1)), round(min(cy0, cy1)), round(max(fx0, fx1)), round(max(cy0, cy1))]},
            "key_fill_source": "clay+beauty",
            "face": {"on": round(face_on, 4), "off": round(face_off, 4),
                     "ratio": round(face_on / max(face_off, 1e-4), 3)},
            "body": {"on": round(body_on, 4), "off": round(body_off, 4),
                     "ratio": round(body_on / max(body_off, 1e-4), 3)},
            "key_side": "camera_right" if key_right else "camera_left",
            "key_half": round(key_l, 4), "fill_half": round(fill_l, 4),
            "key_fill_ratio": round(key_l / max(fill_l, 1e-4), 3),
            "beauty_key_half": round(kb["key"], 4), "beauty_fill_half": round(kb["fill"], 4),
            "beauty_key_fill_ratio": round(kb["key"] / max(kb["fill"], 1e-4), 3),
            "face_lit_mean_255": round(lit_mean, 1), "face_lit_p95_255": round(lit_p95, 1),
            "face_albedo": (getattr(st, "face_albedo", {}) or {}).get(a.id),
            "albedo_gain": (st.light_plan.get("albedo_gain") or {}).get(a.id),
        }
        lo, hi = th["face_lit_mean_range"]
        res["face_exposure_ok"] = bool(lo <= lit_mean <= hi and lit_p95 <= th["face_lit_p95_max"])
        # desk shadow pool: the patch in front of the presenter with their downlight on vs off
        if a.id in desk_patch and "desk_on" in img and "desk_off" in img:
            dc, dfwd = desk_patch[a.id]["center"], desk_patch[a.id]["fwd"]
            sx, sy = dfwd[1], -dfwd[0]
            hw, hd = 0.5 * QA_DESK_PATCH[0], 0.5 * QA_DESK_PATCH[1]
            corners = [px([dc[0] + sx * u * hw + dfwd[0] * v * hd, dc[1] + sy * u * hw + dfwd[1] * v * hd, dc[2]],
                          desk_cams[a.id]) for u in (-1, 1) for v in (-1, 1)]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            d_on = box(_srgb_to_linear(img["desk_on"]), min(xs), max(xs), min(ys), max(ys))
            d_off = box(_srgb_to_linear(img["desk_off"]), min(xs), max(xs), min(ys), max(ys))
            res["desk"] = {"on": round(d_on, 4), "off": round(d_off, 4),
                           "downlight_share": round((d_on - d_off) / max(d_on, 1e-4), 3),
                           "box_px": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]}
        res["pass"] = bool(res["face"]["ratio"] >= th["on_off_ratio_min"] and
                           res["body"]["ratio"] >= th["on_off_ratio_min"] and
                           res["key_fill_ratio"] >= th["key_fill_ratio_min"] and
                           res["beauty_key_fill_ratio"] >= th["beauty_key_fill_ratio_min"] and
                           ("desk" not in res or res["desk"]["downlight_share"] >= th["desk_shadow_min"]))
        per[a.id] = res
    out = {"thresholds": th, "actors": per, "pass": all(r["pass"] for r in per.values())}
    out["status"] = "pass" if out["pass"] else "fail"
    out["failed"] = [k for k, r in per.items() if not r["pass"]]
    out["face_exposure_off"] = [k for k, r in per.items() if not r["face_exposure_ok"]]
    if out["face_exposure_off"]:
        _warn(st, "W_STAGE_LIGHT_QA", "/qa/light_response", "Lit-side face exposure outside the broadcast range for "
              + ", ".join(out["face_exposure_off"]) + " (see face_lit_mean_255 / face_lit_p95_255).")
    return out


def mood_render_qa(st: Stage) -> list:
    """For each timed mood cue: re-render the first framed single at or after the cue's full blend with the
    rig from BEFORE the cue (same frame, same pose) and compare the face's lit-side over shadow-side ratio
    (stops) with the shipped frame. A cue must move the face contrast by ``mood_face_stops_min``."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from starforge.stage import bpy_lighting, light_rig
    out = []
    singles = ("med_single", "mcu_single", "cu_single", "ecu_reaction")
    base = st.light_plan.get("set_levels") or {}
    W, H = st.resolution
    scene = st.scene
    for cue in st.moods:
        t_full = float(cue["time"]) + float(cue.get("blend_s", 0.35))
        f = next((g for g in st.frames if g / st.fps >= t_full - 1e-6 and
                  st.track[min(g, len(st.track) - 1)]["shot"] in singles), None)
        if f is None:
            out.append({"time": cue["time"], "preset": cue["preset"], "status": "skipped",
                        "reason": "no rendered single after the cue"})
            continue
        e = st.track[min(f, len(st.track) - 1)]
        aid = e["subjects"][0]
        t = f / st.fps
        before = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] < cue["time"]], t)
        after = light_rig.mood_at(st.light_plan, st.moods, t)
        before["render"]["light_linking"] = []
        after["render"]["light_linking"] = []
        qa_dir = st.out / "qa"
        qa_dir.mkdir(exist_ok=True)
        p_before = qa_dir / f"mood_before_{f:05}.png"
        bpy_lighting.apply_lights(scene, before, root=ROOT, frame=f)
        _key_set_emission(st, before.get("set_levels") or {}, base, f)
        try:
            scene.frame_set(f)
            _apply_screens(st, t)
            scene.render.filepath = str(p_before)
            bpy.ops.render.render(write_still=True)
        finally:
            bpy_lighting.apply_lights(scene, after, root=ROOT, frame=f)
            _key_set_emission(st, after.get("set_levels") or {}, base, f)
        scene.frame_set(f)
        cam = scene.camera
        subj = _animated_subjects(st, t, t + 1e-3)[aid]
        right = (cam.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()

        def px(p):
            v = world_to_camera_view(scene, cam, Vector(p))
            return v.x * W, (1.0 - v.y) * H

        eye = Vector(subj["eye"])
        xl, _ = px(eye - right * 0.06)
        xr, _ = px(eye + right * 0.06)
        xe, ye = px(eye)
        _, yb = px(Vector(subj["eye"]) * 0.4 + Vector(subj["chin"]) * 0.6)
        key = next((l for l in after["lights"] if l["role"] == "key" and l.get("subject") == aid), None)
        key_right = key is not None and (Vector(key["location"]) - eye).dot(right) > 0

        def halves(path):
            arr = _read_png(path)
            y0, y1 = int(round(min(ye, yb))), int(round(max(ye, yb))) + 1
            lft = float(_luma(arr[y0:y1, max(0, int(xl)):max(int(xe), int(xl) + 1)]).mean())
            rgt = float(_luma(arr[y0:y1, int(xe):min(W, max(int(xr) + 1, int(xe) + 1))]).mean())
            return (rgt, lft) if key_right else (lft, rgt)

        kb, fb = halves(p_before)
        ka, fa = halves(st.out / "frames" / f"{f:05}.png")
        stops = math.log2(max(ka, 1e-4) / max(fa, 1e-4)) - math.log2(max(kb, 1e-4) / max(fb, 1e-4))
        need = float(LIGHT_QA_THRESHOLDS.get("mood_face_stops_min", 0.5))
        rec = {"time": cue["time"], "preset": cue["preset"], "frame": f, "subject": aid, "shot": e["shot"],
               "before": {"key": round(kb, 4), "fill": round(fb, 4)}, "after": {"key": round(ka, 4), "fill": round(fa, 4)},
               "face_contrast_change_stops": round(stops, 3), "pass": abs(stops) >= need,
               "images": {"before": p_before.relative_to(ROOT).as_posix(),
                          "after": (st.out / "frames" / f"{f:05}.png").relative_to(ROOT).as_posix()}}
        if not rec["pass"]:
            _warn(st, "W_STAGE_LIGHT_QA", "/lighting/moods", f"Mood cue {cue['preset']!r} at {cue['time']}s changes the "
                  f"face contrast on {aid}'s {e['shot']} by only {stops:.2f} stops.", got=rec)
        out.append(rec)
    return out


# ============================================================================================ entry
def _broll_manifest(show: str | None) -> str | None:
    p = ROOT / "shows" / str(show) / "assets" / "broll" / "manifest.json"
    return p.relative_to(ROOT).as_posix() if show and p.is_file() else None


def write_outputs(st: Stage, render_seconds: float, qa: dict | None) -> dict:
    out = st.out
    (out / "cameras.json").write_text(json.dumps(st.camera_trace, indent=2), encoding="utf-8")
    if getattr(st, "face_probe", None):
        from starforge.broadcast.face_safe import PROBE_FILE
        (out / PROBE_FILE).write_text(json.dumps(st.face_probe, indent=1), encoding="utf-8")
    (out / "expression_trace.json").write_text(json.dumps(st.expression_trace, indent=2), encoding="utf-8")
    (out / "performance_trace.json").write_text(json.dumps(st.perf_trace, indent=1), encoding="utf-8")
    frames = st.frames
    report = {"frames": len(frames), "seconds": st.duration, "fps": st.fps, "resolution": list(st.resolution),
              "portrait": st.resolution[1] > st.resolution[0], "render_seconds": render_seconds,
              "timeline": st.args.render_doc, "start": 0, "status": "audio-driven staging" if st.lines else
              "silent staging", "source_manifest": _broll_manifest(st.show)}
    report.update(schema=RESULT_SCHEMA, ok=True, frames_dir="frames",
                  frame_range=[min(frames), max(frames)] if frames else [], width=st.resolution[0],
                  height=st.resolution[1], blend=None, cameras="cameras.json",
                  expression_trace="expression_trace.json", performance_trace="performance_trace.json",
                  warnings=st.warnings, errors=[])
    report.update(renderer="stage", profile=st.args.profile, strict=bool(st.args.strict), show=st.show,
                  set={"id": st.set_spec["id"], "path": Path(st.set_path).resolve().relative_to(ROOT).as_posix(),
                       "source": st.set_source},
                  marks=st.mark_of, lighting={"preset": st.preset, "moods": st.moods, "plan": "light_plan.json",
                                              "light_linking": [], "lights": len(st.light_plan["lights"])},
                  lookdev=st.lookdev, passes={k: st.timings[k] for k in st.timings},
                  pass_order=list(PASS_ORDER), measure=st.measure,
                  shots=[{"frame": e["frame"], "camera_id": e["camera_id"], "shot": e["shot"],
                          "subjects": e["subjects"], "resolved": e["resolved"]} for e in st.track if e["cut"]])
    report["qa"] = {"head_pitch": getattr(st, "perf_qa", None), "moods": getattr(st, "mood_qa", []),
                    "mood_render": getattr(st, "mood_render", [])}
    if qa is not None:
        report["qa"]["light_response"] = qa
    report["layout"] = {"desk": getattr(st, "desk_of", {}), "shift_m": getattr(st, "layout_shift", {})}
    report["expression_fallbacks"] = getattr(st, "expression_fallbacks", {})
    report["props"] = {"fan_schedule": getattr(st, "fan_schedule", None),
                       "frames": {str(k): v for k, v in getattr(st, "prop_trace", {}).items()}}
    report["head_pitch_deg"] = {str(k): v for k, v in getattr(st, "head_pitch", {}).items()}
    report["head_roll_deg"] = {str(k): v for k, v in getattr(st, "head_roll", {}).items()}
    report["chin_clearance_m"] = {str(k): v for k, v in getattr(st, "collar_clear", {}).items()}
    report["glance_hints"] = getattr(st, "glance_hints", {})
    report["landmark_overrides"] = getattr(st, "landmark_overrides", {})
    report["face_albedo"] = getattr(st, "face_albedo", {})
    report["face_albedo_hi"] = getattr(st, "face_albedo_hi", {})
    report["lighting"]["camera_shading_stops"] = {str(f): o for f, o in sorted(getattr(st, "camera_shading", {}).items())}
    report["props"]["hand"] = getattr(st, "hand_props", [])
    feeds = getattr(st, "feeds", None) or []
    if feeds:
        report["replay"] = {
            "feeds": [{"entry": f["entry"], "screen": f["screen"], "start": f["start"], "end": f["end"],
                       "fps": f["fps"], "frame_count": f["frame_count"],
                       "index": f["index_path"].relative_to(ROOT).as_posix()} for f in feeds],
            "frames": {str(k): v for k, v in sorted((getattr(st, "feed_trace", {}) or {}).items())
                       if k in set(st.frames)}}
    report["lighting"]["albedo_gain"] = (getattr(st, "light_plan", None) or {}).get("albedo_gain")
    report["framing"] = {str(e["frame"]): e["spec"].get("framing") for e in st.track if e["cut"]}
    for name in ("report.json", "render_manifest.json"):
        (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


PASS_ORDER = ("pass_environment", "pass_layout", "pass_actor_lookdev", "pass_animation", "pass_camera",
              "pass_lighting", "pass_render")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        out = resolve_out(args.out)
    except StageInputError as exc:
        build_parser().error(str(exc))
    (out / "frames").mkdir(parents=True)
    st = Stage(args, out)
    try:
        t_start = time.monotonic()
        load_inputs(st)
        if st.media and not st.anchors.get("screens"):
            _warn(st, "W_BACKEND_UNSUPPORTED", "/overlays", "The set has no screen to show the cutaway image.")
        for name in PASS_ORDER:
            _timed(st, name, globals()[name])
        render_seconds = time.monotonic() - t_start
        qa = None
        if args.light_qa:
            if args.profile != "preview":
                _warn(st, "W_STAGE_LIGHT_QA", "/qa", "--light-qa runs with --profile preview only; skipped.")
            else:
                t0 = time.monotonic()
                qa = light_response_qa(st)
                st.timings["qa_light_response"] = round(time.monotonic() - t0, 3)
        if st.moods and args.profile == "preview":
            t0 = time.monotonic()
            st.mood_render = mood_render_qa(st)
            st.timings["qa_mood_render"] = round(time.monotonic() - t0, 3)
        report = write_outputs(st, render_seconds, qa)
        if qa is not None and not qa["pass"]:
            # the light-response QA is a gate: a rig that does not model every presenter fails the run
            err = {"code": "E_STAGE_LIGHT_QA", "severity": "error", "path": "/qa/light_response",
                   "message": "Light-response QA failed for " + ", ".join(qa["failed"]) + " (see qa.light_response).",
                   "auto_fixable": False, "got": {k: {m: qa["actors"][k][m] for m in ("face", "body", "key_fill_ratio")}
                                                  for k in qa["failed"]}}
            report.update(ok=False, status="failed", errors=[err])
            for name in ("report.json", "render_manifest.json"):
                (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("SF_RENDER_ERROR " + json.dumps(err), flush=True)
            return 2
        print("SF_STUDIO_OUTPUT " + str(out), flush=True)
        return 0
    except Exception as exc:  # the legacy failure manifest shape
        import traceback
        traceback.print_exc()
        errors = getattr(exc, "issues", None) or [getattr(exc, "issue", dict(
            code="E_RENDER_FAILED", severity="error", path="", message=f"{type(exc).__name__}: {exc}",
            auto_fixable=False))]
        failure = failure_manifest(st.fps, st.resolution, st.warnings, errors)
        failure["passes"] = st.timings
        for name in ("report.json", "render_manifest.json"):
            (out / name).write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print("SF_RENDER_ERROR " + json.dumps(failure), flush=True)
        return 2


if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)
