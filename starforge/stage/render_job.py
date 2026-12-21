"""What a stage render is asked for (output, frames, show, set with its props, marks, moods, checks) and the state its
passes share. Pure: imports without Blender."""
from __future__ import annotations

import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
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
