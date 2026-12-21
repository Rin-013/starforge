"""How the checks read a scene: constants, small readers, the registry view, the renderer and the line times."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from starforge.replay import cues as _cues
from starforge.spec import timeref as _tr

from .issues import Issue, make
from .paths import inside, nearby_files

from starforge.project import ENGINE, ROOT

PLAN_LEVELS = ("plan", "preview", "final")   # levels that run the plan checks
SOURCE = "starforge.validate"
CAPS = "starforge://capabilities#/"
RENDERER = "studio_blender"
POSE_DATA = ENGINE / "core" / "poses.json"   # the motion core's pose library
DEFAULT_PAUSE = 0.25          # seconds between lines when the scene does not say (estimate only)
WORDS_PER_SECOND = 2.7        # speech-rate estimate used before the audio stage exists
DEFAULT_GESTURE_HOLD = 0.6
_GROUPS = ("*listeners", "*all", "*speaker")


# ------------------------------------------------------------------------------------------- helpers
def _items(node: Any, key: str) -> list[tuple[int, dict]]:
    v = node.get(key) if isinstance(node, Mapping) else None
    return [(i, x) for i, x in enumerate(v) if isinstance(x, Mapping)] if isinstance(v, list) else []


def _obj(node: Any, key: str) -> dict:
    v = node.get(key) if isinstance(node, Mapping) else None
    return v if isinstance(v, Mapping) else {}


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def _studio_path(rel: str) -> Path | None:
    """Resolve a project-relative path; None when it escapes the studio root (checked lexically first:
    UNC/device/other-drive paths are refused without touching the disk)."""
    return inside(rel, ROOT)


def _file_issue(code: str, path: str, rel: str, what: str, pattern: str = "*") -> Issue | None:
    p = _studio_path(rel)
    if p is None:
        return make("E_PATH_OUTSIDE_STUDIO", path, f"{what} {rel!r} resolves outside the studio folder; use a "
                    "project-relative path", got=rel)
    if p.exists():
        return None
    near = nearby_files(p, ROOT, pattern)
    return make(code, path, f"{what} {rel!r} does not exist", got=rel, candidates=near, cutoff=0.5)


def _unverified(path: str, what: str, value: Any, section: str, extra: str = "", **kw) -> Issue:
    """A registry name that cannot be checked because the registry list is empty (never a silent pass)."""
    return make("W_UNVERIFIED_REF", path, f"{what} {value!r} cannot be verified: the registry lists no {section} "
                "yet (describe -> notes says why), so it may not exist at render time" + extra, got=value,
                allowed_ref=CAPS + section, **kw)


def _pose_names() -> list[str] | None:
    """Pose ids of the motion core's pose library, mirrored entries included."""
    return list(json.loads(POSE_DATA.read_text(encoding="utf-8"))["poses"])


class _Reg:
    """Lookup tables built once from a starforge.capabilities/1 document."""

    def __init__(self, caps: dict):
        self.caps = caps
        g = lambda k: [x for x in caps.get(k) or [] if isinstance(x, Mapping)]  # noqa: E731
        self.shows = {s["id"]: s for s in g("shows") if "id" in s}
        self.presenters = {p["id"]: p for p in g("presenters") if "id" in p}
        self.avatars: dict[str, dict] = {}
        self.avatar_alias: dict[str, str] = {}
        for a in g("avatars"):
            self.avatars[a["id"]] = a
            for al in a.get("aliases") or []:
                self.avatar_alias[al] = a["id"]
        self.voices = {v["id"]: v for v in g("voices") if "id" in v}
        self.voice_names = set(self.voices) | {v.get("prompt") for v in self.voices.values() if v.get("prompt")}
        self.gestures: dict[str, dict] = {}
        self.gesture_alias: dict[str, str] = {}
        for x in g("gestures"):
            self.gestures[x["id"]] = x
            for al in x.get("aliases") or []:
                self.gesture_alias[al] = x["id"]
        self.expressions = {e["id"]: e for e in g("expressions") if "id" in e}
        self.expr_native = {n: e["id"] for e in self.expressions.values() for n in (e.get("vrm0") or []) if n != e["id"]}
        ids = lambda k: [x["id"] for x in g(k) if "id" in x]  # noqa: E731
        self.lighting = ids("lighting_presets")
        self.graphics = ids("graphics")
        self.sfx, self.props, self.sets = ids("sfx"), ids("props"), ids("sets")
        self.marks, self.cameras, self.shot_types = ids("marks"), ids("cameras"), ids("camera_shot_types")
        self.shot_type_recs = {x["id"]: x for x in g("camera_shot_types") if "id" in x}
        self.graphic_recs = {x["id"]: x for x in g("graphics") if "id" in x}
        # named things an actor can look/point at besides cast, props and 'camera'
        self.set_targets = set(self.marks)
        self.stage_marks: tuple | None = None   # (set file, presenter marks, marks + prop anchors)
        self.stage_screens: tuple | None = None  # (set file, screen ids) of the scene's stage set
        for st in g("sets"):
            for k in ("targets", "marks"):
                v = st.get(k)
                self.set_targets |= set(v) if isinstance(v, (list, dict)) else set()
        self.motion_clips = {m["id"]: m for m in g("motion_clips") if "id" in m}
        self.layouts = ids("layouts")
        rep = caps.get("replay") if isinstance(caps.get("replay"), Mapping) else {}
        self.replay_layouts = [x["id"] if isinstance(x, Mapping) else x for x in rep.get("layouts") or []]
        self.replay_speeds = rep.get("speeds")
        self.components = {c.get("id") or c.get("name"): c for c in g("components")}
        self.blocked = {k: c for k, c in self.components.items() if c.get("status") == "blocked" or c.get("commercial_ok") is False}
        self.poses = _pose_names()

    def avatar(self, ref: str) -> dict | None:
        rec = self.avatars.get(ref) or self.avatars.get(self.avatar_alias.get(ref, ""))
        if rec is None and ref in self.presenters:   # bare '<presenter>' = its default variant (avatars.resolve_ref)
            default = self.presenters[ref].get("avatar")
            if isinstance(default, str) and default != ref:
                rec = self.avatars.get(default) or self.avatars.get(self.avatar_alias.get(default, ""))
        return rec


def _registry(caps: dict | None, show: str | None) -> tuple[_Reg | None, list[Issue]]:
    if caps is not None:
        return _Reg(caps), []
    try:
        from starforge.registry import RegistryError, describe
    except Exception as e:  # pragma: no cover - registry is part of the engine
        return None, [make("I_REGISTRY_UNAVAILABLE", "", f"registry checks skipped: {e}", severity="info")]
    try:
        return _Reg(describe(show=show)), []
    except RegistryError:
        try:
            return _Reg(describe()), []
        except Exception as e:  # pragma: no cover
            return None, [make("I_REGISTRY_UNAVAILABLE", "", f"registry checks skipped: {e}", severity="info")]
    except Exception as e:  # pragma: no cover - never let a studio data problem crash validation
        return None, [make("I_REGISTRY_UNAVAILABLE", "", f"registry checks skipped: {e}", severity="info")]


def _cue_table(doc: dict) -> tuple[dict, bool, float]:
    """(cue table, estimated?, scene end). Real timing when every line has it, else a text estimate."""
    lines = [ln for _, ln in _items(doc, "lines")]
    if lines and all(isinstance(ln.get("timing"), Mapping) for ln in lines):
        try:
            table = _tr.cue_table_from_lines(lines)
            end = max((v["end"] for v in table.values()), default=0.0)
            return table, False, float(doc.get("duration") or end)
        except (KeyError, TypeError, ValueError):
            pass
    table, t, prev_end = {}, 0.0, 0.0
    for ln in lines:
        lid = ln.get("id")
        if not isinstance(lid, str):
            continue
        pb = ln.get("pause_before")
        start = prev_end + (pb if isinstance(pb, (int, float)) else DEFAULT_PAUSE)
        ov = ln.get("overlap_prev")
        if isinstance(ov, (int, float)) and ov > 0:
            start = max(0.0, prev_end - ov)
        toks = _cues._norm(str(ln.get("tts_text") or ln.get("text") or ""))
        dur = max(0.5, len(toks) / WORDS_PER_SECOND + 0.2)
        step = dur / max(1, len(toks))
        words = [{"word": w, "start": round(start + k * step, 6), "end": round(start + (k + 1) * step, 6)}
                 for k, w in enumerate(toks)]
        table[lid] = {"start": round(start, 6), "end": round(start + dur, 6), "words": words}
        prev_end = max(prev_end, start + dur)
        t = prev_end
    return table, True, float(doc.get("duration") or t)


def _resolve_all(doc: dict, table: dict) -> dict[str, float]:
    markers = doc.get("markers") if isinstance(doc.get("markers"), Mapping) else {}
    out = {}
    for path, ref in _tr.iter_time_refs(doc):
        try:
            out[path] = _tr.resolve(ref, table, markers)
        except (_tr.TimeRefError, Exception):
            continue
    return out


def _scene_renderer(doc: Mapping) -> tuple[str, set | None]:
    """(renderer id, gestures it implements or None) for the backend plan_shots would compile this scene for:
    env STARFORGE_RENDERER, else the show config's ``stage.renderer``, else legacy
    (:func:`starforge.render.resolve_backend` without an explicit argument). The legacy studio renderer's
    support comes from the registry ``backends`` table; the stage renderer's from its own gesture library
    (the list its strict preflight checks), so validate predicts the refusals of the plan it precedes."""
    try:
        from starforge.render import resolve_backend
        from starforge.render.capabilities import backend_caps
        backend = resolve_backend(doc)
        renderer = backend_caps(backend).get("renderer") or RENDERER
    except Exception:   # unknown env value or unreadable caps: keep the historical default
        return RENDERER, None
    if renderer == RENDERER:
        return renderer, None
    try:
        from starforge.stage.controller import implemented_gestures, load_gesture_library
        return renderer, set(implemented_gestures(load_gesture_library()))
    except Exception:  # pragma: no cover - the stage library is engine data
        return renderer, None
