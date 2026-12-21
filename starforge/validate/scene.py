"""``validate_scene``: every problem in a ``starforge.scene/1`` document, as Issues. Never raises.

Levels (each includes the ones before it):

* ``schema`` pydantic schema only (``starforge.spec.schema_issues``).
* ``refs``   + internal consistency (ids, speakers, actors, markers), registry references (show,
             presenter, avatar, voice, gesture, expression, lighting preset, pose, motion clip, set,
             mark, camera, sfx, graphic, replay layout), word time refs against the line text, files
             the scene points at, and embedded/linked replay programs (``replay.validate_events``).
* ``plan``   + timing sanity (span order, per-actor gesture overlap, events past the end, caption
             overlap), the licence gate (avatar approval and commercial flag, blocked components,
             media licences) and renderer support (``W_BACKEND_UNSUPPORTED``).
* ``preview`` same checks as ``plan``; the level render_preview uses.
* ``final``  + the publish gate render_final uses (the same rule as describe avatars[].publish_ok): an
             avatar whose presenter-profile variant is not ``approved`` (candidate / unverified /
             unregistered) is an error (``E_AVATAR_CANDIDATE_FINAL``) instead of a warning
             (``W_AVATAR_CANDIDATE``), and one whose conformance sidecar is not ``approved`` is an error
             (``E_AVATAR_UNAPPROVED_FINAL``) instead of ``W_AVATAR_UNAPPROVED``.

Registry data comes from :func:`starforge.registry.describe` (pass ``registry=`` to reuse one).
Without resolved audio, plan-level timing uses an estimate from the text and says so in the message.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from starforge import spec as _spec
from starforge.replay import cues as _cues
from starforge.spec import timeref as _tr

from .issues import Issue, as_issues, dedupe, make, problem_pointer, suggest
from .jsonpatch import PatchError, apply_op
from .paths import inside, nearby_files

from starforge.project import ENGINE, ROOT
LEVELS = ("schema", "refs", "plan", "preview", "final")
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


def _stage_set_file(doc: Mapping, reg: _Reg) -> tuple[Path | None, str | None]:
    """(stage set file, pointer it came from) the stage renderer would build: the scene's ``stage.set`` when it
    names an existing stage file, else (no ``stage.set``) the show config's ``stage.set``; None otherwise
    (a registry set id, a missing file: the registry check reports those)."""
    st = _str(_obj(doc, "stage").get("set"))
    if st:
        if st in reg.sets:
            return None, None
        sp = _studio_path(st)
        return (sp, "/stage/set") if sp is not None and sp.is_file() else (None, None)
    if _scene_renderer(doc)[0] == RENDERER:   # the legacy studio renderer ignores the show's stage set
        return None, None
    show = reg.shows.get(doc.get("show")) if isinstance(doc.get("show"), str) else None
    cfg_rel = _str((show or {}).get("config"))
    cfg_p = _studio_path(cfg_rel) if cfg_rel else None
    if cfg_p is None or not cfg_p.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    rel = _str((cfg.get("stage") or {}).get("set")) if isinstance(cfg, Mapping) and isinstance(cfg.get("stage"), Mapping) else None
    sp = _studio_path(rel) if rel else None
    return (sp, "/stage") if sp is not None and sp.is_file() else (None, None)


def _apply_stage_set(doc: Mapping, reg: _Reg) -> list[Issue]:
    """A scene on a stage set file (``starforge.stage_set/1``) is checked against THAT set: its marks replace the
    registry's legacy studio marks for ``cast[].mark`` / ``props[].mark``, and its named look targets (screens
    such as ``replay``, ``monitor`` = the primary screen, ``desk``, anchors, ``camera_main``, ``look_targets``)
    become valid gaze / gesture / replay-look targets. Mutates ``reg`` (built per validation call).
    ``cast[].mark`` must name one of the set's presenter marks. ``props[].mark`` passes when it names a set mark
    or prop anchor and otherwise falls back to the registry rule: the stage renderer places props on its prop
    anchors by prop id, so a prop mark is advisory there."""
    sp, ptr = _stage_set_file(doc, reg)
    if sp is None:
        return []
    try:
        from starforge.stage import set_spec
        anchors = set_spec.set_anchors(set_spec.load_set(sp))
    except Exception as e:   # set_spec.SetSpecError and friends: the stage preflight reports the details
        return [make("E_SET_SCHEMA", ptr, f"stage set {sp.relative_to(ROOT).as_posix()!r} does not load: "
                     f"{type(e).__name__}: {e}", got=sp.relative_to(ROOT).as_posix())]
    marks = [m for m in anchors.get("marks") or {} if isinstance(m, str)]
    prop_anchors = [a for a in anchors.get("props") or {} if isinstance(a, str)]
    if marks:
        reg.stage_marks = (sp.relative_to(ROOT).as_posix(), marks, marks + prop_anchors)
    reg.stage_screens = (sp.relative_to(ROOT).as_posix(),
                         sorted(k for k in anchors.get("screens") or {} if isinstance(k, str)))
    reg.set_targets = set(marks) | {t for t in (anchors.get("look_targets") or {}) if isinstance(t, str)} | \
        set(prop_anchors)
    return []


# --------------------------------------------------------------------------------------- refs level
def _mark_issue(path: str, mark: Any, reg: _Reg, *, prop: bool = False) -> list[Issue]:
    m = _str(mark)
    if not m:
        return []
    if reg.stage_marks:   # the scene is on a stage set file (_apply_stage_set)
        set_file, cast_marks, prop_marks = reg.stage_marks
        if not prop:
            if m in cast_marks:
                return []
            return [make("E_UNKNOWN_MARK", path, f"mark {m!r} is not a presenter mark of the stage set {set_file!r}; "
                         f"known: {cast_marks}", got=m, candidates=cast_marks, allowed_ref=CAPS + "marks")]
        if m in prop_marks:
            return []
    if m in reg.marks:
        return []
    if reg.marks:
        return [make("E_UNKNOWN_MARK", path, f"mark {m!r} is not on any registry set; known: {reg.marks}", got=m,
                     candidates=reg.marks, allowed_ref=CAPS + "marks")]
    return [_unverified(path, "mark", m, "marks")]


_ENUM_DESC = re.compile(r"^\s*([A-Za-z0-9_]+(?:\s*\|\s*[A-Za-z0-9_]+)+)")


def _param_issues(base: str, params: Any, allowed: Mapping, what: str, allowed_ref: str,
                  *, check_values: bool = True) -> list[Issue]:
    """Unknown keys (did_you_mean + a safe rename fix) and, from the registry's one-line descriptions
    ('left|right', 'integer, default 1', 'seconds'), bad values (nearest-value fix)."""
    from starforge.spec.check import unknown_key_fix
    out: list[Issue] = []
    if not isinstance(params, Mapping):
        return out
    names = sorted(allowed)
    for k, v in params.items():
        p = f"{base}/{k}"
        if k not in allowed:
            dym = suggest(str(k), names, cutoff=0.6)
            fix, auto, note = (unknown_key_fix(params, str(k), p, dym[0], f"{base}/{dym[0]}") if dym else
                               ([{"op": "remove", "path": p}], False, ""))
            out.append(make("E_UNKNOWN_PARAM", p, f"{what} has no parameter {k!r}; "
                            + (f"allowed: {names}" if names else "it takes no parameters") + note, got=k,
                            did_you_mean=dym or None, fix=fix, auto_fixable=auto and len(dym) == 1,
                            allowed_ref=allowed_ref))
            continue
        if not check_values:
            continue
        desc = str(allowed.get(k) or "")
        em = _ENUM_DESC.match(desc)
        if em:
            choices = [c.strip() for c in em.group(1).split("|")]
            if v not in choices:
                dym = suggest(str(v), choices, cutoff=0.0)[:1] if isinstance(v, str) else choices[:1]
                out.append(make("E_PARAM_VALUE", p, f"{what}: {k!r} must be one of {choices}, got {v!r}", got=v,
                                did_you_mean=dym, fix=[{"op": "replace", "path": p, "value": dym[0]}],
                                auto_fixable=False, allowed_ref=allowed_ref))
        elif desc.startswith("integer"):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                good = int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 1
                out.append(make("E_PARAM_VALUE", p, f"{what}: {k!r} must be an integer >= 0 ({desc}), got {v!r}",
                                got=v, fix=[{"op": "replace", "path": p, "value": good}], auto_fixable=False,
                                allowed_ref=allowed_ref))
        elif desc.startswith("seconds"):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                out.append(make("E_PARAM_VALUE", p, f"{what}: {k!r} must be seconds >= 0, got {v!r}", got=v,
                                allowed_ref=allowed_ref))
    return out


def _shot_instance(shot: str, reg: _Reg, cast_ids: list, prop_ids: list) -> tuple[str, Any] | None:
    """(shot_type, subject) when ``shot`` is a per-subject instance name such as '<cu>_<cast id>'
    (from a shot type's ``maps_to`` template, or the leading token of a subject shot type)."""
    pool = {"actor": [c for c in cast_ids if isinstance(c, str)], "prop": [p for p in prop_ids if isinstance(p, str)]}
    for tid, rec in reg.shot_type_recs.items():
        subj = rec.get("subject")
        tmpl = rec.get("maps_to")
        if isinstance(tmpl, str) and "{" in tmpl:
            rx = "^" + re.sub(r"\\\{(\w+)\\\}", r"(?P<\1>[A-Za-z0-9_]+?)", re.escape(tmpl)) + "$"
            m = re.match(rx, shot)
            want = pool["prop"] if subj == "prop" else pool["actor"]
            if m and all(v in want for v in m.groupdict().values()):
                vals = list(m.groupdict().values())
                return tid, vals[0] if len(vals) == 1 else vals
        if subj in ("actor", "prop", "actor pair"):
            head = tid.split("_")[0]
            if shot.startswith(head + "_") and shot != tid:
                rest = shot[len(head) + 1:]
                if subj == "actor pair":
                    for k in range(1, rest.count("_") + 1):
                        parts = rest.split("_")
                        a, b = "_".join(parts[:k]), "_".join(parts[k:])
                        if a in pool["actor"] and b in pool["actor"]:
                            return tid, [a, b]
                elif rest in pool["actor" if subj == "actor" else "prop"]:
                    return tid, rest
    return None


def _camera_lock_issues(base: str, lk: Mapping, reg: _Reg, cast_ids: list, prop_ids: list) -> list[Issue]:
    out: list[Issue] = []
    cam, shot, subject = _str(lk.get("camera")), _str(lk.get("shot")), lk.get("subject")
    if cam and cam not in reg.cameras and cam not in reg.shot_types:
        if cam in cast_ids or cam in prop_ids:  # legacy (script v3) use: 'camera' names who to frame
            out.append(make("W_UNVERIFIED_REF", base + "/camera", f"camera {cam!r} names a cast member or prop, not a "
                            "camera; write the framing as 'shot' (a shot type) plus 'subject'", got=cam,
                            did_you_mean=[t for t, r in reg.shot_type_recs.items()
                                          if r.get("subject") == ("prop" if cam in prop_ids else "actor")][:3] or None,
                            auto_fixable=False, allowed_ref=CAPS + "camera_shot_types"))
        elif reg.cameras:
            out.append(make("E_UNKNOWN_CAMERA", base + "/camera", f"camera {cam!r} is not a registry camera; known: "
                            f"{reg.cameras}", got=cam, candidates=reg.cameras, allowed_ref=CAPS + "cameras"))
        else:
            out.append(_unverified(base + "/camera", "camera", cam, "cameras",
                                   f"; prefer 'shot' with a shot type from {reg.shot_types}"))
    rec = reg.shot_type_recs.get(shot or "")
    if shot and rec is None and shot not in reg.cameras:
        inst = _shot_instance(shot, reg, cast_ids, prop_ids)
        if inst is not None and (not reg.cameras or subject is None):
            tid, subj = inst
            fix = [{"op": "replace", "path": base + "/shot", "value": tid}]
            fix.append({"op": "replace" if "subject" in lk else "add", "path": base + "/subject", "value": subj})
            out.append(make("W_UNVERIFIED_REF", base + "/shot", f"shot {shot!r} is a per-subject camera name that the "
                            f"registry cannot verify" + ("" if reg.cameras else " (it lists no cameras yet)")
                            + f"; write it as shot {tid!r} with subject {subj!r}", got=shot, did_you_mean=[tid],
                            fix=fix, auto_fixable=False, allowed_ref=CAPS + "camera_shot_types"))
        else:
            cands = reg.shot_types + reg.cameras
            near = suggest(shot, reg.shot_types, cutoff=0.85)
            if reg.cameras or near:  # a registry camera list exists, or it is plainly a misspelt shot type
                out.append(make("E_UNKNOWN_CAMERA", base + "/shot", f"shot {shot!r} is not a shot type "
                                f"{reg.shot_types}" + (f" or a registry camera {reg.cameras}" if reg.cameras else ""),
                                got=shot, candidates=cands, allowed_ref=CAPS + "camera_shot_types"))
            else:  # may be a renderer camera instance the registry cannot list yet
                out.append(_unverified(base + "/shot", "shot", shot, "cameras",
                                       f"; it is not one of the shot types {reg.shot_types}",
                                       did_you_mean=suggest(shot, reg.shot_types, cutoff=0.5) or None,
                                       replace_with_match=False))
    if subject is None:
        return out
    p = base + "/subject"
    want = rec.get("subject") if rec else None
    names = [x for x in (subject if isinstance(subject, list) else [subject])]
    pool = cast_ids + prop_ids
    if rec is not None and want is None:
        out.append(make("E_CAMERA_SUBJECT", p, f"shot type {shot!r} frames no particular subject; remove 'subject'",
                        got=subject, fix=[{"op": "remove", "path": p}], auto_fixable=False))
        return out
    if want == "actor pair" and not (isinstance(subject, list) and len(subject) == 2 and subject[0] != subject[1]):
        out.append(make("E_CAMERA_SUBJECT", p, f"shot type {shot!r} needs two different cast ids, e.g. "
                        f"{cast_ids[:2]}", got=subject))
        return out
    if want == "screen":
        set_file, screens = reg.stage_screens or (None, [])
        if not isinstance(subject, str):
            out.append(make("E_CAMERA_SUBJECT", p, f"shot type {shot!r} frames one screen; give one screen id",
                            got=subject, fix=[{"op": "replace", "path": p, "value": names[0]}]
                            if names and isinstance(names[0], str) else None, auto_fixable=False))
        elif set_file is None:
            out.append(make("E_CAMERA_SUBJECT", p, f"shot type {shot!r} frames a screen of the scene's stage set, and "
                            "this scene is not on a stage set file (stage.set)", got=subject))
        elif subject not in screens:
            out.append(make("E_UNKNOWN_SUBJECT", p, f"subject {subject!r} is not a screen of the stage set "
                            f"{set_file!r}; known: {screens}", got=subject, candidates=screens, allowed_ref=None))
        return out
    if want in ("actor", "prop") and not isinstance(subject, str):
        out.append(make("E_CAMERA_SUBJECT", p, f"shot type {shot!r} frames one {want}; give one id", got=subject,
                        fix=[{"op": "replace", "path": p, "value": names[0]}] if names else None, auto_fixable=False))
        return out
    if want in ("actor", "actor pair"):
        pool = cast_ids
    elif want == "prop":
        pool = prop_ids
    for k, n in enumerate(names):
        if n not in pool:
            sp = f"{p}/{k}" if isinstance(subject, list) else p
            kind = {"actor": "cast id", "actor pair": "cast id", "prop": "declared prop id"}.get(want, "cast or prop id")
            out.append(make("E_UNKNOWN_SUBJECT", sp, f"subject {n!r} is not a {kind}; known: "
                            f"{[x for x in pool if isinstance(x, str)]}", got=n,
                            candidates=[x for x in pool if isinstance(x, str)], allowed_ref=None))
    return out


def _check_registry(doc: dict, reg: _Reg) -> list[Issue]:
    out: list[Issue] = []
    add = out.append
    show = _str(doc.get("show"))
    show_rec = None
    if show is not None:
        if show not in reg.shows:
            add(make("E_UNKNOWN_SHOW", "/show", f"show {show!r} is not in the registry (shows/registry.json); "
                     f"known: {sorted(reg.shows)}", got=show, candidates=reg.shows, allowed_ref=CAPS + "shows"))
        else:
            show_rec = reg.shows[show]
    show_outputs = (show_rec or {}).get("outputs") or {}
    show_presenters = [p.get("id") for p in (show_rec or {}).get("presenters", []) if isinstance(p, Mapping)]
    outputs = doc.get("outputs")
    if show_rec and isinstance(outputs, list):
        for i, o in enumerate(outputs):
            if isinstance(o, str) and o not in show_outputs:
                add(make("E_UNKNOWN_OUTPUT", f"/outputs/{i}", f"output {o!r} is not defined by show {show!r}; "
                         f"known: {sorted(show_outputs)}", got=o, candidates=show_outputs,
                         allowed_ref=CAPS + "layouts"))
    fps = doc.get("fps", 24)
    out_fps = sorted({o.get("fps") for o in show_outputs.values() if isinstance(o, Mapping) and o.get("fps")})
    if show_rec and out_fps and isinstance(fps, int) and fps not in out_fps:
        add(make("W_FPS_MISMATCH", "/fps", f"scene fps {fps} differs from the show's output fps {out_fps}; frames "
                 "would be resampled at assembly", got=fps, did_you_mean=[str(f) for f in out_fps],
                 fix=[{"op": "replace", "path": "/fps", "value": out_fps[0]}], auto_fixable=False))

    stage = _obj(doc, "stage")
    st = _str(stage.get("set"))
    if st and st not in reg.sets:
        sp = _studio_path(st)
        if sp is None or not sp.is_file():
            if reg.sets:
                add(make("E_UNKNOWN_SET", "/stage/set", f"set {st!r} is not in the registry and is not a stage "
                         f"file; known: {reg.sets}", got=st, candidates=reg.sets, allowed_ref=CAPS + "sets"))
            else:
                add(_unverified("/stage/set", "set", st, "sets", " (and it is not an existing stage file)"))
    if _str(stage.get("layout")) and reg.layouts and stage["layout"] not in reg.layouts:
        add(make("E_UNKNOWN_LAYOUT", "/stage/layout", f"layout {stage['layout']!r} is not known", got=stage["layout"],
                 candidates=reg.layouts, allowed_ref=CAPS + "layouts"))

    light = _obj(doc, "lighting")
    if _str(light.get("preset")) and light["preset"] not in reg.lighting:
        add(make("E_UNKNOWN_LIGHTING_PRESET", "/lighting/preset", f"lighting preset {light['preset']!r} is not in "
                 f"the registry; known: {reg.lighting}", got=light["preset"], candidates=reg.lighting,
                 allowed_ref=CAPS + "lighting_presets"))
    if _str(light.get("rig")):
        iss = _file_issue("E_FILE_MISSING", "/lighting/rig", light["rig"], "lighting rig", "*.json")
        if iss:
            add(iss)
    for i, m in _items(light, "moods"):
        if _str(m.get("preset")) and m["preset"] not in reg.lighting:
            p = f"/lighting/moods/{i}/preset"
            add(make("E_UNKNOWN_LIGHTING_PRESET", p, f"lighting preset {m['preset']!r} is not in the registry; "
                     f"known: {reg.lighting}", got=m["preset"], candidates=reg.lighting,
                     allowed_ref=CAPS + "lighting_presets"))

    # cast
    for i, c in _items(doc, "cast"):
        base = f"/cast/{i}"
        cid = _str(c.get("id"))
        pres = _str(c.get("presenter"))
        avatar = _str(c.get("avatar"))
        if pres is not None and pres not in reg.presenters:
            add(make("E_UNKNOWN_PRESENTER", base + "/presenter", f"presenter {pres!r} has no presenters/<id>/"
                     f"profile.json; known: {sorted(reg.presenters)}", got=pres, candidates=reg.presenters,
                     allowed_ref=CAPS + "presenters"))
        elif pres is None and cid and cid not in reg.presenters and avatar is None:
            add(make("E_UNKNOWN_PRESENTER", base + "/id", f"cast id {cid!r} is not a registry presenter and no "
                     "'presenter' or 'avatar' is given, so no avatar can be chosen", got=cid,
                     candidates=reg.presenters, replace_with_match=False, allowed_ref=CAPS + "presenters",
                     fix=None))
        pid = pres or cid
        if pid in reg.presenters and show_presenters and pid not in show_presenters:
            add(make("W_PRESENTER_NOT_IN_SHOW", base, f"presenter {pid!r} is not part of show {show!r} "
                     f"({show_presenters})", got=pid))
        if avatar is not None:
            if avatar.lower().endswith(".vrm"):
                iss = _file_issue("E_AVATAR_FILE_MISSING", base + "/avatar", avatar, "avatar file", "*.vrm")
                if iss:
                    add(iss)
            elif reg.avatar(avatar) is None:
                cands = list(reg.avatars) + list(reg.avatar_alias)
                dym = suggest(avatar, cands, cutoff=0.5)
                canon = list(dict.fromkeys(reg.avatar_alias.get(d, d) for d in dym))
                add(make("E_UNKNOWN_AVATAR", base + "/avatar", f"avatar {avatar!r} is not in the registry; known: "
                         f"{sorted(reg.avatars)} (aliases: {sorted(reg.avatar_alias)})", got=avatar,
                         did_you_mean=canon or None, allowed_ref=CAPS + "avatars"))
            else:
                rec = reg.avatar(avatar)
                if avatar not in reg.avatars and avatar not in reg.presenters:   # bare presenter = documented form
                    add(make("W_AVATAR_ALIAS", base + "/avatar", f"{avatar!r} is an alias; the canonical avatar id "
                             f"is {rec['id']!r}", got=avatar, did_you_mean=[rec["id"]], allowed_ref=CAPS + "avatars"))
                if rec.get("exists") is False:
                    add(make("E_AVATAR_FILE_MISSING", base + "/avatar", f"avatar {avatar!r} points at "
                             f"{rec.get('path')!r}, which is missing", got=avatar))
                if pid in reg.presenters and rec.get("presenter") and rec["presenter"] != pid:
                    add(make("W_AVATAR_PRESENTER_MISMATCH", base + "/avatar", f"avatar {avatar!r} belongs to "
                             f"presenter {rec['presenter']!r}, not {pid!r}", got=avatar))
        elif pid in reg.presenters and not reg.presenters[pid].get("avatar"):
            add(make("E_UNKNOWN_AVATAR", base + "/avatar", f"presenter {pid!r} has no default avatar; set 'avatar'",
                     allowed_ref=CAPS + "avatars"))
        voice = c.get("voice")
        if isinstance(voice, str):
            if voice == "profile":
                if pid in reg.presenters and not reg.presenters[pid].get("voice"):
                    add(make("E_NO_PROFILE_VOICE", base + "/voice", f"presenter {pid!r} has no voice in its "
                             "profile; give an explicit voice", got=voice))
                elif pid not in reg.presenters and pid is not None:
                    add(make("E_NO_PROFILE_VOICE", base + "/voice", f"'profile' needs a registry presenter; "
                             f"{pid!r} is not one", got=voice))
            elif voice not in reg.voice_names:
                add(make("W_UNKNOWN_VOICE", base + "/voice", f"voice {voice!r} is not a registry voice id or "
                         "known prompt; the TTS engine must know it by name", got=voice,
                         candidates=sorted(reg.voice_names | {"profile"}), allowed_ref=CAPS + "voices",
                         auto_fixable=False))
        out.extend(_mark_issue(base + "/mark", c.get("mark"), reg))

    prop_ids = [p.get("id") for _, p in _items(doc, "props")]
    for i, pr in _items(doc, "props"):
        asset = _str(pr.get("asset"))
        if asset and asset not in reg.props:
            sp = _studio_path(asset)
            if sp is None or not sp.exists():
                if reg.props:
                    add(make("E_UNKNOWN_PROP_ASSET", f"/props/{i}/asset", f"prop asset {asset!r} is not in the "
                             f"registry and is not an existing file; known: {reg.props}", got=asset,
                             candidates=reg.props, allowed_ref=CAPS + "props"))
                else:
                    add(_unverified(f"/props/{i}/asset", "prop asset", asset, "props",
                                    " (and it is not an existing file)"))
        out.extend(_mark_issue(f"/props/{i}/mark", pr.get("mark"), reg, prop=True))

    tracks = _obj(doc, "tracks")
    vocab_note = ""
    if show_rec is not None and not show_rec.get("vocab"):
        vocab_note = (f"; show {show!r} has no show vocabulary file (shows/<id>/vocab.json), so show-specific "
                      "gestures are unknown to the registry")
    for i, gst in _items(tracks, "gestures"):
        name = _str(gst.get("gesture"))
        p = f"/tracks/gestures/{i}/gesture"
        if name is None:
            continue
        if name in reg.gesture_alias and name not in reg.gestures:
            canon = reg.gesture_alias[name]
            add(make("W_GESTURE_ALIAS", p, f"{name!r} is an alias; the canonical gesture id is {canon!r}",
                     got=name, did_you_mean=[canon], allowed_ref=CAPS + "gestures"))
        elif name not in reg.gestures:
            add(make("E_UNKNOWN_GESTURE", p, f"gesture {name!r} is not in the registry; known: "
                     f"{sorted(reg.gestures)}{vocab_note}", got=name,
                     candidates=list(reg.gestures) + list(reg.gesture_alias), allowed_ref=CAPS + "gestures"))
        rec = reg.gestures.get(reg.gesture_alias.get(name, name))
        if rec is not None and "params" in gst and gst["params"] is not None:
            out.extend(_param_issues(f"/tracks/gestures/{i}/params", gst["params"], rec.get("params") or {},
                                     f"gesture {rec['id']!r}", CAPS + "gestures"))
    cast_ids = [c.get("id") for _, c in _items(doc, "cast")]
    targets = set(cast_ids) | set(prop_ids) | {"camera"} | reg.set_targets
    for name in ("gaze", "gestures"):
        for i, ent in _items(tracks, name):
            t = ent.get("target")
            if isinstance(t, str) and t and t not in targets:
                p = f"/tracks/{name}/{i}/target"
                dym = suggest(t, sorted(x for x in targets if isinstance(x, str)))
                where = (f"named set targets: {sorted(reg.set_targets)}" if reg.set_targets else
                         "the registry defines no named set targets")
                add(make("E_UNKNOWN_TARGET", p, f"target {t!r} is not a cast id, a declared prop, 'camera' or a "
                         f"named set target ({where}); the actor would look at nothing", got=t,
                         did_you_mean=dym or None, allowed_ref=CAPS + "marks"))
    for i, e in _items(tracks, "expressions"):
        name = _str(e.get("expression"))
        p = f"/tracks/expressions/{i}/expression"
        if name is None or name in reg.expressions:
            continue
        if name in reg.expr_native:
            canon = reg.expr_native[name]
            add(make("E_UNKNOWN_EXPRESSION", p, f"{name!r} is a VRM 0.x native name; scenes use canonical VRM 1.0 "
                     f"names: {canon!r}", got=name, did_you_mean=[canon], allowed_ref=CAPS + "expressions"))
        else:
            add(make("E_UNKNOWN_EXPRESSION", p, f"expression {name!r} is not canonical; known: "
                     f"{sorted(reg.expressions)}", got=name, candidates=reg.expressions,
                     allowed_ref=CAPS + "expressions"))
    for i, m in _items(tracks, "motion"):
        pose, clip = _str(m.get("pose")), _str(m.get("clip"))
        if pose and reg.poses is not None and pose not in reg.poses:
            add(make("E_UNKNOWN_POSE", f"/tracks/motion/{i}/pose", f"pose {pose!r} is not in the motion core pose "
                     f"library; known: {sorted(reg.poses)}", got=pose, candidates=reg.poses))
        if clip and clip.startswith("lib:"):
            cid = clip[4:]
            if cid not in reg.motion_clips:
                lib = sorted(reg.motion_clips)
                add(make("E_UNKNOWN_MOTION_CLIP", f"/tracks/motion/{i}/clip", f"motion clip {cid!r} is not in the "
                         f"clip library" + (f"; known: {lib}" if lib else " (the library is empty; use a 'pose')"),
                         got=clip, did_you_mean=["lib:" + x for x in suggest(cid, lib)] or None,
                         allowed_ref=CAPS + "motion_clips"))
        elif clip:
            iss = _file_issue("E_FILE_MISSING", f"/tracks/motion/{i}/clip", clip, "motion clip")
            if iss:
                add(iss)
    cam = _obj(tracks, "camera")
    for i, lk in _items(cam, "locks"):
        out.extend(_camera_lock_issues(f"/tracks/camera/locks/{i}", lk, reg, cast_ids, prop_ids))
    for i, s in _items(tracks, "sfx"):
        nm = _str(s.get("name"))
        if nm and nm not in reg.sfx:
            if reg.sfx:
                add(make("E_UNKNOWN_SFX", f"/tracks/sfx/{i}/name", f"sfx {nm!r} is not in the registry; known: "
                         f"{reg.sfx}", got=nm, candidates=reg.sfx, allowed_ref=CAPS + "sfx"))
            else:
                add(_unverified(f"/tracks/sfx/{i}/name", "sfx", nm, "sfx"))
    for i, gr in _items(tracks, "graphics"):
        t = _str(gr.get("type"))
        if t and reg.graphics and t not in reg.graphics:
            add(make("E_UNKNOWN_GRAPHIC", f"/tracks/graphics/{i}/type", f"graphic type {t!r} is not known; known: "
                     f"{reg.graphics}", got=t, candidates=reg.graphics, allowed_ref=CAPS + "graphics"))
        grec = reg.graphic_recs.get(t or "")
        if grec is not None and isinstance(gr.get("params"), Mapping):
            fields = dict(grec.get("fields") or {})
            out.extend(_param_issues(f"/tracks/graphics/{i}/params", gr["params"], fields, f"graphic {t!r}",
                                     CAPS + "graphics", check_values=False))
        pres = _str(gr.get("presenter"))
        if pres and pres not in cast_ids and pres not in reg.presenters:
            add(make("W_UNKNOWN_PRESENTER", f"/tracks/graphics/{i}/presenter", f"graphic presenter {pres!r} is "
                     "neither a cast id nor a registry presenter", got=pres,
                     candidates=list(dict.fromkeys(cast_ids + list(reg.presenters)))))
    for i, r in _items(tracks, "replay"):
        lay = _str(r.get("layout"))
        if lay and reg.replay_layouts and lay not in reg.replay_layouts:
            add(make("E_UNKNOWN_REPLAY_LAYOUT", f"/tracks/replay/{i}/layout", f"replay layout {lay!r} is not "
                     f"known; known: {reg.replay_layouts}", got=lay, candidates=reg.replay_layouts,
                     allowed_ref=CAPS + "replay/layouts"))
    for i, b in _items(tracks, "broll"):
        if _str(b.get("path")):
            iss = _file_issue("E_FILE_MISSING", f"/tracks/broll/{i}/path", b["path"], "b-roll media")
            if iss:
                add(iss)
    vis = _obj(tracks, "visemes")
    if _str(vis.get("backend")):
        try:
            from starforge.lipsync import BACKENDS
        except Exception:  # pragma: no cover
            BACKENDS = ("rhubarb",)
        if vis["backend"] not in BACKENDS:
            add(make("E_UNKNOWN_VISEME_BACKEND", "/tracks/visemes/backend", f"viseme backend {vis['backend']!r} is "
                     f"not available; known: {list(BACKENDS)}", got=vis["backend"], candidates=BACKENDS))
    return out


def _line_tokens(line: Mapping) -> list[list[str]]:
    """Token lists the word refs of a line may match: its timed words when it has them (every token of
    each timed word, as in ``timeref.word_tokens``), plus the text and tts_text, because the resolver
    places a script word the recognizer misheard by aligning the script to the heard words."""
    out = []
    timing = line.get("timing") if isinstance(line.get("timing"), Mapping) else {}
    words = timing.get("words") if isinstance(timing.get("words"), list) else None
    if words:
        out.append([t for t, _, _ in _tr.word_tokens(words)])
    for key in ("text", "tts_text"):
        if isinstance(line.get(key), str):
            out.append(_cues._norm(line[key]))
    return out


def _count(seq: list[str], target: list[str]) -> int:
    n = len(target)
    return sum(1 for k in range(len(seq) - n + 1) if seq[k:k + n] == target) if n else 0


def _check_word_refs(doc: dict) -> list[Issue]:
    out: list[Issue] = []
    lines = {ln.get("id"): ln for _, ln in _items(doc, "lines")}
    for path, ref in _tr.iter_time_refs(doc):
        try:
            r = _tr.parse(ref)
        except _tr.TimeRefError:
            continue
        iss = _word_ref_issue(path, ref, r, lines)
        if iss:
            out.append(iss)
    return out


def _word_ref_issue(path: str, ref: Any, r: "_tr.Ref", lines: Mapping) -> Issue | None:
    """E_TIME_REF_OCCURRENCE / E_TIME_REF_WORD_NOT_FOUND for a word ref the line does not speak."""
    if r.kind != "line" or r.word is None or r.line not in lines:
        return None
    target = _cues._norm(r.word)
    variants = _line_tokens(lines[r.line])
    found = max((_count(v, target) for v in variants), default=0)
    if found >= r.occurrence:
        return None
    if found:
        return make("E_TIME_REF_OCCURRENCE", path, f"{r.word!r} occurs {found} time(s) in line {r.line!r}; "
                    f"#{r.occurrence} was requested", got=ref)
    n = max(1, len(target))
    grams = sorted({" ".join(v[k:k + n]) for v in variants for k in range(len(v) - n + 1)})
    dym = suggest(" ".join(target), grams)
    fix = None
    if dym:
        if isinstance(ref, str):
            new = _tr.Ref("line", line=r.line, word=dym[0], occurrence=1, offset=r.offset).text()
            fix = [{"op": "replace", "path": path, "value": new}]
        elif isinstance(ref, Mapping) and "phrase" in ref:
            fix = [{"op": "replace", "path": path + "/phrase", "value": dym[0]}]
    return make("E_TIME_REF_WORD_NOT_FOUND", path, f"time ref {ref!r}: {r.word!r} is not spoken in line "
                f"{r.line!r} ({lines[r.line].get('text')!r})", got=ref, did_you_mean=dym or None, fix=fix)


def _replay_program_issues(doc: dict, reg: _Reg | None) -> list[Issue]:
    from starforge.replay.timeline import DEFAULT_SPEEDS, ValidationError, validate_events
    out: list[Issue] = []
    table, _est, _end = _cue_table(doc)
    markers = doc.get("markers") if isinstance(doc.get("markers"), Mapping) else {}
    lines = {ln.get("id"): ln for _, ln in _items(doc, "lines")}
    for i, cue in _items(_obj(doc, "tracks"), "replay"):
        base = f"/tracks/replay/{i}/program"
        if isinstance(cue.get("frames"), str) and cue["frames"]:
            iss = _file_issue("E_REPLAY_INDEX", f"/tracks/replay/{i}/frames", cue["frames"], "replay frame bundle",
                              "index.json")
            if iss:
                out.append(iss)
        prog = cue.get("program")
        linked = isinstance(prog, str)
        if linked:
            iss = _file_issue("E_REPLAY_PROGRAM_MISSING", base, prog, "replay program", "program.json")
            if iss:
                out.append(iss)
                continue
            try:
                prog = json.loads(_studio_path(prog).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                out.append(make("E_JSON", base, f"replay program {cue['program']!r} is not readable JSON: {e}",
                                got=cue["program"]))
                continue
        if not isinstance(prog, Mapping):
            out.append(make("E_REPLAY_EVENT", base, "replay program must be an object with 'events'"))
            continue
        if "events" not in prog:
            out.append(make("E_REPLAY_EVENT", base + ("" if linked else "/events"), "replay program has no 'events' "
                            "list" + (f" (in {cue['program']})" if linked else ""), auto_fixable=False,
                            fix=None if linked else [{"op": "add", "path": base + "/events", "value": []}]))

        def at(sub: str) -> str:  # pointer for a problem inside the program
            return base if linked else base + sub

        def note(sub: str) -> str:
            return f" (in {cue['program']}#{sub or '/'})" if linked else ""

        speeds = prog.get("speeds") or (reg.replay_speeds if reg and reg.replay_speeds else DEFAULT_SPEEDS)
        dur = prog.get("duration") if isinstance(prog.get("duration"), (int, float)) else None
        for key in ("events", "portrait_events"):
            if key not in prog:
                continue
            evs = prog[key]
            resolved = evs
            if isinstance(evs, list):
                resolved = []
                for k, ev in enumerate(evs):
                    if not isinstance(ev, Mapping):
                        resolved.append(ev)
                        continue
                    ev2 = dict(ev)
                    if ev.get("at") is not None and (isinstance(ev["at"], (str, Mapping)) and not isinstance(ev["at"], bool)):
                        sub = f"/{key}/{k}/at"
                        secs, issues = _event_time(at(sub), ev["at"], table, markers, lines, doc)
                        for iss in issues:
                            iss.message += note(sub)
                        out.extend(issues)
                        ev2["at"] = secs if secs is not None else 0.0
                    out.extend(_sync_issues(ev, f"/{key}/{k}", at, note, table, markers, lines, doc))
                    out.extend(_studio_event_issues(ev, f"/{key}/{k}", at, note, reg, doc))
                    resolved.append(ev2)
            try:
                validate_events(resolved, clip_duration=dur, speeds=speeds)
            except ValidationError as e:
                out.extend(_replay_problems(e.problems, key, evs, speeds, at, note))
            except Exception as e:  # malformed beyond what the validator expects
                out.append(make("E_REPLAY_EVENT", at(f"/{key}"), f"{key}: {type(e).__name__}: {e}"))
            if key == "events" and isinstance(evs, list):
                out.extend(_label_zone_issues(evs, prog, cue, doc, at, note))
    return out


def _label_zone_issues(evs: list, prog: Mapping, cue: Mapping, doc: Mapping, at, note) -> list[Issue]:
    """W_REPLAY_LABEL_OVERLAP: a telestrator label under the replay chrome (bug, status tag, transport) or the
    clip's declared burnt-in HUD (program.clip.hud_regions), where it would be covered or unreadable."""
    try:
        from starforge.replay import safe_zones
        theme = safe_zones.show_theme(doc.get("show"))
        hits = safe_zones.label_zone_issues(evs, prog, theme, layout=str(cue.get("layout") or "monitor"))
    except Exception:   # fonts / imaging unavailable: the renderer still draws; nothing to report here
        return []
    out = []
    for h in hits:
        sub = f"/events/{h['index']}/position"
        out.append(make("W_REPLAY_LABEL_OVERLAP", at(sub), f"label {h['id']!r} (box {h['box']}) overlaps the "
                        f"{h['zone']} (box {h['zone_box']}), which covers it or makes it unreadable; move "
                        "'position' (and 'align') clear of the replay bug, the status tag and the clip's HUD"
                        + note(sub), got=evs[h["index"]].get("position"), auto_fixable=False))
    return out


def _sync_issues(ev: Mapping, sub: str, at, note, table: dict, markers: Mapping, lines: Mapping,
                 doc: Mapping) -> list[Issue]:
    """A ``replay`` event's ``sync`` ({source_time, at}: the source moment that must land on a time ref; the
    replay's start is solved from it on the real timing, see spec.compile.resolve_replay_program)."""
    if "sync" not in ev:
        return []
    sy, p = ev.get("sync"), at(sub + "/sync")
    if ev.get("type") != "replay":
        return [make("E_REPLAY_EVENT", p, f"'sync' is only defined for 'replay' events (got {ev.get('type')!r})"
                     + note(sub), got=ev.get("type"))]
    if not isinstance(sy, Mapping) or not isinstance(sy.get("source_time"), (int, float)) or             isinstance(sy.get("source_time"), bool) or sy.get("at") is None:
        return [make("E_REPLAY_EVENT", p, "sync must be {source_time: seconds in the clip, at: a time ref}"
                     + note(sub), got=sy)]
    out: list[Issue] = []
    end, start = ev.get("end"), ev.get("start")
    if isinstance(end, (int, float)) and not sy["source_time"] < end:
        out.append(make("E_REPLAY_EVENT", p, f"sync.source_time {sy['source_time']} must be before the replay's end "
                        f"{end}" + note(sub), got=sy["source_time"]))
    if isinstance(start, (int, float)) and sy["source_time"] < start:
        out.append(make("E_REPLAY_EVENT", p, f"sync.source_time {sy['source_time']} is before the replay's start "
                        f"{start}; start is the earliest source time the solved start may take" + note(sub),
                        got=sy["source_time"]))
    if isinstance(sy["at"], (str, Mapping)):
        _secs, issues = _event_time(at(sub + "/sync/at"), sy["at"], table, markers, lines, doc)
        for iss in issues:
            iss.message += note(sub + "/sync/at")
        out.extend(issues)
    return out


def _event_time(path: str, ref: Any, table: dict, markers: Mapping, lines: Mapping,
                doc: Mapping) -> tuple[float | None, list[Issue]]:
    """Seconds for a replay event's cue-ref ``at`` (the same time refs scenes use), plus any issues."""
    from starforge.spec.check import _unknown_line_issue, time_ref_issue
    try:
        r = _tr.parse(ref)
    except _tr.TimeRefError as e:
        return None, as_issues([time_ref_issue(path, ref, e, doc)], source=SOURCE)
    if r.kind == "line" and r.line not in lines:
        valid = [x for x in lines if isinstance(x, str) and _tr.ID_RE.match(x)]
        return None, as_issues([_unknown_line_issue(path, ref, r, valid, list(markers))], source=SOURCE)
    w = _word_ref_issue(path, ref, r, lines)
    if w is not None:
        return None, [w]
    try:
        return _tr.resolve(r, table, markers), []
    except _tr.TimeRefError as e:
        return None, as_issues([e.issue(path)], source=SOURCE)


def _studio_event_issues(ev: Mapping, sub: str, at, note, reg: _Reg | None, doc: Mapping) -> list[Issue]:
    """STUDIO pass-through events (gesture, look, camera) checked like the scene's own tracks."""
    out: list[Issue] = []
    typ = ev.get("type")
    if typ not in ("gesture", "look", "camera"):
        return out
    cast = [c for _, c in _items(doc, "cast")]
    actors = [c.get("id") for c in cast] + [c.get("presenter") for c in cast if c.get("presenter")]
    actors = [a for a in dict.fromkeys(actors) if isinstance(a, str)]
    props = [p.get("id") for _, p in _items(doc, "props") if isinstance(p.get("id"), str)]

    def issue(code, field_, msg, value, cands=None, **kw):
        p = at(f"{sub}/{field_}")
        out.append(make(code, p, msg + note(f"{sub}/{field_}"), got=value, candidates=cands,
                        replace_with_match=p != at("") and code.startswith("E_"), **kw))

    if typ in ("gesture", "look"):
        akey = "actor" if "actor" in ev or "presenter" not in ev else "presenter"
        a = ev.get(akey)
        if a not in actors:
            issue("E_UNKNOWN_ACTOR", akey, f"replay {typ} {akey} {a!r} is not in the cast {actors}", a, actors)
    if typ == "gesture" and reg is not None:
        g = ev.get("gesture")
        if isinstance(g, str) and g not in reg.gestures and g not in reg.gesture_alias:
            issue("E_UNKNOWN_GESTURE", "gesture", f"replay gesture {g!r} is not in the registry; known: "
                  f"{sorted(reg.gestures)}", g, list(reg.gestures) + list(reg.gesture_alias),
                  allowed_ref=CAPS + "gestures")
    if typ == "look":
        t = ev.get("target")
        ok = set(actors) | set(props) | {"camera", "monitor"} | (reg.set_targets if reg else set())
        if not isinstance(t, str) or t not in ok:
            issue("W_UNKNOWN_TARGET", "target", f"replay look target {t!r} is not a cast id, a declared prop, "
                  "'camera' or 'monitor'", t, sorted(ok))
    if typ == "camera" and reg is not None:
        ckey = "camera" if "camera" in ev or "shot" not in ev else "shot"
        c = ev.get(ckey)
        if not isinstance(c, str) or (c not in reg.cameras and c not in reg.shot_types):
            if reg.cameras or not isinstance(c, str):
                issue("E_UNKNOWN_CAMERA", ckey, f"replay camera {c!r} is not a registry camera or shot type",
                      c, reg.cameras + reg.shot_types, allowed_ref=CAPS + "cameras")
            else:
                p = at(f"{sub}/{ckey}")
                out.append(_unverified(p, "replay camera", c, "cameras", note(f"{sub}/{ckey}")))
    return out


_ERASE_RE = re.compile(r"^event \((?P<id>[^)]*)\): target (?P<t>.+) does not exist")


def _replay_problems(problems, key: str, evs: Any, speeds, at, note) -> list[Issue]:
    """validate_events problem strings -> Issues pointing at the field, with nearest-value fixes."""
    out: list[Issue] = []
    evs = evs if isinstance(evs, list) else []
    allowed = sorted(float(s) for s in speeds)
    for prob in problems:
        sub = problem_pointer(prob, list_keys={"event": key})
        m = _ERASE_RE.match(prob)
        if m:
            idx = next((k for k, e in enumerate(evs) if isinstance(e, Mapping) and str(e.get("id")) == m["id"]), None)
            if idx is not None:
                sub = f"/{key}/{idx}/target"
        if not sub.startswith(f"/{key}"):
            sub = f"/{key}" + sub if sub else f"/{key}"
        fix, dym = None, None
        if sub.endswith("/speed"):
            try:
                idx = int(sub.split("/")[2])
                v = evs[idx].get("speed")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    best = min(allowed, key=lambda s: abs(s - v))
                    dym = [str(best)]
                    fix = [{"op": "replace", "path": at(sub), "value": best}]
            except (ValueError, IndexError, AttributeError):
                pass
        p = at(sub)
        out.append(make("E_REPLAY_EVENT", p, prob + note(sub), source="starforge.replay", did_you_mean=dym,
                        fix=fix if p != at("") else None, auto_fixable=False))
    return out


# --------------------------------------------------------------------------------------- plan level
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


def _check_timing(doc: dict) -> list[Issue]:
    out: list[Issue] = []
    table, est, end = _cue_table(doc)
    times = _resolve_all(doc, table)
    sfx = " (times estimated from the text; re-validate after the audio stage for exact checks)" if est else ""
    sev_order = "warning" if est else "error"
    # spans: from/at must not come after to
    seen_spans = set()
    for path in sorted(times):
        if path.endswith("/to"):
            base = path[:-3]
            for k in ("/from", "/at"):
                if base + k in times and times[base + k] > times[path] + 1e-6 and base not in seen_spans:
                    seen_spans.add(base)
                    out.append(make("E_TIME_ORDER", path, f"span ends at {times[path]:.3f}s, before it starts at "
                                    f"{times[base + k]:.3f}s{sfx}", severity=sev_order, got=times[path]))
    # events past the end (only against a declared or derived scene duration)
    if end > 0 and isinstance(doc.get("duration"), (int, float)):
        for path, t in times.items():
            if t > end + 1e-3 and not path.startswith("/markers/"):
                out.append(make("W_EVENT_PAST_END", path, f"resolves to {t:.3f}s, after the scene ends at "
                                f"{end:.3f}s{sfx}", got=round(t, 3)))
    # gesture overlap per actor
    by_actor: dict[str, list] = {}
    for i, g in _items(_obj(doc, "tracks"), "gestures"):
        a, p = g.get("actor"), f"/tracks/gestures/{i}/at"
        if isinstance(a, str) and a not in _GROUPS and p in times:
            hold = g.get("hold") if isinstance(g.get("hold"), (int, float)) else DEFAULT_GESTURE_HOLD
            by_actor.setdefault(a, []).append((times[p], hold, i))
    for a, gs in by_actor.items():
        gs.sort()
        for (t0, h0, i0), (t1, _h1, i1) in zip(gs, gs[1:]):
            if t1 < t0 + h0 - 1e-6:
                out.append(make("W_GESTURE_OVERLAP", f"/tracks/gestures/{i1}/at", f"{a!r} starts a gesture at "
                                f"{t1:.3f}s while gesture /tracks/gestures/{i0} (at {t0:.3f}s, hold {h0:g}s) is still "
                                f"held; the later one cuts it short{sfx}", got=round(t1, 3)))
    # simultaneous captions
    if not est:
        cap = _obj(doc, "captions")
        limit = cap.get("max_simultaneous") if isinstance(cap.get("max_simultaneous"), int) else 3
        spans = sorted((v["start"], v["end"], k) for k, v in table.items())
        ids = [ln.get("id") for _, ln in _items(doc, "lines")]
        for s, _e, lid in spans:
            active = [k for (s2, e2, k) in spans if s2 <= s + 1e-6 and e2 > s + 1e-6]
            if len(active) > limit:
                idx = ids.index(lid) if lid in ids else 0
                out.append(make("E_OVERLAP_LIMIT", f"/lines/{idx}", f"{len(active)} lines overlap at {s:.3f}s "
                                f"({active}); captions show at most {limit} at once", got=len(active)))
                break
    return out


def _variant_of(ref: str, rec: Mapping | None, reg: _Reg) -> tuple[str | None, dict | None]:
    """(``<presenter>@<variant>``, describe -> presenters[].variants[v]) for an avatar reference."""
    for r in (ref, (rec or {}).get("id")):
        if isinstance(r, str) and "@" in r:
            pid, var = r.split("@", 1)
            spec = ((reg.presenters.get(pid) or {}).get("variants") or {}).get(var)
            if isinstance(spec, Mapping):
                return f"{pid}@{var}", dict(spec)
    return None, None


def _variant_gate(ref: str, rec: Mapping | None, reg: _Reg, p: str, pid: str | None, level: str) -> list[Issue]:
    """Profile-variant approval: candidate/unverified works in previews, blocks level 'final'."""
    vid, spec = _variant_of(ref, rec, reg)
    status = (spec or {}).get("status") or ("unverified" if spec else "unregistered")
    if status == "approved":
        return []
    if status == "rejected":
        return [make("E_AVATAR_REJECTED", p, f"avatar {vid!r} is marked 'rejected' in its presenter profile",
                     got=ref)]
    owner = vid.split("@", 1)[0] if vid else ((rec or {}).get("presenter") or pid)
    variants = (reg.presenters.get(owner) or {}).get("variants") or {}
    approved = sorted(((not s.get("default")), s["avatar"]) for s in variants.values()
                      if isinstance(s, Mapping) and s.get("status") == "approved" and s.get("avatar"))
    dym = [a for _d, a in approved] or None
    what = (f"avatar {vid!r} is a {status} variant" if vid else
            f"avatar {ref!r} is not a registered presenter variant")
    if level == "final":
        return [make("E_AVATAR_CANDIDATE_FINAL", p, f"{what}; render_final needs a variant whose presenter profile "
                     "status is 'approved' (a human approves it). Use an approved variant"
                     + (f" ({dym[0]!r})" if dym else "") + " or validate at level 'preview'", got=ref,
                     did_you_mean=dym, fix=[{"op": "add", "path": p, "value": dym[0]}] if dym else None,
                     auto_fixable=False, allowed_ref=CAPS + "presenters")]
    return [make("W_AVATAR_CANDIDATE", p, f"{what}; fine for previews, but validate level 'final' (render_final) "
                 "will refuse it until its presenter profile marks it 'approved'", got=ref, did_you_mean=dym,
                 replace_with_match=False, allowed_ref=CAPS + "presenters")]


def _check_licences(doc: dict, reg: _Reg, level: str = "plan") -> list[Issue]:
    out: list[Issue] = []
    for i, c in _items(doc, "cast"):
        pid = _str(c.get("presenter")) or _str(c.get("id"))
        ref = _str(c.get("avatar")) or (reg.presenters.get(pid) or {}).get("avatar")
        p = f"/cast/{i}/avatar"
        if ref is None:
            continue
        if ref.lower().endswith(".vrm"):
            sp = _studio_path(ref)
            known = next((a for a in reg.avatars.values() if sp and a.get("path") and
                          (ROOT / a["path"]).resolve() == sp), None)
            if known is None:
                out.append(make("W_AVATAR_UNREGISTERED", p, f"avatar file {ref!r} has no registry record; its licence "
                                "is unaudited and render_final will refuse it", got=ref))
                if level == "final":
                    out.extend(_variant_gate(ref, None, reg, p, pid, level))
                continue
            rec = known
        else:
            rec = reg.avatar(ref)
            if rec is None:
                continue
        out.extend(_variant_gate(ref, rec, reg, p, pid, level))
        lic = rec.get("licence") if isinstance(rec.get("licence"), Mapping) else {}
        if lic.get("commercial_ok") is False:
            out.append(make("E_AVATAR_NOT_COMMERCIAL", p, f"avatar {rec.get('id')!r}: VRM meta does not allow "
                            f"commercial use ({lic.get('commercial_usage')!r})", got=ref))
        status = rec.get("status")
        if status == "rejected":
            out.append(make("E_AVATAR_REJECTED", p, f"avatar {rec.get('id')!r} is rejected in its conformance "
                            "sidecar", got=ref))
        elif status != "approved" and level == "final":
            out.append(make("E_AVATAR_UNAPPROVED_FINAL", p, f"avatar {rec.get('id')!r}: conformance sidecar status is "
                            f"{status!r}; level 'final' (render_final) needs an approved conformance sidecar with an "
                            "audited licence, written by the avatar conformance toolchain. describe "
                            "avatars[].publish_blockers says the same; validate at level 'preview' for previews",
                            got=ref, allowed_ref=CAPS + "avatars"))
        elif status != "approved":
            out.append(make("W_AVATAR_UNAPPROVED", p, f"avatar {rec.get('id')!r}: conformance sidecar status is "
                            f"{status!r}; previews work, but level 'final' (render_final) refuses it until an approved "
                            "conformance sidecar (audited licence) exists (E_AVATAR_UNAPPROVED_FINAL)", got=ref))
        voice = c.get("voice")
        if voice == "profile" or voice is None:
            v = reg.voices.get(pid)
            if v and v.get("requires_fetch"):
                out.append(make("I_NETWORK_REQUIRED", f"/cast/{i}/voice", f"voice prompt {v.get('prompt')!r} is "
                                "fetched from the network once if it is not cached yet", severity="info",
                                got=v.get("prompt")))
    tracks = _obj(doc, "tracks")
    for i, m in _items(tracks, "motion"):
        clip = _str(m.get("clip"))
        if clip and clip.startswith("lib:") and clip[4:] in reg.motion_clips:
            rec = reg.motion_clips[clip[4:]]
            comp = rec.get("component") or rec.get("source")
            if rec.get("commercial_ok") is False or comp in reg.blocked:
                out.append(make("E_LICENCE_BLOCKED", f"/tracks/motion/{i}/clip", f"motion clip {clip!r} comes from "
                                f"{comp!r} (licence {rec.get('licence')!r}), which may not appear in published "
                                "episodes", got=clip))
    for i, pr in _items(doc, "props"):
        asset = _str(pr.get("asset"))
        rec = next((x for x in reg.caps.get("props") or [] if isinstance(x, Mapping) and x.get("id") == asset), None)
        if rec and (rec.get("commercial_ok") is False or (rec.get("component") or rec.get("source")) in reg.blocked):
            out.append(make("E_LICENCE_BLOCKED", f"/props/{i}/asset", f"prop asset {asset!r} is blocked from "
                            f"published episodes ({rec.get('licence')!r})", got=asset))
    for i, b in _items(tracks, "broll"):
        lic = str(b.get("licence") or "")
        if re.search(r"(?i)\bNC\b|non[- ]?commercial", lic):
            out.append(make("E_LICENCE_BLOCKED", f"/tracks/broll/{i}/licence", f"b-roll licence {lic!r} forbids "
                            "commercial use", got=lic))
        if re.search(r"(?i)CC[- ]?BY", lic) and not _str(b.get("credit")):
            out.append(make("W_CREDIT_MISSING", f"/tracks/broll/{i}/credit", f"{lic} media needs an attribution "
                            "line in 'credit'"))
        if not lic:
            out.append(make("W_LICENCE_UNKNOWN", f"/tracks/broll/{i}", "b-roll has no 'licence'; the licence.assets "
                            "QA gate will fail it"))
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


def _check_backend(doc: dict, reg: _Reg) -> list[Issue]:
    out: list[Issue] = []
    tracks = _obj(doc, "tracks")
    renderer, stage_gestures = _scene_renderer(doc)
    for i, g in _items(tracks, "gestures"):
        name = _str(g.get("gesture"))
        rec = reg.gestures.get(reg.gesture_alias.get(name, name) if name else "")
        if not rec:
            continue
        if stage_gestures is not None:   # a backend with its own gesture library (the stage renderer)
            names = {name, rec["id"], *(rec.get("aliases") or [])}
            support = "implemented" if names & stage_gestures else "unimplemented"
        else:
            support = (rec.get("backends") or {}).get(renderer)
        notes = str((rec.get("backend_notes") or {}).get(renderer) or "")
        if support in ("unimplemented", None):
            out.append(make("W_BACKEND_UNSUPPORTED", f"/tracks/gestures/{i}/gesture", f"gesture {name!r} is valid "
                            f"but the {renderer} renderer does not implement it yet; it will not be visible, and "
                            "plan_shots / render_preview in strict mode (the default) refuse it "
                            "(E_BACKEND_UNSUPPORTED)", got=name, allowed_ref=CAPS + "gestures"))
            continue
        if support == "partial":
            out.append(make("I_BACKEND_PARTIAL", f"/tracks/gestures/{i}", f"gesture {name!r}: the "
                            f"{renderer} renderer implements it only partly; plan_shots / render_preview in strict "
                            "mode (the default) refuse it (E_BACKEND_UNSUPPORTED) - pass strict=false, or use a fully "
                            "implemented gesture (describe section=gestures)", severity="info", got=name,
                            allowed_ref=CAPS + "gestures"))
            params = g.get("params") if isinstance(g.get("params"), Mapping) else {}
            for param in ("target", "intensity", "hold", "side", "count"):
                if param in g and g[param] is not None:
                    val, path = g[param], f"/tracks/gestures/{i}/{param}"
                elif params.get(param) is not None:
                    val, path = params[param], f"/tracks/gestures/{i}/params/{param}"
                else:
                    continue
                if f"'{param}'" in notes:
                    out.append(make("W_BACKEND_UNSUPPORTED", path, f"the {renderer} renderer ignores {param!r} on "
                                    f"gesture {name!r}: {notes}", got=val))
    # expressions the actor's avatar cannot show
    avatar_of = {}
    for _, c in _items(doc, "cast"):
        pid = _str(c.get("presenter")) or _str(c.get("id"))
        ref = _str(c.get("avatar")) or (reg.presenters.get(pid) or {}).get("avatar")
        rec = reg.avatar(ref) if ref and not ref.lower().endswith(".vrm") else None
        if rec and isinstance(rec.get("expressions"), list):
            avatar_of[c.get("id")] = rec
    first: dict[tuple, int] = {}
    uses: dict[tuple, int] = {}
    for i, e in _items(tracks, "expressions"):
        name, a = _str(e.get("expression")), e.get("actor")
        rec = avatar_of.get(a)
        if name and rec and name in reg.expressions and name not in rec["expressions"]:
            first.setdefault((a, name), i)
            uses[(a, name)] = uses.get((a, name), 0) + 1
    for (a, name), i in first.items():  # one warning per actor + expression, at its first use
        rec, n = avatar_of[a], uses[(a, name)]
        fb = (reg.expressions.get(name) or {}).get("fallback")
        out.append(make("W_EXPR_UNAVAILABLE", f"/tracks/expressions/{i}/expression", f"avatar {rec['id']!r} of "
                        f"{a!r} has no {name!r} expression (it has {rec['expressions']}); "
                        + (f"falls back to {fb!r}" if fb else "nothing will show")
                        + (f"; {n} uses in this scene, only the first is reported" if n > 1 else ""), got=name))
    return out


# ------------------------------------------------------------------------------------------ public
def validate_scene(doc: Any, *, level: str = "plan", registry: dict | None = None) -> list[Issue]:
    """Every issue in a scene dict, in check order. Never raises for bad input.

    ``level``: ``schema`` | ``refs`` | ``plan`` (default; the most thorough without audio) | ``preview``
    (same as plan) | ``final`` (plan + the publish gate: unapproved avatar variants are errors).
    ``registry``: a ``starforge.capabilities/1`` dict to check against (default: ``describe(show=...)``).
    """
    if level not in LEVELS:
        return [make("E_BAD_ARGUMENT", "/level", f"level must be one of {list(LEVELS)}", got=level,
                     candidates=LEVELS)]
    if not isinstance(doc, Mapping):
        return [make("E_SCHEMA_TYPE", "", f"a scene must be a JSON object, got {type(doc).__name__}")]
    doc = dict(doc)
    issues: list[Issue] = []

    def guarded(fn, *a):
        try:
            issues.extend(as_issues(fn(*a), source=SOURCE))
        except Exception as e:  # a malformed document must never crash the validator
            issues.append(make("I_CHECK_SKIPPED", "", f"{fn.__name__} skipped on a malformed document: "
                               f"{type(e).__name__}: {e}", severity="info"))

    guarded(lambda: as_issues(_spec.schema_issues(doc), source="starforge.spec"))
    if level == "schema":
        return dedupe(issues)
    guarded(lambda: as_issues(_spec.consistency_issues(doc), source="starforge.spec"))
    show = doc.get("show") if isinstance(doc.get("show"), str) else None
    reg, extra = _registry(registry, show)
    issues.extend(extra)
    if reg is not None:
        guarded(_apply_stage_set, doc, reg)
        guarded(_check_registry, doc, reg)
    guarded(_check_word_refs, doc)
    guarded(_replay_program_issues, doc, reg)
    if level in PLAN_LEVELS:
        guarded(_check_timing, doc)
        if reg is not None:
            guarded(_check_licences, doc, reg, level)
            guarded(_check_backend, doc, reg)
            # generic shot types (cu_single + subject) must map to a renderer camera
            from starforge.registry import cameras as _cams
            guarded(lambda: as_issues(_cams.scene_lock_issues(doc, reg.caps), source="starforge.registry.cameras"))
    # the registry-aware error supersedes the spec-level warning on the same target
    hard = {i.path for i in issues if i.code == "E_UNKNOWN_TARGET"}
    issues = [i for i in issues if not (i.code == "W_UNKNOWN_TARGET" and i.path in hard)]
    # ... and the spec-level warning ("it must be a named set target") is answered when the registry (or the
    # scene's stage set) confirms the target is one
    if reg is not None and reg.set_targets:
        issues = [i for i in issues if not (i.code == "W_UNKNOWN_TARGET" and i.source == "starforge.spec"
                                            and isinstance(i.got, str) and i.got in reg.set_targets)]
    return dedupe(issues)


def has_errors(issues: Iterable[Issue | dict]) -> bool:
    return any((i["severity"] if isinstance(i, dict) else i.severity) == "error" for i in issues)


def apply_fixes(doc: Any, issues: Iterable[Issue | dict], *, only_auto: bool = True) -> tuple[Any, list[dict], list[dict]]:
    """Apply the ``fix`` patches of (auto-fixable) issues to a copy of ``doc``.

    Returns ``(patched_doc, applied, skipped)``; ``applied``/``skipped`` are Issue dicts (skipped ones
    carry ``skip_reason``). Each issue's patch is all-or-nothing; later patches see earlier ones.
    """
    import copy
    out = copy.deepcopy(doc)
    applied, skipped = [], []
    for iss in as_issues(issues):
        if not iss.fix or (only_auto and not iss.auto_fixable):
            continue
        trial = copy.deepcopy(out)
        try:
            for k, op in enumerate(iss.fix):
                trial = apply_op(trial, dict(op), k)
        except PatchError as e:
            skipped.append({**iss.to_dict(), "skip_reason": e.issue["message"]})
            continue
        out = trial
        applied.append(iss.to_dict())
    return out, applied, skipped


__all__ = ["validate_scene", "apply_fixes", "has_errors", "LEVELS", "PLAN_LEVELS"]
