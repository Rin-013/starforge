"""Refs-level checks: the names, params, set, camera locks and word references a scene uses."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from starforge.replay import cues as _cues
from starforge.spec import timeref as _tr

from .issues import Issue, make, suggest

from starforge.project import ROOT

from .scene_view import (
    _file_issue, _items, _obj, _Reg, _scene_renderer, _str, _studio_path, _unverified, CAPS, RENDERER)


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
