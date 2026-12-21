"""Refs-level checks of the replay programs a scene carries: events, zones and sync times."""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

from starforge.spec import timeref as _tr

from .issues import Issue, as_issues, make, problem_pointer

from .scene_view import _cue_table, _file_issue, _items, _obj, _Reg, _studio_path, _unverified, CAPS, SOURCE
from .refs import _word_ref_issue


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
