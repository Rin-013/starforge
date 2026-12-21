"""Shot planning: camera locks first, a data-driven default policy for the rest (plan_shots stage 'shots').

Camera locks in ``tracks.camera.locks`` are always honoured (resolved to named renderer cameras by
``starforge.registry.cameras`` when the scene is compiled). Unless ``tracks.camera.auto`` is
``"none"``, the time no lock covers is filled by the default policy in ``shot_rules.json``: an
establishing wide, a close-up of each speaker at their line start (every n-th one a medium), a group
shot while lines overlap, and a wide re-establishing shot when none has been seen for
``reestablish.every_s`` seconds. Optional rules: ``replay_insert`` (cut to an insert of the set screen while a
replay program seeks, freezes, slows or draws on it, then back to the speaker), ``overlap.pair_shot`` (a two-shot
of the two people talking over each other instead of the group shot) and ``reaction`` (a listener reaction shot
when one single would hold longer than ``max_hold_s``; every ``wide_every``-th reaction cuts to the wide instead),
``wide_rhythm`` (a wide re-establishes at least every ``max_gap_s`` of program and after ``max_singles``
consecutive singles, also inside one long single), ``graphic_safe`` (while a lower third / title card is on, a
tight single is widened so the graphic has a face-free zone; :func:`graphic_delays` holds a graphic that would
open on an authored close-up until the next clear shot within ``max_delay_s``) and ``wide_moves`` (a seeded share
of the policy's wides gets a ``pan_wide`` / ``arc_wide`` camera move, carried to the render doc event as
``move``). Policy shots are generic shot types (``cu_single`` + subject ...),
emitted as extra camera locks marked ``x_legacy: {auto: true, source: "shot_policy"}`` in the
resolved scene only - the agent's scene file is never changed.

Pure data in, data out: no renderer, numpy or registry import at module load.
"""
from __future__ import annotations

import copy
import json
import zlib
from pathlib import Path
from typing import Any, Mapping

RULES_PATH = Path(__file__).resolve().parent / "shot_rules.json"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "shot_rules.schema.json"
SOURCE = "shot_policy"


class ShotRulesError(ValueError):
    def __init__(self, issues: list[dict]):
        super().__init__(issues[0]["message"] if issues else "invalid shot rules")
        self.issues = issues


def _merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_rules(*layers: Mapping | None) -> dict | None:
    """Partial rule overrides deep-merged in order (later wins): e.g. the show config's ``plan.shot_rules``,
    then the scene's. None when every layer is empty."""
    out: dict = {}
    for layer in layers:
        if isinstance(layer, Mapping) and layer:
            out = _merge(out, layer)
    return out or None


def load_rules(overrides: Mapping | None = None, *, path: str = "/plan/shot_rules") -> dict:
    """Default rules deep-merged with ``overrides``; checked against shot_rules.schema.json."""
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    if overrides:
        if not isinstance(overrides, Mapping):
            raise ShotRulesError([_issue("E_SHOT_RULES_INVALID", path, "shot_rules overrides must be an object",
                                         got=type(overrides).__name__)])
        rules = _merge(rules, overrides)
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - jsonschema is a base dependency
        return rules
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(rules), key=lambda e: list(e.path))
    if errs:
        defaults = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        out = []
        for e in errs:
            ptr = "".join(f"/{p}" for p in e.path)
            fix = None
            cur: Any = defaults
            for p in e.path:
                cur = cur.get(p) if isinstance(cur, dict) else None
            if cur is not None and ptr:
                fix = [{"op": "replace", "path": path + ptr, "value": cur}]
            elif ptr:
                fix = [{"op": "remove", "path": path + ptr}]
            out.append(_issue("E_SHOT_RULES_INVALID", path + ptr, f"shot_rules{ptr or ''}: {e.message}",
                              got=e.instance if not isinstance(e.instance, (dict, list)) else None, fix=fix))
        raise ShotRulesError(out)
    return rules


def _issue(code: str, path: str, message: str, **kw) -> dict:
    sev = "warning" if code.startswith("W_") else "info" if code.startswith("I_") else "error"
    out = {"code": code, "severity": sev, "path": path, "message": message, "source": "starforge.plan.shots"}
    for k in ("got", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = False
    return out


def lock_windows(locks: list[dict], times: list[float | None], until: list[float | None], rules: Mapping) -> list:
    """[(start, end)] each authored lock keeps policy cuts away from."""
    hold = float(rules.get("lock_hold_s", 3.0))
    out = []
    for lk, t, u in zip(locks, times, until):
        if t is None:
            continue
        end = u if u is not None and u > t else t + max(float(lk.get("min_hold") or 0.0), hold)
        out.append((t, end))
    return out


def replay_windows(events: list[Mapping] | None, rules: Mapping, *, duration: float | None = None) -> list[tuple]:
    """Screen-insert windows ``[(start, end, screen, ids)]`` for replay program events on a set screen.

    ``events``: ``[{t, type, span?, screen?, id?}]`` in scene seconds (``span``: how long the event keeps
    changing the picture: a drawing's reveal, a slow-motion replay's length). Rule ``replay_insert``: events whose
    type is in ``events`` open a window from ``t - lead_s`` to ``t + span + tail_s`` (a drawing's span is at least
    ``draw_s``); windows closer than ``merge_gap_s`` merge, and each lasts at least ``min_s``. Empty when the
    rule's ``shot`` is null."""
    r = rules.get("replay_insert") or {}
    if not r.get("shot") or not events:
        return []
    kinds = set(r.get("events") or ())
    lead, tail = float(r.get("lead_s", 0.3)), float(r.get("tail_s", 1.0))
    draw, gap, least = float(r.get("draw_s", 0.5)), float(r.get("merge_gap_s", 1.5)), float(r.get("min_s", 1.2))
    drawing = {"circle", "arrow", "trajectory", "freehand", "cross", "highlight", "label"}
    spans = []
    for e in events:
        if e.get("type") not in kinds or e.get("t") is None:
            continue
        t = float(e["t"])
        span = max(float(e.get("span") or 0.0), draw if e["type"] in drawing else 0.0)
        a, b = max(0.0, t - lead), t + span + tail
        if duration is not None:
            b = min(b, float(duration))
        if b > a:
            spans.append([a, b, e.get("screen") or r.get("screen") or "replay", [e.get("id")]])
    spans.sort(key=lambda w: w[0])
    out: list[list] = []
    for w in spans:
        if out and w[2] == out[-1][2] and w[0] - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], w[1])
            out[-1][3] += w[3]
        else:
            out.append(w)
    for w in out:
        if w[1] - w[0] < least:
            w[1] = w[0] + least if duration is None else min(float(duration), w[0] + least)
    return [(round(a, 3), round(b, 3), sc, [i for i in ids if i is not None]) for a, b, sc, ids in out]


def policy_locks(lines: list[Mapping], rules: Mapping, *, windows: list | None = None,
                 duration: float | None = None, replay_events: list[Mapping] | None = None,
                 cast: list[str] | None = None, authored: list[Mapping] | None = None,
                 graphics: list[Mapping] | None = None) -> list[dict]:
    """Policy cuts as scene camera-lock entries. ``lines``: ``[{id, speaker, start, end}]`` (seconds).

    ``windows``: authored lock windows (no policy cut inside). ``replay_events``: replay program events on a set
    screen, in scene seconds (see :func:`replay_windows`); with rule ``replay_insert.shot`` set, each window cuts
    to an insert of the screen and back to whoever is speaking when it ends. ``cast``: ids for reaction shots
    (default: the lines' speakers). ``authored``: the authored locks ``[{at, shot, subject?}]`` (resolved
    seconds) so ``wide_rhythm`` / ``wide_moves`` see what is on screen between policy cuts. ``graphics``: the
    scheduled graphics ``[{type, start, end}]`` (seconds) for ``graphic_safe``."""
    windows = windows or []
    lines = sorted((ln for ln in lines if ln.get("start") is not None and ln.get("end") is not None),
                   key=lambda ln: (ln["start"], ln["id"]))
    opening, spk, ovl, rest = (rules.get(k) or {} for k in ("open", "speaker", "overlap", "reestablish"))
    react = rules.get("reaction") or {}
    wide = {s for s in (opening.get("shot"), ovl.get("shot"), rest.get("shot")) if s}
    inserts = replay_windows(replay_events, rules, duration=duration)
    ins_shot = (rules.get("replay_insert") or {}).get("shot")
    # (time, shot, subject, why, priority): 2 = screen insert, 1 = speaker / group, 0 = return to the speaker
    cuts: list[tuple[float, str, Any, str, int]] = []
    last_wide: float | None = None
    open_hold = 0.0
    if opening.get("shot"):
        cuts.append((0.0, opening["shot"], None, "open", 1))
        last_wide = 0.0
        open_hold = float(opening.get("hold_s", 0.0))
    n = 0
    lead = float(spk.get("lead_s", 0.0))
    for ln in lines:
        start, end = float(ln["start"]), float(ln["end"])
        if end - start < float(spk.get("min_line_s", 0.0)):
            continue
        t = max(0.0, start - lead, open_hold if cuts and cuts[0][3] == "open" else 0.0)
        if t >= end - 0.5:
            continue
        playing = [o for o in lines if o is not ln and o["start"] <= t < o["end"]]
        if playing and ovl.get("shot"):
            others = sorted({o.get("speaker") for o in playing} - {ln.get("speaker")})
            if ovl.get("pair_shot") and len(others) == 1 and ln.get("speaker"):
                cuts.append((t, ovl["pair_shot"], [others[0], ln["speaker"]], f"overlap at {ln['id']}", 1))
                continue
            cuts.append((t, ovl["shot"], None, f"overlap at {ln['id']}", 1))
            if ovl["shot"] in wide:
                last_wide = t
            continue
        if rest.get("shot") and t > 0 and (last_wide is None or t - last_wide >= float(rest.get("every_s", 20.0))):
            cuts.append((t, rest["shot"], None, f"re-establish before {ln['id']}", 1))
            last_wide = t
            t = t + float(rest.get("hold_s", 2.0))
            if t >= end - 0.5:
                continue
        n += 1
        every = int(spk.get("alternate_every") or 0)
        shot = spk.get("alternate_shot") if every and spk.get("alternate_shot") and n % every == 0 else spk.get("shot")
        if shot:
            cuts.append((t, shot, ln.get("speaker"), f"speaker of {ln['id']}", 1))
            if shot in wide:
                last_wide = t
    min_cut = float(rules.get("min_cut_s", 0.0))
    for a, b, screen, ids in inserts:
        cuts.append((a, ins_shot, screen, f"replay insert ({', '.join(map(str, ids))})", 2))
        # back to whoever is talking when the insert ends, unless a line starts right after it anyway
        if any(b - 1e-6 <= float(o["start"]) < b + min_cut + 0.3 for o in lines):
            continue
        talking = [o for o in lines if float(o["start"]) <= b < float(o["end"]) - 0.5]
        if talking and spk.get("shot"):
            cur = max(talking, key=lambda o: float(o["start"]))
            cuts.append((b, spk["shot"], cur.get("speaker"), f"back to {cur['id']} after the replay insert", 0))

    def in_any(t, spans):
        return any(a - 1e-6 <= t < b for a, b, *_ in spans)

    def ends_insert(t):
        return any(abs(t - b) < 1e-6 for _a, b, *_ in inserts)

    out: list[dict] = []
    prev: tuple | None = None
    for t, shot, subject, why, prio in sorted(cuts, key=lambda c: (c[0], -c[4])):
        t = round(t, 3)
        if duration is not None and t >= duration:
            continue
        if in_any(t, windows):
            continue
        if prio < 2 and in_any(t, inserts) and not (prio == 0 and ends_insert(t)):
            continue
        # the same shot again is no cut, unless an authored lock cut away in between (then it is a cut back)
        if prev is not None and (prev[1], prev[2]) == (shot, subject) and                 not any(prev[0] < w[0] <= t for w in windows):
            continue
        if prev is not None and t - prev[0] < min_cut:
            if prio <= prev[3] or not out:
                continue
            # a screen insert beats the speaker cut it lands right after, and takes over its cut point (the
            # insert starts a little earlier rather than the new speaker flashing on screen for a moment)
            t = out.pop()["at"]
            prev = (out[-1]["at"], out[-1]["shot"], out[-1].get("subject"), 1) if out else None
            if prev is not None and ((prev[1], prev[2]) == (shot, subject) or t - prev[0] < min_cut):
                continue
        entry: dict = {"at": t, "shot": shot}
        if subject is not None:
            entry["subject"] = subject
        entry["x_legacy"] = {"auto": True, "source": SOURCE, "reason": why}
        out.append(entry)
        prev = (t, shot, subject, prio)
    if react.get("max_hold_s"):
        out = _reactions(out, lines, react, windows=windows, inserts=inserts, duration=duration, cast=cast,
                         singles={spk.get("shot"), spk.get("alternate_shot")} - {None})
    end_all = float(duration) if duration is not None else max([float(ln["end"]) for ln in lines] + [0.0])
    authored = [dict(a, at=float(a["at"])) for a in authored or () if a.get("at") is not None]
    rhythm = rules.get("wide_rhythm") or {}
    if rhythm.get("max_gap_s") or rhythm.get("max_singles"):
        avoid = set(rhythm.get("avoid_graphics") or ())
        named = [(float(g["start"]), float(g["end"])) for g in graphics or () if g.get("type") in avoid
                 and g.get("start") is not None and g.get("end") is not None]
        out = _wide_rhythm(out, rhythm, authored=authored, windows=list(windows), inserts=list(inserts) + named,
                           end_all=end_all, min_cut=min_cut)
    gsafe = rules.get("graphic_safe") or {}
    if gsafe.get("graphics") and graphics:
        out = _graphic_safe(out, gsafe, graphics, authored=authored, end_all=end_all, min_cut=min_cut)
    wm = rules.get("wide_moves") or {}
    if float(wm.get("share") or 0.0) > 0.0:
        out = _wide_moves(out, wm, authored=authored, end_all=end_all)
    return out


def _entry(at: float, shot: str, subject: Any, why: str) -> dict:
    e: dict = {"at": round(float(at), 3), "shot": shot}
    if subject is not None:
        e["subject"] = subject
    e["x_legacy"] = {"auto": True, "source": SOURCE, "reason": why}
    return e


def _timeline(out: list[dict], authored: list[Mapping], end_all: float) -> list[tuple[float, float, Mapping, bool]]:
    """``[(start, end, entry, is_policy)]``: what is on screen, policy cuts and authored locks merged (an
    authored lock wins a tie)."""
    rows = sorted([(float(a["at"]), 0, a, False) for a in authored] + [(float(e["at"]), 1, e, True) for e in out],
                  key=lambda r: (r[0], r[1]))
    merged: list = []
    for t, _k, e, pol in rows:
        if merged and abs(merged[-1][0] - t) < 1e-6:
            continue
        merged.append((t, e, pol))
    return [(t, merged[i + 1][0] if i + 1 < len(merged) else end_all, e, pol) for i, (t, e, pol) in enumerate(merged)]


def _h01(*parts: Any) -> float:
    return (zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0xFFFFFFFF) / 0xFFFFFFFF


def _wide_rhythm(out: list[dict], rule: Mapping, *, authored: list[Mapping], windows: list, inserts: list,
                 end_all: float, min_cut: float) -> list[dict]:
    """Rule ``wide_rhythm``: a wide (``shots``, in rotation) for ``hold_s`` whenever no wide has been on screen
    for ``max_gap_s`` or ``max_singles`` singles in a row have played - at the next policy single's cut, or
    inside a long single (a policy single, or an authored one once its lock window is over), then back to it.
    A single resumes after the wide only when ``min_back_s`` of it is left (else the wide holds to its end).
    No rhythm wide starts inside ``inserts`` (screen inserts, and graphics of the rule's ``avoid_graphics`` types:
    a lower third stays on the person it names). Authored locks are never replaced; they count."""
    max_gap = float(rule["max_gap_s"]) if rule.get("max_gap_s") else None
    max_singles = int(rule["max_singles"]) if rule.get("max_singles") else None
    hold = float(rule.get("hold_s", 3.0))
    back = max(min_cut, float(rule.get("min_back_s", 2.0)))
    shots = [s for s in rule.get("shots") or ["med_wide"] if s]
    singles = set(rule.get("singles") or ())
    wides = set(rule.get("wides") or ()) | set(shots)
    spans = list(windows) + list(inserts)

    def busy(t0, t1):
        return any(w[0] - 1e-6 < t1 and t0 < w[1] for w in spans)

    new: list[dict] = []
    last_wide, run, k = 0.0, 0, 0
    for a, b, e, pol in _timeline(out, authored, end_all):
        shot = e.get("shot")
        if pol:
            new.append(e)
        if shot in wides:
            last_wide, run = b, 0
            continue
        if shot not in singles:
            run = 0
            continue
        cur = a
        if pol:
            need = (max_singles is not None and run >= max_singles) or (max_gap is not None and a - last_wide >= max_gap)
            if need and b - a >= min_cut and not busy(a, min(b, a + hold)):
                why = (f"wide after {run} singles" if max_singles is not None and run >= max_singles
                       else f"wide after {a - last_wide:.1f} s without one")
                new.pop()
                new.append(_entry(a, shots[k % len(shots)], None, why))
                k += 1
                if b - (a + hold) >= back:
                    new.append(_entry(a + hold, shot, e.get("subject"), f"back to {e.get('subject')} after the wide"))
                    last_wide, run, cur = a + hold, 1, a + hold
                else:
                    last_wide, run = b, 0
                    continue
            else:
                run += 1
        else:
            run += 1
            # an authored lock may be cut away from once its window (min_hold / lock_hold_s) is over
            cur = max([w[1] for w in windows if abs(float(w[0]) - a) < 1e-6] + [a]) - min_cut
        while max_gap is not None:
            tw = max(cur + min_cut, last_wide + max_gap)
            while busy(tw, tw + hold) and tw + hold <= b - back:   # slide past an insert / a lower third
                tw = max(w[1] for w in spans if w[0] - 1e-6 < tw + hold and tw < w[1])
            if tw + hold > b - back:
                break
            new.append(_entry(tw, shots[k % len(shots)], None, f"wide inside {e.get('subject')}'s "
                              f"{b - a:.1f} s single ({tw - last_wide:.1f} s without one)"))
            k += 1
            new.append(_entry(tw + hold, shot, e.get("subject"), f"back to {e.get('subject')} after the wide"))
            last_wide, run, cur = tw + hold, 1, tw + hold
    return _dedupe(new, authored, end_all)


def _dedupe(out: list[dict], authored: list[Mapping], end_all: float) -> list[dict]:
    """Drop policy cuts that repeat what is already on screen (same shot and subject)."""
    keep: list[dict] = []
    prev = None
    for _a, _b, e, pol in _timeline(sorted(out, key=lambda x: x["at"]), authored, end_all):
        cur = (e.get("shot"), json.dumps(e.get("subject"), sort_keys=True))
        if pol and cur == prev:
            continue
        prev = cur
        if pol:
            keep.append(e)
    return keep


def _graphic_safe(out: list[dict], rule: Mapping, graphics: list[Mapping], *, authored: list[Mapping],
                  end_all: float, min_cut: float) -> list[dict]:
    """Rule ``graphic_safe``: while a graphic of a listed type is on screen, a policy shot listed in ``widen``
    (a close-up; ``widen_for.<type>`` adds or overrides entries per graphic type) becomes its wider replacement
    (``cu_single`` -> ``med_single``; a group shot drops the subject), cutting in at the graphic's
    start and back at its end when the close-up holds at least ``min_back_s`` (2) either side (else the whole
    shot is widened). Overlaps shorter than ``min_cut_s`` (a fade) are left to the compositor's safe anchors."""
    types = set(rule.get("graphics") or ())
    back = max(min_cut, float(rule.get("min_back_s", 2.0)))
    for g in sorted((g for g in graphics if g.get("type") in types and g.get("start") is not None),
                    key=lambda g: float(g["start"])):
        g0, g1 = float(g["start"]), float(g["end"])
        widen = _widen_map(rule, g["type"])
        for a, b, e, pol in _timeline(out, authored, end_all):
            if not pol or e.get("shot") not in widen or min(b, g1) - max(a, g0) < min_cut:
                continue
            s0, s1 = max(a, g0), min(b, g1)
            s0 = a if s0 - a < back else s0
            s1 = b if b - s1 < back else s1
            why = f"graphic-safe framing for the {g['type']} at {g0:.2f} s"
            repl = widen[e["shot"]]
            wide = _entry(s0, repl, None if repl in _GROUP_SHOTS else e.get("subject"), why)
            add = [wide]
            if s1 < b:
                add.append(_entry(s1, e["shot"], e.get("subject"), f"back to {e.get('subject')} after the "
                                                                          f"{g['type']}"))
            out = [x for x in out if x is not e] + ([e] if s0 > a else []) + add
            out.sort(key=lambda x: x["at"])
    return _dedupe(out, authored, end_all)


def graphic_delays(entries: list[Mapping], graphics: list[Mapping], rules: Mapping, *,
                   duration: float | None = None) -> list[dict]:
    """Rule ``graphic_safe``: graphics that would open on a shot listed in ``widen`` (an authored close-up the
    policy may not change) wait for the next shot that is not, if one starts within ``max_delay_s``.
    ``entries``: every camera lock ``[{at, shot}]`` (resolved seconds); ``graphics``: ``[{index, type, start,
    end}]``. Returns ``[{index, from, to, reason}]``."""
    rule = rules.get("graphic_safe") or {}
    types = set(rule.get("graphics") or ())
    if not types or not graphics:
        return []
    max_delay = float(rule.get("max_delay_s", 2.0))
    cuts = sorted((float(e["at"]), e.get("shot")) for e in entries if e.get("at") is not None)
    out = []
    for g in graphics:
        if g.get("type") not in types or g.get("start") is None:
            continue
        g0 = float(g["start"])
        widen = set(_widen_map(rule, g["type"]))
        on = [c for c in cuts if c[0] <= g0 + 1e-6]
        if not on or on[-1][1] not in widen:
            continue
        nxt = next((c for c in cuts if g0 + 1e-6 < c[0] <= g0 + max_delay + 1e-6 and c[1] not in widen), None)
        if nxt is None or (duration is not None and nxt[0] >= float(duration)):
            continue
        out.append({"index": g.get("index"), "from": round(g0, 3), "to": round(nxt[0], 3),
                    "reason": f"{g['type']} held {nxt[0] - g0:.2f} s from the {on[-1][1]} to the {nxt[1]}"})
    return out


_GROUP_SHOTS = {"ext_wide", "med_wide", "three_shot", "wide"}


def _widen_map(rule: Mapping, gtype: str) -> dict:
    """``graphic_safe`` tight shot -> wider replacement for one graphic type: ``widen`` updated with
    ``widen_for[gtype]`` (a wide title card may need a group shot where a lower third only needs a medium)."""
    m = dict(rule.get("widen") or {})
    m.update(((rule.get("widen_for") or {}).get(gtype)) or {})
    return m


def _wide_moves(out: list[dict], rule: Mapping, *, authored: list[Mapping], end_all: float) -> list[dict]:
    """Rule ``wide_moves``: a seeded ``share`` of the policy's wides (``shots``) holding at least ``min_hold_s``
    get one of ``moves`` (weighted), in ``x_legacy.move`` (the render doc event's ``move``). The first moving
    wide's direction is seeded; each later one travels the other way from the one before it (no run of
    moves all drifting one way), except straight after a cut from a moving wide, where it keeps that
    direction (movement matched across the cut, never clashing). Deterministic for a given cut time, shot
    and ``seed``."""
    share, shots = float(rule.get("share") or 0.0), set(rule.get("shots") or ())
    moves = [m for m in rule.get("moves") or [] if isinstance(m, Mapping) and m.get("type")]
    if not moves:
        return out
    seed, min_hold = rule.get("seed", 0), float(rule.get("min_hold_s", 3.0))
    total = sum(float(m.get("weight", 1.0)) for m in moves) or 1.0
    prev, prev_end = None, None
    for a, b, e, pol in _timeline(out, authored, end_all):
        if not pol or e.get("shot") not in shots or b - a < min_hold or "move" in (e.get("x_legacy") or {}):
            continue
        if _h01(seed, "pick", f"{a:.3f}", e["shot"]) >= share:
            continue
        r, acc, pick = _h01(seed, "move", f"{a:.3f}") * total, 0.0, moves[-1]
        for m in moves:
            acc += float(m.get("weight", 1.0))
            if r < acc:
                pick = m
                break
        mv = {k: v for k, v in pick.items() if k != "weight"}
        if "direction" not in mv:
            if prev is None:
                mv["direction"] = "right" if _h01(seed, "dir", f"{a:.3f}") >= 0.5 else "left"
            elif prev_end is not None and abs(prev_end - a) < 1e-6:
                mv["direction"] = prev                      # cut from a moving wide: match its movement
            else:
                mv["direction"] = "left" if prev == "right" else "right"
        prev, prev_end = mv["direction"], b
        e.setdefault("x_legacy", {})["move"] = mv
    return out


def _reactions(out: list[dict], lines: list[Mapping], react: Mapping, *, windows, inserts, duration, cast,
               singles: set) -> list[dict]:
    """Rule ``reaction``: a speaker single held longer than ``max_hold_s`` gets a listener's reaction shot
    (``shot``, ``hold_s`` long) every ``every_s``, then cuts back to the speaker."""
    max_hold, every = float(react["max_hold_s"]), float(react.get("every_s", react["max_hold_s"]))
    hold, rshot = float(react.get("hold_s", 1.8)), react.get("shot", "cu_single")
    people = list(cast or []) or sorted({str(ln.get("speaker")) for ln in lines if ln.get("speaker")})
    bounds = sorted({float(e["at"]) for e in out} | {float(w[0]) for w in windows} | {float(w[0]) for w in inserts})
    end_all = float(duration) if duration is not None else max([float(ln["end"]) for ln in lines] + [0.0])

    def busy(t0, t1):
        return any(w[0] - 1e-6 < t1 and t0 < w[1] for w in list(windows) + list(inserts))

    def listener(subject, t):
        before = [ln for ln in lines if float(ln["start"]) <= t and ln.get("speaker") not in (None, subject)]
        if before:
            return max(before, key=lambda ln: float(ln["start"]))["speaker"]
        after = [ln for ln in lines if float(ln["start"]) > t and ln.get("speaker") not in (None, subject)]
        if after:
            return min(after, key=lambda ln: float(ln["start"]))["speaker"]
        return next((p for p in people if p != subject), None)

    wide_every = int(react.get("wide_every") or 0)
    wide_shot = react.get("wide_shot") or "med_wide"
    n_react = 0
    extra = []
    for e in out:
        if e["shot"] not in singles or not isinstance(e.get("subject"), str):
            continue
        t0 = float(e["at"])
        t1 = next((b for b in bounds if b > t0 + 1e-6), end_all)
        if t1 - t0 <= max_hold:
            continue
        k = 1
        while t0 + k * every + hold <= t1 - 1.2:
            tr = round(t0 + k * every, 3)
            who = listener(e["subject"], tr)
            if who and not busy(tr, tr + hold):
                n_react += 1
                if wide_every and n_react % wide_every == 0:
                    extra.append({"at": tr, "shot": wide_shot, "x_legacy": {
                        "auto": True, "source": SOURCE, "reason": f"reaction on the wide during {e['subject']}'s "
                                                                  f"{t1 - t0:.1f} s single"}})
                else:
                    extra.append({"at": tr, "shot": rshot, "subject": who,
                                  "x_legacy": {"auto": True, "source": SOURCE, "reason": f"reaction of {who} during "
                                               f"{e['subject']}'s {t1 - t0:.1f} s single"}})
                extra.append({"at": round(tr + hold, 3), "shot": e["shot"], "subject": e["subject"],
                              "x_legacy": {"auto": True, "source": SOURCE, "reason": f"back to {e['subject']}"}})
            k += 1
    return sorted(out + extra, key=lambda e: e["at"])


def shot_list(render_doc: Mapping) -> list[dict]:
    """The cut list of a compiled render doc: ``[{t, until, camera, shot, subject, source}]``."""
    cams = [e for e in render_doc.get("events") or [] if isinstance(e, Mapping) and e.get("type") == "camera"]
    cams.sort(key=lambda e: e["time"])
    end = render_doc.get("duration")
    out = []
    for i, e in enumerate(cams):
        nxt = cams[i + 1]["time"] if i + 1 < len(cams) else end
        row = {"t": e["time"], "until": e.get("until", nxt), "camera": e.get("camera") or e.get("shot"),
               "shot": e.get("shot"), "subject": e.get("subject"),
               "source": "policy" if e.get("source") == SOURCE else "lock"}
        if e.get("move") is not None:
            row["move"] = e["move"]
        out.append(row)
    return out


__all__ = ["load_rules", "policy_locks", "replay_windows", "lock_windows", "graphic_delays", "shot_list",
           "merge_rules", "ShotRulesError", "RULES_PATH", "SOURCE"]
