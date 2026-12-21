"""What the performance planner returns: the patch, its check against the scene and the statistics."""
from __future__ import annotations

import copy
import json
import re
from typing import Mapping

from .performance_rules import _issue, TRACKS
from .performance_lines import EPS


# ------------------------------------------------------------------------------------------- outputs
def _patch(doc: Mapping, proposed: list[dict], old_auto: Mapping[str, list[int]]) -> list[dict]:
    tracks = doc.get("tracks") if isinstance(doc.get("tracks"), Mapping) else None
    new = {t: [p["entry"] for p in proposed if p["track"] == t] for t in TRACKS}
    ops: list[dict] = []
    if tracks is None:
        body = {t: v for t, v in new.items() if v}
        return [{"op": "add", "path": "/tracks", "value": body}] if body else []
    for t in TRACKS:
        cur = tracks.get(t)
        if not isinstance(cur, list):
            if new[t]:
                ops.append({"op": "add", "path": f"/tracks/{t}", "value": new[t]})
            continue
        for i in sorted(old_auto.get(t, ()), reverse=True):
            ops.append({"op": "remove", "path": f"/tracks/{t}/{i}"})
        ops += [{"op": "add", "path": f"/tracks/{t}/-", "value": e} for e in new[t]]
    return ops


def _apply_and_check(doc: dict, result: dict, reg: Mapping, validate: bool) -> None:
    """Patch in memory; validate; drop any proposal the validator rejects (never ship an error)."""
    from starforge.validate import apply_patch, to_dicts
    from starforge.validate import validate_scene as _validate
    patched = apply_patch(doc, result["patch"]) if result["patch"] else copy.deepcopy(doc)
    result["scene"] = patched
    if not validate:
        return
    proposed = result["proposed"]
    tracks = patched.get("tracks") if isinstance(patched.get("tracks"), Mapping) else {}
    first_new = {t: len(tracks.get(t) or []) - sum(1 for p in proposed if p["track"] == t) for t in TRACKS}
    order = {t: [p for p in proposed if p["track"] == t] for t in TRACKS}

    def new_entry(path: str):
        m = re.match(r"^/tracks/(gestures|gaze|expressions)/(\d+)(?:/|$)", path or "")
        if not m:
            return None
        t, i = m.group(1), int(m.group(2))
        k = i - first_new[t]
        return (t, k) if 0 <= k < len(order[t]) else None

    all_issues = to_dicts(_validate(patched, level="plan", registry=reg))
    bad = {new_entry(i["path"]) for i in all_issues if i["severity"] == "error"} - {None}
    if bad:
        drop = {id(order[t][k]) for t, k in bad}
        dropped = [p for p in proposed if id(p) in drop]
        result["proposed"] = [p for p in proposed if id(p) not in drop]
        result["patch"] = _patch(doc, result["proposed"], _old_auto_from_patch(result["patch"]))
        patched = apply_patch(doc, result["patch"]) if result["patch"] else copy.deepcopy(doc)
        result["scene"] = patched
        for p in dropped:
            result["issues"].append(_issue("W_PLAN_DROPPED", f"/tracks/{p['track']}", f"dropped proposal "
                                           f"{p['entry']} because the validator rejected it", got=p["entry"]))
        return _apply_and_check(doc, result, reg, validate)
    new_issues = [i for i in all_issues if new_entry(i["path"]) is not None]
    grouped: dict[tuple, list] = {}
    for i in new_issues:
        grouped.setdefault((i["code"], json.dumps(i.get("got"), sort_keys=True, default=str)), []).append(i)
    for (_code, _got), group in grouped.items():
        head = dict(group[0])
        if len(group) > 1:
            head["message"] += f" ({len(group)} proposed entries have this issue; the first is shown)"
        result["issues"].append(head)
    errors = sum(1 for i in all_issues if i["severity"] == "error")
    result["stats"]["validation"] = {
        "scene_errors_after": errors, "scene_warnings_after": sum(1 for i in all_issues if i["severity"] == "warning"),
        "new_entry_errors": sum(1 for i in new_issues if i["severity"] == "error"),
        "new_entry_warnings": sum(1 for i in new_issues if i["severity"] == "warning"),
        "note": "scene_* counts include problems that were already in the scene before planning; "
                "issue paths under /tracks point into the patched scene"}


def _old_auto_from_patch(patch: list[dict]) -> dict:
    out: dict[str, list[int]] = {}
    for op in patch:
        m = re.match(r"^/tracks/(\w+)/(\d+)$", op.get("path", ""))
        if op.get("op") == "remove" and m:
            out.setdefault(m.group(1), []).append(int(m.group(2)))
    return out


def _speech_gaps(intervals: list[tuple[float, float]], times: list[float]) -> tuple[float, float, float | None]:
    """(speech seconds, largest speech-time gap without a gesture, program time where that gap ends)."""
    merged: list[list[float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    total, pos = 0.0, []
    for a, b in merged:
        for t in sorted(times):
            if a - EPS <= t <= b + EPS:
                pos.append((total + (t - a), t))
        total += b - a
    marks = [(0.0, merged[0][0] if merged else None)] + pos + [(total, merged[-1][1] if merged else None)]
    gap, where = 0.0, None
    for (p0, _t0), (p1, t1) in zip(marks, marks[1:]):
        if p1 - p0 > gap:
            gap, where = p1 - p0, t1
    return total, gap, where


def _stats(lines, cast, book, proposed, authored, blink_counts, end, dens, max_gap, timing_src, seed, mode,
           mode_src, issues, ceiling=0.0, render_status=None, backend=None) -> dict:
    by_kind: dict[str, int] = {}
    for p in proposed:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
    speakers = {}
    for s in dict.fromkeys(l.speaker for l in lines):
        iv = [(l.start, l.end) for l in lines if l.speaker == s]
        times = [b.t for b in book.by_actor.get(s, ())]
        speech, gap, where = _speech_gaps(iv, times)
        n = sum(1 for t in times if any(a - EPS <= t <= b + EPS for a, b in iv))
        per6 = round(n * 6.0 / speech, 3) if speech > 0 else None
        met = gap <= max_gap + 1e-3
        speakers[s] = {"speech_s": round(speech, 3), "gestures_in_speech": n, "gestures_per_6s": per6,
                       "gestures_per_min": round(n * 60.0 / speech, 1) if speech > 0 else None,
                       "max_per_min": ceiling or None,
                       "max_speech_gap_s": round(gap, 3), "target_max_gap_s": round(max_gap, 3), "met": met,
                       "auto_gestures": sum(1 for p in proposed if p["track"] == "gestures"
                                            and p["entry"]["actor"] == s)}
        if render_status is not None:
            vis = [b.t for b in book.by_actor.get(s, ()) if render_status.get(b.gesture) in ("implemented", "partial")]
            _sp, rgap, rwhere = _speech_gaps(iv, vis)
            rn = sum(1 for t in vis if any(a - EPS <= t <= b + EPS for a, b in iv))
            speakers[s]["renderable"] = {"backend": backend, "gestures_in_speech": rn,
                                         "gestures_per_6s": round(rn * 6.0 / speech, 3) if speech > 0 else None,
                                         "max_speech_gap_s": round(rgap, 3), "met": rgap <= max_gap + 1e-3}
            if met and rgap > max_gap + 1e-3:
                met = False
                where = rwhere
                gap = rgap
                speakers[s]["met"] = False
        if not met:
            li = next((l for l in lines if l.speaker == s and where is not None and l.start - EPS <= where
                       <= l.end + EPS), None)
            issues.append(_issue("W_PLAN_DENSITY_UNMET", f"/lines/{li.index}" if li else "/lines",
                                 f"{s!r} speaks {gap:.2f} s without a "
                                 + (f"gesture {backend!r} renders" if render_status is not None else "gesture")
                                 + f" (target <= {max_gap:.2f} s); "
                                 "authored gestures and the spacing rules left no free slot. Move or shorten an "
                                 "authored gesture there, or raise density", got=round(gap, 3)))
    blink_rate = {a: round(n * 60.0 / end, 2) if end > 0 else None for a, n in blink_counts.items()}
    return {"seed": seed, "density": dens, "timing": timing_src, "scene_end_s": round(end, 3),
            "lines": len(lines), "words": {s: sum(1 for l in lines if l.words_source == s) for s in
                                           ("words", "cue_table", "estimated")},
            "visemes_lines": sum(1 for l in lines if l.peaks or l.pauses),
            "proposed": len(proposed), "by_kind": by_kind,
            "authored_kept": {"gestures": len(authored["gestures"]),
                              "gaze_actors_with_overrides": sorted(authored["gaze"])},
            "replaced_auto": sum(len(v) for v in authored["old_auto"].values()),
            "speakers": speakers, "blinks_per_min": blink_rate,
            "speaker_gaze_mode": {"mode": mode, "source": mode_src}}
