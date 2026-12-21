"""Data-level quality gates. Entry point: :func:`run` -> ``starforge.qa/1``.

Inputs are data only: the scene (``starforge.scene/1``), the line WAVs its ``lines[].timing.audio``
name, ``starforge.visemes/1`` files (given per line, else found in the lip-sync cache by the WAV's
sha256), and an optional mix WAV or assembled mp4. Times come from ``lines[].timing`` when every
line has it (``timing: "audio"``), else from the validator's text estimate (``"estimated"``; gates
that need real timing say so and skip).

Every gate returns ``{id, status, measured, threshold, message, fix_hint, path?, issues[]}``. A gate
never raises: a crash becomes ``E_QA_GATE_CRASHED`` with status ``fail`` (never a silent pass).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import assembler_audio_defaults, catalogue
from .report import build, gate_result, skipped

from starforge.project import ROOT

from .context import (  # noqa: F401
    _entry_at, _esc, _iss, _merge_spans, _num, _read_samples, _section_of, _shift_ref, _WORD_RE, BEAT_TRACKS, Ctx,
    DEFAULT_GESTURE_HOLD, GROUP_ACTORS, LIPSYNC_CACHE)
from .audio_gates import _envelopes, _lag, g_clipping, g_coverage, g_loudness, g_offset  # noqa: F401


class QAError(ValueError):
    """Caller mistakes in run() arguments (unknown gate, bad threshold). ``issues`` are Issue dicts."""

    def __init__(self, code: str, issues: list[dict]):
        self.code = code
        self.issues = issues
        super().__init__(issues[0]["message"] if issues else code)


# ------------------------------------------------------------------------------------------ gates
def g_refs(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given (pass scene or path)")
    from starforge.validate import to_dicts, validate_scene
    issues = [d for d in to_dicts(validate_scene(ctx.doc, level="refs")) if d["severity"] in ("error", "warning")]
    errs = [i for i in issues if i["severity"] == "error"]
    th = g["threshold_resolved"]
    measured = {"errors": len(errs), "warnings": len(issues) - len(errs)}
    if len(errs) > th.get("max_errors", 0):
        fixable = [i for i in errs if i.get("fix")]
        manual = [i for i in errs if not i.get("fix")]
        parts, calls = [], []
        if fixable:
            parts.append(f"{len(fixable)} error(s) carry a JSON Patch 'fix': apply them with patch_scene "
                         "(validate_scene fix=true returns them combined as fix_patch)")
            if ctx.scene_path:
                calls.append({"tool": "validate_scene", "arguments": {"path": ctx.scene_path, "fix": True}})
        for i in manual[:5]:
            sec = _section_of(i)
            parts.append(f"no automatic fix for {i['path'] or '/'} ({i['code']}, got {i.get('got')!r}): "
                         + (f"choose a name from describe section={sec}" if sec else "edit it by hand"))
            if sec and {"tool": "describe", "arguments": {"section": sec}} not in calls:
                calls.append({"tool": "describe", "arguments": {"section": sec}})
        if len(manual) > 5:
            parts.append(f"{len(manual) - 5} more without a fix (see issues)")
        return gate_result(g, "fail", measured, f"{len(errs)} unresolved reference(s); first: {errs[0]['path'] or '/'}"
                           f": {errs[0]['message']}", "; ".join(parts), path=errs[0]["path"], issues=issues,
                           fix_calls=calls or None)
    if issues:
        return gate_result(g, "warn", measured, f"references resolve; {len(issues)} warning(s), first: "
                           f"{issues[0]['path'] or '/'}: {issues[0]['message']}",
                           "read the warnings; they do not block rendering", path=issues[0]["path"], issues=issues)
    return gate_result(g, "pass", measured, "every reference resolves")


def g_overlap(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given")
    tracks = ctx.doc.get("tracks") if isinstance(ctx.doc.get("tracks"), dict) else {}
    gestures = [(i, x) for i, x in enumerate(tracks.get("gestures") or []) if isinstance(x, dict)]
    gestures_by_index = dict(gestures)
    min_gap = float(g["threshold_resolved"].get("min_gap_s", 0.0))
    by_actor: dict[str, list] = {}
    unresolved = 0
    for i, x in gestures:
        a, p = x.get("actor"), f"/tracks/gestures/{i}/at"
        if not isinstance(a, str) or a in GROUP_ACTORS:
            continue
        if p not in ctx.times:
            unresolved += 1
            continue
        hold = x.get("hold") if _num(x.get("hold")) else DEFAULT_GESTURE_HOLD
        by_actor.setdefault(a, []).append((ctx.times[p], float(hold), i, "hold" in x))
    pairs, issues = [], []
    for a, gs in sorted(by_actor.items()):
        gs.sort()
        for (t0, h0, i0, has_hold), (t1, _h1, i1, _) in zip(gs, gs[1:]):
            over = t0 + h0 + min_gap - t1
            if over <= 1e-6:
                continue
            pairs.append({"actor": a, "first": f"/tracks/gestures/{i0}", "second": f"/tracks/gestures/{i1}",
                          "first_at": round(t0, 3), "second_at": round(t1, 3), "overlap_s": round(over, 3)})
            new_hold = round(t1 - t0 - min_gap, 3)
            moved = None
            if new_hold >= 0.2:
                fix = [{"op": "replace" if has_hold else "add", "path": f"/tracks/gestures/{i0}/hold",
                        "value": new_hold}]
            else:  # they start almost together: move the second one to where the first ends
                moved = _shift_ref(gestures_by_index[i1].get("at"), over + 0.01)
                fix = ([{"op": "replace", "path": f"/tracks/gestures/{i1}/at", "value": moved}]
                       if moved is not None else None)
            issues.append(_iss("W_QA_GESTURE_OVERLAP", f"/tracks/gestures/{i1}/at",
                               f"{a!r} starts gesture /tracks/gestures/{i1} at {t1:.3f}s while /tracks/gestures/{i0} "
                               f"(at {t0:.3f}s, hold {h0:g}s) is still held ({over:.3f}s overlap)"
                               + ("; the fix shortens the first hold" if moved is None and fix else
                                  f"; they start almost together, so the fix moves the second to {moved!r} (after the "
                                  "first ends)" if fix else "; move one of them (they start almost together)"),
                               got=round(t1, 3), fix=fix))
    measured = {"gestures": len(gestures), "overlaps": len(pairs), "pairs": pairs, "unresolved": unresolved,
                "estimated": ctx.estimated}
    if pairs:
        p = pairs[0]
        return gate_result(g, "warn", measured, f"{len(pairs)} same-actor gesture overlap(s); first: {p['actor']!r} "
                           f"{p['second']} starts {p['overlap_s']}s before {p['first']} ends",
                           f"shorten the first gesture's hold or move the second one later (first: {p['actor']!r} "
                           f"{p['first']} / {p['second']}); each issue carries a JSON Patch",
                           path=issues[0]["path"], issues=issues)
    return gate_result(g, "pass", measured, f"no same-actor gesture overlaps ({len(gestures)} gesture(s))")


def g_dead_air(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given")
    spans = sorted((v["start"], v["end"], lid) for lid, v in ctx.table.items())
    if len(spans) < 2:
        return skipped(g, "fewer than two timed lines")
    max_gap = float(g["threshold_resolved"]["max_gap_s"])
    beats, auto_ignored = [], 0
    for p, t in ctx.times.items():
        parts = p.split("/")
        if (len(parts) > 2 and parts[1] == "tracks" and parts[2] in BEAT_TRACKS) or p.startswith("/lighting/moods/"):
            owner = _entry_at(ctx.doc, p)
            if isinstance(owner, Mapping) and owner.get("auto") is True:
                auto_ignored += 1      # proposed, not authored: never excuses silence
                continue
            beats.append((t, p))
    gaps, excused, issues = [], [], []
    cur_end, cur_lid = spans[0][1], spans[0][2]
    for s, e, lid in spans[1:]:
        gap = s - cur_end
        if gap > max_gap + 1e-6:
            inside = [p for t, p in beats if cur_end - 1e-6 <= t <= s + 1e-6]
            rec = {"after": cur_lid, "before": lid, "from": round(cur_end, 3), "to": round(s, 3), "gap_s": round(gap, 3)}
            if inside:
                excused.append({**rec, "beat": inside[0]})
            else:
                gaps.append(rec)
                j = ctx.line_index.get(lid)
                ln = ctx.doc["lines"][j] if j is not None else {}
                fix = None
                if ctx.estimated and j is not None and _num(ln.get("pause_before")):
                    # estimated timing: the gap IS pause_before, so shortening it clears the warning
                    value = round(max(0.0, float(ln["pause_before"]) - (gap - max_gap) - 0.1), 3)
                    fix = [{"op": "replace", "path": f"/lines/{j}/pause_before", "value": value}]
                    how = "; the fix shortens pause_before"
                elif ctx.estimated:
                    how = "; put an authored beat in the gap (sfx, cutaway, replay, event)"
                else:
                    how = ("; the gap is in the resolved audio timing (lines[].timing), so no scene patch clears it: "
                           "re-run the audio stage with a shorter pause_before (synthesize_lines, planned) or put an "
                           "authored beat in the gap (tracks.sfx / camera / replay / events)")
                issues.append(_iss("W_QA_DEAD_AIR", f"/lines/{j}" if j is not None else "",
                                   f"{gap:.2f}s of dead air between {cur_lid!r} (ends {cur_end:.2f}s) and {lid!r} "
                                   f"(starts {s:.2f}s) with no authored beat (sfx, cutaway, replay, event...) in it; "
                                   f"limit {max_gap:g}s" + how, got=round(gap, 3), fix=fix))
        if e > cur_end:
            cur_end, cur_lid = e, lid
    measured = {"gaps": gaps, "excused": excused, "longest_gap_s": max([x["gap_s"] for x in gaps + excused], default=0.0),
                "estimated": ctx.estimated, "auto_beats_ignored": auto_ignored,
                "auto_beats_note": "auto_beats_ignored counts planner-proposed (\"auto\": true) beat entries; they are "
                                   "never counted as beats that excuse a silence - only authored ones are"}
    if gaps:
        x = gaps[0]
        if ctx.estimated:
            hint = (f"shorten pause_before of line {x['before']!r} (issue fix) or put an authored beat in the gap "
                    "(tracks.sfx from describe section=sfx, a camera cutaway, a replay or an event)")
        else:
            hint = (f"timing is resolved from audio, so pause_before patches do not move line {x['before']!r}: put an "
                    "authored beat in the gap (tracks.sfx from describe section=sfx, a camera cutaway, a replay or an "
                    "event), or retime in the audio stage (synthesize_lines, planned) and re-run run_qa")
        return gate_result(g, "warn", measured, f"{len(gaps)} dead-air gap(s) over {max_gap:g}s; first {x['gap_s']}s "
                           f"between {x['after']!r} and {x['before']!r}", hint, path=issues[0]["path"], issues=issues)
    return gate_result(g, "pass", measured, "no unintended silence between lines"
                       + (f" ({len(excused)} long gap(s) carry an authored beat)" if excused else ""))


def _speech(ctx: Ctx) -> dict[str, dict]:
    """speaker -> {seconds, words, lines[ids], first_index}; seconds from word timings when present."""
    out: dict[str, dict] = {}
    for i, ln in ctx.lines:
        sp, lid = ln.get("speaker"), ln["id"]
        if not isinstance(sp, str) or lid not in ctx.table:
            continue
        span = ctx.table[lid]
        words = [w for w in span.get("words") or [] if isinstance(w, dict) and _num(w.get("start")) and _num(w.get("end"))]
        secs = (max(w["end"] for w in words) - min(w["start"] for w in words)) if (words and not ctx.estimated) \
            else span["end"] - span["start"]
        rec = out.setdefault(sp, {"seconds": 0.0, "words": 0, "lines": [], "first_index": i})
        rec["seconds"] += max(0.0, float(secs))
        rec["words"] += len(_WORD_RE.findall(str(ln.get("text") or "")))
        rec["lines"].append(lid)
    return out


def _cast_ptr(ctx: Ctx, speaker: str, fallback: int) -> str:
    for i, c in enumerate((ctx.doc or {}).get("cast") or []):
        if isinstance(c, dict) and c.get("id") == speaker:
            return f"/cast/{i}"
    return f"/lines/{fallback}"


def g_wpm(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given")
    if not ctx.table:
        return skipped(g, "the scene has no lines")
    if ctx.estimated:
        return skipped(g, "needs real line timing (lines[].timing from the audio stage); the estimate assumes a "
                       "fixed speech rate", "run the audio stage (synthesize_lines / plan_shots) and re-run run_qa")
    th = g["threshold_resolved"]
    lo, hi, min_s = float(th["min_wpm"]), float(th["max_wpm"]), float(th["min_speech_s"])
    speakers, issues, too_short = {}, [], []
    for sp, rec in sorted(_speech(ctx).items()):
        if rec["seconds"] < min_s:
            too_short.append(sp)
            continue
        wpm = rec["words"] / (rec["seconds"] / 60.0)
        speakers[sp] = {"wpm": round(wpm, 1), "words": rec["words"], "seconds": round(rec["seconds"], 3)}
        if wpm < lo or wpm > hi:
            slow = wpm < lo
            issues.append(_iss("W_QA_PACING_WPM", _cast_ptr(ctx, sp, rec["first_index"]),
                               f"{sp!r} speaks at {wpm:.0f} words/min over {rec['seconds']:.1f}s "
                               f"({'below' if slow else 'above'} {lo:.0f}-{hi:.0f})", got=round(wpm, 1)))
    measured = {"speakers": speakers, "not_measured": too_short}
    if too_short:
        measured["not_measured_reason"] = (f"less than min_speech_s = {min_s:g} s of own speech in this scene, too "
                                           "little for a meaningful words-per-minute rate")
    if not speakers:
        return skipped(g, f"no speaker has {min_s:g}s of speech", measured=measured)
    if issues:
        sp = next(s for s, r in speakers.items() if not lo <= r["wpm"] <= hi)
        slow = speakers[sp]["wpm"] < lo
        return gate_result(g, "warn", measured, f"{len(issues)} speaker(s) outside {lo:.0f}-{hi:.0f} words/min; "
                           f"{sp!r} at {speakers[sp]['wpm']:.0f}",
                           (f"{sp!r} is slow: tighten pauses/text or raise the voice tempo" if slow else
                            f"{sp!r} is rushed: split long lines, add pause_before, or lower the voice tempo"),
                           path=issues[0]["path"], issues=issues)
    return gate_result(g, "pass", measured, f"all speakers between {lo:.0f} and {hi:.0f} words/min")


def _own_speech(ctx: Ctx) -> dict[str, dict]:
    """speaker -> {spans: merged own line spans, seconds, first_index}: the planner's definition of speech time."""
    out: dict[str, dict] = {}
    for i, ln in ctx.lines:
        sp, lid = ln.get("speaker"), ln["id"]
        if not isinstance(sp, str) or lid not in ctx.table:
            continue
        rec = out.setdefault(sp, {"raw": [], "first_index": i})
        rec["raw"].append((float(ctx.table[lid]["start"]), float(ctx.table[lid]["end"])))
    for rec in out.values():
        rec["spans"] = _merge_spans(rec.pop("raw"))
        rec["seconds"] = sum(b - a for a, b in rec["spans"])
    return out


def g_density(ctx: Ctx, g: dict) -> dict:
    """Gestures that START inside the actor's own lines, per minute of those lines (merged spans): the same
    definition plan_performance uses (stats.speakers[].gestures_in_speech). Listener gestures are reported apart."""
    if ctx.doc is None:
        return skipped(g, "no scene given")
    th = g["threshold_resolved"]
    lo, hi, min_s = float(th["min_per_min"]), float(th["max_per_min"]), float(th["min_speech_s"])
    speech = _own_speech(ctx)
    if not speech:
        return skipped(g, "the scene has no timed lines")
    tracks = ctx.doc.get("tracks") if isinstance(ctx.doc.get("tracks"), dict) else {}
    inside: dict[str, list] = {}
    listening: dict[str, int] = {}
    unresolved = 0
    for i, x in enumerate(tracks.get("gestures") or []):
        if not isinstance(x, dict) or not isinstance(x.get("actor"), str) or x["actor"] in GROUP_ACTORS:
            continue
        a, t = x["actor"], ctx.times.get(f"/tracks/gestures/{i}/at")
        if t is None:
            unresolved += 1
            continue
        if any(s0 - 1e-6 <= t <= s1 + 1e-6 for s0, s1 in (speech.get(a) or {}).get("spans", ())):
            inside.setdefault(a, []).append((t, i, x.get("auto") is True))
        else:
            listening[a] = listening.get(a, 0) + 1
    speakers, issues, too_short, removes = {}, [], [], []
    for sp, rec in sorted(speech.items()):
        if rec["seconds"] < min_s:
            too_short.append(sp)
            continue
        mine = sorted(inside.get(sp, []))
        n = len(mine)
        rate = n / (rec["seconds"] / 60.0)
        speakers[sp] = {"gestures": n, "auto": sum(1 for m in mine if m[2]), "listener_gestures": listening.get(sp, 0),
                        "speech_s": round(rec["seconds"], 3), "per_min": round(rate, 1)}
        if lo - 1e-9 <= rate <= hi + 1e-9:
            continue
        fix = None
        if rate > hi:
            excess = n - int(math.floor(hi * rec["seconds"] / 60.0 + 1e-9))
            ts = [m[0] for m in mine]
            crowd = []      # drop the most crowded auto gestures first (smallest distance to a neighbour)
            for k, (t, i, auto) in enumerate(mine):
                if auto:
                    near = min(abs(t - ts[k - 1]) if k else math.inf, abs(ts[k + 1] - t) if k + 1 < n else math.inf)
                    crowd.append((near, i))
            drop = sorted(i for _near, i in sorted(crowd)[:excess])
            if drop:
                fix = [{"op": "remove", "path": f"/tracks/gestures/{i}"} for i in sorted(drop, reverse=True)]
                removes += drop
            speakers[sp]["excess"] = excess
            speakers[sp]["authored_over_ceiling"] = excess > len(drop)
        issues.append(_iss("W_QA_PERFORMANCE_DENSITY", _cast_ptr(ctx, sp, rec["first_index"]),
                           f"{sp!r} starts {n} gesture(s) during {rec['seconds']:.1f}s of their own lines = "
                           f"{rate:.1f}/min ({'under' if rate < lo else 'over'} {lo:g}-{hi:g})"
                           + (f"; the fix removes the {len(fix)} most crowded auto gesture(s)" if fix else ""),
                           got=round(rate, 1), fix=fix))
    measured = {"speakers": speakers, "not_measured": too_short, "unresolved": unresolved, "estimated": ctx.estimated,
                "counted": "gestures whose 'at' falls inside the actor's own lines (listener gestures excluded)"}
    if too_short:
        measured["not_measured_reason"] = (f"less than {min_s:g} s of own speech in this scene, too little for a "
                                           "meaningful gestures-per-minute rate")
    if not speakers:
        return skipped(g, f"no speaker has {min_s:g}s of speech", measured=measured)
    if not issues:
        return gate_result(g, "pass", measured, f"every speaker between {lo:g} and {hi:g} gestures per minute of "
                           "their own speech")
    sp = next(s for s, r in speakers.items() if not lo - 1e-9 <= r["per_min"] <= hi + 1e-9)
    low = speakers[sp]["per_min"] < lo
    target = {"path": ctx.scene_path} if ctx.scene_path else {}
    calls = [{"tool": "plan_performance", "arguments": {**target, "replace_auto": True}}] if ctx.scene_path else None
    where = "" if ctx.scene_path else " (pass the same scene)"
    if low:
        need = math.ceil(lo * speakers[sp]["speech_s"] / 60.0) - speakers[sp]["gestures"]
        hint = (f"add about {need} gesture(s) for {sp!r} inside their lines: call plan_performance{where} (default "
                "density 'normal' meets the floor) and save its patch with patch_scene, or add tracks.gestures "
                "entries by hand (names from describe section=gestures)")
    else:
        authored = [s for s, r in speakers.items() if r.get("authored_over_ceiling")]
        hint = (f"{sp!r} gestures too often: apply fix_patch with patch_scene (removes the most crowded auto "
                f"gestures) or re-run plan_performance{where} (it never exceeds this ceiling) and save its patch"
                + (f"; authored gestures alone exceed the ceiling for {authored}: remove or merge some by hand"
                   if authored else ""))
    fix_patch = [{"op": "remove", "path": f"/tracks/gestures/{i}"} for i in sorted(set(removes), reverse=True)]
    return gate_result(g, "warn", measured, f"{len(issues)} speaker(s) outside {lo:g}-{hi:g} gestures per minute "
                       f"of their own speech; {sp!r} at {speakers[sp]['per_min']}", hint, path=issues[0]["path"],
                       issues=issues, fix_calls=calls, fix_patch=fix_patch or None)


GATES: dict[str, Callable[[Ctx, dict], dict]] = {
    "refs.unresolved": g_refs,
    "timing.overlap": g_overlap,
    "timing.dead_air": g_dead_air,
    "pacing.words_per_minute": g_wpm,
    "performance.density": g_density,
    "lipsync.coverage": g_coverage,
    "lipsync.offset": g_offset,
    "audio.clipping": g_clipping,
    "audio.loudness": g_loudness,
}


# ------------------------------------------------------------------------------------------ selection
def select(gates: Any) -> list[dict]:
    """Catalogue entries for ``gates`` (None = every implemented gate). Accepts exact ids, aliases and
    family prefixes ('lipsync' or 'lipsync.*'). Raises :class:`QAError` (E_UNKNOWN_QA_GATE)."""
    cat = catalogue()
    by_id = {g["id"]: g for g in cat}
    alias = {a: g["id"] for g in cat for a in g.get("aliases", [])}
    if gates is None:
        return [g for g in cat if g.get("status") == "implemented"]
    if isinstance(gates, str):
        gates = [s.strip() for s in gates.split(",") if s.strip()]
    if not isinstance(gates, list) or not all(isinstance(x, str) for x in gates):
        raise QAError("E_BAD_ARGUMENT", [_iss("E_BAD_ARGUMENT", "/gates", "gates must be a list of gate ids",
                                              got=gates if not isinstance(gates, (dict, list)) else None)])
    if not gates:   # an empty selection would run nothing and read as a pass
        raise QAError("E_BAD_ARGUMENT", [_iss("E_BAD_ARGUMENT", "/gates", "gates is empty, so no gate would run; "
                                              "omit 'gates' to run every implemented gate, or name some (describe "
                                              "section=qa_gates)", fix=[{"op": "remove", "path": "/gates"}])])
    from starforge.validate.issues import suggest
    want, bad = [], []
    families = sorted({g.split(".")[0] for g in by_id})
    for k, x in enumerate(gates):
        name = x.strip()
        fam = name[:-2] if name.endswith(".*") else name
        if name in by_id:
            want.append(name)
        elif name in alias:
            want.append(alias[name])
        elif fam in families:
            want += [g for g in by_id if g.split(".")[0] == fam]
        else:
            dym = suggest(name, list(by_id) + families, cutoff=0.5)
            bad.append(_iss("E_UNKNOWN_QA_GATE", f"/gates/{k}", f"unknown QA gate {name!r}; known: {list(by_id)} "
                            f"(or a family: {families})", got=name, did_you_mean=dym or None,
                            fix=[{"op": "replace", "path": f"/gates/{k}", "value": dym[0]}] if dym else None,
                            auto=len(dym) == 1))
    if bad:
        raise QAError("E_UNKNOWN_QA_GATE", bad)
    order = [g["id"] for g in cat]
    return [by_id[i] for i in sorted(dict.fromkeys(want), key=order.index)]


def resolve_thresholds(selected: list[dict], overrides: Any) -> list[dict]:
    """Copy each gate with ``threshold_resolved`` ($assembler.* / $plan.* filled, overrides applied)."""
    from starforge.validate.issues import suggest
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise QAError("E_BAD_ARGUMENT", [_iss("E_BAD_ARGUMENT", "/thresholds", "thresholds must be an object "
                                              "{gate_id: {key: value}}")])
    cat = {g["id"]: g for g in catalogue()}
    bad = []
    for gid, vals in overrides.items():
        if gid not in cat:
            dym = suggest(gid, cat, cutoff=0.5)
            bad.append(_iss("E_UNKNOWN_QA_GATE", f"/thresholds/{_esc(gid)}", f"unknown QA gate {gid!r} in thresholds",
                            got=gid, did_you_mean=dym or None,
                            fix=[{"op": "move", "from": f"/thresholds/{_esc(gid)}", "path": f"/thresholds/{_esc(dym[0])}"}]
                            if dym else None, auto=len(dym) == 1))
            continue
        if not isinstance(vals, dict):
            bad.append(_iss("E_BAD_ARGUMENT", f"/thresholds/{_esc(gid)}", f"thresholds[{gid!r}] must be an object"))
            continue
        keys = list(cat[gid].get("threshold", {}))
        for k, v in vals.items():
            ptr = f"/thresholds/{_esc(gid)}/{_esc(k)}"
            if k not in keys:
                dym = suggest(k, keys, cutoff=0.5)
                bad.append(_iss("E_BAD_ARGUMENT", ptr, f"gate {gid!r} has no threshold {k!r}; keys: {keys}", got=k,
                                did_you_mean=dym or None,
                                fix=[{"op": "move", "from": ptr, "path": f"/thresholds/{_esc(gid)}/{_esc(dym[0])}"}]
                                if dym else None, auto=len(dym) == 1))
            elif not _num(v):
                bad.append(_iss("E_BAD_ARGUMENT", ptr, f"threshold {gid}.{k} must be a number", got=v))
    if bad:
        raise QAError(bad[0]["code"], bad)
    from . import planner_rules, threshold_value
    audio, rules = assembler_audio_defaults(), planner_rules()
    out = []
    for g in selected:
        th = {}
        for k, v in g.get("threshold", {}).items():
            th[k] = threshold_value(v, audio, rules)
        ov = overrides.get(g["id"]) or {}
        th.update(ov)
        out.append({**g, "threshold_resolved": th, "threshold_override": dict(ov)})
    return out


# ------------------------------------------------------------------------------------------ run
def run(scene: dict | None = None, *, scene_path: str | None = None, assembled: Path | None = None,
        mix: Path | None = None, gates: Any = None, visemes: Mapping[str, Path] | None = None,
        thresholds: Any = None, root: Path = ROOT, lipsync_cache: Path | None = LIPSYNC_CACHE) -> dict:
    """Run the selected gates and return a ``starforge.qa/1`` document.

    ``scene`` is a starforge.scene/1 dict (optional when only audio gates apply), ``assembled`` an
    assembled media file, ``mix`` a mix WAV, ``visemes`` ``{line_id: visemes path}`` (lines not listed
    are looked up in ``lipsync_cache`` by WAV sha256), ``gates`` ids / families (None = all
    implemented), ``thresholds`` ``{gate_id: {key: number}}`` overrides. Paths must already be
    resolved and checked by the caller. Raises :class:`QAError` only for bad ``gates``/``thresholds``.
    """
    selected = resolve_thresholds(select(gates), thresholds)
    ctx = Ctx(scene, scene_path=scene_path, assembled=assembled, mix=mix, visemes=visemes, root=root,
              lipsync_cache=lipsync_cache)
    results = []
    for g in selected:
        t0 = time.perf_counter()
        if g.get("status") != "implemented" or g["id"] not in GATES:
            r = skipped(g, f"planned, not implemented yet; depends on: {g.get('depends_on', 'unspecified')}",
                        planned=True, depends_on=g.get("depends_on"))
        else:
            try:
                r = GATES[g["id"]](ctx, g)
            except Exception as e:  # a crashing gate must never read as a pass
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-1]
                where = f"{Path(tb.filename).name}:{tb.lineno}"
                r = gate_result(g, "fail", None, f"gate crashed: {type(e).__name__}: {e} ({where})",
                                "report this; the gate could not check anything",
                                issues=[_iss("E_QA_GATE_CRASHED", "", f"{g['id']} crashed: {type(e).__name__}: {e} "
                                             f"({where})")])
        r["seconds"] = round(time.perf_counter() - t0, 3)
        results.append(r)
    inputs = {"assembled": ctx.rel(assembled), "mix": ctx.rel(mix),
              "visemes": {k: ctx.rel(Path(v)) for k, v in (visemes or {}).items()}}
    if ctx.scene_mix is not None:   # what the audio gates measured when no assembled/mix was passed
        inputs["scene_mix"] = ctx.rel(ctx.scene_mix)
    sid = scene.get("id") if isinstance(scene, dict) else None
    return build(results, scene_id=sid, scene_path=scene_path, fps=ctx.fps if scene is not None else None,
                 timing=ctx.timing, inputs=inputs)


__all__ = ["run", "select", "resolve_thresholds", "QAError", "GATES", "Ctx", "LIPSYNC_CACHE"]
