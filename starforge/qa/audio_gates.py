"""Gates that read the audio: lip-sync coverage and offset, clipping, loudness."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import assembler_audio_defaults
from .report import gate_result, skipped

from .context import _iss, _max_run, _num, Ctx, FULL_SCALE


def g_coverage(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given")
    recs = ctx.line_visemes()
    no_audio = [ln["id"] for _, ln in ctx.lines if ln["id"] not in recs]
    if not recs:
        return skipped(g, "no line has timing.audio yet", "run the audio stage first (synthesize_lines / plan_shots)",
                       measured={"lines_with_audio": 0, "lines_without_audio": len(no_audio)})
    max_err = float(g["threshold_resolved"]["max_duration_error_frames"])
    issues, calls, lines = [], [], {}
    for lid, rec in recs.items():
        i = rec["index"]
        own = list(rec["issues"])
        doc = rec.get("doc")
        info = {"audio": rec["wav_rel"], "visemes": ctx.rel(Path(rec["visemes"])) if rec.get("visemes") else None,
                "source": rec.get("source")}
        if doc is not None:
            vfps = int(doc["frames_fps"])
            n = len(doc["weights"])
            err = abs(n / vfps - rec["wav_duration"]) * ctx.fps
            info.update(frames=n, frames_fps=vfps, duration_error_frames=round(err, 3))
            vrel = info["visemes"]
            if doc.get("wav_sha256") != rec["wav_sha256"]:
                own.append(_iss("E_QA_VISEMES_STALE", f"/lines/{i}", f"line {lid!r} visemes {vrel} were made from a "
                                f"different WAV (wav_sha256 {str(doc.get('wav_sha256'))[:12]}... != "
                                f"{rec['wav_sha256'][:12]}...); the audio changed after lip sync", got=vrel))
            if vfps != ctx.fps:
                own.append(_iss("E_QA_VISEMES_FPS_MISMATCH", f"/lines/{i}", f"line {lid!r} visemes {vrel} are at "
                                f"{vfps} fps; the scene is {ctx.fps} fps", got=vfps))
            if err > max_err + 1e-9:
                own.append(_iss("E_QA_VISEMES_DURATION_MISMATCH", f"/lines/{i}",
                                f"line {lid!r} visemes {vrel} last {n / vfps:.3f}s ({n} frames at {vfps} fps) but the "
                                f"WAV lasts {rec['wav_duration']:.3f}s: {err:.2f} frames off (limit {max_err:g})",
                                got=round(err, 3)))
        if own:
            info["ok"] = False
            if rec.get("fix_call") and any(x["code"] != "E_QA_AUDIO_MISSING" for x in own):
                c = json.loads(json.dumps(rec["fix_call"]))
                if any(x["code"] in ("E_QA_VISEMES_STALE", "E_QA_VISEMES_DURATION_MISMATCH") for x in own):
                    c["arguments"]["refresh"] = True
                calls.append(c)
        else:
            info["ok"] = True
        lines[lid] = info
        issues += own
    covered = sum(1 for x in lines.values() if x["ok"])
    measured = {"lines_with_audio": len(recs), "covered": covered, "lines_without_audio": len(no_audio),
                "lines": lines}
    if issues:
        bad = [lid for lid, x in lines.items() if not x["ok"]]
        hint = (f"run lipsync for line(s) {bad} (fix_calls holds the exact calls) and pass the results as "
                "run_qa visemes={line_id: path}" if calls else
                f"re-run the audio stage for line(s) {bad}; their WAVs are missing")
        return gate_result(g, "fail", measured, f"{len(bad)} of {len(recs)} line(s) with audio lack matching visemes; "
                           f"first: {issues[0]['message']}", hint, path=issues[0]["path"], issues=issues,
                           fix_calls=calls or None)
    return gate_result(g, "pass", measured, f"all {len(recs)} line(s) with audio have matching visemes")


def _lag(mouth, env, max_lag: int) -> tuple[float, float, list]:
    """(lag frames, r at the peak, curve). Positive lag = mouth after sound. Parabolic sub-frame peak.
    A peak on the first or last lag of the window is not a real maximum; callers check :func:`_at_edge`."""
    import numpy as np
    n = len(mouth)
    curve = []
    for lag in range(-max_lag, max_lag + 1):
        a, b = (mouth[lag:], env[:n - lag]) if lag >= 0 else (mouth[:n + lag], env[-lag:])
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            curve.append(float("nan"))
            continue
        curve.append(float(np.corrcoef(a, b)[0, 1]))
    c = np.array(curve)
    if np.all(np.isnan(c)):
        return float("nan"), float("nan"), curve
    k = int(np.nanargmax(c))
    off = 0.0
    if 0 < k < len(c) - 1 and not (np.isnan(c[k - 1]) or np.isnan(c[k + 1])):
        d = c[k - 1] - 2 * c[k] + c[k + 1]
        if d < 0:
            off = 0.5 * (c[k - 1] - c[k + 1]) / d
    return float(k - max_lag + off), float(c[k]), curve


def _at_edge(lag: float, max_lag: int) -> bool:
    return abs(lag) >= max_lag - 0.5


def _envelopes(doc: dict, data, sr: int):
    import numpy as np
    w = np.asarray(doc["weights"], dtype=np.float64)
    fps = int(doc["frames_fps"])
    n = w.shape[0]
    mouth = np.clip(w.sum(axis=1), 0.0, 1.0) if n else np.zeros(0)
    mono = data.mean(axis=1).astype(np.float64)
    hop = sr / float(fps)
    env = np.empty(n)
    for k in range(n):   # window centred on k/fps, where frame k of the visemes is sampled (no half-frame bias)
        seg = mono[max(0, int(round((k - 0.5) * hop))):max(0, int(round((k + 0.5) * hop)))]
        env[k] = math.sqrt(float(np.mean(seg * seg))) if seg.size else 0.0
    db = 20.0 * np.log10(np.maximum(env, 1e-9))
    db = np.maximum(db, (db.max() if n else 0.0) - 40.0)
    return mouth, db, fps


def g_offset(ctx: Ctx, g: dict) -> dict:
    if ctx.doc is None:
        return skipped(g, "no scene given")
    recs = ctx.line_visemes()
    usable = {lid: r for lid, r in recs.items() if r.get("doc") is not None}
    if not usable:
        why = "no line has timing.audio yet" if not recs else "no line with audio has readable visemes"
        return skipped(g, why, "run lipsync for the lines (see lipsync.coverage fix_calls), then re-run run_qa")
    th = g["threshold_resolved"]
    max_lag, min_r, min_frames = float(th["max_lag_frames"]), float(th["min_r"]), int(th["min_frames"])
    max_lead = float(th.get("max_lead_frames", max_lag))

    def out_of_sync(lag_frames: float) -> bool:   # late beyond max_lag, or early beyond max_lead
        return lag_frames > max_lag + 1e-9 or -lag_frames > max_lead + 1e-9

    lines, issues, not_measured = {}, [], {}
    worst = None
    for lid, rec in usable.items():
        i, doc = rec["index"], rec["doc"]
        data, sr = ctx.samples(rec["wav"])
        mouth, env, vfps = _envelopes(doc, data, sr)
        if len(mouth) < min_frames:
            not_measured[lid] = f"{len(mouth)} frames < {min_frames}"
            continue
        window = max(2, min(int(round(vfps * float(th.get("search_s", 1.0)))), len(mouth) // 2))
        lag, r, _ = _lag(mouth, env, window)
        if math.isnan(lag):
            not_measured[lid] = "flat envelope (silence or constant mouth)"
            continue
        lag_scene = lag * ctx.fps / vfps
        ms = lag / vfps * 1000.0
        rec_out = {"lag_frames": round(lag_scene, 2), "lag_ms": round(ms, 1), "r": round(r, 3),
                   "window_frames": window, "visemes": ctx.rel(Path(rec["visemes"]))}
        # an unreliable measurement never gets a direction or a shift: low r, or a peak on the window edge
        if r < min_r or _at_edge(lag, window):
            why = (f"envelopes correlate weakly (r={r:.2f} < {min_r:g})" if r < min_r else
                   f"the best match is at the edge of the +-{window}-frame search window (r={r:.2f})")
            rec_out["measurable"] = False
            lines[lid] = rec_out
            code = "W_QA_LIPSYNC_LOW_CORRELATION" if r < min_r else "W_QA_LIPSYNC_UNMEASURABLE"
            issues.append(_iss(code, f"/lines/{i}", f"line {lid!r}: offset not measurable: {why}; no direction or "
                               "shift is implied. Regenerate the visemes from this WAV and its transcript "
                               "(fix_calls) or check by eye", got=round(r, 3)))
            continue
        rec_out["measurable"] = True
        lines[lid] = rec_out
        if worst is None or abs(lag_scene) > abs(lines[worst]["lag_frames"]):
            worst = lid
        if out_of_sync(lag_scene):
            late = lag_scene > 0
            issues.append(_iss("E_QA_LIPSYNC_OFFSET", f"/lines/{i}",
                               f"line {lid!r}: mouth is {abs(lag_scene):.1f} frames ({abs(ms):.0f} ms) "
                               f"{'LATE (after the voice)' if late else 'EARLY (before the voice)'}; limit "
                               f"{max_lag if late else max_lead:g} frames {'late' if late else 'early'} (r={r:.2f}, "
                               f"visemes {lines[lid]['visemes']})",
                               got=round(lag_scene, 2)))
    measured = {"lines": lines, "not_measured": not_measured,
                "worst": {"line": worst, **lines[worst]} if worst else None}
    if not lines:
        return skipped(g, "no line long enough to measure", measured=measured)
    fails = [x for x in issues if x["code"] == "E_QA_LIPSYNC_OFFSET"]
    if fails:
        lid = next(k for k, v in lines.items() if v.get("measurable") and out_of_sync(v["lag_frames"]))
        v, rec = lines[lid], usable[lid]
        late = v["lag_frames"] > 0
        n = max(1, int(math.floor(abs(v["lag_frames"]) + 0.5)))
        calls = [{"tool": "lipsync", "arguments": {**usable[k]["fix_call"]["arguments"], "refresh": True}}
                 for k, x in lines.items() if (not x.get("measurable") or out_of_sync(x["lag_frames"]))
                 and usable[k].get("fix_call")]
        hint = (f"line {lid!r}: visemes are {abs(v['lag_frames']):.1f} frames {'late' if late else 'early'}; "
                f"regenerate them with lipsync(wav={rec['wav_rel']!r}, line_id={lid!r}, fps={ctx.fps}, refresh=true) "
                f"or shift the weights {'earlier' if late else 'later'} by {n} frame(s)"
                + (f"; {len(fails) - 1} more line(s) in issues" if len(fails) > 1 else ""))
        return gate_result(g, "fail", measured, f"{len(fails)} line(s) out of sync; worst {worst!r} at "
                           f"{lines[worst]['lag_frames']:+.1f} frames", hint, path=fails[0]["path"], issues=issues,
                           fix_calls=calls or None)
    if issues:
        calls = [{"tool": "lipsync", "arguments": {**usable[k]["fix_call"]["arguments"], "refresh": True}}
                 for k, x in lines.items() if not x.get("measurable") and usable[k].get("fix_call")]
        n_ok = sum(1 for x in lines.values() if x.get("measurable"))
        return gate_result(g, "warn", measured, f"{n_ok} line(s) in sync (late <= {max_lag:g}, early <= {max_lead:g} frames), but "
                           f"{len(issues)} line(s) could not be measured reliably", "regenerate those lines' visemes "
                           "from their WAV and transcript (fix_calls), then re-run run_qa; or check them by eye",
                           path=issues[0]["path"], issues=issues, fix_calls=calls or None)
    return gate_result(g, "pass", measured, f"{len(lines)} line(s) in sync; worst {worst!r} "
                       f"{lines[worst]['lag_frames']:+.1f} frames")


def _audio_targets(ctx: Ctx) -> list[tuple[str, Path, str]]:
    """[(label, path, pointer)] for mix-level inputs: assembled, mix, else scene audio.mix."""
    out = []
    if ctx.assembled is not None:
        out.append(("assembled", ctx.assembled, "/assembled"))
    if ctx.mix is not None:
        out.append(("mix", ctx.mix, "/mix"))
    if not out and ctx.doc is not None:
        a = ctx.doc.get("audio") if isinstance(ctx.doc.get("audio"), dict) else {}
        if isinstance(a.get("mix"), str) and a["mix"]:
            from starforge.validate.paths import inside
            p = inside(a["mix"], ctx.root)
            if p is not None and p.is_file():
                out.append(("scene audio.mix", p, "/audio/mix"))
                ctx.scene_mix = p
    return out


def g_clipping(ctx: Ctx, g: dict) -> dict:
    import numpy as np
    th = g["threshold_resolved"]
    ceiling = 10 ** (float(th.get("max_sample_dbfs", 0.0)) / 20.0)
    full = FULL_SCALE * ceiling
    max_run = int(th["max_consecutive_full_scale"])
    files = _audio_targets(ctx)
    if not files and ctx.doc is not None:
        for i, ln in ctx.lines:
            p, rel, problem = ctx.line_audio(i, ln)
            if p is not None:
                files.append((f"line {ln['id']}", p, f"/lines/{i}/timing/audio"))
    if not files:
        return skipped(g, "no audio to scan: pass assembled= or mix=, or give lines timing.audio")
    measured, issues = {}, []
    status = "pass"
    for label, p, ptr in files:
        try:
            data, sr = ctx.samples(p)
        except Exception as e:
            issues.append(_iss("E_QA_AUDIO_UNREADABLE", ptr, f"{label} {ctx.rel(p)} cannot be decoded: {e}",
                               got=ctx.rel(p)))
            status = "fail"
            continue
        a = np.abs(data)
        peak = float(a.max()) if a.size else 0.0
        overs = int((a > 1.0 + 1e-6).sum())
        fs = a >= full - 1e-7
        run = max((_max_run(fs[:, c]) for c in range(fs.shape[1])), default=0)
        n_fs = int(fs.sum())
        measured[ctx.rel(p)] = {"peak_dbfs": round(20 * math.log10(peak), 2) if peak > 0 else None,
                                "full_scale_samples": n_fs, "longest_full_scale_run": run, "overs": overs}
        j = int(ptr.split("/")[2]) if ptr.startswith("/lines/") else None
        fix = None
        if j is not None:
            ln = ctx.doc["lines"][j]
            gain = float(ln["gain"]) if _num(ln.get("gain")) else 1.0
            fix = [{"op": "replace" if "gain" in ln else "add", "path": f"/lines/{j}/gain",
                    "value": round(gain * 10 ** (-3 / 20), 3)}]
        if overs or run > max_run:
            status = "fail"
            issues.append(_iss("E_QA_CLIPPING", f"/lines/{j}" if j is not None else ptr,
                               f"{label} {ctx.rel(p)} clips: {overs} sample(s) over full scale, longest run of "
                               f"{run} full-scale samples (limit {max_run}); peak {measured[ctx.rel(p)]['peak_dbfs']} "
                               "dBFS", got=run, fix=fix))
        elif n_fs:
            status = "warn" if status == "pass" else status
            issues.append(_iss("W_QA_FULL_SCALE_SAMPLES", f"/lines/{j}" if j is not None else ptr,
                               f"{label} {ctx.rel(p)} touches full scale {n_fs} time(s) (no sustained clipping)",
                               got=n_fs, fix=fix))
    if status == "pass":
        return gate_result(g, "pass", measured, f"no clipping in {len(files)} file(s)")
    hint = ("lower the clipping line's gain by 3 dB (the issue's JSON Patch) and re-run the audio stage, or re-assemble "
            "(assemble_episode applies a true-peak limiter)")
    return gate_result(g, status, measured, issues[0]["message"], hint, path=issues[0]["path"], issues=issues)


def g_loudness(ctx: Ctx, g: dict) -> dict:
    files = _audio_targets(ctx)
    if not files:
        return skipped(g, "no mix to measure: pass assembled= (an assembled mp4) or mix= (a mix WAV)",
                       "assemble_episode output or the audio stage mix")
    th = dict(g["threshold_resolved"])
    over = g.get("threshold_override") or {}
    defaults = assembler_audio_defaults()
    scene_audio = (ctx.doc or {}).get("audio") if isinstance((ctx.doc or {}).get("audio"), dict) else {}
    try:
        from starforge.edit import measure_loudness
    except ImportError as e:
        return gate_result(g, "fail", None, f"starforge.edit cannot be imported here: {e}", "run doctor",
                           issues=[_iss("E_QA_MEASUREMENT_FAILED", files[0][2], f"cannot measure loudness: {e}")])
    measured, issues, used = {}, [], {}
    for label, p, ptr in files:
        target, ceiling, source = defaults.get("target_lufs"), defaults.get("true_peak_db"), "assembler default"
        if _num(scene_audio.get("target_lufs")):
            target, source = float(scene_audio["target_lufs"]), "scene audio"
        if _num(scene_audio.get("true_peak_db")):
            ceiling = float(scene_audio["true_peak_db"])
        if label == "assembled":
            rep = p.with_suffix(".report.json")
            try:
                lo = json.loads(rep.read_text(encoding="utf-8"))["audio"]["loudness"]
                if _num(lo.get("target_lufs")):
                    target, source = float(lo["target_lufs"]), f"assembler report {ctx.rel(rep)}"
                if _num(lo.get("true_peak_ceiling_db")):
                    ceiling = float(lo["true_peak_ceiling_db"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if _num(over.get("target_lufs")):
            target, source = float(over["target_lufs"]), "run_qa thresholds"
        if _num(over.get("true_peak_db")):
            ceiling = float(over["true_peak_db"])
        tol, tp_tol = float(th.get("tolerance_lu", 1.0)), float(th.get("true_peak_tolerance_db", 0.05))
        used = {"target_lufs": target, "tolerance_lu": tol, "true_peak_db": ceiling, "true_peak_tolerance_db": tp_tol,
                "target_source": source}
        try:
            m = measure_loudness(p)
        except (OSError, RuntimeError, ValueError) as e:
            issues.append(_iss("E_QA_MEASUREMENT_FAILED", ptr, f"cannot measure {label} {ctx.rel(p)}: {e} (FFmpeg "
                               "with the ebur128 filter must be on PATH; see doctor)", got=ctx.rel(p)))
            continue
        i_lufs, tp = m.get("integrated_lufs"), m.get("true_peak_dbtp")
        premaster = label == "scene audio.mix"
        measured[ctx.rel(p)] = {"integrated_lufs": i_lufs, "true_peak_dbtp": tp, "lra_lu": m.get("lra_lu"),
                                "target_lufs": target, "true_peak_db": ceiling, "target_source": source,
                                "role": "pre-master (scene audio.mix)" if premaster else label}
        problems = []
        if i_lufs is None:
            problems.append(("E_QA_LOUDNESS_OFF_TARGET", f"{label} {ctx.rel(p)} is silent (no measurable integrated "
                             f"loudness); target {target} LUFS", None))
        elif abs(i_lufs - target) > tol + 1e-9:
            problems.append(("E_QA_LOUDNESS_OFF_TARGET", f"{label} {ctx.rel(p)} measures {i_lufs:.1f} LUFS; target "
                             f"{target:g} +-{tol:g} LU ({source})", i_lufs))
        if tp is not None and tp > ceiling + tp_tol:
            problems.append(("E_QA_TRUE_PEAK_OVER", f"{label} {ctx.rel(p)} true peak {tp:.2f} dBTP is over the "
                             f"{ceiling:g} dBTP ceiling", tp))
        for code, msg, got in problems:
            if premaster:   # the assembler masters this file later: informative, never blocking
                issues.append(_iss("W_QA_LOUDNESS_PREMASTER", ptr, msg + "; this is the scene's pre-master mix, "
                                   "which assemble_episode normalises to the delivery target, so it does not "
                                   "block. Measure the delivery with run_qa(assembled=<assembled mp4>)", got=got))
            else:
                issues.append(_iss(code, ptr, msg, got=got))
    g = dict(g, threshold_resolved={**th, **{k: v for k, v in used.items() if k != "target_source"}})
    if issues and all(i["code"] == "W_QA_LOUDNESS_PREMASTER" for i in issues):
        return gate_result(g, "warn", measured, issues[0]["message"],
                           "nothing to fix in the scene: delivery loudness is set by assemble_episode. Assemble the "
                           "episode (assemble_episode rundown=...) and re-run run_qa with assembled=<its output> to "
                           "check the delivered file", path=issues[0]["path"], issues=issues)
    if issues:
        calls = None
        for label, p, _ptr in files:
            if label != "assembled":
                continue
            try:
                rep_doc = json.loads(p.with_suffix(".report.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rd = rep_doc.get("rundown") if isinstance(rep_doc, dict) else None
            if isinstance(rd, str) and rd:
                calls = [{"tool": "assemble_episode", "arguments": {"rundown": rd, "out": ctx.rel(p)}}]
        hint = ("re-assemble with assemble_episode (it normalises to the rundown audio.target_lufs with a true-peak "
                "limiter)" + (" - fix_calls has the exact call" if calls else "")
                + ", or normalise the mix you passed as mix= to the target")
        return gate_result(g, "fail", measured, issues[0]["message"], hint, path=issues[0]["path"], issues=issues,
                           fix_calls=calls)
    return gate_result(g, "pass", measured, "on target: " + "; ".join(
        f"{k} {v['integrated_lufs']:.1f} LUFS / {v['true_peak_dbtp']} dBTP" for k, v in measured.items()))
