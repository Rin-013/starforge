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

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import assembler_audio_defaults, catalogue
from .report import build, gate_result, skipped

from starforge.project import ROOT
LIPSYNC_CACHE = ROOT / "output" / ".starforge" / "lipsync"
FULL_SCALE = 32767.0 / 32768.0
BEAT_TRACKS = ("sfx", "replay", "broll", "graphics", "props", "events", "motion", "gestures", "camera")
# A gap is excused only by an authored beat: entries with "auto": true (planner nods, gaze, blinks) never
# excuse dead air, so plan_performance cannot hide silence the audio really has (review P1).
GROUP_ACTORS = ("*listeners", "*all", "*speaker")
DEFAULT_GESTURE_HOLD = 0.6
_WORD_RE = re.compile(r"[\w]+(?:['’][\w]+)*", re.UNICODE)
_HEAD_RE = {k: re.compile(rb'"' + k.encode() + rb'"\s*:\s*"([^"]*)"') for k in ("schema", "wav_sha256", "line_id")}
_FPS_RE = re.compile(rb'"frames_fps"\s*:\s*(\d+)')


class QAError(ValueError):
    """Caller mistakes in run() arguments (unknown gate, bad threshold). ``issues`` are Issue dicts."""

    def __init__(self, code: str, issues: list[dict]):
        self.code = code
        self.issues = issues
        super().__init__(issues[0]["message"] if issues else code)


def _iss(code: str, path: str, message: str, *, got: Any = None, fix: list | None = None, auto: bool = False,
         did_you_mean: list | None = None) -> dict:
    from starforge.validate.issues import make
    return make(code, path, message, got=got, fix=fix, auto_fixable=auto, did_you_mean=did_you_mean,
                replace_with_match=False, source="starforge.qa").to_dict()


def _esc(s: Any) -> str:
    return str(s).replace("~", "~0").replace("/", "~1")


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _shift_ref(ref: Any, delta: float) -> Any:
    """``ref`` moved by ``delta`` seconds, keeping its anchor ("L3.start+1" -> "L3.start+1.4"); None if not possible."""
    import dataclasses
    from starforge.spec import timeref as tr
    try:
        r = tr.parse(ref)
    except Exception:
        return None
    if r.kind == "seconds":
        return round(max(0.0, (r.seconds or 0.0) + delta), 3)
    if r.word_index is not None:
        return None
    return dataclasses.replace(r, offset=round(r.offset + delta, 3)).text()


def _entry_at(doc: Mapping | None, pointer: str) -> Any:
    """The scene object that owns a time-ref pointer such as /tracks/gestures/3/at (None if absent)."""
    node: Any = doc
    for part in pointer.split("/")[1:-1]:
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, Mapping):
            node = node.get(part)
        else:
            return None
    return node


def _merge_spans(spans) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _section_of(issue: Mapping) -> str | None:
    ref = issue.get("allowed_ref")
    return ref.rsplit("/", 1)[-1] if isinstance(ref, str) and "#/" in ref else None


# ------------------------------------------------------------------------------------------ context
class Ctx:
    """Everything the gates share: the scene, resolved times, inputs and lazily read audio."""

    def __init__(self, doc: dict | None, *, scene_path: str | None, assembled: Path | None, mix: Path | None,
                 visemes: Mapping[str, Path] | None, root: Path, lipsync_cache: Path | None):
        self.doc = doc if isinstance(doc, dict) else None
        self.scene_path = scene_path
        self.assembled, self.mix = assembled, mix
        self.visemes_arg = dict(visemes or {})
        self.root = root
        self.lipsync_cache = lipsync_cache
        fps = self.doc.get("fps") if self.doc else None
        self.fps = fps if isinstance(fps, int) and not isinstance(fps, bool) and fps > 0 else 24
        self.lines: list[tuple[int, dict]] = [(i, ln) for i, ln in enumerate((self.doc or {}).get("lines") or [])
                                              if isinstance(ln, dict) and isinstance(ln.get("id"), str)]
        self.line_index = {ln["id"]: i for i, ln in self.lines}
        self.table: dict = {}
        self.estimated = True
        self.times: dict[str, float] = {}
        if self.doc is not None and self.lines:
            from starforge.validate.scene import _cue_table, _resolve_all
            self.table, self.estimated, _end = _cue_table(self.doc)
            self.times = _resolve_all(self.doc, self.table)
        self.scene_mix: Path | None = None    # set when a gate measured the scene's own (pre-master) audio.mix
        self._audio: dict[str, tuple] = {}
        self._sha: dict[str, str] = {}
        self._line_visemes: dict | None = None
        self._cache_index: dict | None = None

    # ---- naming
    def rel(self, p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return p.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(p)

    @property
    def timing(self) -> str | None:
        if not self.lines:
            return None
        return "estimated" if self.estimated else "audio"

    # ---- audio
    def sha256(self, p: Path) -> str:
        key = str(p)
        if key not in self._sha:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            self._sha[key] = h.hexdigest()
        return self._sha[key]

    def samples(self, p: Path):
        """(float32 array [frames, channels], sample rate). soundfile first, PyAV for containers."""
        key = str(p)
        if key not in self._audio:
            self._audio[key] = _read_samples(p)
        return self._audio[key]

    def line_audio(self, i: int, ln: dict) -> tuple[Path | None, str | None, dict | None]:
        """(path, rel, issue) for a line's timing.audio; (None, None, None) when the line has no audio."""
        timing = ln.get("timing") if isinstance(ln.get("timing"), dict) else {}
        rel = timing.get("audio")
        if not isinstance(rel, str) or not rel:
            return None, None, None
        from starforge.validate.paths import inside
        p = inside(rel, self.root)
        ptr = f"/lines/{i}/timing/audio"
        if p is None:
            return None, rel, _iss("E_PATH_OUTSIDE_STUDIO", ptr, f"line {ln['id']!r} audio {rel!r} is outside the "
                                   "studio folder", got=rel)
        if not p.is_file():
            return None, rel, _iss("E_QA_AUDIO_MISSING", ptr, f"line {ln['id']!r} audio {rel!r} does not exist "
                                   "(re-run the audio stage)", got=rel)
        return p, rel, None

    # ---- visemes
    def cache_index(self) -> dict[str, list[tuple[Path, str | None, int | None]]]:
        """wav_sha256 -> [(visemes path, line_id, frames_fps)] from the lip-sync cache (file heads only)."""
        if self._cache_index is None:
            idx: dict = {}
            d = self.lipsync_cache
            if d is not None and d.is_dir():
                for p in sorted(d.glob("*.json")):
                    try:
                        with open(p, "rb") as f:
                            head = f.read(1024)
                    except OSError:
                        continue
                    m = {k: rx.search(head) for k, rx in _HEAD_RE.items()}
                    if not m["schema"] or m["schema"].group(1) != b"starforge.visemes/1" or not m["wav_sha256"]:
                        continue
                    fps = _FPS_RE.search(head)
                    idx.setdefault(m["wav_sha256"].group(1).decode(), []).append(
                        (p, m["line_id"].group(1).decode() if m["line_id"] else None,
                         int(fps.group(1)) if fps else None))
            self._cache_index = idx
        return self._cache_index

    def line_visemes(self) -> dict[str, dict]:
        """Per line with audio: {index, wav, wav_rel, issues[], visemes, doc, source, duration, ...}."""
        if self._line_visemes is not None:
            return self._line_visemes
        out: dict[str, dict] = {}
        for i, ln in self.lines:
            lid = ln["id"]
            wav, rel, problem = self.line_audio(i, ln)
            if rel is None:
                continue
            rec: dict = {"index": i, "wav": wav, "wav_rel": rel, "issues": [], "doc": None, "visemes": None,
                         "source": None}
            out[lid] = rec
            if problem:
                rec["issues"].append(problem)
                continue
            try:
                data, sr = self.samples(wav)
                rec["wav_duration"] = data.shape[0] / float(sr)
            except Exception as e:  # unreadable audio is a finding, not a crash
                rec["issues"].append(_iss("E_QA_AUDIO_UNREADABLE", f"/lines/{i}/timing/audio",
                                          f"line {lid!r} audio {rel!r} cannot be decoded: {e}", got=rel))
                continue
            sha = self.sha256(wav)
            call = {"tool": "lipsync", "arguments": {"wav": rel, "text": ln.get("text"), "line_id": lid,
                                                     "fps": self.fps}}
            rec["fix_call"] = call
            vp, source = self.visemes_arg.get(lid), "argument"
            if vp is None:
                source = "cache"
                cands = self.cache_index().get(sha, [])
                cands = sorted(cands, key=lambda c: (c[1] != lid, c[2] != self.fps, c[0].name))
                vp = cands[0][0] if cands else None
            if vp is None:
                rec["issues"].append(_iss(
                    "E_QA_VISEMES_MISSING", f"/lines/{i}",
                    f"line {lid!r} has audio ({rel}) but no visemes: none passed for it and none in the lip-sync "
                    f"cache for this WAV; call lipsync(wav={rel!r}, text=..., line_id={lid!r}, fps={self.fps})",
                    got=lid))
                continue
            rec["visemes"], rec["source"] = vp, source
            try:
                doc = json.loads(Path(vp).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                rec["issues"].append(_iss("E_QA_VISEMES_INVALID", f"/lines/{i}", f"line {lid!r} visemes "
                                          f"{self.rel(Path(vp))} cannot be read: {e}", got=self.rel(Path(vp))))
                continue
            from starforge.lipsync import validate_visemes
            bad = validate_visemes(doc) if isinstance(doc, dict) else [{"message": "not a JSON object"}]
            if bad:
                rec["issues"].append(_iss("E_QA_VISEMES_INVALID", f"/lines/{i}", f"line {lid!r} visemes "
                                          f"{self.rel(Path(vp))} is not a valid starforge.visemes/1 document: "
                                          f"{bad[0].get('message')}", got=self.rel(Path(vp))))
                continue
            rec["doc"] = doc
            rec["wav_sha256"] = sha
        self._line_visemes = out
        return out


# ------------------------------------------------------------------------------------------ audio io
def _read_samples(p: Path):
    import numpy as np
    try:
        import soundfile as sf
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
        return data, int(sr)
    except Exception as first:
        try:
            import av
        except ImportError:
            raise first from None
        chunks, sr = [], None
        with av.open(str(p)) as c:
            if not c.streams.audio:
                raise ValueError("no audio stream") from None
            st = c.streams.audio[0]
            for frame in c.decode(st):
                a = frame.to_ndarray()
                sr = frame.sample_rate
                if frame.format.is_planar:
                    a = a.T
                else:
                    a = a.reshape(-1, len(frame.layout.channels))
                if a.dtype.kind == "i":
                    a = a.astype(np.float32) / float(np.iinfo(a.dtype).max + 1)
                chunks.append(a.astype(np.float32, copy=False))
        if not chunks:
            raise ValueError("audio stream decoded to no samples") from None
        return np.concatenate(chunks, axis=0), int(sr)


def _max_run(mask) -> int:
    import numpy as np
    if not mask.any():
        return 0
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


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
