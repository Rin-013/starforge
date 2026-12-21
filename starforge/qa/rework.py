"""Rework gates: cheap CPU checks that stop a GPU render that is wrong, duplicated or out of date.

Three gates, each a pure function that returns a list of *problems* (never raises on bad data):

* :func:`drawing_visibility` - every telestrator drawing of a segment's replay programs must be on air at some
  point: drawn during an insert / fullscreen shot (else ``W_DRAWING_DRAWN_OFF_AIR``), and at least visible in an
  insert, a wide or a fullscreen window before it is cleared (else ``E_DRAWING_NEVER_SEEN``).
* :func:`preview_report_problems` - a final may only render a segment whose preview report is clean: no
  ``over_face_issues``, no ``render_issues`` (``W_VRM_VALIDATION`` excepted, as the report builder does) and no
  ``failed_renders``.
* :func:`stale_or_duplicate` - refuse a final render of a segment whose preview is older than a newer rendered
  preview of that segment, or that another run already rendered from the identical render doc
  (:func:`render_doc_key` = normalized render doc + replay program sha256s).

Problem shape (plain dicts, JSON-safe)::

    {"gate": "drawing_visibility" | "preview_report" | "stale_or_duplicate",
     "code": "E_..." | "W_...", "severity": "error" | "warning", "segment": str | None,
     "message": str, ...gate-specific details}

:func:`decide` turns problems into a go/no-go with an explicit override (``{"by": who, "reason": why}``) that is
recorded, never implied. Nothing here renders, writes files or touches a GPU.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from starforge.project import ROOT
SCHEMA_KEY = "starforge.render_doc_key/1"
SCHEMA_DECISION = "starforge.rework_gate/1"
# drawing event types (== starforge.replay.timeline.DRAWING; kept literal so this module imports nothing heavy)
DRAWING_TYPES = frozenset({"circle", "arrow", "trajectory", "freehand", "cross", "highlight", "label"})
DEFAULT_DRAW_DURATION = 0.5          # == timeline default draw_duration
IGNORE_LAYERS = ("credit",)          # the source credit label is not an analysis drawing
REPORT_IGNORE_CODES = ("W_VRM_VALIDATION",)   # == preview_report_ep1v4.py: licence-text warnings on every render
_EPS = 1e-6


class GateRefused(RuntimeError):
    """Raised by :func:`enforce` when a gate has errors and no valid override. ``decision``: :func:`decide`'s."""

    def __init__(self, message: str, decision: dict):
        super().__init__(message)
        self.decision = decision


def _problem(gate: str, code: str, message: str, segment: str | None = None, **details) -> dict:
    return {"gate": gate, "code": code, "severity": "error" if code.startswith("E_") else "warning",
            "segment": segment, "message": message, **details}


def _load(x: Any) -> Any:
    if isinstance(x, (str, os.PathLike)):
        p = Path(x)
        if not p.is_absolute():
            p = ROOT / p
        return json.loads(p.read_text(encoding="utf-8"))
    return x


def _rel(p: Any) -> str | None:
    if p is None:
        return None
    q = Path(p)
    if not q.is_absolute():
        q = ROOT / q
    try:
        q = q.resolve()
        return q.relative_to(ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return Path(p).as_posix()


def _epoch(v: Any) -> float | None:
    """Seconds since the epoch from a number or an ISO-8601 string (naive = UTC); None if unreadable."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).timestamp()
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


# ============================================================================== 1. drawing visibility
def shot_kind(camera: Any) -> str:
    """``insert`` (a replay insert: the screen fills the frame), ``wide`` (the set wall is in shot) or ``face``."""
    c = str(camera or "")
    if c.startswith("insert"):
        return "insert"
    if "wide" in c:
        return "wide"
    return "face"


def _programs(programs: Any) -> list[dict]:
    """A resolved program, a list of programs, or a flat list of events (scene seconds) -> list of programs."""
    if programs is None:
        return []
    if isinstance(programs, Mapping):
        return [dict(programs)] if "events" in programs else []
    progs = list(programs)
    if progs and all(isinstance(p, Mapping) and "events" in p for p in progs):
        return [dict(p) for p in progs]
    if all(isinstance(e, Mapping) for e in progs):        # bare events, already in scene seconds
        return [{"scene_start": 0.0, "duration": None, "events": progs}]
    return []


def drawing_visibility(prep_or_shots: Any, programs: Any, *, fullscreen_windows: Sequence | None = None,
                       duration: float | None = None, segment: str | None = None,
                       ignore_layers: Iterable[str] = IGNORE_LAYERS) -> list[dict]:
    """Problems for telestrator drawings the program never shows.

    ``prep_or_shots``: a segment prep dict (``shots`` ``[{t, until, camera}]``, ``fullscreen_windows``
    ``[[a, b]]``, ``duration``, ``segment``) or the shot list itself. ``programs``: resolved replay programs
    (``{scene_start, duration, events}``; event ``at`` is program-relative), one program, or bare events in scene
    seconds. ``fullscreen_windows`` / ``duration`` / ``segment`` override the prep's.

    A drawing lives from ``scene_start + at`` until the first later ``clear`` of its layer (a clear without a
    layer clears all), an ``erase`` naming it, its own ``duration``, the program's end or the segment's end.
    It is *drawn on air* when an insert shot or a fullscreen window covers part of ``[at, at + draw_duration]``;
    *seen* when an insert, a wide or a fullscreen window covers part of its life.
    -> ``E_DRAWING_NEVER_SEEN`` (error) / ``W_DRAWING_DRAWN_OFF_AIR`` (warning: it pops in already drawn)."""
    prep = prep_or_shots if isinstance(prep_or_shots, Mapping) else {}
    shots = list(prep.get("shots") or []) if prep else list(prep_or_shots or [])
    wins = [(float(a), float(b)) for a, b in (fullscreen_windows if fullscreen_windows is not None
                                              else prep.get("fullscreen_windows") or [])]
    seg_end = duration if duration is not None else prep.get("duration")
    seg_end = float(seg_end) if isinstance(seg_end, (int, float)) and not isinstance(seg_end, bool) else None
    segment = segment or prep.get("segment")
    skip = set(ignore_layers or ())
    spans = []
    for s in shots:
        try:
            spans.append((float(s["t"]), float(s["until"]), shot_kind(s.get("camera")), s.get("camera")))
        except (KeyError, TypeError, ValueError):
            continue
    out: list[dict] = []
    for pi, prog in enumerate(_programs(programs)):
        off = float(prog.get("scene_start") or 0.0)
        pdur = prog.get("duration")
        ends = [off + float(pdur)] if isinstance(pdur, (int, float)) and not isinstance(pdur, bool) else []
        if seg_end is not None:
            ends.append(seg_end)
        evs = [e for e in prog.get("events") or [] if isinstance(e, Mapping) and isinstance(e.get("at"), (int, float))]
        for k, e in enumerate(evs):
            if e.get("type") not in DRAWING_TYPES or e.get("layer") in skip:
                continue
            t = float(e["at"]) + off
            dd = e.get("draw_duration")
            dd = float(dd) if isinstance(dd, (int, float)) and not isinstance(dd, bool) else DEFAULT_DRAW_DURATION
            layer = e.get("layer", "analysis")
            gone = list(ends)
            if isinstance(e.get("duration"), (int, float)):
                gone.append(t + float(e["duration"]))
            for j, c in enumerate(evs):
                ct = float(c["at"]) + off
                if ct < t - _EPS or (abs(ct - t) <= _EPS and j <= k):
                    continue
                if c.get("type") == "clear" and ("layer" not in c or c.get("layer") == layer):
                    gone.append(ct)
                elif c.get("type") == "erase":
                    tg = c.get("target")
                    if e.get("id") in (tg if isinstance(tg, list) else [tg]):
                        gone.append(ct)
            until = min(gone) if gone else float("inf")
            draw_end = t + dd
            at_draw = sorted({cam for a, b, kd, cam in spans if a <= draw_end + _EPS and b >= t - _EPS})
            on_air = any(a <= draw_end + _EPS and b >= t - _EPS for a, b in wins) or any(
                kd == "insert" and a <= draw_end + _EPS and b >= t - _EPS for a, b, kd, _c in spans)
            seen = on_air or any(a < until and b > t for a, b in wins) or any(
                kd in ("insert", "wide") and a < until and b > t for a, b, kd, _c in spans)
            if on_air:
                continue
            det = {"drawing": e.get("id"), "type": e.get("type"), "layer": layer, "program": pi,
                   "at": round(t, 3), "until": None if until == float("inf") else round(until, 3),
                   "cameras_at_draw": at_draw}
            if not seen:
                out.append(_problem("drawing_visibility", "E_DRAWING_NEVER_SEEN",
                                    f"telestrator drawing {e.get('id')!r} ({e.get('type')}) at {t:.2f} s is never on "
                                    f"air: no insert, wide or fullscreen shot shows it before it is cleared "
                                    f"(cameras while drawn: {', '.join(at_draw) or 'none'})", segment, **det))
            else:
                out.append(_problem("drawing_visibility", "W_DRAWING_DRAWN_OFF_AIR",
                                    f"telestrator drawing {e.get('id')!r} at {t:.2f} s is drawn off air "
                                    f"({', '.join(at_draw) or 'no shot'}) and only seen later, already drawn",
                                    segment, **det))
    return out


def _program_index(p: Path) -> int:
    m = re.match(r"replay_program_(\d+)\.resolved\.json$", p.name)
    return int(m.group(1)) if m else 10 ** 6


def load_segment(seg_dir: str | os.PathLike) -> tuple[dict, list[dict]]:
    """``(prep, programs)`` of a preview / final segment folder (``prep.json`` + ``replay_program_N.resolved.json``,
    in index order)."""
    sd = Path(seg_dir)
    if not sd.is_absolute():
        sd = ROOT / sd
    prep = json.loads((sd / "prep.json").read_text(encoding="utf-8"))
    progs = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(sd.glob("replay_program_*.resolved.json"), key=_program_index)]
    return prep, progs


def drawing_visibility_dir(seg_dir: str | os.PathLike, **kw) -> list[dict]:
    """:func:`drawing_visibility` of a segment folder (its ``prep.json`` and resolved replay programs)."""
    prep, progs = load_segment(seg_dir)
    kw.setdefault("segment", prep.get("segment") or Path(seg_dir).name)
    return drawing_visibility(prep, progs, **kw)


# ============================================================================== 2. preview report
def preview_report_problems(report: Any, segments: Iterable[str] | str | None = None, *,
                            ignore_codes: Iterable[str] = REPORT_IGNORE_CODES) -> list[dict]:
    """Problems that forbid a final from using a preview run, from its ``report.json`` (a dict or a path).

    ``segments``: the segments the final will render (default: every segment in the report); a segment the report
    does not cover is an error (``E_PREVIEW_REPORT_NO_SEGMENT``), as is a missing/unreadable report
    (``E_PREVIEW_REPORT_MISSING``). Per segment: each ``over_face_issues`` entry -> ``E_PREVIEW_OVER_FACE``; each
    ``render_issues`` code not in ``ignore_codes`` -> ``E_PREVIEW_RENDER_ISSUE`` (``W_GRAPHIC_OVER_FACE`` is not
    repeated when ``over_face_issues`` already lists it); each ``failed_renders`` entry -> ``E_PREVIEW_RENDER_FAILED``."""
    src = _rel(report) if isinstance(report, (str, os.PathLike)) else None
    try:
        rep = _load(report)
    except (OSError, ValueError) as e:
        return [_problem("preview_report", "E_PREVIEW_REPORT_MISSING", f"preview report {src} is missing or "
                         f"unreadable ({type(e).__name__}); the final cannot vouch for the preview", None,
                         report=src)]
    if not isinstance(rep, Mapping) or not isinstance(rep.get("segments"), Mapping):
        return [_problem("preview_report", "E_PREVIEW_REPORT_MISSING", f"preview report {src} has no 'segments'",
                         None, report=src)]
    src = src or rep.get("run")
    segs = rep["segments"]
    want = [segments] if isinstance(segments, str) else list(segments) if segments is not None else list(segs)
    ignore = set(ignore_codes or ())
    out: list[dict] = []
    for seg in want:
        s = segs.get(seg)
        if not isinstance(s, Mapping):
            out.append(_problem("preview_report", "E_PREVIEW_REPORT_NO_SEGMENT", f"preview report {src} has no "
                                f"entry for {seg} (not rendered or not reported)", seg, report=src))
            continue
        over = [i for i in s.get("over_face_issues") or [] if i]
        for i in over:
            msg = i.get("message") if isinstance(i, Mapping) else str(i)
            out.append(_problem("preview_report", "E_PREVIEW_OVER_FACE", f"preview {seg}: graphic over a face: {msg}",
                                seg, report=src, issue=i))
        for i in s.get("render_issues") or []:
            code = i.get("code") if isinstance(i, Mapping) else str(i)
            if code in ignore or (code == "W_GRAPHIC_OVER_FACE" and over):
                continue
            out.append(_problem("preview_report", "E_PREVIEW_RENDER_ISSUE", f"preview {seg} render issue {code}"
                                + (f": {i.get('message') or i.get('example')}" if isinstance(i, Mapping) else ""),
                                seg, report=src, issue=i))
        for i in s.get("failed_renders") or []:
            out.append(_problem("preview_report", "E_PREVIEW_RENDER_FAILED", f"preview {seg} has a failed render: "
                                f"{i.get('code') if isinstance(i, Mapping) else i}", seg, report=src, issue=i))
    return out


# ============================================================================== 3. stale / duplicate
def normalize_render_doc(doc: Mapping) -> dict:
    """The picture-relevant render doc: without ``lines[].words`` (the stage renderer does not read them), the
    replay overlays' raw ``program`` text and feed paths (``frames_dir``, ``index``: the program sha256 stands for
    the feed) and ``mix`` (sound). Same rules as the pilot finals' ``norm_doc`` (size and avatars kept)."""
    d = copy.deepcopy(dict(doc))
    for ln in d.get("lines") or []:
        if isinstance(ln, dict):
            ln.pop("words", None)
    for e in (d.get("overlays") or {}).get("replay") or []:
        if isinstance(e, dict):
            for k in ("program", "frames_dir", "index"):
                e.pop(k, None)
    d.pop("mix", None)
    return d


def _shas(program_shas: Any) -> list[list[str]]:
    if program_shas is None:
        return []
    if isinstance(program_shas, Mapping):
        items = list(program_shas.items())
    else:
        items = list(enumerate(program_shas))

    def k(kv):
        try:
            return (0, int(kv[0]), "")
        except (TypeError, ValueError):
            return (1, 0, str(kv[0]))
    return [[str(i), str(s)] for i, s in sorted(items, key=k)]


def render_doc_key(doc: Mapping, program_shas: Any = ()) -> str:
    """sha256 (hex) identifying the picture of a render: :func:`normalize_render_doc` of ``doc`` plus the resolved
    replay programs' sha256 (``program_shas``: list in replay index order, or ``{index: sha}``). Two renders with
    the same key render the same frames."""
    payload = {"schema": SCHEMA_KEY, "doc": normalize_render_doc(doc), "programs": _shas(program_shas)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _log_events(log: Path, seg: str, event: str) -> list[float]:
    out = []
    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("seg") == seg and ev.get("event") == event:
            t = _epoch(ev.get("at"))
            if t is not None:
                out.append(t)
    return out


def final_record(seg_dir: str | os.PathLike, *, doc: Mapping | None = None) -> dict | None:
    """``{kind: "final", run, segment, key, status, started, finished, preview_run}`` for a final segment folder
    (``<run>/<seg>/prep.json`` with ``render_doc`` and ``replays[].program_sha256``); None without a prep.json or
    a readable render doc. ``status``: ``done`` (``renders.json``), ``started`` (a ``render_final_start`` in the
    run's ``log.jsonl`` or ``renders.partial.json``) or ``prepared``. Times are epoch seconds."""
    sd = Path(seg_dir)
    if not sd.is_absolute():
        sd = ROOT / sd
    try:
        prep = json.loads((sd / "prep.json").read_text(encoding="utf-8"))
        rd = doc if doc is not None else _load(prep["render_doc"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    shas = {str(r.get("index", i)): r.get("program_sha256") for i, r in enumerate(prep.get("replays") or [])
            if isinstance(r, Mapping)}
    seg = prep.get("segment") or sd.name
    starts = _log_events(sd.parent / "log.jsonl", seg, "render_final_start")
    done = sd / "renders.json"
    partial = sd / "renders.partial.json"
    status = "done" if done.is_file() else ("started" if starts or partial.is_file() else "prepared")
    started = min(starts) if starts else (partial.stat().st_mtime if partial.is_file() else None)
    return {"kind": "final", "run": _rel(sd.parent), "segment": seg, "key": render_doc_key(rd, shas),
            "status": status, "started": started, "finished": done.stat().st_mtime if done.is_file() else None,
            "preview_run": _rel(prep["preview_run"]) if prep.get("preview_run") else None, "dir": _rel(sd)}


def preview_records(run_dir: str | os.PathLike) -> list[dict]:
    """``[{kind: "preview", run, segment, created, rendered, script}]`` for a preview run folder (one per
    ``<seg>/prep.json``). ``created``: ``state.prep.json`` ``created`` (else the segment prep's mtime);
    ``rendered``: the segment has ``renders.json``."""
    rd = Path(run_dir)
    if not rd.is_absolute():
        rd = ROOT / rd
    try:
        state = json.loads((rd / "state.prep.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    out = []
    for pp in sorted(rd.glob("*/prep.json")):
        sd = pp.parent
        created = _epoch(state.get("created")) or pp.stat().st_mtime
        out.append({"kind": "preview", "run": _rel(rd), "segment": sd.name, "created": created,
                    "rendered": (sd / "renders.json").is_file(), "script": state.get("script")})
    return out


def scan_runs(root: str | os.PathLike, *, previews: str = "preview-*", finals: str = "final-*") -> list[dict]:
    """Preview and final records of every run under ``root`` (e.g. ``output/<show>/<episode>``): preview runs
    ``<root>/<previews>/``; final segment folders ``<root>/<finals>/[<lane>/]<seg>/prep.json``."""
    r = Path(root)
    if not r.is_absolute():
        r = ROOT / r
    out: list[dict] = []
    for d in sorted(r.glob(previews)):
        if d.is_dir():
            out += preview_records(d)
    for d in sorted(r.glob(finals)):
        if not d.is_dir():
            continue
        for pp in sorted(list(d.glob("*/prep.json")) + list(d.glob("*/*/prep.json"))):
            if any(part.startswith("_failed_prep") for part in pp.parts):
                continue
            rec = final_record(pp.parent)
            if rec:
                out.append(rec)
    return out


def stale_or_duplicate(candidate: Mapping, others: Iterable[Mapping], *, as_of: Any = None,
                       require_rendered_preview: bool = True, preview_script: str | None = None) -> list[dict]:
    """Problems with starting a final render of ``candidate`` (a :func:`final_record`-shaped dict: ``segment``,
    ``key``, ``run``, ``preview_run``; ``preview_created`` optional, else looked up in ``others``).

    ``others``: :func:`scan_runs` records. Only records that existed at ``as_of`` (default now) count.
    * ``E_RENDER_STALE_PREVIEW``: another preview run of the same segment was created after the candidate's
      preview (rendered previews only unless ``require_rendered_preview=False``; only runs whose ``script`` is
      ``preview_script`` when given).
    * ``E_RENDER_DUPLICATE``: a different run finished rendering this segment from the identical render doc key.
    * ``W_RENDER_DUPLICATE_IN_FLIGHT``: a different run started (not finished) the identical render (it may
      have crashed, so this only warns)."""
    now = _epoch(as_of) if as_of is not None else datetime.now(timezone.utc).timestamp()
    seg, key = candidate.get("segment"), candidate.get("key")
    run, pv = _rel(candidate.get("run")), _rel(candidate.get("preview_run"))
    others = [o for o in others if isinstance(o, Mapping) and o.get("segment") == seg]
    out: list[dict] = []
    created = _epoch(candidate.get("preview_created"))
    if created is None and pv:
        created = next((_epoch(o.get("created")) for o in others if o.get("kind") == "preview" and
                        _rel(o.get("run")) == pv), None)
    if pv and created is not None:
        newer = [o for o in others if o.get("kind") == "preview" and _rel(o.get("run")) != pv
                 and (_epoch(o.get("created")) or 0) > created and (_epoch(o.get("created")) or 0) <= now
                 and (o.get("rendered") or not require_rendered_preview)
                 and (preview_script is None or o.get("script") == preview_script)]
        if newer:
            n = max(newer, key=lambda o: _epoch(o.get("created")) or 0)
            out.append(_problem("stale_or_duplicate", "E_RENDER_STALE_PREVIEW",
                                f"{seg}: the final uses preview {pv} ({_iso(created)}) but a newer preview of "
                                f"{seg} exists: {n.get('run')} ({_iso(_epoch(n.get('created')))})", seg,
                                preview_run=pv, newer_previews=[o.get("run") for o in newer]))
    if key:
        for o in others:
            if o.get("kind") != "final" or o.get("key") != key or _rel(o.get("run")) == run:
                continue
            fin, st = _epoch(o.get("finished")), _epoch(o.get("started"))
            if o.get("status") == "done" and fin is not None and fin <= now:
                out.append(_problem("stale_or_duplicate", "E_RENDER_DUPLICATE",
                                    f"{seg}: {o.get('run')} already rendered this segment from the identical render "
                                    f"doc (key {key[:12]}) at {_iso(fin)}; reuse it instead of rendering again", seg,
                                    key=key, other_run=o.get("run"), other_finished=_iso(fin)))
            elif o.get("status") in ("started", "done") and st is not None and st <= now:
                out.append(_problem("stale_or_duplicate", "W_RENDER_DUPLICATE_IN_FLIGHT",
                                    f"{seg}: {o.get('run')} started rendering the identical render doc (key "
                                    f"{key[:12]}) at {_iso(st)} and has not finished (running or crashed)", seg,
                                    key=key, other_run=o.get("run"), other_started=_iso(st)))
    return out


# ============================================================================== decisions / override
def errors(problems: Iterable[Mapping]) -> list[dict]:
    return [dict(p) for p in problems if p.get("severity") == "error"]


def parse_override(text: str | None) -> dict | None:
    """``"who: why"`` (a command-line flag) -> ``{"by": who, "reason": why}``; None for empty. ValueError when
    either part is empty."""
    if text is None or not str(text).strip():
        return None
    by, sep, why = str(text).partition(":")
    if not sep or not by.strip() or not why.strip():
        raise ValueError("an override must say who and why: 'name: reason'")
    return {"by": by.strip(), "reason": why.strip()}


def decide(problems: Iterable[Mapping], *, override: Mapping | None = None, gate: str | None = None) -> dict:
    """Go / no-go: ``{schema, gate, ok, errors, warnings, overridden, override}``. Errors block unless
    ``override`` = ``{"by": who, "reason": why}`` (both non-empty; ValueError otherwise); an override is recorded
    with its time and the codes it waved through, and is ignored (``override: None``) when nothing blocks."""
    probs = [dict(p) for p in problems]
    errs = [p for p in probs if p.get("severity") == "error"]
    rec = {"schema": SCHEMA_DECISION, "gate": gate, "ok": not errs, "errors": errs,
           "warnings": [p for p in probs if p.get("severity") != "error"], "overridden": [], "override": None}
    if override is not None and errs:
        by, why = override.get("by"), override.get("reason")
        if not (isinstance(by, str) and by.strip() and isinstance(why, str) and why.strip()):
            raise ValueError("an override needs a non-empty 'by' (who) and 'reason' (why)")
        rec.update(ok=True, overridden=errs, override={
            "by": by.strip(), "reason": why.strip(), "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "codes": sorted({p["code"] for p in errs})})
    return rec


def enforce(problems: Iterable[Mapping], *, override: Mapping | None = None, gate: str | None = None) -> dict:
    """:func:`decide`, raising :class:`GateRefused` when it is not ok. Returns the decision (log it)."""
    d = decide(problems, override=override, gate=gate)
    if not d["ok"]:
        first = d["errors"][0]
        raise GateRefused(f"{gate or first.get('gate')} gate refuses: {len(d['errors'])} error(s); first: "
                          f"{first['code']} {first['message']}", d)
    return d


__all__ = ["drawing_visibility", "drawing_visibility_dir", "load_segment", "shot_kind", "preview_report_problems",
           "normalize_render_doc", "render_doc_key", "final_record", "preview_records", "scan_runs",
           "stale_or_duplicate", "errors", "decide", "enforce", "parse_override", "GateRefused", "DRAWING_TYPES",
           "IGNORE_LAYERS", "REPORT_IGNORE_CODES"]
