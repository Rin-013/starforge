"""Auto-performance planner: speech timing -> proposed gestures, nods, gaze and blinks.

    from starforge.plan import propose_performance, plan_performance
    proposed = propose_performance(scene, seed=0)        # [{track, entry, t, line, kind, reason}]
    result = plan_performance(scene, seed=0, apply=True)  # {proposed, patch, scene, stats, issues}

Data in, data out. The input is a ``starforge.scene/1`` dict whose lines carry resolved timing
(``lines[].timing`` from :func:`starforge.spec.importers.from_v3_timeline` or the audio stage) or a
resolved cue table (``cue_table=``, the :func:`starforge.replay.cues.load_cue_table` shape). Word
timings (``words=``, the :func:`starforge.replay.cues.word_timings` format per line) and
``starforge.visemes/1`` documents (``visemes=``, per line) sharpen the result when present;
without them words are estimated from the text and the result says so.

What it proposes (all rules and every threshold live in ``performance_rules.json``):

* speaker **beat gestures** on stressed or long words and phrase onsets, at least one per
  ``max_gap_s`` (6 s) of each speaker's speech, never within 1.2 s of another gesture by the same
  actor and never overlapping an authored gesture;
* **head_tilt** on the speaker's questions ('?');
* listener **nods** at the speaker's sentence ends (seeded, so deterministic);
* listener **gaze** to the current speaker, and speaker gaze at line starts (to the camera when
  the show config says ``performance.speaker_gaze: "camera"``, else alternating listeners);
  authored gaze (props, camera, anything) is an override that is never interrupted;
* **blinks** every 2-6 s per cast member (seeded), moved off viseme peaks.

Every proposed entry carries ``"auto": true``. Authored entries (no ``auto``) are never moved,
changed or removed; earlier auto entries are replaced on re-planning (``replace_auto=True``).
Every gesture/expression name is checked against the live registry (``describe``); a rule name
the registry does not know is skipped with ``W_PLAN_UNKNOWN_VOCAB`` and never emitted. Times are
written as line-relative time refs (``"L3.start+1.25"``), so the plan survives retiming of lines.

Nothing here names a show or presenter, imports a renderer, or writes files.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from starforge.spec import timeref as _tr

from starforge.project import ROOT
RULES_PATH = Path(__file__).with_name("performance_rules.json")
RULES_SCHEMA = "starforge.performance_rules/1"
RULES_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "performance_rules.schema.json"
SOURCE = "starforge.plan.performance"
CAPS = "starforge://capabilities#/"
KINDS = ("beats", "head_tilts", "nods", "listener_gaze", "speaker_gaze", "blinks")
TRACKS = ("gestures", "gaze", "expressions")
_GROUPS = ("*listeners", "*all", "*speaker")
_LETTERS = re.compile(r"[A-Za-z]")
_TOKEN = re.compile(r"[a-z0-9']+")
_TRAIL = "\"')]}”’"
EPS = 1e-6


class PlanError(ValueError):
    """A caller mistake that stops planning (bad argument, unreadable rules). ``issue`` is an Issue dict."""

    def __init__(self, code: str, message: str, path: str = "", **kw):
        super().__init__(message)
        self.code = code
        self.issue = _issue(code, path, message, **kw)


def _issue(code: str, path: str, message: str, **kw) -> dict:
    sev = {"E": "error", "W": "warning", "I": "info"}[code[0]]
    out = {"code": code, "severity": sev, "path": path, "message": message}
    for k in ("got", "allowed_ref", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = bool(kw.get("auto_fixable") and out.get("fix"))
    out["source"] = SOURCE
    return out


# ------------------------------------------------------------------------------------------- rules
def _deep_merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_rules(overrides: Mapping | None = None) -> dict:
    """``performance_rules.json`` deep-merged with ``overrides`` (same shape). Raises :class:`PlanError`."""
    try:
        rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlanError("E_PLAN_RULES_INVALID", f"cannot read {RULES_PATH.name}: {e}") from None
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise PlanError("E_PLAN_RULES_INVALID", "rules overrides must be an object shaped like "
                            "performance_rules.json", "/rules", got=type(overrides).__name__)
        unknown = [k for k in overrides if k not in rules]
        if unknown:
            from starforge.validate.issues import suggest
            dym = suggest(unknown[0], list(rules), cutoff=0.5)
            raise PlanError("E_PLAN_RULES_INVALID", f"unknown rules section {unknown[0]!r}; sections: "
                            f"{sorted(k for k in rules if k not in ('schema', 'description'))}",
                            f"/rules/{unknown[0]}", got=unknown[0], did_you_mean=dym or None)
        defaults = rules
        rules = _deep_merge(rules, overrides)
        check_rules(rules, defaults)
    if rules.get("schema") != RULES_SCHEMA:
        raise PlanError("E_PLAN_RULES_INVALID", f"rules schema must be {RULES_SCHEMA!r}", "/rules/schema",
                        got=rules.get("schema"))
    return rules


def _ptr_get(doc: Any, parts: list) -> tuple[bool, Any]:
    node = doc
    for k in parts:
        if isinstance(node, Mapping) and k in node:
            node = node[k]
        elif isinstance(node, list) and isinstance(k, int) and 0 <= k < len(node):
            node = node[k]
        else:
            return False, None
    return True, node


def _esc(k: Any) -> str:
    return str(k).replace("~", "~0").replace("/", "~1")


def check_rules(rules: Mapping, defaults: Mapping | None = None) -> None:
    """Raise :class:`PlanError` ``E_PLAN_RULES_INVALID`` (pointer under ``/rules``) when merged rules break
    ``starforge/schemas/performance_rules.schema.json`` (types and ranges) or a range is reversed. The
    fix puts the default value back (or removes an unknown key)."""
    import jsonschema
    schema = json.loads(RULES_SCHEMA_PATH.read_text(encoding="utf-8"))
    errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(dict(rules)),
                  key=lambda e: (len(e.absolute_path), list(map(str, e.absolute_path))))
    problems = []
    for e in errs:
        parts = list(e.absolute_path)
        if e.validator == "additionalProperties":   # name the unknown key itself
            extra = [k for k in (e.instance or {}) if k not in (e.schema.get("properties") or {})]
            if extra:
                parts = parts + [extra[0]]
        sub = e.schema.get("type") or e.schema.get("enum") or e.schema.get("const")
        expected = (f"expected {sub}" if sub else "") + "".join(
            f", {k} {e.schema[k]}" for k in ("minimum", "exclusiveMinimum", "maximum") if k in e.schema)
        problems.append((parts, f"{e.message}" + (f" ({expected.lstrip(', ')})" if expected else "")))
    for sec, key in (("blinks", "interval_s"), ("blinks", "first_s")):
        ok, v = _ptr_get(rules, [sec, key])
        if ok and isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[0] > v[1]:
            problems.append(([sec, key], f"{sec}.{key} is [min, max] seconds; min {v[0]} > max {v[1]}"))
    ok_lo, lo = _ptr_get(rules, ["beats", "min_per_min"])
    ok_hi, hi = _ptr_get(rules, ["beats", "max_per_min"])
    if ok_lo and ok_hi and isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo > hi:
        problems.append((["beats", "min_per_min"], f"beats.min_per_min {lo} > beats.max_per_min {hi}"))
    if not problems:
        return
    parts, msg = problems[0]
    ptr = "/rules" + "".join("/" + _esc(k) for k in parts)
    has_default, default = _ptr_get(defaults, parts) if defaults is not None else (False, None)
    _found, got = _ptr_get(rules, parts)
    fix = ([{"op": "replace", "path": ptr, "value": default}] if has_default else
           [{"op": "remove", "path": ptr}] if _found else None)
    more = f" (+{len(problems) - 1} more problem(s))" if len(problems) > 1 else ""
    raise PlanError("E_PLAN_RULES_INVALID", f"rules {ptr[7:] or '/'}: {msg}{more}. The rules shape is "
                    "get_schema name=performance_rules; the fix restores the default", ptr,
                    got=got if isinstance(got, (str, int, float, bool)) or got is None else type(got).__name__,
                    fix=fix, allowed_ref="starforge://schema/performance_rules")


def resolve_density(density: Any, rules: Mapping) -> float:
    presets = {k: v for k, v in (rules.get("density_presets") or {}).items() if isinstance(v, (int, float))}
    if isinstance(density, str):
        if density in presets:
            return float(presets[density])
        try:
            density = float(density)
        except ValueError:
            from starforge.validate.issues import suggest
            dym = suggest(density, list(presets), cutoff=0.4)
            raise PlanError("E_BAD_ARGUMENT", f"density must be a number in (0, 3] or one of {sorted(presets)}",
                            "/density", got=density, did_you_mean=dym or None,
                            fix=[{"op": "replace", "path": "/density", "value": dym[0]}] if dym else None,
                            auto_fixable=len(dym) == 1) from None
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not 0 < density <= 3:
        raise PlanError("E_BAD_ARGUMENT", f"density must be a number in (0, 3] or one of {sorted(presets)}",
                        "/density", got=density, fix=[{"op": "replace", "path": "/density", "value": 1.0}])
    return float(density)


# ------------------------------------------------------------------------------------------- inputs
@dataclass
class Word:
    raw: str              # as written (punctuation, capitals kept)
    norm: str             # lower-case token text
    start: float          # absolute seconds
    end: float
    index: int
    score: float = 0.0
    category: str = "default"
    onset: bool = False
    reasons: list = field(default_factory=list)


@dataclass
class LineInfo:
    index: int
    id: str
    speaker: str
    text: str
    start: float
    end: float
    words: list = field(default_factory=list)
    words_source: str = "estimated"
    pauses: list = field(default_factory=list)   # absolute (a, b) silent intervals from visemes
    peaks: list = field(default_factory=list)    # absolute (a, b) viseme peak intervals

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _estimate_words(text: str, start: float, end: float, rules: Mapping) -> list[Word]:
    raws = [w for w in str(text).split() if _TOKEN.search(w.lower())]
    if not raws:
        return []
    pw = (rules.get("words") or {}).get("pause_weight") or {}
    weights = []
    for k, w in enumerate(raws):
        letters = len("".join(_TOKEN.findall(w.lower())))
        tail = w.rstrip(_TRAIL)[-1:] if k < len(raws) - 1 else ""
        weights.append((letters + 1, float(pw.get(tail, 0))))
    total = sum(a + b for a, b in weights) or 1.0
    span = max(0.0, end - start)
    out, acc = [], 0.0
    for k, (w, (a, b)) in enumerate(zip(raws, weights)):
        s = start + span * acc / total
        e = start + span * (acc + a) / total
        acc += a + b
        out.append(Word(w, " ".join(_TOKEN.findall(w.lower())), round(s, 6), round(e, 6), k))
    return out


def _real_words(words: list, text: str, offset: float) -> list[Word]:
    good = []
    for w in words:
        if not isinstance(w, Mapping):
            continue
        try:
            s, e = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        raw = str(w.get("word", "")).strip()
        if _TOKEN.search(raw.lower()):
            good.append((raw, s + offset, e + offset))
    text_words = [w for w in str(text).split() if _TOKEN.search(w.lower())]
    use_text = len(text_words) == len(good)   # same word count: take punctuation and capitals from the text
    return [Word(text_words[k] if use_text else raw, " ".join(_TOKEN.findall((text_words[k] if use_text else raw)
                                                                          .lower())), round(s, 6), round(e, 6), k)
            for k, (raw, s, e) in enumerate(good)]


def _viseme_intervals(doc: Mapping, line: LineInfo, rules: Mapping) -> tuple[list, list]:
    """(pauses, peaks) as absolute intervals from a starforge.visemes/1 document."""
    vr, br = rules.get("visemes") or {}, rules.get("blinks") or {}
    fps = float(doc["frames_fps"])
    rows = doc["weights"]
    silent_max = float(vr.get("silence_max_weight", 0.08))
    min_pause = float(vr.get("min_pause_s", 0.15))
    peak = float(br.get("viseme_peak", 0.6))

    def runs(pred):
        out, a = [], None
        for k, row in enumerate(rows + [None]):
            hit = row is not None and pred(max(row) if row else 0.0)
            if hit and a is None:
                a = k
            elif not hit and a is not None:
                out.append((line.start + a / fps, line.start + k / fps))
                a = None
        return out

    pauses = [(a, b) for a, b in runs(lambda m: m < silent_max) if b - a >= min_pause - EPS]
    peaks = runs(lambda m: m >= peak)
    return pauses, peaks


def _load_doc(v: Any, what: str, path: str, issues: list) -> Any:
    if isinstance(v, (str, Path)):
        p = Path(v)
        p = p if p.is_absolute() else ROOT / p
        try:
            p.resolve().relative_to(ROOT)
        except ValueError:
            issues.append(_issue("W_PLAN_INPUT_UNUSABLE", path, f"{what} {str(v)!r} is outside the studio folder; "
                                 "ignored", got=str(v)))
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            issues.append(_issue("W_PLAN_INPUT_UNUSABLE", path, f"{what} {str(v)!r} is not readable JSON ({e}); "
                                 "ignored", got=str(v)))
            return None
    return v


def _by_line(arg: Any, what: str, key: str, issues: list) -> dict:
    """``{line_id: value}`` from a mapping, or from a list of documents carrying ``line_id``."""
    arg = _load_doc(arg, what, f"/{key}", issues)
    if arg is None:
        return {}
    if isinstance(arg, Mapping):
        return dict(arg)
    if isinstance(arg, list):
        out = {}
        for i, d in enumerate(arg):
            d = _load_doc(d, what, f"/{key}/{i}", issues)
            if isinstance(d, Mapping) and isinstance(d.get("line_id"), str):
                out[d["line_id"]] = d
            elif d is not None:
                issues.append(_issue("W_PLAN_INPUT_UNUSABLE", f"/{key}/{i}", f"{what} item has no 'line_id'; pass "
                                     f"an object {{line_id: ...}} instead", got=None))
        return out
    issues.append(_issue("W_PLAN_INPUT_UNUSABLE", f"/{key}", f"{what} must be an object keyed by line id (or a "
                         f"list of documents with 'line_id'), got {type(arg).__name__}; ignored"))
    return {}


# ------------------------------------------------------------------------------------------- timing
def _timing(doc: Mapping, cue_table: Mapping | None, issues: list) -> tuple[dict, str, float]:
    """(cue table, source, scene end). source: cue_table | lines.timing | estimated."""
    lines = [ln for ln in doc.get("lines") or [] if isinstance(ln, Mapping)]
    if cue_table is not None:
        if not isinstance(cue_table, Mapping):
            raise PlanError("E_BAD_ARGUMENT", "cue_table must be {line_id: {start, end, words?}}", "/cue_table")
        table, src = {k: dict(v) for k, v in cue_table.items() if isinstance(v, Mapping)}, "cue_table"
    elif lines and all(isinstance(ln.get("timing"), Mapping) for ln in lines):
        table, src = _tr.cue_table_from_lines(lines), "lines.timing"
    else:
        from starforge.validate.scene import _cue_table
        table, _est, _end = _cue_table(dict(doc))
        for v in table.values():
            v["words"] = []          # re-estimated below from the raw text (keeps punctuation)
        src = "estimated"
        if lines:   # no lines at all is W_PLAN_NO_LINES; an estimate warning would be noise
            issues.append(_issue("W_PLAN_TIMING_ESTIMATED", "/lines", "not every line has resolved timing "
                                 "(lines[].timing); times are estimated from the text. Re-plan once the lines carry "
                                 "timing from the audio stage (or a scene imported with import_timeline) for a "
                                 "performance that lands on the real words."))
    end = max((float(v.get("end", 0)) for v in table.values()), default=0.0)
    if isinstance(doc.get("duration"), (int, float)) and not isinstance(doc.get("duration"), bool):
        end = max(end, float(doc["duration"]))
    return table, src, end


def _lines(doc: Mapping, table: Mapping, words_arg: dict, words_timebase: str, vis: dict, rules: Mapping,
           issues: list) -> list[LineInfo]:
    out = []
    known = set()
    for i, ln in enumerate(doc.get("lines") or []):
        if not isinstance(ln, Mapping) or not isinstance(ln.get("id"), str) or ln["id"] not in table:
            continue
        lid = ln["id"]
        known.add(lid)
        row = table[lid]
        try:
            start = float(row["start"])
            end = float(row.get("end", start + float(row.get("duration", 0))))
        except (KeyError, TypeError, ValueError):
            continue
        text = str(ln.get("tts_text") or ln.get("text") or "")
        info = LineInfo(i, lid, str(ln.get("speaker")), text, start, end)
        if lid in words_arg:
            w = words_arg[lid]
            if isinstance(w, Mapping) and isinstance(w.get("words"), list):
                w = w["words"]
            if isinstance(w, list):
                info.words = _real_words(w, text, start if words_timebase == "line_relative" else 0.0)
                info.words_source = "words"
            else:
                issues.append(_issue("W_PLAN_INPUT_UNUSABLE", f"/words/{lid}", "word timings must be a list of "
                                     "{word, start, end}; estimated instead"))
        elif row.get("words"):
            info.words = _real_words(row["words"], text, 0.0)
            info.words_source = "cue_table"
        if not info.words:
            info.words = _estimate_words(text, start, end, rules)
            info.words_source = "estimated"
        if lid in vis:
            v = _load_doc(vis[lid], "visemes", f"/visemes/{lid}", issues)
            if v is not None:
                try:
                    if v.get("schema") != "starforge.visemes/1" or not v.get("weights"):
                        raise ValueError("not a starforge.visemes/1 document with weights")
                    info.pauses, info.peaks = _viseme_intervals(v, info, rules)
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    issues.append(_issue("W_PLAN_INPUT_UNUSABLE", f"/visemes/{lid}", f"visemes for {lid!r} are "
                                         f"unusable ({e}); ignored"))
        out.append(info)
    for key, arg in (("words", words_arg), ("visemes", vis)):
        for lid in arg:
            if lid not in known:
                from starforge.validate.issues import suggest
                dym = suggest(str(lid), sorted(known), cutoff=0.5)
                issues.append(_issue("W_PLAN_INPUT_UNUSABLE", f"/{key}/{lid}", f"{key} given for line {lid!r}, "
                                     "which the scene does not have (or has no timing); ignored", got=lid,
                                     did_you_mean=dym or None))
    out.sort(key=lambda l: (l.start, l.index))
    return out


# ------------------------------------------------------------------------------------------- scoring
def _score_words(line: LineInfo, rules: Mapping) -> None:
    br = rules.get("beats") or {}
    sc = br.get("score") or {}
    stop = set(rules.get("stopwords") or [])
    breaks = str((rules.get("words") or {}).get("phrase_break_chars", ",;:.!?-"))
    words = line.words
    if not words:
        return
    durs = [max(0.0, w.end - w.start) for w in words]
    mean = sum(durs) / len(durs) if durs else 0.0
    # sentence membership: '?' and '!' sentences
    sentence_kind, cur = [], []
    for w in words:
        cur.append(w)
        tail = w.raw.rstrip(_TRAIL)[-1:]
        if tail in ".!?" or w is words[-1]:
            kind = "question" if tail == "?" else "exclaim" if tail == "!" else "plain"
            sentence_kind += [kind] * len(cur)
            cur = []
    for k, w in enumerate(words):
        prev_tail = words[k - 1].raw.rstrip(_TRAIL)[-1:] if k else ""
        onset = k == 0 or prev_tail in breaks
        if not onset and k and any(abs(b - w.start) <= 0.12 for _a, b in line.pauses):
            onset = True
            w.reasons.append("after a pause")
        if not onset and k and line.words_source != "estimated" and w.start - words[k - 1].end >= float(
                (rules.get("visemes") or {}).get("min_pause_s", 0.15)):
            onset = True
            w.reasons.append("after a pause")
        letters = "".join(_LETTERS.findall(w.raw))
        caps = len(letters) >= 2 and letters.isupper()
        content = w.norm not in stop and len(w.norm.replace("'", "")) >= int(sc.get("content_min_chars", 5))
        s = 0.0
        if onset:
            s += float(sc.get("phrase_onset", 1.5))
            w.reasons.append("phrase onset")
        if caps:
            s += float(sc.get("caps", 2.0))
            w.reasons.append("stressed (capitals)")
        if sentence_kind[k] == "exclaim" and (content or onset):
            s += float(sc.get("exclaim", 1.0))
            w.reasons.append("exclamation")
        if len(words) >= 3 and mean > 0 and durs[k] / mean >= float(sc.get("long_word_ratio", 1.35)):
            s += float(sc.get("long_word", 1.0))
            w.reasons.append("long word")
        if content:
            s += float(sc.get("content_word", 0.5))
        w.onset, w.score = onset, round(s, 6)
        w.category = ("emphatic" if caps or sentence_kind[k] == "exclaim" else
                      "question" if sentence_kind[k] == "question" else "default")


# ------------------------------------------------------------------------------------------- booking
@dataclass
class Booked:
    t: float
    hold: float
    authored: bool
    gesture: str


class Book:
    """Every gesture per actor (authored and proposed) plus the authored windows that lock time."""

    def __init__(self, rules: Mapping, end: float):
        self.by_actor: dict[str, list[Booked]] = {}
        self.locked: list[tuple[float, float, str]] = []
        self.spacing = float((rules.get("spacing") or {}).get("min_same_actor_s", 1.2))
        self.any_actor = bool((rules.get("locked") or {}).get("avoid_any_actor", True))
        self.end = end

    def add(self, actor: str, t: float, hold: float, authored: bool, gesture: str) -> Booked:
        b = Booked(t, hold, authored, gesture)
        self.by_actor.setdefault(actor, []).append(b)
        if authored:
            self.locked.append((t, t + hold, actor))
        return b

    def remove(self, actor: str, booked: Booked) -> None:
        self.by_actor[actor] = [b for b in self.by_actor.get(actor, ()) if b is not booked]

    def allowed(self, actor: str, t: float, hold: float) -> bool:
        if t < -EPS or t + hold > self.end + 0.5:
            return False
        for b in self.by_actor.get(actor, ()):
            if abs(t - b.t) < self.spacing - EPS:
                return False
            if t < b.t + b.hold - EPS and b.t < t + hold - EPS:
                return False
        for a, b, who in self.locked:
            if (self.any_actor or who == actor) and t < b - EPS and a < t + hold - EPS:
                return False
        return True

    def times(self, actor: str, a: float, b: float) -> list[float]:
        return sorted(x.t for x in self.by_actor.get(actor, ()) if a - EPS <= x.t <= b + EPS)

    def last_gesture(self, actor: str, before: float) -> str | None:
        prev = [x for x in self.by_actor.get(actor, ()) if x.t <= before + EPS]
        return max(prev, key=lambda x: x.t).gesture if prev else None


# ------------------------------------------------------------------------------------------- anchors
class Anchor:
    """Seconds -> a line-relative time ref ("L3.start+1.25"), so plans survive retiming of lines.

    A time inside (or after the start of) a given line is written against that line's start; any
    other time against the latest line containing it, else the end of the latest line before it,
    else plain seconds (before the first line).
    """

    def __init__(self, lines: list[LineInfo]):
        self.lines = [l for l in lines if _tr.ID_RE.match(l.id)]

    def base(self, t: float, line: LineInfo | None = None) -> tuple[LineInfo | None, str]:
        if line is not None and line in self.lines and t >= line.start - EPS:
            return line, "start"
        inside = [l for l in self.lines if l.start - EPS <= t <= l.end + EPS]
        if inside:
            return max(inside, key=lambda l: (l.start, l.index)), "start"
        before = [l for l in self.lines if l.end <= t + EPS]
        if before:
            return max(before, key=lambda l: (l.end, l.index)), "end"
        return None, "start"

    @staticmethod
    def fmt(base_line: LineInfo | None, edge: str, t: float) -> tuple[Any, float]:
        t = max(0.0, t)
        if base_line is None:
            v = round(t, 3)
            return v, v
        base = base_line.start if edge == "start" else base_line.end
        off = round(max(0.0, t - base), 3)
        ref = f"{base_line.id}.{edge}" + (("+" + f"{off:.3f}".rstrip("0").rstrip(".")) if off > 0 else "")
        return ref, round(base + off, 6)

    def __call__(self, t: float, line: LineInfo | None = None) -> tuple[Any, float]:
        b, edge = self.base(t, line)
        return self.fmt(b, edge, t)

    def span(self, t0: float, t1: float) -> tuple[Any, float, Any, LineInfo | None]:
        """(from ref, from seconds, to ref, base line): both ends written against the same base."""
        b, edge = self.base(t0)
        r0, s0 = self.fmt(b, edge, t0)
        r1, _s1 = self.fmt(b, edge, t1)
        return r0, s0, r1, b


# ------------------------------------------------------------------------------------------- registry
def _registry(doc: Mapping, registry: Mapping | None) -> dict:
    if registry is None:
        from starforge.registry import describe
        show = doc.get("show") if isinstance(doc.get("show"), str) else None
        try:
            registry = describe(show=show)
        except Exception:  # unknown show etc.: the validator reports it; plan with the engine vocabulary
            registry = describe()
    return dict(registry)


def _vocab(reg: Mapping) -> tuple[set, set]:
    gestures = {g["id"] for g in reg.get("gestures") or [] if isinstance(g, Mapping) and g.get("id")}
    expressions = {e["id"] if isinstance(e, Mapping) else e for e in reg.get("expressions") or []}
    return gestures, {e for e in expressions if isinstance(e, str)}


def _avatar_expressions(doc: Mapping, reg: Mapping) -> dict[str, list | None]:
    avatars = {}
    for a in reg.get("avatars") or []:
        if isinstance(a, Mapping):
            for k in [a.get("id")] + list(a.get("aliases") or []):
                if isinstance(k, str):
                    avatars[k] = a
    presenters = {p.get("id"): p for p in reg.get("presenters") or [] if isinstance(p, Mapping)}
    out = {}
    for c in doc.get("cast") or []:
        if not isinstance(c, Mapping) or not isinstance(c.get("id"), str):
            continue
        pid = c.get("presenter") or c["id"]
        ref = c.get("avatar") or (presenters.get(pid) or {}).get("avatar")
        rec = avatars.get(ref) if isinstance(ref, str) else None
        out[c["id"]] = rec.get("expressions") if rec and isinstance(rec.get("expressions"), list) else None
    return out


def _show_speaker_gaze(doc: Mapping, reg: Mapping, rules: Mapping, issues: list) -> tuple[str, str]:
    """(mode, source) for speaker gaze at line starts: show config value, else the rules default."""
    g = (rules.get("gaze") or {}).get("speaker") or {}
    default = str(g.get("default", "alternate_listeners"))
    key = str(g.get("show_config_key", "performance.speaker_gaze"))
    allowed = list(g.get("show_config_values") or ["camera", "alternate_listeners"])
    show = doc.get("show")
    rec = next((s for s in reg.get("shows") or [] if isinstance(s, Mapping) and s.get("id") == show), None)
    if not rec or not isinstance(rec.get("config"), str):
        return default, "rules default"
    p = (ROOT / rec["config"]).resolve()
    try:
        p.relative_to(ROOT)
        node: Any = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default, "rules default"
    for part in key.split("."):
        node = node.get(part) if isinstance(node, Mapping) else None
    if node is None:
        return default, "rules default"
    if node not in allowed:
        from starforge.validate.issues import suggest
        issues.append(_issue("W_PLAN_SHOW_CONFIG", "/show", f"show config {rec['config']} sets {key} = {node!r}; "
                             f"expected one of {allowed}; using {default!r}", got=node,
                             did_you_mean=suggest(str(node), allowed, cutoff=0.4) or None))
        return default, "rules default"
    return str(node), f"show config {key}"


def _weighted(rules_map: Mapping, known: set, path: str, issues: list, seen: set) -> dict[str, float]:
    from starforge.validate.issues import suggest
    out = {}
    for name, w in (rules_map or {}).items():
        if name not in known:
            if (path, name) not in seen and name not in seen:   # names in seen: filtered by backend, reported
                seen.add((path, name))
                issues.append(_issue("W_PLAN_UNKNOWN_VOCAB", f"{path}/{name}", f"rules name {name!r} is not a "
                                     "registry gesture; it is skipped and never emitted", got=name,
                                     allowed_ref=CAPS + "gestures",
                                     did_you_mean=suggest(name, sorted(known)) or None))
            continue
        if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0:
            out[name] = float(w)
    return out


def _pick(rng: random.Random, weights: Mapping[str, float], avoid: str | None) -> str | None:
    opts = dict(weights)
    if avoid in opts and len(opts) > 1:
        opts.pop(avoid)
    if not opts:
        return None
    names = sorted(opts)
    r = rng.random() * sum(opts[n] for n in names)
    for n in names:
        r -= opts[n]
        if r <= 0:
            return n
    return names[-1]


def _rng(seed: Any, *key: Any) -> random.Random:
    return random.Random("|".join(str(k) for k in (seed,) + key))


# ------------------------------------------------------------------------------------------- authored
def _authored(doc: Mapping, table: Mapping, cast: list[str], lines: list[LineInfo], rules: Mapping,
              replace_auto: bool) -> dict:
    """Resolved authored entries; earlier auto entries are listed for replacement (or kept as booked)."""
    markers = doc.get("markers") if isinstance(doc.get("markers"), Mapping) else {}
    tracks = doc.get("tracks") if isinstance(doc.get("tracks"), Mapping) else {}
    lock_hold = float((rules.get("locked") or {}).get("default_hold_s", 0.6))
    gz = rules.get("gaze") or {}
    override_min = float(gz.get("override_min_s", 2.0))
    out = {"gestures": [], "gaze": {}, "gaze_starts": {}, "gaze_rule": set(), "blinks": {}, "old_auto": {},
           "kept_auto": []}

    def res(ref):
        try:
            return _tr.resolve(ref, table, markers)
        except Exception:
            return None

    def actors(a):
        if a in _GROUPS:
            return list(cast)
        return [a] if isinstance(a, str) else []

    blink_name = str((rules.get("blinks") or {}).get("expression", "blink"))
    for track in TRACKS:
        items = tracks.get(track) if isinstance(tracks.get(track), list) else []
        for i, e in enumerate(items):
            if not isinstance(e, Mapping):
                continue
            is_auto = e.get("auto") is True
            if is_auto and replace_auto:
                out["old_auto"].setdefault(track, []).append(i)
                continue
            if track == "gestures":
                t = res(e.get("at"))
                if t is None:
                    continue
                hold = e.get("hold") if isinstance(e.get("hold"), (int, float)) and not isinstance(
                    e.get("hold"), bool) else lock_hold
                for a in actors(e.get("actor")):
                    if is_auto:
                        out["kept_auto"].append((a, t, float(hold), str(e.get("gesture"))))
                    else:
                        out["gestures"].append((a, t, float(hold), str(e.get("gesture"))))
            elif track == "gaze":
                if e.get("rule") is not None and e.get("at") is None:
                    for a in ([e["actor"]] if e.get("actor") not in _GROUPS else
                              (cast if e.get("actor") in ("*listeners", "*all") else [])):
                        out["gaze_rule"].add(a)
                    continue
                t = res(e.get("at")) if e.get("at") is not None else 0.0
                if t is None:
                    continue
                if e.get("to") is not None and res(e.get("to")) is not None:
                    t1 = res(e.get("to"))
                elif isinstance(e.get("hold"), (int, float)) and not isinstance(e.get("hold"), bool):
                    t1 = t + float(e["hold"])
                else:
                    t1 = t + override_min
                for a in actors(e.get("actor")):
                    own = [l for l in lines if l.speaker == a and l.start - EPS <= t <= l.end + EPS]
                    end = max([t1] + [l.end for l in own]) if e.get("to") is None and e.get("hold") is None else t1
                    out["gaze"].setdefault(a, []).append((t, end))
                    out["gaze_starts"].setdefault(a, []).append(t)
            elif track == "expressions" and e.get("expression") in (blink_name, "blinkLeft", "blinkRight"):
                t0 = res(e.get("from"))
                t1 = res(e.get("to")) if e.get("to") is not None else None
                if t0 is None:
                    continue
                for a in actors(e.get("actor")):
                    out["blinks"].setdefault(a, []).append((t0, t1 if t1 is not None else t0 + 0.2))
    return out


def _in_any(t: float, spans: Iterable[tuple[float, float]]) -> tuple[float, float] | None:
    for a, b in spans:
        if a - EPS <= t < b - EPS:
            return a, b
    return None


# ------------------------------------------------------------------------------------------- planner
def plan_performance(scene: Mapping, *, words: Any = None, visemes: Any = None, seed: int = 0,
                     density: Any = 1.0, include: Iterable[str] | None = None, rules: Mapping | None = None,
                     cue_table: Mapping | None = None, words_timebase: str = "line_relative",
                     registry: Mapping | None = None, replace_auto: bool = True, apply: bool = False,
                     validate: bool = True, backend: str | None = None) -> dict:
    """Plan the performance of one scene. Returns ``{proposed, patch, stats, issues[, scene]}``.

    ``proposed``: ``[{track, entry, t, line, kind, reason}]`` - ``entry`` is the exact scene track entry
    (``"auto": true``), ``t`` its resolved seconds. ``patch``: RFC 6902 ops that remove earlier auto
    entries and append the new ones (pass to ``patch_scene``). ``scene`` (with ``apply=True``): the
    patched document, in memory. ``backend`` (a renderer id from describe gestures[].backends, e.g. the
    studio renderer) limits emitted gesture names to what that renderer shows (rules ``backend.allow_status``,
    default implemented + partial) and measures density on those. Raises :class:`PlanError` for bad
    arguments (rules overrides are checked against get_schema name=performance_rules); everything else is
    an Issue in ``issues``.
    """
    if not isinstance(scene, Mapping):
        raise PlanError("E_SCHEMA_TYPE", f"a scene must be a JSON object, got {type(scene).__name__}", "/scene")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PlanError("E_BAD_ARGUMENT", "seed must be an integer", "/seed", got=seed)
    if words_timebase not in ("line_relative", "absolute"):
        raise PlanError("E_BAD_ARGUMENT", "words_timebase must be 'line_relative' (cues.word_timings output) or "
                        "'absolute'", "/words_timebase", got=words_timebase)
    kinds = list(KINDS) if include is None else list(include)
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        from starforge.validate.issues import suggest
        dym = suggest(str(bad[0]), KINDS, cutoff=0.5)
        raise PlanError("E_BAD_ARGUMENT", f"include: unknown kind {bad[0]!r}; kinds: {list(KINDS)}", "/include",
                        got=bad[0], did_you_mean=dym or None)
    overrides_given = rules is not None
    rules = load_rules(rules)
    dens = resolve_density(density, rules)
    try:
        return _plan(scene, words, visemes, seed, dens, kinds, rules, cue_table, words_timebase, registry,
                     replace_auto, apply, validate, backend)
    except PlanError:
        raise
    except (TypeError, ValueError, AttributeError, KeyError) as e:
        if not overrides_given:
            raise
        raise PlanError("E_PLAN_RULES_INVALID", f"the rules overrides could not be used ({type(e).__name__}: {e}); "
                        "check them against get_schema name=performance_rules", "/rules") from None


def _plan(scene, words, visemes, seed, dens, kinds, rules, cue_table, words_timebase, registry, replace_auto,
          apply, validate, backend) -> dict:
    doc = dict(scene)
    issues: list[dict] = []
    reg = _registry(doc, registry)
    known_g, known_e = _vocab(reg)
    seen: set = set()
    renderable = _renderable(reg, backend, rules, known_g, issues)
    if renderable is not None:
        dropped_names = sorted(known_g - renderable)
        known_g = set(renderable)
        seen.update(dropped_names)   # registry names the backend cannot show: I_PLAN_BACKEND_FILTERED, not unknown
        if dropped_names:
            issues.append(_issue("I_PLAN_BACKEND_FILTERED", "/backend", f"backend {backend!r}: only gestures it "
                                 f"renders are proposed; skipped {dropped_names} (describe section=gestures, "
                                 "backends)", got=backend))

    table, timing_src, end = _timing(doc, cue_table, issues)
    words_arg = _by_line(words, "word timings", "words", issues) if words is not None else {}
    vis_arg = _by_line(visemes, "visemes", "visemes", issues) if visemes is not None else {}
    lines = _lines(doc, table, words_arg, words_timebase, vis_arg, rules, issues)
    cast = [c["id"] for c in doc.get("cast") or [] if isinstance(c, Mapping) and isinstance(c.get("id"), str)]
    for l in lines:
        if l.speaker not in cast:
            cast.append(l.speaker)
    for l in lines:
        _score_words(l, rules)
    if not lines:
        issues.append(_issue("W_PLAN_NO_LINES", "/lines", "the scene has no timed lines, so there is no speech to "
                             "perform to; add lines (and run the audio stage) first"))

    authored = _authored(doc, table, cast, lines, rules, replace_auto)
    book = Book(rules, end)
    for a, t, hold, g in authored["gestures"]:
        book.add(a, t, hold, True, g)
    for a, t, hold, g in authored["kept_auto"]:
        book.add(a, t, hold, False, g)
    anchor = Anchor(lines)
    proposed: list[dict] = []

    def speaking(actor: str, t: float) -> bool:
        return any(l.speaker == actor and l.start - EPS <= t < l.end - EPS for l in lines)

    def add_gesture(actor, t, gesture, hold, intensity, line, kind, reason, score=0.0):
        ref, tt = anchor(t, line)
        entry = {"actor": actor, "at": ref, "gesture": gesture, "hold": hold}
        if intensity is not None:
            entry["intensity"] = intensity
        entry["auto"] = True
        booked = book.add(actor, tt, hold, False, gesture)
        proposed.append({"track": "gestures", "entry": entry, "t": tt, "line": line.id if line else None,
                         "kind": kind, "reason": reason, "_booked": booked, "_score": score})

    br = rules.get("beats") or {}
    lead = float(br.get("lead_s", 0.12))
    beat_hold = float(br.get("hold_s", 0.6))
    end_margin = float(br.get("end_margin_s", 0.25))
    intens = br.get("intensity") or {}
    cats = {c: _weighted(m, known_g, f"/rules/beats/gestures/{c}", issues, seen)
            for c, m in (br.get("gestures") or {}).items()}
    fallback_cat = next((c for c in ("default", *cats) if cats.get(c)), None)

    variety = cats.pop("variety", None) or {}
    fallback_cat = next((c for c in ("default", *cats) if cats.get(c)), None)

    def beat_name(rng, category, actor, t):
        weights = dict(cats.get(category) or (cats.get(fallback_cat) if fallback_cat else None) or {})
        if len(weights) < 2:   # e.g. a strict backend left one name: top up from 'variety' so beats alternate
            for n, w in variety.items():
                weights.setdefault(n, w)
        avoid = book.last_gesture(actor, t) if br.get("avoid_repeat", True) else None
        return _pick(rng, weights, avoid)

    # 1. head tilts on questions --------------------------------------------------------------------
    ht = rules.get("head_tilt") or {}
    tilt = str(ht.get("gesture", "head_tilt"))
    if "head_tilts" in kinds and _known(tilt, known_g, "/rules/head_tilt/gesture", issues, seen):
        for l in lines:
            for w in l.words:
                if w.raw.rstrip(_TRAIL).endswith("?"):
                    t = max(l.start, w.start - float(ht.get("lead_s", 0.1)))
                    hold = float(ht.get("hold_s", 0.8))
                    if book.allowed(l.speaker, t, hold):
                        add_gesture(l.speaker, t, tilt, hold, None, l, "head_tilt",
                                    f"question: {w.raw!r} ends with '?'", score=99.0)

    # 2. beat gestures on stressed / long words and phrase onsets ---------------------------------------
    target_iv = float(br.get("target_interval_s", 3.0))
    min_score = float(br.get("min_score", 1.5))
    if "beats" in kinds and fallback_cat:
        for l in lines:
            cap = int(l.duration * dens / target_iv + 0.5)
            rng = _rng(seed, "beat", l.id)
            placed = 0
            cands = sorted((w for w in l.words if w.score >= min_score - EPS), key=lambda w: (-w.score, w.start))
            for w in cands:
                if placed >= cap:
                    break
                t = max(l.start, w.start - lead)
                if t > l.end - end_margin:
                    continue
                name = beat_name(rng, w.category, l.speaker, t)
                if name and book.allowed(l.speaker, t, beat_hold):
                    add_gesture(l.speaker, t, name, beat_hold, intens.get(w.category, intens.get("default")),
                                l, "beat", f"{', '.join(w.reasons) or 'beat'}: {w.raw!r}", score=w.score)
                    placed += 1

    # 3. density fill: no stretch of speech longer than max_gap / density without a gesture -----------
    max_gap = float(br.get("max_gap_s", 6.0)) / dens
    if float(br.get("max_per_min", 0) or 0) > 0:   # a gap target the rate ceiling can still meet (2 beats' spacing)
        max_gap = max(max_gap, 120.0 / float(br["max_per_min"]))
    if "beats" in kinds and fallback_cat:
        since: dict[str, float] = {}
        for l in lines:
            s = l.speaker
            cursor = l.start
            elapsed = since.get(s, 0.0)
            rng = _rng(seed, "fill", l.id)
            guard, first = 0, True
            while guard < 100:
                guard += 1
                deadline = cursor + max(0.0, max_gap - elapsed)
                nxt = [g for g in book.times(s, cursor - EPS, l.end)
                       if (g >= cursor - EPS if first else g > cursor + EPS)]
                first = False
                if nxt and nxt[0] <= deadline + EPS:
                    cursor, elapsed = nxt[0], 0.0
                    continue
                if deadline >= l.end - EPS:
                    elapsed += l.end - cursor
                    break
                lo, hi = cursor, min(deadline, l.end - end_margin)
                pick = None
                opts = sorted((w for w in l.words if lo - EPS <= max(l.start, w.start - lead) <= hi + EPS),
                              key=lambda w: (-w.score, -w.start))
                for w in opts:
                    t = max(l.start, w.start - lead)
                    if book.allowed(s, t, beat_hold):
                        pick = (t, w)
                        break
                if pick is None:
                    t = hi
                    while t >= lo - EPS:
                        if book.allowed(s, t, beat_hold):
                            pick = (t, None)
                            break
                        t -= 0.1
                if pick is None:      # cannot place here; reported by the density stats below
                    cursor, elapsed = deadline, 0.0
                    continue
                t, w = pick
                cat = w.category if w is not None else "default"
                name = beat_name(rng, cat, s, t)
                if name is None:
                    break
                add_gesture(s, t, name, beat_hold, intens.get(cat, intens.get("default")), l, "beat",
                            f"density fill (keeps a gesture every {max_gap:g} s of speech)"
                            + (f": {w.raw!r}" if w is not None else ""), score=w.score if w is not None else 0.0)
                cursor, elapsed = t, 0.0
            since[s] = elapsed

    # 3b. ceiling: never more than beats.max_per_min gestures per minute of a speaker's own speech -----
    ceiling = float(br.get("max_per_min", 0) or 0)
    if ceiling > 0:
        proposed[:] = _enforce_ceiling(lines, book, proposed, ceiling, max_gap, issues,
                                       float(br.get("rate_min_speech_s", 0) or 0))

    # 4. listener nods at the speaker's sentence ends ------------------------------------------------
    nr = rules.get("nods") or {}
    nod = str(nr.get("gesture", "nod"))
    if "nods" in kinds and _known(nod, known_g, "/rules/nods/gesture", issues, seen):
        p = min(1.0, float(nr.get("probability", 0.35)) * dens)
        ends = str(nr.get("sentence_end_chars", ".!"))
        hold = float(nr.get("hold_s", 0.5))
        for l in lines:
            for k, w in enumerate(l.words):
                tail = w.raw.rstrip(_TRAIL)[-1:]
                last = k == len(l.words) - 1
                if not (tail in ends or (last and tail not in "?,;:-")):
                    continue
                t = min(w.end, l.end) + float(nr.get("delay_s", 0.15))
                rng = _rng(seed, "nod", l.id, k)
                listeners = [a for a in cast if a != l.speaker and not speaking(a, t)]
                rng.shuffle(listeners)
                n = 0
                for a in listeners:
                    if n >= int(nr.get("max_listeners_per_sentence", 1)):
                        break
                    if rng.random() < p and book.allowed(a, t, hold):
                        add_gesture(a, t, nod, hold, nr.get("intensity"), l, "nod",
                                    f"listener nod at {l.speaker}'s sentence end ({w.raw!r})")
                        n += 1

    # 5. gaze: speaker at line starts, listeners to the speaker --------------------------------------
    gz = rules.get("gaze") or {}
    mode, mode_src = _show_speaker_gaze(doc, reg, rules, issues)
    prefer_prev = bool((gz.get("speaker") or {}).get("prefer_previous_speaker", True))
    delay = float(gz.get("listener_delay_s", 0.2))
    min_left = float(gz.get("min_line_left_s", 0.3))
    windows = authored["gaze"]
    starts = authored["gaze_starts"]
    last_auto: dict[str, tuple[float, Any]] = {}
    spoken: dict[str, int] = {}
    prev_speaker = None

    def add_gaze(actor, t, target, line, kind, reason):
        ref, tt = anchor(t, line)
        entry = {"actor": actor, "at": ref, "target": target, "auto": True}
        proposed.append({"track": "gaze", "entry": entry, "t": tt, "line": line.id, "kind": kind,
                         "reason": reason})
        last_auto[actor] = (tt, target)

    def authored_since(actor, t0, t1):
        return any(t0 - EPS <= s <= t1 + EPS for s in starts.get(actor, ()))

    if lines and authored["gaze_rule"] and "listener_gaze" in kinds:
        issues.append(_issue("I_PLAN_GAZE_RULE_PRESENT", "/tracks/gaze", "an authored {rule: speaker} gaze entry "
                             f"already makes {sorted(authored['gaze_rule'])} follow the speaker; no listener gaze "
                             "proposed for them"))
    for l in lines:
        s = l.speaker
        listeners = [a for a in cast if a != s]
        if "speaker_gaze" in kinds:
            covered = _in_any(l.start, windows.get(s, ())) or any(
                l.start - 0.3 <= x <= l.start + 0.5 for x in starts.get(s, ()))
            if not covered:
                if mode == "camera" or not listeners:
                    target, why = "camera", f"speaker gaze ({mode_src})"
                elif prefer_prev and prev_speaker in listeners:
                    target, why = prev_speaker, "speaker answers the previous speaker"
                else:
                    target = listeners[spoken.get(s, 0) % len(listeners)]
                    why = "speaker gaze alternates between listeners"
                add_gaze(s, l.start, target, l, "speaker_gaze", why)
        spoken[s] = spoken.get(s, 0) + 1
        if "listener_gaze" in kinds:
            for a in listeners:
                if a in authored["gaze_rule"]:
                    continue
                t = l.start + delay
                if speaking(a, t):
                    continue
                win = _in_any(t, windows.get(a, ()))
                while win is not None:       # an authored gaze override is never interrupted
                    t = win[1]
                    win = _in_any(t, windows.get(a, ()))
                if t > l.end - min_left or speaking(a, t):
                    continue
                prev = last_auto.get(a)
                if prev and prev[1] == s and not authored_since(a, prev[0], t) and not any(
                        x.speaker == a and prev[0] - EPS <= x.start <= t + EPS for x in lines):
                    continue
                add_gaze(a, t, s, l, "listener_gaze", f"listener looks at the speaker {s!r}")
        prev_speaker = s

    # 6. blinks ----------------------------------------------------------------------------------------
    bl = rules.get("blinks") or {}
    blink = str(bl.get("expression", "blink"))
    av_expr = _avatar_expressions(doc, reg)
    blink_counts: dict[str, int] = {}
    if "blinks" in kinds and lines and end > 0:
        if blink not in known_e:
            issues.append(_issue("W_PLAN_UNKNOWN_VOCAB", "/rules/blinks/expression", f"rules expression {blink!r} is "
                                 "not a registry expression; no blinks proposed", got=blink,
                                 allowed_ref=CAPS + "expressions"))
        else:
            lo_iv, hi_iv = (list(bl.get("interval_s") or [2.0, 6.0]) + [6.0])[:2]
            f_lo, f_hi = (list(bl.get("first_s") or [0.3, 2.0]) + [2.0])[:2]
            dur = float(bl.get("duration_s", 0.15))
            pad = float(bl.get("peak_pad_s", 0.05))
            for a in cast:
                have = av_expr.get(a)
                if have is not None and blink not in have:
                    issues.append(_issue("I_PLAN_BLINK_UNAVAILABLE", "/cast", f"{a!r}'s avatar has no {blink!r} "
                                         f"expression (it has {have}); no blinks proposed for {a!r}", got=a))
                    continue
                rng = _rng(seed, "blink", a)
                avoid = [(x - pad, y + pad) for l in lines if l.speaker == a for x, y in l.peaks]
                avoid += [(x - pad, y + pad) for x, y in authored["blinks"].get(a, ())]
                avoid.sort()
                t = rng.uniform(float(f_lo), float(f_hi))
                n = 0
                limit = int(end / max(float(lo_iv), 0.5)) + 2     # rules are range-checked; belt and braces
                while t + dur <= end + EPS and n < limit:
                    for _ in range(len(avoid) + 1):   # move off every peak the blink would touch
                        hit = next(((x, y) for x, y in avoid if t < y - EPS and x < t + dur - EPS), None)
                        if hit is None:
                            break
                        t = hit[1]
                    if t + dur > end + EPS:
                        break
                    ref0, t0, ref1, line = anchor.span(t, t + dur)
                    moved = any(abs(t - y) < EPS for _x, y in avoid)
                    entry = {"actor": a, "from": ref0, "to": ref1, "expression": blink, "auto": True}
                    proposed.append({"track": "expressions", "entry": entry, "t": t0,
                                     "line": line.id if line is not None else None, "kind": "blink",
                                     "reason": "blink" + (" (moved off a viseme peak)" if moved else "")})
                    n += 1
                    t += rng.uniform(float(lo_iv), float(hi_iv))
                blink_counts[a] = n

    for p_ in proposed:
        p_.pop("_booked", None)
        p_.pop("_score", None)
    proposed.sort(key=lambda p: (TRACKS.index(p["track"]), p["t"], str(p["entry"].get("actor"))))
    stats = _stats(lines, cast, book, proposed, authored, blink_counts, end, dens, max_gap, timing_src, seed, mode,
                   mode_src, issues, ceiling, _render_status(reg, backend), backend)
    patch = _patch(doc, proposed, authored["old_auto"])
    result = {"proposed": proposed, "patch": patch, "stats": stats, "issues": issues}
    if authored["old_auto"]:
        n_old = sum(len(v) for v in authored["old_auto"].values())
        issues.append(_issue("I_PLAN_AUTO_REPLACED", "/tracks", f"{n_old} earlier auto entries (auto: true) are "
                             "replaced by this plan; authored entries are untouched"))
    if apply or validate:
        _apply_and_check(doc, result, reg, validate)
        if not apply:
            result.pop("scene", None)
    return result


def _known(name: str, known: set, path: str, issues: list, seen: set) -> bool:
    if name in known:
        return True
    if (path, name) not in seen and name not in seen:
        from starforge.validate.issues import suggest
        seen.add((path, name))
        issues.append(_issue("W_PLAN_UNKNOWN_VOCAB", path, f"rules name {name!r} is not a registry gesture; it is "
                             "skipped and never emitted", got=name, allowed_ref=CAPS + "gestures",
                             did_you_mean=suggest(name, sorted(known)) or None))
    return False


# ------------------------------------------------------------------------------------------- backend
def _render_status(reg: Mapping, backend: str | None) -> dict[str, str] | None:
    """gesture -> status on ``backend`` (None when no backend is named or the registry has no such data)."""
    if not backend:
        return None
    return {g["id"]: str((g.get("backends") or {}).get(backend, "unimplemented"))
            for g in reg.get("gestures") or [] if isinstance(g, Mapping) and g.get("id")}


def _renderable(reg: Mapping, backend: Any, rules: Mapping, known: set, issues: list) -> set | None:
    if backend is None:
        return None
    names = sorted({b for g in reg.get("gestures") or [] if isinstance(g, Mapping)
                    for b in (g.get("backends") or {})})
    if not isinstance(backend, str) or backend not in names:
        from starforge.validate.issues import suggest
        dym = suggest(str(backend), names, cutoff=0.4)
        raise PlanError("E_BAD_ARGUMENT", f"backend {backend!r} is not a renderer the registry knows; known: {names} "
                        "(describe section=gestures, gestures[].backends)", "/backend", got=backend,
                        did_you_mean=dym or None, fix=[{"op": "replace", "path": "/backend", "value": dym[0]}]
                        if dym else None, auto_fixable=len(dym) == 1)
    allow = set((rules.get("backend") or {}).get("allow_status") or ["implemented", "partial"])
    status = _render_status(reg, backend) or {}
    return {n for n in known if status.get(n) in allow}


# ------------------------------------------------------------------------------------------- ceiling
def _merged(iv: list) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _speech_pos(merged: list, t: float) -> float:
    acc = 0.0
    for a, b in merged:
        if t <= b + EPS:
            return acc + min(max(0.0, t - a), b - a)
        acc += b - a
    return acc


def _enforce_ceiling(lines: list, book: Book, proposed: list, ceiling: float, max_gap: float,
                     issues: list, min_speech: float = 0.0) -> list:
    """Drop the speaker's own lowest-priority auto gestures until gestures-in-speech per minute <= ceiling.
    Never drops authored gestures and never opens a speech gap longer than ``max_gap``."""
    drop: set = set()
    for s in dict.fromkeys(l.speaker for l in lines):
        merged = _merged([(l.start, l.end) for l in lines if l.speaker == s])
        speech = sum(b - a for a, b in merged)
        if speech <= 0:
            continue
        if speech < min_speech - EPS:
            continue           # too little speech for a per-minute rate (QA performance.density skips it too)
        allowed = int(math.floor(ceiling * speech / 60.0 + 1e-9))
        mine = [b for b in book.by_actor.get(s, ()) if any(a - EPS <= b.t <= e + EPS for a, e in merged)]
        excess = len(mine) - allowed
        if excess <= 0:
            continue
        by_booked = {id(p["_booked"]): p for p in proposed if p["track"] == "gestures" and p.get("_booked")}
        while excess > 0:
            pos = sorted((_speech_pos(merged, b.t), id(b)) for b in mine)
            best = None
            for k, (x, bid) in enumerate(pos):
                p = by_booked.get(bid)
                if p is None or id(p) in drop:
                    continue
                prev_x = pos[k - 1][0] if k else 0.0
                next_x = pos[k + 1][0] if k + 1 < len(pos) else speech
                if next_x - prev_x > max_gap + 1e-3:
                    continue           # removing it would open a gap longer than max_gap
                key = (p.get("_score", 0.0), min(x - prev_x, next_x - x), -x)
                if best is None or key < best[0]:
                    best = (key, p)
            if best is None:
                break
            p = best[1]
            drop.add(id(p))
            mine = [b for b in mine if b is not p["_booked"]]
            book.remove(s, p["_booked"])
            excess -= 1
        if excess > 0:
            authored = sum(1 for b in mine if b.authored)
            issues.append(_issue("W_PLAN_DENSITY_OVER", "/tracks/gestures",
                                 f"{s!r} keeps {len(mine)} gestures in {speech:.1f} s of speech "
                                 f"({len(mine) * 60.0 / speech:.1f}/min, ceiling {ceiling:g}/min); {authored} are "
                                 "authored and the rest are needed to keep a gesture every "
                                 f"{max_gap:g} s. Remove or merge authored gestures to get under the ceiling",
                                 got=round(len(mine) * 60.0 / speech, 1)))
    return [p for p in proposed if id(p) not in drop]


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


def propose_performance(scene: Mapping, *, words: Any = None, visemes: Any = None, seed: int = 0,
                        density: Any = 1.0, **kw) -> list[dict]:
    """The proposed track entries only: ``[{track, entry, t, line, kind, reason}]``, every entry ``auto: true``.

    Authored entries are never part of the output and never overlapped; see :func:`plan_performance`
    for the patch, stats and issues (keyword arguments are the same).
    """
    kw.setdefault("validate", False)
    return plan_performance(scene, words=words, visemes=visemes, seed=seed, density=density, **kw)["proposed"]


__all__ = ["propose_performance", "plan_performance", "load_rules", "check_rules", "PlanError", "KINDS",
           "RULES_PATH", "RULES_SCHEMA_PATH"]
