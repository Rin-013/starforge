"""What the performance planner reads of a scene: its lines, word times, mouth shapes and word scores."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from starforge.spec import timeref as _tr

from starforge.project import ROOT

from .performance_rules import _issue, PlanError

_LETTERS = re.compile(r"[A-Za-z]")
_TOKEN = re.compile(r"[a-z0-9']+")
_TRAIL = "\"')]}”’"
EPS = 1e-6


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
