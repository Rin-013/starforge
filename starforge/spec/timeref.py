"""Time references for ``starforge.scene/1``: one grammar, one resolver.

Every ``at`` / ``from`` / ``to`` in a scene is a *time ref* on the single program clock (seconds):

* a JSON number ``>= 0``: absolute seconds (a numeric string such as ``"12.5"`` is accepted too);
* a string in this grammar::

      ref    := ( line_id '.' ( 'start' | 'end' | 'word:' text [ '#' n ] )
                | 'marker:' marker_id ) [ ( '+' | '-' ) seconds ]
      line_id, marker_id := [A-Za-z_][A-Za-z0-9_]*      (never '+', '-', '.', ':')
      text   := one or more characters except '#', '+', '-'   (spoken words; word text can never
                contain '+', '-' or '#': write a hyphenated word with a space, 'word:cobalt blue',
                or use the object form {"cue": "L2", "phrase": "cobalt-blue"})
      n      := 1, 2, ...   (n-th occurrence of ``text`` in the line; default 1)

  Examples: ``"L3.start"``, ``"L3.end+0.2"``, ``"L2.word:manual"``, ``"L2.word:the wall#2-0.05"``,
  ``"marker:punch"``, ``"marker:punch-0.2"``;
* a dict in the ``starforge.replay.cues`` form ``{cue, edge|word|phrase, offset}``, plus the
  extensions ``{"phrase": ..., "occurrence": n}`` and ``{"marker": id, "offset": s}``.

:func:`resolve` wraps :func:`starforge.replay.cues.resolve_time` for line edges and integer word
indexes. Word text is matched here against the *tokens* of the timed words (a timed word such as
'cobalt-blue' yields the tokens 'cobalt' and 'blue', its span split between them by length), so
'word:cobalt blue', 'word:blue' and the n-th occurrence of a phrase (``#n``; ``edge: end`` lands on
its last word) all resolve. Markers resolve recursively (with cycle detection) and the signed
offset is applied. Every failure raises :class:`TimeRefError`, which carries a stable ``code``, the
offending ``got`` value and, when possible, ``did_you_mean`` plus ``fix_value`` (a whole corrected
ref; :func:`suggest_ref` computes these, with the scene's line and marker ids when known).

Misheard anchor words: the timed words come from a speech recognizer, which can mishear the very word a
ref names (a host's name in 'L4.word:<name>' heard as a different word). When the phrase is not among the timed
words but IS in the line's script (``text`` or ``tts_text``, kept in the cue table entry as ``script``),
the script tokens are aligned to the heard tokens (difflib) and the ref lands where the script word was
spoken: on the heard word(s) that replaced it, or in the gap where a dropped word belongs. Such a
resolution is reported through ``resolve(..., notes=[...])`` (compile turns it into
``W_TIME_REF_WORD_ALIGNED``). A phrase that is in neither the timed words nor the script still raises.
"""
from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

from starforge.replay import cues as _cues

ID_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NUM = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_REF = (r"^(?:(?P<line>" + ID_PATTERN + r")\.(?:(?P<edge>start|end)|word:(?P<word>[^#+\-]+?)"
        r"(?:#(?P<occ>[1-9][0-9]*))?)|marker:(?P<marker>" + ID_PATTERN + r"))"
        r"(?:(?P<sign>[+-])(?P<off>" + _NUM + r"))?$")
REF_RE = re.compile(_REF)
NUM_RE = re.compile(r"^" + _NUM + r"$")
ID_RE = re.compile(r"^" + ID_PATTERN + r"$")
# Same grammar without named groups (portable to ECMA-262 and Python ``re``) for JSON Schema.
JSON_SCHEMA_PATTERN = "^(?:" + re.sub(r"\(\?P<[a-z]+>", "(?:", _REF)[1:-1] + "|" + _NUM + ")$"

GRAMMAR = ("number | <line_id>.start | <line_id>.end | <line_id>.word:<text>[#n] | marker:<marker_id>, "
           "optionally followed by +seconds or -seconds")
TIME_KEYS = ("at", "from", "to")
_DICT_KEYS = {"cue", "edge", "word", "phrase", "occurrence", "offset", "marker"}


class TimeRefError(ValueError):
    """A time ref that cannot be parsed (``E_TIME_REF``) or resolved (``E_TIME_REF_UNRESOLVED``)."""

    def __init__(self, message: str, *, code: str = "E_TIME_REF", got: Any = None,
                 did_you_mean: list[str] | None = None, fix_value: Any = None, auto: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.got = got
        self.did_you_mean = did_you_mean or []
        self.fix_value = fix_value
        self.auto = auto

    def issue(self, path: str = "") -> dict:
        """This error as a ``starforge.issue`` dict (``fix`` replaces the whole ref at ``path``)."""
        out = {"code": self.code, "severity": "error", "path": path, "message": self.message,
               "got": self.got, "auto_fixable": False}
        if self.did_you_mean:
            out["did_you_mean"] = list(self.did_you_mean)
        if self.fix_value is not None:
            out["fix"] = [{"op": "replace", "path": path, "value": self.fix_value}]
            out["auto_fixable"] = bool(self.auto)
        return out


@dataclass(frozen=True)
class Ref:
    """A parsed time ref. ``kind`` is ``seconds``, ``line`` or ``marker``."""
    kind: str
    seconds: float | None = None
    line: str | None = None
    edge: str | None = None          # start | end (line refs without a word)
    word: str | None = None          # spoken text (phrase lookup)
    word_index: int | None = None    # cues.py integer word index (dict form only)
    occurrence: int = 1
    marker: str | None = None
    offset: float = 0.0

    def text(self) -> str:
        """Canonical string form (numbers stay numbers)."""
        if self.kind == "seconds":
            return repr(self.seconds)
        if self.kind == "marker":
            base = f"marker:{self.marker}"
        elif self.word is not None:
            base = f"{self.line}.word:{self.word}" + (f"#{self.occurrence}" if self.occurrence != 1 else "")
        elif self.word_index is not None:
            raise TimeRefError("integer word indexes have no string form", got=self.word_index)
        else:
            base = f"{self.line}.{self.edge}"
        if self.offset:
            base += ("+" if self.offset > 0 else "-") + format(abs(self.offset), "g")
        return base

    def anchors(self, line_id: str, edge: str) -> bool:
        """True when this ref is exactly ``<line_id>.<edge>`` with no word and no offset."""
        return (self.kind == "line" and self.line == line_id and self.edge == edge and self.word is None
                and self.word_index is None and self.offset == 0)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse(ref: Any) -> Ref:
    """Parse a time ref (number, grammar string or cue dict). Raises :class:`TimeRefError`."""
    if isinstance(ref, bool) or ref is None:
        raise TimeRefError(f"time ref must be a number, string or object, got {ref!r}; grammar: {GRAMMAR}",
                           got=ref)
    if isinstance(ref, (int, float)):
        if not _finite(ref) or ref < 0:
            raise TimeRefError(f"time in seconds must be a finite number >= 0, got {ref!r}", got=ref)
        return Ref("seconds", seconds=float(ref))
    if isinstance(ref, str):
        if NUM_RE.match(ref):
            return Ref("seconds", seconds=float(ref))
        m = REF_RE.match(ref)
        if not m:
            raise _bad_ref(ref)
        off = float(m["off"]) if m["off"] else 0.0
        off = -off if m["sign"] == "-" else off
        if m["marker"]:
            return Ref("marker", marker=m["marker"], offset=off)
        if m["edge"]:
            return Ref("line", line=m["line"], edge=m["edge"], offset=off)
        word = " ".join(m["word"].split())
        if not _cues._norm(word):
            raise TimeRefError(f"time ref {ref!r}: word text must contain a letter or digit", got=ref)
        return Ref("line", line=m["line"], word=word, occurrence=int(m["occ"] or 1), offset=off)
    if isinstance(ref, Mapping):
        extra = set(ref) - _DICT_KEYS
        if extra:
            raise TimeRefError(f"time ref object has unknown keys {sorted(extra)}; allowed {sorted(_DICT_KEYS)}",
                               got=dict(ref))
        off = ref.get("offset", 0.0)
        if not _finite(off):
            raise TimeRefError(f"time ref offset must be a finite number, got {off!r}", got=dict(ref))
        if "marker" in ref:
            if "cue" in ref or not isinstance(ref["marker"], str) or not ID_RE.match(ref["marker"]):
                raise TimeRefError("marker time ref needs {'marker': <marker_id>, 'offset'?} only", got=dict(ref))
            return Ref("marker", marker=ref["marker"], offset=float(off))
        cue = ref.get("cue")
        if not isinstance(cue, str) or not ID_RE.match(cue):
            raise TimeRefError(f"time ref object needs a 'cue' line id matching {ID_PATTERN}, got {cue!r}",
                               got=dict(ref))
        edge = ref.get("edge", "start")
        if edge not in ("start", "end"):
            raise TimeRefError(f"edge must be 'start' or 'end', got {edge!r}", got=dict(ref))
        occ = ref.get("occurrence", 1)
        if isinstance(occ, bool) or not isinstance(occ, int) or occ < 1:
            raise TimeRefError(f"occurrence must be an integer >= 1, got {occ!r}", got=dict(ref))
        if "word" in ref and "phrase" in ref:
            raise TimeRefError("use either 'word' (integer index) or 'phrase' (text), not both", got=dict(ref))
        if "word" in ref:
            w = ref["word"]
            if isinstance(w, bool) or not isinstance(w, int):
                raise TimeRefError(f"'word' is an integer word index (use 'phrase' for text), got {w!r}",
                                   got=dict(ref))
            return Ref("line", line=cue, edge=edge, word_index=w, offset=float(off))
        if "phrase" in ref:
            p = ref["phrase"]
            if not isinstance(p, str) or not _cues._norm(p):
                raise TimeRefError(f"'phrase' must be text with a letter or digit, got {p!r}", got=dict(ref))
            return Ref("line", line=cue, edge=edge, word=" ".join(p.split()), occurrence=occ, offset=float(off))
        return Ref("line", line=cue, edge=edge, offset=float(off))
    raise TimeRefError(f"time ref must be a number, string or object, got {type(ref).__name__}", got=ref)


def is_valid(ref: Any) -> bool:
    try:
        parse(ref)
        return True
    except TimeRefError:
        return False


def to_cue_spec(ref: Any) -> dict | float:
    """The ``starforge.replay.cues`` dict form of a line ref (numbers pass through)."""
    r = ref if isinstance(ref, Ref) else parse(ref)
    if r.kind == "seconds":
        return r.seconds
    if r.kind == "marker":
        raise TimeRefError("marker refs have no cues.py form; use resolve()", got=r.marker)
    spec: dict = {"cue": r.line, "edge": r.edge or "start"}
    if r.word is not None:
        spec["phrase"] = r.word
    if r.word_index is not None:
        spec["word"] = r.word_index
    if r.offset:
        spec["offset"] = r.offset
    return spec


def _marker_at(m: Any) -> Any:
    if isinstance(m, Mapping) and "at" in m:
        return m["at"]
    if hasattr(m, "at"):
        return m.at
    return m


def resolve(ref: Any, cue_table: Mapping[str, Mapping], markers: Mapping[str, Any] | None = None,
            *, _stack: tuple = (), notes: list | None = None) -> float:
    """Seconds on the program clock for ``ref``.

    ``cue_table`` is ``starforge.replay.cues.load_cue_table`` output (``{line_id: {start, end,
    words: [{word, start, end}] absolute}}``, optionally ``script: [text, tts_text]``). ``markers`` maps marker
    id to a marker (``{"at": ref}``, an object with ``.at``, or a bare ref). Raises :class:`TimeRefError`
    (``E_TIME_REF_UNRESOLVED``). A word ref resolved by aligning the script to misheard words appends
    ``{line, phrase, heard, time}`` to ``notes`` when given.
    """
    r = ref if isinstance(ref, Ref) else parse(ref)
    if r.kind == "seconds":
        return round(r.seconds, 6)
    if r.kind == "marker":
        markers = markers or {}
        if r.marker not in markers:
            raise TimeRefError(f"unknown marker {r.marker!r}", code="E_TIME_REF_UNRESOLVED", got=r.marker,
                               did_you_mean=difflib.get_close_matches(r.marker, list(markers), n=3))
        if r.marker in _stack:
            raise TimeRefError(f"marker cycle: {' -> '.join(_stack + (r.marker,))}", code="E_MARKER_CYCLE",
                               got=r.marker)
        base = resolve(_marker_at(markers[r.marker]), cue_table, markers, _stack=_stack + (r.marker,),
                       notes=notes)
        return max(0.0, round(base + r.offset, 6))
    if r.line not in cue_table:
        raise TimeRefError(f"unknown line {r.line!r} in time ref", code="E_TIME_REF_UNRESOLVED", got=r.line,
                           did_you_mean=difflib.get_close_matches(r.line, list(cue_table), n=3))
    if r.word is not None:
        return _resolve_phrase(r, cue_table[r.line], notes)
    try:
        return _cues.resolve_time(to_cue_spec(r), cue_table)
    except _cues.CueError as e:
        raise TimeRefError(str(e), code="E_TIME_REF_UNRESOLVED", got=r.word or r.line) from None


def word_tokens(words: Any) -> list[tuple[str, float, float]]:
    """``(token, start, end)`` for every normalised token of timed words ``[{word, start, end}]``.

    A timed word with several tokens ('cobalt-blue') gets its span split between them in proportion
    to token length, so each token can be targeted on its own.
    """
    out: list[tuple[str, float, float]] = []
    for w in words or []:
        if not isinstance(w, Mapping):
            continue
        toks = _cues._norm(str(w.get("word", "")))
        try:
            s, e = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        total = sum(len(t) for t in toks) or 1
        acc = 0
        for t in toks:
            a = s + (e - s) * acc / total
            acc += len(t)
            out.append((t, round(a, 6), round(s + (e - s) * acc / total, 6)))
    return out


def phrase_hits(tokens: list[str], target: list[str]) -> list[int]:
    """Start indexes of every occurrence of ``target`` in ``tokens``."""
    n = len(target)
    return [k for k in range(len(tokens) - n + 1) if n and tokens[k:k + n] == target]


def _resolve_phrase(r: Ref, line: Mapping, notes: list | None = None) -> float:
    words = line.get("words") or []
    if not words:
        raise TimeRefError(f"line {r.line!r} has no word timings (load the cue table with words)",
                           code="E_TIME_REF_UNRESOLVED", got=r.word)
    toks = word_tokens(words)
    target = _cues._norm(r.word)
    hits = phrase_hits([t for t, _, _ in toks], target)
    if not hits:
        got = _aligned_phrase(r, toks, target, line.get("script"))
        if got is None:
            raise TimeRefError(f"phrase {r.word!r} not found in cue {r.line!r}: {' '.join(t for t, _, _ in toks)}",
                               code="E_TIME_REF_UNRESOLVED", got=r.word)
        t, heard = got
        if notes is not None:
            notes.append({"line": r.line, "phrase": r.word, "occurrence": r.occurrence, "heard": heard,
                          "time": round(t, 6)})
        return max(0.0, round(t + r.offset, 6))
    if len(hits) < r.occurrence:
        raise TimeRefError(f"{r.word!r} occurs {len(hits)} time(s) in line {r.line!r}; #{r.occurrence} requested",
                           code="E_TIME_REF_UNRESOLVED", got=r.word)
    k = hits[r.occurrence - 1]
    t = toks[k + len(target) - 1][2] if r.edge == "end" else toks[k][1]
    return max(0.0, round(t + r.offset, 6))


def _aligned_phrase(r: Ref, toks: list[tuple[str, float, float]], target: list[str],
                    script: Any) -> tuple[float, str] | None:
    """(time, what was heard there) for a phrase of the line's script that the recognizer misheard: the
    script tokens are aligned to the heard tokens and the phrase's script position is mapped onto the
    heard timeline (heard words that replaced it share their span in proportion; a dropped word sits in
    the gap between its heard neighbours). None when no script variant contains the phrase."""
    if not toks or not target:
        return None
    heard = [t for t, _, _ in toks]
    variants = [script] if isinstance(script, str) else list(script or [])
    for text in variants:
        if not isinstance(text, str):
            continue
        ref_toks = _cues._norm(text)
        hits = phrase_hits(ref_toks, target)
        if len(hits) < r.occurrence:
            continue
        k0 = hits[r.occurrence - 1]
        k1 = k0 + len(target) - 1
        span = _script_spans(ref_toks, toks)
        t = span[k1][1] if r.edge == "end" else span[k0][0]
        j0, j1 = span[k0][2], span[k1][3]
        said = " ".join(heard[j0:j1]) if j1 > j0 else "(not heard)"
        return t, said
    return None


def _script_spans(ref_toks: list[str], toks: list[tuple[str, float, float]]) -> list[tuple]:
    """Per script token: (start, end, first heard index, end heard index) on the heard timeline."""
    heard = [t for t, _, _ in toks]
    out: list = [None] * len(ref_toks)
    sm = difflib.SequenceMatcher(None, ref_toks, heard, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "insert":
            continue
        if op == "equal":
            for k in range(i2 - i1):
                _t, a, b = toks[j1 + k]
                out[i1 + k] = (a, b, j1 + k, j1 + k + 1)
            continue
        if j2 > j1:                                     # replace: share the heard block's span
            a, b = toks[j1][1], toks[j2 - 1][2]
        else:                                           # delete: the gap between the heard neighbours
            a = toks[j1 - 1][2] if j1 > 0 else toks[0][1]
            b = max(a, toks[j1][1] if j1 < len(toks) else toks[-1][2])
        n = i2 - i1
        for k in range(n):
            out[i1 + k] = (a + (b - a) * k / n, a + (b - a) * (k + 1) / n, j1, j2)
    return out


TRACK_TIME_KEYS = {"gestures": ("at",), "expressions": ("from", "to"), "gaze": ("at", "to"), "motion": ("at",),
                   "props": ("at",), "sfx": ("at", "to"), "graphics": ("at",), "replay": ("at",),
                   "broll": ("from", "to"), "events": ("at",)}


def iter_time_refs(doc: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(json_pointer, ref)`` for every schema-defined time field of a scene dict.

    Only these fields are time refs: ``markers.<id>.at``, ``lighting.moods[].at``, the ``at``/``from``/
    ``to`` of track entries (``tracks.<name>[]``, see :data:`TRACK_TIME_KEYS`) and
    ``tracks.camera.locks[].at``/``to``. Free-form bags (``params``, ``voice.tts``,
    ``props[].transform``, ``audio.music``, ``x_legacy``) and embedded replay programs are never
    walked, whatever their keys are called. ``path`` prefixes every pointer.
    """
    if not isinstance(doc, Mapping):
        return

    def entries(node: Any, base: str, keys: tuple):
        if not isinstance(node, list):
            return
        for i, ent in enumerate(node):
            if not isinstance(ent, Mapping):
                continue
            for k in keys:
                v = ent.get(k)
                if v is not None and not isinstance(v, list):
                    yield f"{base}/{i}/{k}", v

    markers = doc.get("markers")
    if isinstance(markers, Mapping):
        for mid, m in markers.items():
            if isinstance(m, Mapping) and m.get("at") is not None and not isinstance(m.get("at"), list):
                yield f"{path}/markers/{_esc(str(mid))}/at", m["at"]
    lighting = doc.get("lighting")
    if isinstance(lighting, Mapping):
        yield from entries(lighting.get("moods"), f"{path}/lighting/moods", ("at",))
    tracks = doc.get("tracks")
    if isinstance(tracks, Mapping):
        for name, keys in TRACK_TIME_KEYS.items():
            yield from entries(tracks.get(name), f"{path}/tracks/{name}", keys)
        cam = tracks.get("camera")
        if isinstance(cam, Mapping):
            yield from entries(cam.get("locks"), f"{path}/tracks/camera/locks", ("at", "to"))


# ------------------------------------------------------------------------------------ suggestions
_EDGE_WORDS = {"begin": "start", "beginning": "start", "starts": "start", "started": "start", "in": "start",
               "open": "start", "first": "start", "head": "start", "onset": "start", "s": "start",
               "finish": "end", "finished": "end", "ending": "end", "ends": "end", "stop": "end", "out": "end",
               "close": "end", "last": "end", "done": "end", "tail": "end", "e": "end"}
_TAIL_OFF = re.compile(r"\s*([+-])\s*(" + _NUM + r")\s*$")
_WORD_TAIL = re.compile(r"^(?P<line>[^.\s]+)\s*\.\s*word\s*:\s*(?P<text>.+?)\s*(?:#\s*(?P<occ>[1-9][0-9]*))?"
                        r"(?:\s*(?P<sign>[+-])\s*(?P<off>" + _NUM + r"))?\s*$")


def _pick(x: str, ids) -> str | None:
    """``x`` when it is a known id (or no ids are given and it is a valid id), else the closest valid
    id, matched case-insensitively first; None when nothing is close. Never returns an invalid id."""
    valid = [i for i in dict.fromkeys(ids or ()) if isinstance(i, str) and ID_RE.match(i)]
    if not valid:
        return x if ID_RE.match(x) else None
    if x in valid:
        return x
    low = {i.lower(): i for i in valid}
    if x.lower() in low:
        return low[x.lower()]
    m = difflib.get_close_matches(x.lower(), list(low), n=1, cutoff=0.5)
    return low[m[0]] if m else None


def _word_text(text: str) -> str:
    return " ".join(re.sub(r"[+#-]", " ", text).split())


def suggest_ref(ref: Any, line_ids=(), marker_ids=()) -> list[str]:
    """Corrected whole-ref strings for a malformed or dangling string ref, best first.

    Handles stray whitespace ('L2.end + 0.5'), hyphens in word text ('L2.word:well-known'), edge
    near-misses and synonyms ('L2.strat', 'L2.finish'), a bare marker or line id ('punch' ->
    'marker:punch'), a misspelt 'marker:' prefix, and - when ``line_ids``/``marker_ids`` are given -
    misspelt or wrongly-cased ids ('l2.end' -> 'L2.end', 'marker:punh' -> 'marker:punch'). Every
    suggestion parses; ids that are themselves invalid are never suggested.
    """
    if not isinstance(ref, str) or not ref.strip():
        return []
    s = ref.strip()
    out: list[str] = []
    wm = _WORD_TAIL.match(s)
    if wm:
        lid = _pick(wm["line"], line_ids)
        text = _word_text(wm["text"])
        if lid and text:
            occ = f"#{wm['occ']}" if wm["occ"] else ""
            off = f"{wm['sign']}{wm['off']}" if wm["off"] else ""
            out.append(f"{lid}.word:{text}{occ}{off}")
    else:
        m_off = _TAIL_OFF.search(s)
        off = f"{m_off[1]}{m_off[2]}" if m_off else ""
        head = s[:m_off.start()].strip() if m_off else s
        if NUM_RE.match(head) and not off:
            out.append(head)
        mm = re.match(r"^([A-Za-z_]+)\s*:\s*(\S+)$", head)
        lm = re.match(r"^([^.\s]+)\s*\.\s*([A-Za-z_]+)$", head)
        if mm:
            pre = mm[1].lower()
            if pre in ("m", "mk", "mark", "marks", "markers") or difflib.SequenceMatcher(None, pre, "marker").ratio() >= 0.6:
                mid = _pick(mm[2], marker_ids)
                if mid:
                    out.append(f"marker:{mid}{off}")
        elif lm:
            lid = _pick(lm[1], line_ids)
            e = lm[2].lower()
            edge = e if e in ("start", "end") else _EDGE_WORDS.get(e)
            if edge is None:
                hit = difflib.get_close_matches(e, ["start", "end"], n=1, cutoff=0.5)
                edge = hit[0] if hit else None
            if lid and edge:
                out.append(f"{lid}.{edge}{off}")
        elif ID_RE.match(head):
            known_m = [i for i in marker_ids or () if isinstance(i, str)]
            known_l = [i for i in line_ids or () if isinstance(i, str)]
            low_m = {i.lower(): i for i in known_m}
            low_l = {i.lower(): i for i in known_l}
            if head.lower() in low_m:
                out.append(f"marker:{low_m[head.lower()]}{off}")
            elif head.lower() in low_l:
                out.append(f"{low_l[head.lower()]}.start{off}")
            else:
                mid = _pick(head, known_m) if known_m else None
                if mid:
                    out.append(f"marker:{mid}{off}")
                elif not known_m and not known_l:
                    out.append(f"marker:{head}{off}")
    good = []
    for c in dict.fromkeys(out):
        if c != ref and is_valid(c):
            good.append(c)
    return good


def _bad_ref(ref: str) -> TimeRefError:
    """The E_TIME_REF for a string that does not match the grammar, with a context-free suggestion."""
    sug = suggest_ref(ref)
    wm = _WORD_TAIL.match(ref.strip())
    if wm and re.search(r"[+#-]", wm["text"]):
        msg = (f"bad time ref {ref!r}: word text cannot contain '+', '-' or '#'; write a hyphenated word with a "
               f"space ('{wm['line']}.word:{_word_text(wm['text'])}') or use the object form "
               f"{{\"cue\": \"{wm['line']}\", \"phrase\": \"{wm['text']}\"}}")
    else:
        msg = (f"bad time ref {ref!r}; expected {GRAMMAR}. Line and marker ids may not contain '+', '-', '.' "
               f"or ':'; markers need the 'marker:' prefix; word text cannot contain '+', '-' or '#'")
    if sug:
        msg += f"; did you mean {sug[0]!r}?"
    safe = bool(sug) and (re.sub(r"\s+", "", ref) == re.sub(r"\s+", "", sug[0]) or (wm is not None))
    return TimeRefError(msg, got=ref, did_you_mean=sug[:3], fix_value=sug[0] if sug else None,
                        auto=safe and len(sug) == 1)


def _esc(s: str) -> str:
    return s.replace("~", "~0").replace("/", "~1")


def cue_table_from_lines(lines: list[Mapping]) -> dict:
    """Cue table from scene lines that carry ``timing`` ({start, duration}); lines without it are skipped."""
    table = {}
    for ln in lines:
        t = ln.get("timing") if isinstance(ln, Mapping) else getattr(ln, "timing", None)
        if t is None:
            continue
        t = t if isinstance(t, Mapping) else t.model_dump()
        lid = ln["id"] if isinstance(ln, Mapping) else ln.id
        start = float(t["start"])
        table[lid] = {"start": start, "end": start + float(t["duration"]), "words": list(t.get("words") or []),
                      "script": _script_of(ln)}
    return table


def _script_of(ln: Any) -> list[str]:
    """The line's script variants (text, tts_text) for aligning misheard anchor words."""
    get = ln.get if isinstance(ln, Mapping) else (lambda k: getattr(ln, k, None))
    return [x for x in (get("text"), get("tts_text")) if isinstance(x, str) and x]
