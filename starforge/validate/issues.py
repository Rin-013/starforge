"""The one error shape every Starforge tool returns to an agent (``starforge.issue/1``, interface I1).

    Issue(code="E_UNKNOWN_GESTURE", severity="error", path="/tracks/gestures/3/gesture",
          message="gesture 'nodd' is not in the registry", got="nodd", did_you_mean=["nod"],
          fix=[{"op": "replace", "path": "/tracks/gestures/3/gesture", "value": "nod"}], auto_fixable=True)

* ``code``      stable id, catalogued in ``starforge/schemas/issue_codes.json`` (E_ error, W_ warning, I_ info)
* ``path``      RFC 6901 JSON Pointer into the checked document ('' = the whole document)
* ``fix``       RFC 6902 JSON Patch against the same document; ``auto_fixable`` = safe to apply unreviewed
* ``did_you_mean`` closest valid values (difflib against the live registry)

Also here: :func:`problems_to_issues`, which turns the free-text problem lists of older validators
(``starforge.replay.timeline.ValidationError`` / ``starforge.edit`` rundowns) into Issues with real
pointers, and :func:`catalogue` for the code table.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .jsonpatch import escape, pointer

SEVERITIES = ("error", "warning", "info")
CODES_PATH = Path(__file__).resolve().parents[1] / "schemas" / "issue_codes.json"
CODE_RE = re.compile(r"^[EWI]_[A-Z0-9_]+$")
_FIELDS = ("code", "severity", "path", "message", "got", "allowed_ref", "did_you_mean", "fix", "auto_fixable",
           "source")


@dataclass
class Issue:
    """One machine-readable problem. ``to_dict()`` drops empty optional fields."""
    code: str
    severity: str
    path: str
    message: str
    got: Any = None
    allowed_ref: str | None = None
    did_you_mean: list[str] | None = None
    fix: list[dict] | None = None
    auto_fixable: bool = False
    source: str | None = None
    _has_got: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self):
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.got is not None:
            self._has_got = True
        if self.auto_fixable and not self.fix:
            self.auto_fixable = False

    @property
    def is_error(self) -> bool:
        return self.severity == "error"

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "_has_got"}
        out = {"code": d["code"], "severity": d["severity"], "path": d["path"], "message": d["message"]}
        if self._has_got:
            out["got"] = d["got"]
        for k in ("allowed_ref", "did_you_mean", "fix", "source"):
            if d[k]:
                out[k] = d[k]
        out["auto_fixable"] = bool(d["auto_fixable"])
        return out

    @classmethod
    def from_dict(cls, d: dict, *, source: str | None = None) -> "Issue":
        kw = {k: d[k] for k in _FIELDS if k in d}
        kw.setdefault("severity", "warning" if str(d.get("code", "")).startswith("W_") else "error")
        kw.setdefault("path", "")
        kw.setdefault("message", d.get("code", ""))
        if source and not kw.get("source"):
            kw["source"] = source
        iss = cls(**kw)
        iss._has_got = "got" in d and d["got"] is not None
        return iss

    # dict-style read access, so Issue objects and Issue dicts can be handled alike
    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def make(code: str, path: str, message: str, *, severity: str | None = None, got: Any = None,
         candidates: Iterable[str] | None = None, replace_with_match: bool = True, allowed_ref: str | None = None,
         did_you_mean: list[str] | None = None, fix: list[dict] | None = None, auto_fixable: bool | None = None,
         source: str = "starforge.validate", cutoff: float = 0.6) -> Issue:
    """Build an Issue. With ``candidates``, did_you_mean comes from difflib and, when
    ``replace_with_match``, the fix replaces the value at ``path`` with the best match
    (auto_fixable only when exactly one candidate is close)."""
    if severity is None:
        severity = {"E": "error", "W": "warning", "I": "info"}[code[0]]
    if candidates is not None and did_you_mean is None and isinstance(got, str):
        did_you_mean = suggest(got, candidates, cutoff=cutoff)
    if did_you_mean and fix is None and replace_with_match:
        fix = [{"op": "replace", "path": path, "value": did_you_mean[0]}]
    if auto_fixable is None:
        auto_fixable = bool(fix) and bool(did_you_mean) and len(did_you_mean) == 1
    iss = Issue(code=code, severity=severity, path=path, message=message, got=got, allowed_ref=allowed_ref,
                did_you_mean=did_you_mean or None, fix=fix or None, auto_fixable=auto_fixable, source=source)
    iss._has_got = got is not None
    return iss


def suggest(got: str, candidates: Iterable[str], *, n: int = 3, cutoff: float = 0.6) -> list[str]:
    """Close matches (case-insensitive, original spelling returned)."""
    cands = [c for c in dict.fromkeys(candidates) if isinstance(c, str)]
    lower = {c.lower(): c for c in cands}
    hits = difflib.get_close_matches(str(got).lower(), list(lower), n=n, cutoff=cutoff)
    return [lower[h] for h in hits]


def as_issues(items: Iterable[Issue | dict], *, source: str | None = None) -> list[Issue]:
    return [i if isinstance(i, Issue) else Issue.from_dict(i, source=source) for i in items]


def to_dicts(items: Iterable[Issue | dict]) -> list[dict]:
    return [i.to_dict() if isinstance(i, Issue) else dict(i) for i in items]


def dedupe(items: Sequence[Issue]) -> list[Issue]:
    """Drop repeats of the same (code, path); the first one wins."""
    seen, out = set(), []
    for i in items:
        key = (i.code, i.path)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def counts(items: Iterable[Issue | dict]) -> dict:
    c = {s: 0 for s in SEVERITIES}
    for i in items:
        c[i["severity"] if isinstance(i, dict) else i.severity] += 1
    return c


# ---------------------------------------------------------------------------------- legacy problems
_LEAD = re.compile(r"^(?P<name>[A-Za-z_]+)\[(?P<idx>\d+)\](?:\s*\([^)]*\))?\s*:?\s*(?P<rest>.*)$", re.S)
_DOTTED = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\b(?P<rest>.*)$", re.S)


def problem_pointer(problem: str, *, list_keys: dict[str, str] | None = None,
                    known_keys: Iterable[str] = ()) -> str:
    """JSON Pointer for a free-text problem such as ``"event[3] (c1): bad colour"`` or
    ``"audio.rate must be ..."``. ``list_keys`` maps the label used in messages to the real key
    (``{"event": "events"}``)."""
    list_keys = list_keys or {}
    m = _LEAD.match(problem)
    if m:
        name = list_keys.get(m["name"], m["name"])
        ptr = f"/{escape(name)}/{m['idx']}"
        sub = _SUBPATH.match(m["rest"])  # "data.dimensions[2][1]: ..." -> /data/dimensions/2/1
        if sub:
            return ptr + pointer(_SUBPATH_TOKEN.findall(sub["p"]))
        field_ = _field_of(m["rest"])
        return ptr + ("/" + escape(field_) if field_ else "")
    known = set(known_keys)
    d = _DOTTED.match(problem)
    if d and d["key"].split(".")[0] in known:
        return pointer(d["key"].split("."))
    return ""


# "<member path>: message" (dotted keys and [index]) after the "name[i] (id):" lead
_SUBPATH = re.compile(r"^(?P<p>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[\d+\])*):\s")
_SUBPATH_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|(?<=\[)\d+(?=\])")

# Phrases older validators use, mapped to the member they are about (checked in order).
_FIELD_PHRASES = (
    (r"^unknown type\b", "type"), (r"^(?:missing string id|duplicate id)\b", "id"),
    (r"^missing path\b", "path"), (r"^file not found\b", "path"), (r"^audio file not found\b", "audio"),
    (r"^audio must be a path\b", "audio"), (r"^still duration\b", "duration"),
    (r"^sting needs a video\b", "video"), (r"^sting video not found\b", "video"),
    (r"^sting directory has no PNG\b", "video"), (r"^sting audio\b", "audio"),
    (r"^dip frames\b", "frames"), (r"^(?:between must be|unknown item id|items must be adjacent|more than one "
                                     r"transition)", "between"),
    (r"^seek to\b", "source_time"), (r"^replay end\b", "end"), (r"^step of\b", "frames"),
    (r"^(?:points needs|every point|\d+ points exceeds)", "points"), (r"^unresolved cue time\b", "at"),
    (r"^'at' must\b", "at"), (r"^missing ([A-Za-z_][A-Za-z0-9_]*)\b", None),
    (r"^([A-Za-z_][A-Za-z0-9_]*)=\S+ out of range", None), (r"^([A-Za-z_][A-Za-z0-9_]*) \S+ not in allowed", None),
)


def _field_of(rest: str) -> str | None:
    for pat, name in _FIELD_PHRASES:
        f = re.match(pat, rest)
        if f:
            return name or f.group(1)
    f = re.match(r"^'?([A-Za-z_][A-Za-z0-9_]*)'?\s+(?:must|is|has|needs|out of|not|unknown|missing)", rest)
    if f and f.group(1) not in ("not", "missing", "unknown", "duplicate", "still", "sting", "file", "audio"):
        return f.group(1)
    return None


def problems_to_issues(problems: Sequence[str], *, code: str, base: str = "", source: str,
                       list_keys: dict[str, str] | None = None, known_keys: Iterable[str] = (),
                       note: str = "") -> list[Issue]:
    """Wrap a legacy validator's problem strings as Issues (pointer = ``base`` + parsed location)."""
    out = []
    for p in problems:
        sub = problem_pointer(p, list_keys=list_keys, known_keys=known_keys)
        msg = p + (f" ({note}{sub or '/'})" if note else "")
        out.append(Issue(code=code, severity="error", path=base + ("" if note else sub), message=msg, source=source))
    return out


# ---------------------------------------------------------------------------------- catalogue
_CATALOGUE: dict | None = None


def catalogue() -> dict:
    """``{code: {description, severity, auto_fixable, source}}`` from ``issue_codes.json``."""
    global _CATALOGUE
    if _CATALOGUE is None:
        _CATALOGUE = json.loads(CODES_PATH.read_text(encoding="utf-8"))["codes"]
    return _CATALOGUE


__all__ = ["Issue", "make", "suggest", "as_issues", "to_dicts", "dedupe", "counts", "problems_to_issues",
           "problem_pointer", "catalogue", "SEVERITIES", "CODES_PATH"]
