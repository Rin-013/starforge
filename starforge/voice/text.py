# SPDX-License-Identifier: Apache-2.0
"""Script-side helpers: normalised units (English words / Chinese characters), scripted pauses, WER/CER
alignment and the expected duration of a line.

Normalisation is symmetric (script and ASR text go through the same function), so '43', 'forty-three' and
'Forty three' all compare equal, and 'N. B. A.' equals 'NBA'.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

PAUSE_ELLIPSIS = ("...", "…", "……")
PAUSE_DASH = ("—", "–", "--", "——")

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SPELL = {"centre": "center", "centres": "centers", "defence": "defense", "colour": "color", "colours": "colors",
          "favourite": "favorite", "metre": "meter", "metres": "meters", "organise": "organize",
          "organised": "organized", "realise": "realize", "realised": "realized", "theatre": "theater",
          "practise": "practice", "grey": "gray", "programme": "program", "analyse": "analyze",
          "okay": "ok", "o.k.": "ok", "alright": "all right", "mr": "mister", "mrs": "missus", "vs": "versus"}


def number_words(n: int) -> str:
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    if n < 1_000_000:
        return number_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + number_words(n % 1000))
    return " ".join(_ONES[int(d)] for d in str(n))


def is_cjk_char(c: str) -> bool:
    o = ord(c)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF


def is_cjk(text: str) -> bool:
    chars = [c for c in text if not c.isspace() and unicodedata.category(c)[0] in "LN"]
    return bool(chars) and sum(is_cjk_char(c) for c in chars) / len(chars) >= 0.3


def _letters_run(m: re.Match) -> str:
    return " " + re.sub(r"[^A-Za-z]", "", m.group(0)) + " "


def normalize_tokens(text: str) -> list[str]:
    """Comparable tokens: English words (lower case, no punctuation, numbers spelled out) or single CJK
    characters (plus any Latin words inside Chinese)."""
    t = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    t = re.sub(r"(?:\b[A-Za-z]\.\s?){2,}", _letters_run, t)          # N. B. A. -> NBA
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)                          # 1,000 -> 1000
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9']+|[㐀-䶿一-鿿豈-﫿]", t):
        if is_cjk_char(tok[0]):
            out.append(tok)
            continue
        w = tok.lower().strip("'").replace("'", "")
        if not w:
            continue
        if w.isdigit():
            out.extend(number_words(int(w)).split())
            continue
        m = re.fullmatch(r"(\d+)(st|nd|rd|th|s)", w)
        if m:
            out.extend(number_words(int(m.group(1))).split())
            continue
        out.extend(_SPELL.get(w, w).split())
    return out


@dataclass
class ScriptUnits:
    """A script line as normalised units plus where the script asks for a pause."""
    text: str
    tokens: list[str]
    pause_after: dict[int, str] = field(default_factory=dict)   # token index -> 'ellipsis' | 'dash'
    leading_pause: bool = False                                # line starts with '...'
    ends_with_dash: bool = False                               # an interrupted line ('Was that—')
    ends_with_ellipsis: bool = False
    cjk: bool = False

    @property
    def n_units(self) -> int:
        return len(self.tokens)


_MARK = re.compile(r"(\.\.\.+|…+|——|—|–|--|\s-\s)")


def script_units(text: str) -> ScriptUnits:
    """Split a script line into normalised tokens and record the token after which each '...' or dash falls."""
    su = ScriptUnits(text=text, tokens=[], cjk=is_cjk(text))
    stripped = text.strip().strip("\"'“”")
    for piece in _MARK.split(stripped):
        if piece is None or piece == "":
            continue
        if _MARK.fullmatch(piece):
            kind = "ellipsis" if piece.startswith(".") or piece.startswith("…") else "dash"
            if not su.tokens:
                if kind == "ellipsis":
                    su.leading_pause = True
            else:
                su.pause_after[len(su.tokens) - 1] = kind
            continue
        su.tokens.extend(normalize_tokens(piece))
    su.ends_with_dash = bool(re.search(r"(—|–|--)\s*[\"'”]?\s*$", stripped))
    su.ends_with_ellipsis = bool(re.search(r"(\.\.\.|…)\s*[\"'”]?\s*$", stripped))
    if su.tokens:
        # a pause mark at the very end is not an internal pause
        su.pause_after.pop(len(su.tokens) - 1, None)
    return su


# ----------------------------------------------------------------------------------- alignment
@dataclass
class Alignment:
    ref: list[str]
    hyp: list[str]
    ops: list[tuple[str, int | None, int | None]]    # ('ok'|'sub'|'del'|'ins', ref_i, hyp_j)

    @property
    def errors(self) -> int:
        return sum(1 for o in self.ops if o[0] != "ok")

    @property
    def wer(self) -> float:
        return self.errors / max(1, len(self.ref))

    def counts(self) -> dict:
        c = {"sub": 0, "del": 0, "ins": 0}
        for o in self.ops:
            if o[0] in c:
                c[o[0]] += 1
        return c

    def ref_to_hyp(self) -> dict[int, int]:
        """Script token index -> ASR token index, for matches and substitutions."""
        return {i: j for op, i, j in self.ops if op in ("ok", "sub") and i is not None and j is not None}

    def describe(self, limit: int = 8) -> list[str]:
        out = []
        for op, i, j in self.ops:
            if op == "sub":
                out.append(f"'{self.ref[i]}' heard as '{self.hyp[j]}'")
            elif op == "del":
                out.append(f"'{self.ref[i]}' missing")
            elif op == "ins":
                out.append(f"extra '{self.hyp[j]}'")
        return out[:limit]


def align(ref: list[str], hyp: list[str]) -> Alignment:
    """Levenshtein alignment with backtrace (substitution, deletion and insertion cost 1)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + c, d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops: list = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return Alignment(ref, hyp, ops)


# ------------------------------------------------------------------------------ expected length
def expected_duration_s(su: ScriptUnits, rate: float | None = None, pause_s: float = 0.4) -> float:
    """Expected spoken length: units / rate plus the scripted pauses. ``rate`` is words/s for English
    (default 3.0, a touch under Pocket's 3.4 and the Qwen clone's 3.6) or characters/s for Chinese
    (default 4.5; the bake-off measured 4.2-6.7)."""
    r = rate or (4.5 if su.cjk else 3.0)
    return su.n_units / r + pause_s * (len(su.pause_after) + (1 if su.leading_pause else 0))


def runaway_limit_s(expected_s: float, factor: float = 2.5, slack_s: float = 4.0) -> float:
    """A take longer than this is a runaway: max(2.5 x expected, expected + 4 s)."""
    return max(factor * expected_s, expected_s + slack_s)


def max_new_tokens_for(text: str, rate: float | None = None, frame_rate_hz: float = 12.5,
                       margin_s: float = 2.0) -> int:
    """Hard generation cap for Qwen3-TTS-12Hz (12.5 codec frames per second of audio): the runaway limit
    plus ``margin_s``, so a take that hits the cap is long enough to be flagged as a runaway rather than
    silently truncated mid-word into something that looks plausible."""
    su = script_units(text)
    cap = runaway_limit_s(expected_duration_s(su, rate)) + margin_s
    return int(cap * frame_rate_hz + 0.999)
