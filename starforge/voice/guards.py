# SPDX-License-Identifier: Apache-2.0
"""Take guards for any TTS engine (Pocket or Qwen).

``process_take`` runs, in this order:

1. raw-take checks: cut-off tail and onset, clipping, near-silence, runaway length;
2. trim leading/trailing silence to a natural 60-120 ms, BEFORE any loudness change;
3. 5-15 ms fades in and out;
4. ASR checks (local Whisper, offline): WER/CER against the script, first and last words present,
   untranscribed sound outside the word span, a quiet line-end word (> 10 dB under the line median);
5. stall detector: internal gaps over 0.6 s that are not at a scripted '...' or dash;
6. scripted pauses: a leading '...' always gets a pause (the models ignore it), an internal '...' gets one
   when the model left less than 0.25 s;
7. loudness normalisation of the trimmed take (gated BS.1770 = active speech), peak ceiling -1 dBFS.

A take is ``ok`` when it has no ``major`` flag. ``minor`` flags mean "listen to this"; ``info`` never
counts. The ASR is injected (``asr=callable(audio, sr, language) -> [{word, start, end}]``) so the checks
stay pure and testable; ``starforge.voice.asr.local_whisper`` is the production backend.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import audio as A
from .text import ScriptUnits, align, expected_duration_s, normalize_tokens, runaway_limit_s, script_units

MAJOR, MINOR, INFO = "major", "minor", "info"

AsrFn = Callable[[np.ndarray, int, str], Sequence[dict]]


@dataclass
class GuardConfig:
    # voice activity (the bake-off eval rule: within 40 dB of the loudest 10 ms frame and above -55 dBFS)
    floor_dbfs: float = -55.0
    rel_db: float = 40.0
    # trim + fades
    keep_head_s: float = 0.08
    keep_tail_s: float = 0.10
    fade_in_ms: float = 8.0
    fade_out_ms: float = 12.0
    # loudness (raw Pocket takes average about -21 LUFS)
    target_lufs: float = -21.0
    ceiling_dbfs: float = -1.0
    near_silent_lufs: float = -45.0
    # cut-off: last 40 ms near speech level with no trailing silence, or a loud first 10 ms
    cutoff_tail_ms: float = 40.0
    cutoff_near_db: float = 12.0
    cutoff_abs_dbfs: float = -30.0
    cutoff_min_trail_s: float = 0.02
    onset_abs_dbfs: float = -25.0
    # ASR
    max_wer: float = 0.15                 # above: major; any error at or below: minor
    cjk_edge_severity: str = "minor"      # Chinese first/last character: ASR cannot tell same-pinyin homophones
    edge_margin_s: float = 0.25           # sound this far outside the ASR word span is 'untranscribed'
    min_island_s: float = 0.06
    last_word_drop_db: float = 10.0
    # timing
    stall_s: float = 0.6
    max_scripted_pause_s: float = 1.6
    min_scripted_pause_s: float = 0.25
    ellipsis_pause_s: float = 0.45
    leading_pause_s: float = 0.45
    insert_pauses: bool = True
    rate: float | None = None             # words/s (English) or chars/s (Chinese); None = text.py defaults
    runaway_factor: float = 2.5
    runaway_slack_s: float = 4.0
    too_short_factor: float = 0.33
    # clipping
    clip_major_samples: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TakeReport:
    text: str
    ok: bool = True
    flags: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    edits: list[dict] = field(default_factory=list)
    asr: dict | None = None

    def flag(self, code: str, severity: str, message: str, **kw: Any) -> None:
        self.flags.append({"code": code, "severity": severity, "message": message, **kw})
        if severity == MAJOR:
            self.ok = False

    def codes(self, severity: str | None = None) -> list[str]:
        return [f["code"] for f in self.flags if severity is None or f["severity"] == severity]

    @property
    def n_major(self) -> int:
        return len(self.codes(MAJOR))

    @property
    def n_minor(self) -> int:
        return len(self.codes(MINOR))

    def to_dict(self) -> dict:
        return {"text": self.text, "ok": self.ok, "major": self.codes(MAJOR), "minor": self.codes(MINOR),
                "flags": self.flags, "metrics": self.metrics, "edits": self.edits, "asr": self.asr}


# ------------------------------------------------------------------------------------ helpers
def _r(v: float | None, n: int = 3) -> float | None:
    return None if v is None else round(float(v), n)


def _hyp_tokens(words: Sequence[dict]) -> list[tuple[str, float, float]]:
    """ASR words -> normalised tokens with times (a word that normalises to several tokens, e.g. '43', or a
    Chinese phrase chunk, spreads its time evenly over them)."""
    out: list[tuple[str, float, float]] = []
    for w in words:
        toks = normalize_tokens(str(w.get("word", "")))
        if not toks:
            continue
        s, e = float(w.get("start") or 0.0), float(w.get("end") or w.get("start") or 0.0)
        step = max(e - s, 0.0) / len(toks)
        for k, t in enumerate(toks):
            out.append((t, s + k * step, s + (k + 1) * step))
    return out


def _word_levels(x: np.ndarray, sr: int, toks: list[tuple[str, float, float]]) -> list[float]:
    """95th-percentile 10 ms frame level inside each token's time span."""
    lv = A.frame_db(x, sr)
    out = []
    for _, s, e in toks:
        a = max(0, int(s / A.FRAME_S))
        b = min(len(lv), max(a + 1, int(np.ceil(e / A.FRAME_S))))
        out.append(float(np.percentile(lv[a:b], 95)) if b > a else -200.0)
    return out


def _gap_after_hyp_index(gap: tuple[float, float], toks: list[tuple[str, float, float]]) -> int | None:
    """Index of the ASR token a silent gap follows (the last token starting before the gap's middle)."""
    mid = 0.5 * (gap[0] + gap[1])
    k = None
    for i, (_, s, _e) in enumerate(toks):
        if s < mid:
            k = i
    return k


# ------------------------------------------------------------------------------------- guards
def raw_checks(x: np.ndarray, sr: int, su: ScriptUnits, cfg: GuardConfig, rep: TakeReport) -> None:
    dur = len(x) / sr if sr else 0.0
    lv = A.frame_db(x, sr)
    voiced, thr = A.voiced_mask(lv, cfg.floor_dbfs, cfg.rel_db)
    span = A.speech_span(x, sr, cfg.floor_dbfs, cfg.rel_db)
    m = rep.metrics
    m.update(raw_duration_s=_r(dur), raw_peak_dbfs=_r(A.peak_dbfs(x), 2), raw_lufs=A.lufs(x, sr),
             clipped_samples=A.clipped_samples(x), voice_threshold_dbfs=_r(thr, 1))
    if span is None or m["raw_lufs"] is None or m["raw_lufs"] < cfg.near_silent_lufs:
        rep.flag("near_silent", MAJOR, f"no usable speech (integrated loudness {m['raw_lufs']} LUFS)")
        return
    lead, trail = span[0], dur - span[1]
    speech_db = float(np.median(lv[voiced])) if voiced.any() else -200.0
    # the QUIETEST 10 ms frame of the final 40 ms: an abrupt cut stays at speech level to the last sample,
    # while a natural word end that merely reaches the file end decays (L62's 'down?' -35 -> -78 dBFS)
    n_fr = max(1, int(round(cfg.cutoff_tail_ms / 1000 / A.FRAME_S)))
    tail_db = float(np.min(lv[-n_fr:])) if len(lv) else -200.0
    head_db = A.rms_db(x[: max(1, int(sr * 0.010))])
    m.update(lead_silence_s=_r(lead), trail_silence_s=_r(trail), speech_median_dbfs=_r(speech_db, 1),
             tail_dbfs=_r(tail_db, 1), head10ms_dbfs=_r(head_db, 1), speech_span_s=_r(span[1] - span[0]))
    # cut-off tail: the take ends at speech level with no trailing silence (an interrupted '—' line may)
    near = tail_db >= speech_db - cfg.cutoff_near_db or tail_db >= cfg.cutoff_abs_dbfs
    if near and trail < cfg.cutoff_min_trail_s:
        if su.ends_with_dash:
            rep.flag("cutoff_tail", INFO, "ends at speech level, but the script line ends in a dash (interruption)")
        else:
            rep.flag("cutoff_tail", MAJOR, f"the last {cfg.cutoff_tail_ms:.0f} ms stay at or above {tail_db:.1f} dBFS "
                     f"(speech median {speech_db:.1f}) with {trail * 1000:.0f} ms of trailing silence: cut off",
                     tail_dbfs=_r(tail_db, 1))
    if head_db >= cfg.onset_abs_dbfs and lead < 0.01:
        rep.flag("cutoff_onset", MAJOR, f"the first 10 ms are at {head_db:.1f} dBFS with no lead-in: the "
                 "take starts mid-sound")
    # clipping (irreversible: normalisation cannot repair it)
    c = m["clipped_samples"]
    if c >= cfg.clip_major_samples:
        rep.flag("clipping", MAJOR, f"{c} clipped samples (|x| >= {A.CLIP_LEVEL})", samples=c)
    elif c:
        rep.flag("clipping", MINOR, f"{c} clipped sample(s)", samples=c)
    # runaway / too short, on the voiced span
    exp = expected_duration_s(su, cfg.rate)
    lim = runaway_limit_s(exp, cfg.runaway_factor, cfg.runaway_slack_s)
    spoken = span[1] - span[0]
    m.update(expected_s=_r(exp), runaway_limit_s=_r(lim))
    if spoken > lim:
        rep.flag("runaway", MAJOR, f"speech runs {spoken:.1f} s against an expected {exp:.1f} s (limit "
                 f"{lim:.1f} s): the model did not stop", spoken_s=_r(spoken))
    elif su.n_units >= 2 and spoken < cfg.too_short_factor * exp:
        rep.flag("too_short", MAJOR, f"speech is only {spoken:.2f} s against an expected {exp:.1f} s",
                 spoken_s=_r(spoken))


def asr_checks(x: np.ndarray, sr: int, su: ScriptUnits, words: Sequence[dict], cfg: GuardConfig,
               rep: TakeReport) -> list[tuple[str, float, float]]:
    toks = _hyp_tokens(words)
    hyp = [t for t, _, _ in toks]
    al = align(su.tokens, hyp)
    unit = "cer" if su.cjk else "wer"
    rep.asr = {"heard": " ".join(str(w.get("word", "")).strip() for w in words).strip(),
               "script_tokens": su.tokens, "heard_tokens": hyp, unit: round(al.wer, 3), **al.counts(),
               "errors": al.describe()}
    rep.metrics[unit] = round(al.wer, 3)
    if not hyp:
        rep.flag("asr_empty", MAJOR, "the ASR heard nothing")
        return toks
    if al.errors:
        sev = MAJOR if al.wer > cfg.max_wer else MINOR
        rep.flag("asr_mismatch", sev, f"{unit.upper()} {al.wer:.2f}: " + "; ".join(al.describe()), **{unit: round(al.wer, 3)})
    if su.tokens:
        edge = cfg.cjk_edge_severity if su.cjk else MAJOR
        if hyp[0] != su.tokens[0]:
            rep.flag("first_word", edge, f"first word heard '{hyp[0]}', script '{su.tokens[0]}'")
        if hyp[-1] != su.tokens[-1]:
            rep.flag("last_word", edge, f"last word heard '{hyp[-1]}', script '{su.tokens[-1]}'")
    # sound islands outside the ASR word span (a fragment Whisper ignored, or a leaked reference word)
    lv = A.frame_db(x, sr)
    v, _ = A.voiced_mask(lv, cfg.floor_dbfs, cfg.rel_db)
    w0, w1 = toks[0][1], toks[-1][2]
    for a, b in A.runs_of(v, True):
        s, e = a * A.FRAME_S, b * A.FRAME_S
        if e - s < cfg.min_island_s:
            continue
        if e < w0 - cfg.edge_margin_s or s > w1 + cfg.edge_margin_s:
            rep.flag("untranscribed_sound", MINOR, f"sound at {s:.2f}-{e:.2f} s lies outside the heard words "
                     f"({w0:.2f}-{w1:.2f} s)", at=[_r(s), _r(e)])
    # quiet line-end word (a swallowed 'me'); other deep word dips are 'listen to this'
    if len(toks) >= 3 and not su.cjk:
        lev = _word_levels(x, sr, toks)
        med = float(np.median(lev))
        rep.metrics["word_level_median_dbfs"] = _r(med, 1)
        rep.metrics["last_word_level_dbfs"] = _r(lev[-1], 1)
        if lev[-1] < med - cfg.last_word_drop_db:
            rep.flag("last_word_quiet", MAJOR, f"last word '{toks[-1][0]}' is {med - lev[-1]:.1f} dB under the "
                     "line median", drop_db=_r(med - lev[-1], 1))
        dips = [(toks[i][0], round(med - l, 1)) for i, l in enumerate(lev[:-1]) if l < med - cfg.last_word_drop_db]
        if dips:
            rep.flag("word_dip", MINOR, "words more than 10 dB under the line median: " +
                     ", ".join(f"'{w}' -{d} dB" for w, d in dips), words=dips)
    return toks


def timing_checks(x: np.ndarray, sr: int, su: ScriptUnits, toks: list[tuple[str, float, float]] | None,
                  cfg: GuardConfig, rep: TakeReport) -> list[dict]:
    """Stalls and scripted pauses. Returns the pauses to insert: [{at_s, dur_s, why}]."""
    gaps = A.internal_gaps(x, sr, min_gap_s=0.05, floor_dbfs=cfg.floor_dbfs, rel_db=cfg.rel_db)
    long_gaps = [g for g in gaps if g[1] - g[0] > cfg.stall_s]
    rep.metrics["internal_gaps_s"] = [[_r(a), _r(b)] for a, b in gaps if b - a >= 0.25]
    inserts: list[dict] = []
    if toks:
        hyp = [t for t, _, _ in toks]
        al = align(su.tokens, hyp)
        r2h = al.ref_to_hyp()
        # the heard boundary of each scripted pause: from the end of its word to the start of the next
        bounds = {r: (toks[r2h[r]][2], toks[r2h[r] + 1][1] if r2h[r] + 1 < len(toks) else toks[r2h[r]][2])
                  for r in su.pause_after if r in r2h}
        tol = 0.25                                   # Whisper word times are good to about +-0.1-0.2 s
        for g in long_gaps:
            k = _gap_after_hyp_index(g, toks)
            r = next((r for r, (b0, b1) in bounds.items() if b0 - tol <= g[1] and b1 + tol >= g[0]), None)
            L = g[1] - g[0]
            if r is not None:
                if L > cfg.max_scripted_pause_s:
                    rep.flag("long_scripted_pause", MINOR, f"{L:.2f} s pause at the scripted "
                             f"{su.pause_after[r]} after '{su.tokens[r]}'", at=[_r(g[0]), _r(g[1])])
            else:
                after = f"after '{hyp[k]}'" if k is not None else "before the first word"
                rep.flag("stall", MAJOR, f"{L:.2f} s of silence {after} where the script has no '...' or dash",
                         at=[_r(g[0]), _r(g[1])])
        # scripted '...' the model ignored
        for r, kind in sorted(su.pause_after.items()):
            if kind != "ellipsis":
                continue
            k = r2h.get(r)
            if k is None or k + 1 >= len(toks):
                rep.flag("scripted_pause_unverified", MINOR, f"cannot place the '...' after '{su.tokens[r]}' "
                         "(word not heard)")
                continue
            t0, t1 = toks[k][2] - 0.15, toks[k + 1][1] + 0.15
            have = max([min(b, t1) - max(a, t0) for a, b in gaps if b > t0 and a < t1] or [0.0])
            if have < cfg.min_scripted_pause_s:
                inserts.append({"at_s": A.quietest_point(x, sr, max(0.0, t0 + 0.1), t1 - 0.1),
                                "dur_s": round(cfg.ellipsis_pause_s - max(have, 0.0), 3),
                                "why": f"scripted '...' after '{su.tokens[r]}' had {have:.2f} s"})
    else:
        allowed = len(su.pause_after)
        if len(long_gaps) > allowed:
            rep.flag("stall", MAJOR, f"{len(long_gaps)} internal gap(s) over {cfg.stall_s} s but the script has "
                     f"{allowed} '...'/dash pause(s) (no ASR: positions unchecked)",
                     at=[[_r(a), _r(b)] for a, b in long_gaps])
        elif long_gaps:
            rep.flag("stall_unverified", MINOR, "long gap(s) may be the scripted pauses; no ASR to place them")
    if su.leading_pause:
        inserts.append({"at_s": 0.0, "dur_s": cfg.leading_pause_s, "why": "scripted leading '...'"})
    return inserts


# ----------------------------------------------------------------------------------- entry points
def process_take(x: np.ndarray, sr: int, text: str, cfg: GuardConfig | None = None, *,
                 asr: AsrFn | None = None, words: Sequence[dict] | None = None,
                 language: str | None = None) -> tuple[np.ndarray, TakeReport]:
    """Run every guard and return (processed audio, report). ``words`` (relative to the TRIMMED take) may be
    given instead of ``asr``; with neither, the ASR checks are skipped and flagged ``asr_skipped``."""
    cfg = cfg or GuardConfig()
    x = np.asarray(x, dtype=np.float32)
    su = script_units(text)
    rep = TakeReport(text=text)
    rep.metrics["guard_config"] = cfg.to_dict()
    raw_checks(x, sr, su, cfg, rep)
    if "near_silent" in rep.codes(MAJOR):
        return x.copy(), rep
    # 1. trim BEFORE loudness, 2. fades
    y, tinfo = A.trim_to_speech(x, sr, cfg.keep_head_s, cfg.keep_tail_s, cfg.floor_dbfs, cfg.rel_db)
    rep.edits.append({"op": "trim", **tinfo})
    y = A.apply_fades(y, sr, cfg.fade_in_ms, cfg.fade_out_ms)
    rep.edits.append({"op": "fade", "in_ms": cfg.fade_in_ms, "out_ms": cfg.fade_out_ms})
    # 3. ASR on the trimmed take (timestamps are relative to it)
    toks = None
    if words is None and asr is not None:
        words = list(asr(y, sr, language or ("zh" if su.cjk else "en")))
    if words is not None:
        toks = asr_checks(y, sr, su, words, cfg, rep)
    else:
        rep.flag("asr_skipped", INFO, "no ASR: word, first/last-word and line-end checks were skipped")
    # 4. stalls + scripted pauses
    inserts = timing_checks(y, sr, su, toks, cfg, rep)
    if cfg.insert_pauses and inserts:
        for ins in sorted(inserts, key=lambda d: -d["at_s"]):      # back to front keeps earlier times valid
            y = A.insert_silence(y, sr, ins["at_s"], ins["dur_s"])
            rep.edits.append({"op": "insert_pause", "at_s": _r(ins["at_s"]), "dur_s": _r(ins["dur_s"]),
                              "why": ins["why"]})
            rep.flag("pause_inserted", INFO, f"inserted {ins['dur_s']:.2f} s at {ins['at_s']:.2f} s ({ins['why']})")
    elif inserts:
        for ins in inserts:
            rep.flag("scripted_pause_missing", MINOR, ins["why"])
    # 5. loudness on the trimmed take
    y, linfo = A.normalize_loudness(y, sr, cfg.target_lufs, cfg.ceiling_dbfs)
    rep.edits.append({"op": "loudness", **linfo})
    if linfo["peak_limited"] and linfo["lufs_after"] is not None and linfo["lufs_after"] < cfg.target_lufs - 2:
        rep.flag("loudness_short", MINOR, f"peak ceiling held the take at {linfo['lufs_after']} LUFS "
                 f"(target {cfg.target_lufs})")
    rep.metrics.update(out_duration_s=_r(len(y) / sr), out_lufs=linfo["lufs_after"],
                       out_peak_dbfs=_r(A.peak_dbfs(y), 2))
    return y, rep


def check_take(x: np.ndarray, sr: int, text: str, cfg: GuardConfig | None = None, **kw) -> TakeReport:
    """Report only (the processed audio is discarded). Nothing is repaired, so a scripted '...' the take left
    out is flagged ``scripted_pause_missing`` (minor) instead of being silently inserted into discarded audio"""
    from dataclasses import replace
    return process_take(x, sr, text, replace(cfg or GuardConfig(), insert_pauses=False), **kw)[1]
