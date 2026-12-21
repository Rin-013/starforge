"""Deterministic replay timeline.

Two clocks:
  * presentation time ``t``: the output clock. It only moves forward.
  * source time ``s``: the clip's media clock. It is moved by seek / replay / step / pause.

A pause holds the source frame while dialogue, studio animation and telestration continue.
A seek changes the source clock, never the output clock. All times are exact ``Fraction``s
internally, so 0.25x replays map to source frames without float drift.

Events are declarative data (never code), validated up front, and ordered deterministically by
``(at, list index)``. Times referencing dialogue cues must be resolved first (see ``cues.py``).
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Sequence

SCHEMA_VERSION = 1

PLAYBACK = {"seek", "pause", "play", "replay", "step", "speed"}
DRAWING = {"circle", "arrow", "trajectory", "freehand", "cross", "highlight", "label"}
CONTROL = {"clear", "erase"}
GRAPHIC = {"lower_third", "score_card", "rankings", "title_card", "hide_graphic", "reframe"}
STUDIO = {"gesture", "camera", "look"}  # passed through to the studio/presenter timeline
ALL_TYPES = PLAYBACK | DRAWING | CONTROL | GRAPHIC | STUDIO

DEFAULT_SPEEDS = (Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2))
END_STATES = {"paused", "play", "loop"}
LABEL_ALIGN = {"left", "center", "right"}   # label 'position' x = the plate's left edge / centre / right edge
MAX_EVENTS = 5000
MAX_POINTS = 2000          # per freehand / trajectory stroke
MAX_TOTAL_POINTS = 50000   # per program
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
THEME_KEY = re.compile(r"^[a-z][a-z0-9_]*$")   # a broadcast theme colour name, e.g. 'gold'
MAX_SCORE_DIMENSIONS = 10  # rows that fit a 1080p score card
MAX_RANKING_ROWS = 12      # rows that fit a 1080p rankings table
MAX_GRAPHIC_TEXT = 120     # characters per graphic text field
EPS = Fraction(1, 1_000_000)


class ValidationError(ValueError):
    """Raised with every problem found, not just the first."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def F(x) -> Fraction:
    """Exact Fraction from a JSON number (uses the decimal repr, so 14.32 -> 1432/100)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"not a number: {x!r}")
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError(f"non-finite number: {x!r}")
    return Fraction(repr(x)) if isinstance(x, float) else Fraction(x)


# ----------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------
def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _point(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_finite(c) and 0 <= c <= 1 for c in v)


def _text(e: dict, key: str, where: str, problems: list[str], *, required: bool = False, prefix: str = "") -> None:
    """Optional (or required) non-empty string field of at most MAX_GRAPHIC_TEXT characters."""
    v = e.get(key)
    if v is None:
        if required:
            problems.append(f"{where}: {prefix}{key}: missing (a string of 1..{MAX_GRAPHIC_TEXT} characters)")
        return
    if not isinstance(v, str) or not v.strip() or len(v) > MAX_GRAPHIC_TEXT:
        problems.append(f"{where}: {prefix}{key}: must be a string of 1..{MAX_GRAPHIC_TEXT} characters, got {v!r}")


def _colour_ok(c) -> bool:
    return isinstance(c, str) and bool(HEX.match(c) or THEME_KEY.match(c))


def _score_card_problems(data, where: str) -> list[str]:
    """Problems in a score_card ``data`` payload (fields documented in starforge.broadcast.graphics)."""
    out: list[str] = []
    if not isinstance(data, dict):
        return [f"{where}: data: must be an object with 'dimensions' (list of [label, value]), got "
                f"{type(data).__name__}"]
    scale = data.get("scale_max", 10)
    if not _finite(scale) or scale <= 0:
        out.append(f"{where}: data.scale_max: must be a number > 0 (default 10), got {scale!r}")
        scale = None
    dims = data.get("dimensions")
    if not isinstance(dims, list) or not dims:
        out.append(f"{where}: data.dimensions: must be a non-empty list of [label, value] pairs")
    else:
        if len(dims) > MAX_SCORE_DIMENSIONS:
            out.append(f"{where}: data.dimensions: {len(dims)} rows exceeds {MAX_SCORE_DIMENSIONS} (the card would "
                       "not fit the frame); split it into two cards")
        for k, row in enumerate(dims):
            if not (isinstance(row, (list, tuple)) and len(row) == 2):
                out.append(f"{where}: data.dimensions[{k}]: must be a [label, value] pair, got {row!r}")
                continue
            label, val = row
            if not isinstance(label, str) or not label.strip() or len(label) > MAX_GRAPHIC_TEXT:
                out.append(f"{where}: data.dimensions[{k}][0]: label must be a string of 1..{MAX_GRAPHIC_TEXT} "
                           f"characters, got {label!r}")
            if val is not None and (not _finite(val) or val < 0 or (scale is not None and val > scale)):
                hi = "data.scale_max" if scale is None else f"{scale:g} (data.scale_max)"
                out.append(f"{where}: data.dimensions[{k}][1]: value must be null (not scored) or a number in "
                           f"0..{hi}, got {val!r}")
    tmax = data.get("total_max")
    if tmax is not None and (not _finite(tmax) or tmax <= 0):
        out.append(f"{where}: data.total_max: must be a number > 0, got {tmax!r}")
    total = data.get("total")
    if total is not None and (not _finite(total) or total < 0 or (_finite(tmax) and tmax > 0 and total > tmax)):
        out.append(f"{where}: data.total: must be null or a number in 0..total_max, got {total!r}")
    for key in ("title", "subtitle", "total_label", "verdict"):
        v = data.get(key)
        if v is not None and not isinstance(v, str):
            out.append(f"{where}: data.{key}: must be a string, got {type(v).__name__}")
    th = data.get("bar_thresholds")
    if th is not None:
        if not isinstance(th, list):
            out.append(f"{where}: data.bar_thresholds: must be a list of {{max, colour}} objects")
        else:
            for k, t in enumerate(th):
                col = t.get("colour", t.get("color")) if isinstance(t, dict) else None
                if not (isinstance(t, dict) and _finite(t.get("max")) and _colour_ok(col)):
                    out.append(f"{where}: data.bar_thresholds[{k}]: must be {{\"max\": number, \"colour\": theme "
                               f"key or #RRGGBB}}, got {t!r}")
    for key in ("bar_colour", "bar_color"):
        if key in data and not _colour_ok(data[key]):
            out.append(f"{where}: data.{key}: must be a theme colour key (e.g. 'gold') or #RRGGBB, got {data[key]!r}")
    return out


def _rankings_problems(e: dict, where: str) -> list[str]:
    out: list[str] = []
    _text(e, "title", where, out)
    rows = e.get("rows")
    if not isinstance(rows, list) or not rows:
        return out + [f"{where}: rows: must be a non-empty list of {{rank, title, score, total_max}} objects"]
    if len(rows) > MAX_RANKING_ROWS:
        out.append(f"{where}: rows: {len(rows)} rows exceeds {MAX_RANKING_ROWS} (the table would not fit the frame)")
    for k, r in enumerate(rows):
        if not isinstance(r, dict):
            out.append(f"{where}: rows[{k}]: must be an object {{rank, title, score, total_max}}, got {r!r}")
            continue
        _text(r, "title", where, out, required=True, prefix=f"rows[{k}].")
        rank = r.get("rank")
        if rank is not None and not ((isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1)
                                     or (isinstance(rank, str) and 0 < len(rank) <= 4)):
            out.append(f"{where}: rows[{k}].rank: must be an integer >= 1 or a short label like 'T3', got {rank!r}")
        score, tmax = r.get("score"), r.get("total_max")
        if tmax is not None and (not _finite(tmax) or tmax <= 0):
            out.append(f"{where}: rows[{k}].total_max: must be a number > 0 (default 50), got {tmax!r}")
        if score is not None and (not _finite(score) or score < 0):
            out.append(f"{where}: rows[{k}].score: must be null or a number >= 0, got {score!r}")
    return out


def _studio_problems(e: dict, typ: str, where: str) -> list[str]:
    """STUDIO pass-through cues: the fields the presenter studio needs (names are checked by the scene validator)."""
    out: list[str] = []

    def name(*keys, what):
        vals = [e.get(k) for k in keys if e.get(k) is not None]
        if not vals:
            out.append(f"{where}: {keys[0]}: missing {what} (" + " or ".join(repr(k) for k in keys) + ")")
        elif not all(isinstance(v, str) and v for v in vals):
            out.append(f"{where}: {keys[0]}: {what} must be a non-empty string, got {vals[0]!r}")

    if typ == "gesture":
        name("presenter", "actor", what="presenter id")
        name("gesture", what="gesture id")
    elif typ == "look":
        name("presenter", "actor", what="presenter id")
        name("target", what="look target")
    elif typ == "camera":
        name("shot", "camera", what="camera shot or camera id")
    if "hold" in e and (not _finite(e["hold"]) or e["hold"] < 0):
        out.append(f"{where}: hold must be a number of seconds >= 0")
    return out


def validate_events(events: Sequence[dict], *, clip_duration: float | None = None,
                    speeds: Iterable = DEFAULT_SPEEDS) -> list[dict]:
    """Validate a raw event list. Returns normalized copies with Fraction ``at`` and ``order``.

    Rejects: unknown types, duplicate ids, non-finite / negative times, unresolved cues,
    out-of-range seeks/replays, disallowed speeds, bad coordinates or colours, oversized strokes,
    malformed graphic payloads (score_card ``data``, rankings ``rows``, lower_third / title_card
    text) and studio cues without their presenter / gesture / target / shot.
    """
    problems: list[str] = []
    if not isinstance(events, (list, tuple)):
        raise ValidationError(["events must be a list"])
    if len(events) > MAX_EVENTS:
        problems.append(f"too many events ({len(events)} > {MAX_EVENTS})")
    speeds = {F(s) for s in speeds}
    dur = F(clip_duration) if clip_duration is not None else None
    seen: set[str] = set()
    total_points = 0
    out: list[dict] = []
    for i, raw in enumerate(events):
        where = f"event[{i}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: not an object")
            continue
        e = dict(raw)
        eid = e.get("id")
        where = f"event[{i}] ({eid})"
        typ = e.get("type")
        if not isinstance(eid, str) or not eid:
            problems.append(f"{where}: missing string id")
        elif eid in seen:
            problems.append(f"{where}: duplicate id")
        else:
            seen.add(eid)
        if typ not in ALL_TYPES:
            problems.append(f"{where}: unknown type {typ!r}")
            continue
        at = e.get("at")
        if isinstance(at, dict):
            problems.append(f"{where}: unresolved cue time {at}; run cues.resolve_cues first")
            continue
        if not _finite(at) or at < 0:
            problems.append(f"{where}: 'at' must be a finite number >= 0")
            continue
        e["at"] = F(at)
        e["order"] = i

        def need_num(key, lo=None, hi=None, default=None, integer=False):
            v = e.get(key, default)
            if v is None:
                problems.append(f"{where}: missing {key}")
                return None
            if not _finite(v) or (integer and int(v) != v):
                problems.append(f"{where}: {key} must be a finite {'integer' if integer else 'number'}")
                return None
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                problems.append(f"{where}: {key}={v} out of range [{lo}, {hi}]")
                return None
            return v

        if typ == "seek":
            s = need_num("source_time", 0, None)
            if s is not None and dur is not None and F(s) > dur:
                problems.append(f"{where}: seek to {s}s beyond clip duration {float(dur):.3f}s")
        elif typ in ("play", "speed"):
            sp = e.get("speed", 1 if typ == "play" else None)
            if not _finite(sp) or F(sp) not in speeds:
                problems.append(f"{where}: speed {sp!r} not in allowed {sorted(float(s) for s in speeds)}")
        elif typ == "replay":
            a = need_num("start", 0)
            b = need_num("end", 0)
            if a is not None and b is not None:
                if b <= a:
                    problems.append(f"{where}: replay end must be after start")
                if dur is not None and F(b) > dur:
                    problems.append(f"{where}: replay end {b}s beyond clip duration {float(dur):.3f}s")
            sp = e.get("speed", 1)
            if not _finite(sp) or F(sp) not in speeds:
                problems.append(f"{where}: speed {sp!r} not in allowed {sorted(float(s) for s in speeds)}")
            if e.get("end_state", "paused") not in END_STATES:
                problems.append(f"{where}: end_state must be one of {sorted(END_STATES)}")
        elif typ == "step":
            n = need_num("frames", -1000, 1000, integer=True)
            if n == 0:
                problems.append(f"{where}: step of 0 frames")
        elif typ in DRAWING:
            col = e.get("color", "#FACC15")
            if not isinstance(col, str) or not HEX.match(col):
                problems.append(f"{where}: color must be #RRGGBB")
            need_num("draw_duration", 0, 30, default=0.5)
            need_num("width", 1, 64, default=6)
            if "duration" in e:
                need_num("duration", 0, 3600)
            if not isinstance(e.get("layer", "analysis"), str):
                problems.append(f"{where}: layer must be a string")
            if typ == "circle":
                if not _point(e.get("center")):
                    problems.append(f"{where}: center must be [x, y] in 0..1")
                r = e.get("radius")
                rs = [r, r] if _finite(r) else r
                if not (isinstance(rs, (list, tuple)) and len(rs) == 2 and all(_finite(v) and 0 < v <= 1 for v in rs)):
                    problems.append(f"{where}: radius must be a number or [rx, ry] in (0, 1]")
            elif typ == "arrow":
                for k in ("from", "to"):
                    if not _point(e.get(k)):
                        problems.append(f"{where}: {k} must be [x, y] in 0..1")
                if "via" in e and not _point(e["via"]):
                    problems.append(f"{where}: via must be [x, y] in 0..1")
            elif typ in ("trajectory", "freehand"):
                pts = e.get("points")
                if not isinstance(pts, (list, tuple)) or len(pts) < 2:
                    problems.append(f"{where}: points needs at least 2 [x, y] pairs")
                else:
                    if len(pts) > MAX_POINTS:
                        problems.append(f"{where}: {len(pts)} points exceeds {MAX_POINTS}")
                    total_points += len(pts)
                    if not all(_point(p) for p in pts):
                        problems.append(f"{where}: every point must be [x, y] in 0..1")
            elif typ == "cross":
                if not _point(e.get("center")):
                    problems.append(f"{where}: center must be [x, y] in 0..1")
                need_num("size", 0.005, 0.5, default=0.04)
            elif typ == "highlight":
                rect = e.get("rect")
                if not (isinstance(rect, (list, tuple)) and len(rect) == 4 and all(_finite(v) for v in rect)
                        and 0 <= rect[0] < 1 and 0 <= rect[1] < 1 and rect[2] > 0 and rect[3] > 0
                        and rect[0] + rect[2] <= 1 + 1e-9 and rect[1] + rect[3] <= 1 + 1e-9):
                    problems.append(f"{where}: rect must be [x, y, w, h] inside 0..1")
            elif typ == "label":
                if not _point(e.get("position")):
                    problems.append(f"{where}: position must be [x, y] in 0..1")
                txt = e.get("text")
                if not isinstance(txt, str) or not txt.strip() or len(txt) > 80:
                    problems.append(f"{where}: text must be 1..80 characters")
                if e.get("align", "left") not in LABEL_ALIGN:
                    problems.append(f"{where}: align must be one of {sorted(LABEL_ALIGN)} (which edge of the label "
                                    "'position' x names)")
                need_num("size", 8, 200, default=30)
        elif typ == "clear":
            if "layer" in e and not isinstance(e["layer"], str):
                problems.append(f"{where}: layer must be a string")
            need_num("fade", 0, 5, default=0.15)
        elif typ == "erase":
            tgt = e.get("target")
            if not (isinstance(tgt, str) or (isinstance(tgt, list) and all(isinstance(x, str) for x in tgt))):
                problems.append(f"{where}: target must be an id or list of ids")
        elif typ in ("lower_third", "score_card", "rankings", "title_card"):
            need_num("duration", 0.1, 600)
            if typ == "score_card":
                problems.extend(_score_card_problems(e.get("data"), where))
            elif typ == "rankings":
                problems.extend(_rankings_problems(e, where))
            elif typ == "lower_third":
                if e.get("presenter") is None and e.get("name") is None:
                    problems.append(f"{where}: presenter: missing; a lower_third needs 'presenter' (presenter id, "
                                    "name and role come from the profile) or an explicit 'name'")
                for key in ("presenter", "name", "role", "tag"):
                    _text(e, key, where, problems)
            else:
                _text(e, "title", where, problems, required=True)
                _text(e, "subtitle", where, problems)
        elif typ in STUDIO:
            problems.extend(_studio_problems(e, typ, where))
        elif typ == "hide_graphic":
            if not isinstance(e.get("target"), str):
                problems.append(f"{where}: target must be a graphic event id")
        elif typ == "reframe":
            rect = e.get("crop")
            if not (isinstance(rect, (list, tuple)) and len(rect) == 4 and all(_finite(v) for v in rect)
                    and rect[2] > 0 and rect[3] > 0 and rect[0] >= 0 and rect[1] >= 0
                    and rect[0] + rect[2] <= 1 + 1e-9 and rect[1] + rect[3] <= 1 + 1e-9):
                problems.append(f"{where}: crop must be [x, y, w, h] inside 0..1")
            need_num("transition", 0, 10, default=0.6)
        out.append(e)
    if total_points > MAX_TOTAL_POINTS:
        problems.append(f"too many stroke points in total ({total_points} > {MAX_TOTAL_POINTS})")
    # erase / hide targets must exist
    ids = {e["id"] for e in out if isinstance(e.get("id"), str)}
    for e in out:
        if e["type"] in ("erase", "hide_graphic"):
            targets = e["target"] if isinstance(e["target"], list) else [e["target"]]
            for tg in targets:
                if tg not in ids:
                    problems.append(f"event ({e['id']}): target {tg!r} does not exist")
    if problems:
        raise ValidationError(problems)
    out.sort(key=lambda e: (e["at"], e["order"]))
    return out


# ----------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PlaybackState:
    source_time: Fraction       # exact media time to display
    frame_index: int            # index into the clip's frame table
    status: str                 # 'live' | 'replay' | 'paused' | 'ended'
    rate: Fraction              # current playback rate (0 when paused)


@dataclass
class _Clock:
    mode: str = "playing"
    rate: Fraction = Fraction(1)
    anchor_t: Fraction = Fraction(0)
    anchor_s: Fraction = Fraction(0)
    replay: tuple | None = None  # (start, end, speed, end_state)


class Timeline:
    """Evaluates a validated event list at any presentation time (pure, deterministic)."""

    def __init__(self, events: Sequence[dict], frame_times: Sequence[Fraction], duration: Fraction,
                 *, start_source: Fraction = Fraction(0), autoplay: bool = True):
        if not frame_times:
            raise ValueError("clip has no frames")
        self.events = list(events)
        self.frame_times = [F(x) for x in frame_times]
        self.duration = F(duration)
        self.start_source = self.snap(F(start_source))
        self.autoplay = autoplay
        self._playback = [e for e in self.events if e["type"] in PLAYBACK]
        self._draw = [e for e in self.events if e["type"] in DRAWING]
        self._clears = [e for e in self.events if e["type"] in CONTROL]
        self._graphics = [e for e in self.events if e["type"] in GRAPHIC]
        self.studio_cues = [e for e in self.events if e["type"] in STUDIO]

    # -- frames ----------------------------------------------------------------------------
    def frame_at(self, s: Fraction) -> int:
        """Index of the frame displayed at source time s (largest pts <= s)."""
        i = bisect.bisect_right(self.frame_times, s) - 1
        return max(0, min(i, len(self.frame_times) - 1))

    def snap(self, s: Fraction) -> Fraction:
        """``s`` moved onto a frame's pts when it is within EPS (1 us) of it. Source times are written to JSON
        with 6 decimals, so a frame time such as 1132/30 = 37.7333.. is stored as 37.733333, a hair before
        the frame; without the snap a seek to it showed frame 1131."""
        i = bisect.bisect_left(self.frame_times, s - EPS)
        if i < len(self.frame_times) and abs(self.frame_times[i] - s) <= EPS:
            return self.frame_times[i]
        return s

    def _last_time(self) -> Fraction:
        return self.frame_times[-1]

    # -- clock -------------------------------------------------------------------------------
    def _source_now(self, c: _Clock, t: Fraction) -> tuple[Fraction, str, Fraction]:
        if c.mode == "paused":
            return c.anchor_s, "paused", Fraction(0)
        s = c.anchor_s + (t - c.anchor_t) * c.rate
        if c.replay is not None:
            start, end, speed, end_state = c.replay
            if s >= end:
                if end_state == "loop":
                    span = end - start
                    s = start + (s - start) % span
                    return s, "replay", c.rate
                t_end = c.anchor_t + (end - c.anchor_s) / c.rate
                if end_state == "paused":
                    return end - EPS, "paused", Fraction(0)
                # 'play': continue at 1x from the end of the range
                s = end + (t - t_end)
                return self._clamp_end(s, "live")
            return s, "replay", c.rate
        return self._clamp_end(s, "live" if c.rate == 1 else "replay", c.rate)

    def _clamp_end(self, s, status, rate=Fraction(1)):
        if s >= self.duration:
            return self.duration - EPS, "ended", Fraction(0)
        return max(Fraction(0), s), status, rate if status != "ended" else Fraction(0)

    def playback(self, t) -> PlaybackState:
        t = F(t)
        c = _Clock(mode="playing" if self.autoplay else "paused", anchor_s=self.start_source)
        for e in self._playback:
            at = e["at"]
            if at > t:
                break
            s_now, status_now, _ = self._source_now(c, at)
            typ = e["type"]
            if typ == "seek":
                c.anchor_s, c.anchor_t, c.replay = self.snap(F(e["source_time"])), at, None
                if c.mode == "playing" and c.rate != 1:
                    c.rate = Fraction(1)
            elif typ == "pause":
                c.mode, c.anchor_s, c.anchor_t, c.replay = "paused", s_now, at, None
            elif typ == "play":
                c.mode, c.rate, c.anchor_s, c.anchor_t, c.replay = "playing", F(e.get("speed", 1)), s_now, at, None
            elif typ == "speed":
                if c.mode == "playing":
                    c.anchor_s, c.anchor_t, c.rate = s_now, at, F(e["speed"])
                    if c.replay:
                        c.replay = (c.replay[0], c.replay[1], c.rate, c.replay[3])
            elif typ == "replay":
                sp = F(e.get("speed", 1))
                c.mode, c.rate, c.anchor_s, c.anchor_t = "playing", sp, self.snap(F(e["start"])), at
                c.replay = (F(e["start"]), F(e["end"]), sp, e.get("end_state", "paused"))
            elif typ == "step":
                idx = self.frame_at(s_now) + int(e["frames"])
                idx = max(0, min(idx, len(self.frame_times) - 1))
                c.mode, c.anchor_s, c.anchor_t, c.replay = "paused", self.frame_times[idx], at, None
        s, status, rate = self._source_now(c, t)
        return PlaybackState(s, self.frame_at(s), status, rate)

    # -- annotations -------------------------------------------------------------------------
    def drawings(self, t) -> list[tuple[dict, float, float]]:
        """Visible drawings at t as (event, reveal 0..1, opacity 0..1), in z then time order."""
        t = F(t)
        visible = []
        for d in self._draw:
            if d["at"] > t:
                continue
            if "duration" in d and t >= d["at"] + F(d["duration"]):
                continue
            opacity = 1.0
            removed = False
            for c in self._clears:
                if (c["at"], c["order"]) <= (d["at"], d["order"]) or c["at"] > t:
                    continue
                if c["type"] == "clear" and c.get("layer", d.get("layer", "analysis")) != d.get("layer", "analysis") \
                        and "layer" in c:
                    continue
                if c["type"] == "erase":
                    tg = c["target"] if isinstance(c["target"], list) else [c["target"]]
                    if d["id"] not in tg:
                        continue
                fade = F(c.get("fade", 0.15)) if c["type"] == "clear" else Fraction(0)
                gone = t - c["at"]
                if fade == 0 or gone >= fade:
                    removed = True
                    break
                opacity = min(opacity, float(1 - gone / fade))
            if removed:
                continue
            dd = F(d.get("draw_duration", 0.5))
            reveal = 1.0 if dd == 0 else float(min(Fraction(1), (t - d["at"]) / dd))
            visible.append((d, reveal, opacity))
        visible.sort(key=lambda v: (v[0].get("z", 0), v[0]["at"], v[0]["order"]))
        return visible

    # -- graphics ----------------------------------------------------------------------------
    def graphics(self, t) -> list[tuple[dict, float]]:
        """Active broadcast graphics as (event, local time since start)."""
        t = F(t)
        out = []
        for g in self._graphics:
            if g["type"] in ("hide_graphic", "reframe") or g["at"] > t:
                continue
            end = g["at"] + F(g.get("duration", 0))
            for h in self._graphics:
                if h["type"] == "hide_graphic" and h["target"] == g["id"] and h["at"] >= g["at"]:
                    end = min(end, h["at"])
            if t < end:
                out.append((g, float(t - g["at"]), float(end - g["at"])))
        return out

    def crop(self, t, default=(0.0, 0.0, 1.0, 1.0)) -> tuple[float, float, float, float]:
        """Current normalized source crop (eased between reframe events)."""
        t = F(t)
        cur = tuple(default)
        for g in self._graphics:
            if g["type"] != "reframe" or g["at"] > t:
                continue
            tr = float(g.get("transition", 0.6))
            target = tuple(float(v) for v in g["crop"])
            u = 1.0 if tr == 0 else min(1.0, float(t - g["at"]) / tr)
            u = u * u * (3 - 2 * u)
            cur = tuple(a + (b - a) * u for a, b in zip(cur, target))
        return cur

    def studio_track(self) -> list[dict]:
        """Gesture / camera / look cues for the presenter studio, with float times."""
        out = []
        for e in self.studio_cues:
            d = {k: v for k, v in e.items() if k not in ("at", "order")}
            d["time"] = float(e["at"])
            out.append(d)
        return out
