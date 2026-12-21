"""Cost-based split of segments between GPU lanes (a plan only: nothing is launched).

Each lane renders at a measured cost per frame (``DEFAULT_RATES``: lane 0 1.142 s/frame, lane 1 2.134 s/frame,
from real final renders; pass ``--rate`` for other cards). A segment
costs ``frames x rate + overhead_s`` on a lane. :func:`split_lanes` minimises the wall time of the slowest lane
(the makespan): an exhaustive search when the problem is small (an episode usually is), else the classic
heaviest-first greedy (each segment, largest first, goes to the lane where it would finish soonest). Within a
lane, segments run heaviest first.

    from starforge.jobs.split import split_lanes, format_plan
    plan = split_lanes({"seg5_replay": 2058, "seg6_calculated": 1719, "seg3_desk_open": 862})
    print(format_plan(plan))

CLI (prints the plan; ``--json`` for the dict)::

    python -m starforge.jobs.split seg5_replay=2058 seg6_calculated=1719 seg3_desk_open=862
    python -m starforge.jobs.split --from-run output/<show>/<episode>/preview-<stamp>
    python -m starforge.jobs.split ... --rate 0=1.142 --rate 1=2.134 --pin seg4_clip=1 --overhead 30
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "starforge.lane_split/1"
DEFAULT_RATES = {"0": 1.142, "1": 2.134}      # seconds per rendered frame (Blender final, 64 samples)
EXACT_LIMIT = 250_000                          # lanes ** free segments at most for the exhaustive search
from starforge.project import ROOT


def _segments(segments: Any) -> list[tuple[str, int]]:
    """``{name: frames}``, ``[(name, frames)]`` or ``[{segment|name, frames}]`` -> ``[(name, frames)]``."""
    if isinstance(segments, Mapping):
        items = list(segments.items())
    else:
        items = []
        for s in segments or []:
            if isinstance(s, Mapping):
                items.append((s.get("segment") or s.get("name"), s.get("frames")))
            else:
                name, frames = s
                items.append((name, frames))
    out, seen = [], set()
    for name, frames in items:
        if not isinstance(name, str) or not name:
            raise ValueError(f"segment name must be a non-empty string, got {name!r}")
        if name in seen:
            raise ValueError(f"segment {name!r} listed twice")
        if isinstance(frames, bool) or not isinstance(frames, (int, float)) or frames < 0 or frames != int(frames):
            raise ValueError(f"{name}: frames must be a non-negative integer, got {frames!r}")
        seen.add(name)
        out.append((name, int(frames)))
    return out


def _rates(rates: Mapping | None) -> dict[str, float]:
    r = {str(k): float(v) for k, v in (DEFAULT_RATES if rates is None else rates).items()}
    if not r:
        raise ValueError("at least one lane rate is needed")
    for k, v in r.items():
        if not v > 0:
            raise ValueError(f"lane {k}: rate must be > 0 s/frame, got {v}")
    return r


def _heaviest_first(names: Iterable[str], frames: Mapping[str, int]) -> list[str]:
    return sorted(names, key=lambda n: (-frames[n], n))


def split_lanes(segments: Any, rates: Mapping | None = None, *, overhead_s: float = 0.0,
                pin: Mapping[str, Any] | None = None, exact_limit: int = EXACT_LIMIT) -> dict:
    """Assign segments to lanes to minimise the slowest lane's time. Pure; launches nothing.

    ``segments``: ``{name: frames}`` (frames Blender renders, i.e. studio frames) or ``[(name, frames)]``.
    ``rates``: ``{lane: seconds per frame}`` (default :data:`DEFAULT_RATES`). ``overhead_s``: fixed seconds per
    segment on any lane (prep, Blender start). ``pin``: ``{name: lane}`` segments that must go to a lane.

    Returns ``{schema, rates, overhead_s, method: exact|greedy, makespan_s, greedy_makespan_s, total_lane_s,
    lanes: {lane: {segments: [heaviest first], frames, seconds}}, assignment: {name: lane},
    segments: [{segment, frames, lane, seconds}] (heaviest first)}``."""
    segs = _segments(segments)
    rate = _rates(rates)
    lanes = sorted(rate, key=lambda k: (rate[k], k))          # fastest first (tie-break order)
    frames = dict(segs)
    pin = {str(k): str(v) for k, v in (pin or {}).items()}
    for name, lane in pin.items():
        if name not in frames:
            raise ValueError(f"pinned segment {name!r} is not in the segment list")
        if lane not in rate:
            raise ValueError(f"{name} is pinned to unknown lane {lane!r} (lanes: {', '.join(sorted(rate))})")
    over = float(overhead_s)

    def cost(name: str, lane: str) -> float:
        return frames[name] * rate[lane] + over

    base = {k: 0.0 for k in lanes}
    for name, lane in pin.items():
        base[lane] += cost(name, lane)
    free = _heaviest_first([n for n in frames if n not in pin], frames)

    def score(assign: Mapping[str, str]) -> tuple:
        load = dict(base)
        for n, ln in assign.items():
            load[ln] += cost(n, ln)
        # minimise the makespan, then the total lane time, then prefer the deterministic first-found
        return (round(max(load.values()), 6), round(sum(load.values()), 6))

    greedy: dict[str, str] = {}
    load = dict(base)
    for n in free:
        best = min(lanes, key=lambda ln: (load[ln] + cost(n, ln), rate[ln], ln))
        greedy[n] = best
        load[best] += cost(n, best)
    best_assign, method = greedy, "greedy"
    if free and len(lanes) ** len(free) <= exact_limit:
        best_score = score(greedy)
        for combo in itertools.product(lanes, repeat=len(free)):
            a = dict(zip(free, combo))
            sc = score(a)
            if sc < best_score:
                best_assign, best_score = a, sc
        method = "exact"
    elif not free:
        method = "exact"
    assign = {**pin, **best_assign}
    out_lanes = {}
    for ln in sorted(rate):
        names = _heaviest_first([n for n, l2 in assign.items() if l2 == ln], frames)
        out_lanes[ln] = {"segments": names, "frames": sum(frames[n] for n in names),
                         "seconds": round(sum(cost(n, ln) for n in names), 1)}
    rows = [{"segment": n, "frames": frames[n], "lane": assign[n], "seconds": round(cost(n, assign[n]), 1),
             **({"pinned": True} if n in pin else {})} for n in _heaviest_first(frames, frames)]
    return {"schema": SCHEMA, "rates": dict(rate), "overhead_s": over, "method": method,
            "makespan_s": round(max([v["seconds"] for v in out_lanes.values()] or [0.0]), 1),
            "greedy_makespan_s": round(score(greedy)[0], 1),
            "total_lane_s": round(sum(v["seconds"] for v in out_lanes.values()), 1),
            "lanes": out_lanes, "assignment": {n: assign[n] for n in _heaviest_first(frames, frames)},
            "segments": rows}


def format_plan(plan: Mapping) -> str:
    """Human-readable plan (one block per lane, heaviest first)."""
    def mmss(s: float) -> str:
        s = int(round(s))
        return f"{s // 60}:{s % 60:02d}"
    lines = [f"lane split ({plan['method']}): slowest lane {mmss(plan['makespan_s'])} "
             f"({plan['makespan_s']:.0f} s), total {plan['total_lane_s']:.0f} lane-s; nothing launched"]
    for ln, v in plan["lanes"].items():
        lines.append(f"  lane {ln} @ {plan['rates'][ln]:.3f} s/frame: {mmss(v['seconds'])} ({v['seconds']:.0f} s), "
                     f"{v['frames']} frames")
        for row in plan["segments"]:
            if row["lane"] == ln:
                lines.append(f"    {row['segment']:<24} {row['frames']:>6} frames  {row['seconds']:>7.0f} s"
                             + ("  (pinned)" if row.get("pinned") else ""))
        if v["segments"]:
            lines.append(f"    --segments {','.join(v['segments'])}")
    return "\n".join(lines)


def studio_frames(prep: Mapping, fps: float | None = None) -> int:
    """Frames Blender renders for a segment prep: ``studio_frames`` when recorded (finals), else the frames of
    ``duration`` x ``fps`` outside its ``fullscreen_windows`` (``a <= t < b``, as the pilot finals count)."""
    if isinstance(prep.get("studio_frames"), int):
        return int(prep["studio_frames"])
    f = float(fps or prep.get("fps") or 30)
    n = int(round(float(prep["duration"]) * f))
    wins = [(float(a), float(b)) for a, b in prep.get("fullscreen_windows") or []]
    return sum(1 for k in range(n) if not any(a <= k / f < b for a, b in wins))


def segments_from_run(run: str | Path, only: Iterable[str] | None = None, fps: float | None = None) -> dict:
    """``{segment: studio frames}`` from a preview or final run folder (``<run>/<seg>/prep.json`` or
    ``<run>/<lane>/<seg>/prep.json``; a segment seen twice keeps its first folder in sorted order)."""
    r = Path(run)
    if not r.is_absolute():
        r = ROOT / r
    want = set(only) if only else None
    out: dict[str, int] = {}
    for pp in sorted(list(r.glob("*/prep.json")) + list(r.glob("*/*/prep.json"))):
        if any(p.startswith("_failed_prep") for p in pp.parts):
            continue
        seg = pp.parent.name
        if seg in out or (want is not None and seg not in want):
            continue
        out[seg] = studio_frames(json.loads(pp.read_text(encoding="utf-8")), fps)
    return out


def _kv(items: Iterable[str], what: str) -> dict:
    out = {}
    for it in items or []:
        k, sep, v = str(it).partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"{what} must be name=value, got {it!r}")
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starforge.jobs.split",
                                 description="Plan which GPU lane renders which segment (prints a plan; launches "
                                             "nothing).")
    ap.add_argument("segments", nargs="*", help="name=frames (studio frames Blender renders)")
    ap.add_argument("--from-run", action="append", default=[], help="preview/final run folder(s) with <seg>/prep.json")
    ap.add_argument("--only", default=None, help="comma-separated segment names to keep (with --from-run)")
    ap.add_argument("--rate", action="append", default=[],
                    help="lane=seconds_per_frame; overrides that lane's default (0=1.142 1=2.134), other lanes keep "
                         "theirs; a new lane name adds a lane")
    ap.add_argument("--pin", action="append", default=[], help="segment=lane")
    ap.add_argument("--overhead", type=float, default=0.0, help="fixed seconds per segment (default 0)")
    ap.add_argument("--fps", type=float, default=None, help="fps for preps without studio_frames (default prep fps)")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    a = ap.parse_args(argv)
    segs: dict[str, int] = {}
    only = [s for s in (a.only or "").split(",") if s] or None
    for run in a.from_run:
        for k, v in segments_from_run(run, only, a.fps).items():
            segs.setdefault(k, v)
    for k, v in _kv(a.segments, "segment").items():
        try:
            segs[k] = int(v)
        except ValueError:
            raise SystemExit(f"{k}: frames must be an integer, got {v!r}")
    if not segs:
        ap.error("no segments (give name=frames or --from-run)")
    rates = None
    if a.rate:
        try:
            # one --rate must not silently drop the other lane (everything would land on one GPU)
            rates = {**DEFAULT_RATES, **{k: float(v) for k, v in _kv(a.rate, "--rate").items()}}
        except ValueError as e:
            raise SystemExit(f"--rate: {e}")
    try:
        plan = split_lanes(segs, rates, overhead_s=a.overhead, pin=_kv(a.pin, "--pin"))
    except ValueError as e:
        raise SystemExit(str(e))
    print(json.dumps(plan, indent=2) if a.json else format_plan(plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
