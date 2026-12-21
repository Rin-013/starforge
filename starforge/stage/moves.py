"""Camera moves and camera tracks (pure): ``evaluate_move`` and ``plan_camera_track``.

A move is a string (``"push_in"``), a dict (``{"type": "push_in", "amount": 0.08, "ease": "ease_in_out"}``)
or a list of those, applied in order to the running CamSpec. Every move takes ``ease`` (``linear``,
``ease_in``, ``ease_out``, ``ease_in_out`` = smootherstep, ``critically_damped``) and an optional
``start``/``end`` window inside the shot (fractions of ``u``).

=================  ==========================================================================
``static``         nothing.
``push_in``        dolly toward the aim point by ``amount`` x distance (default 0.08) or ``distance_m``.
``pull_out``       the reverse of ``push_in``.
``dolly_left``     truck along the camera's horizontal left/right by ``distance_m`` (default 0.4);
``dolly_right``    ``keep_target: true`` keeps the aim point (a parallax pivot).
``arc``            orbit the aim point by ``angle_deg`` (default 12, positive = counter-clockwise from above).
``crane_up``       raise/lower by ``distance_m`` (default 0.35); the aim point follows by ``target_follow``.
``crane_down``
``pan_follow``     re-aim from the base aim to ``to`` ([x,y,z]) or by ``offset``.
``broadcast_float``  pedestal drift: ``amplitude_m`` (0.012), ``aim_m`` (0.005), periods in ``period_s``
                   ([6, 10]) seeded per camera; continuous across the whole shot.
``handheld``       seeded fBm: ``amplitude_m`` (0.012), ``aim_m`` (0.012), ``roll_deg`` (0.35),
                   ``frequency_hz`` (0.7), ``octaves`` (3).
``rack_focus``     focus from ``from`` (default the base focus) to ``to``: a distance or a point.
``zoom``           lens to ``to_lens_mm`` or ``factor`` x the base lens.
``pan_wide``       broadcast dolly/jib across a wide: truck ``distance_m`` (0.5) toward ``direction``
                   (``left`` | ``right`` | ``auto`` = seeded) with the aim following by ``aim_follow``
                   (0.5; 1 = a pure truck, 0 = the aim stays put).
``arc_wide``       slow orbit of a wide around its aim point by ``angle_deg`` (6) toward ``direction``,
                   optionally rising ``rise_m``.
=================  ==========================================================================

``pan_wide`` / ``arc_wide`` take their defaults, speed caps and window from the grammar's ``track.moves``
(:func:`fit_moves`, applied by :func:`plan_camera_track`): the move runs ``min_s``..``max_s`` seconds from
the cut with ease-in/out, is slowed under ``max_speed_mps`` / ``max_turn_deg_s`` (peak, so it never whips),
and is flipped, shortened or dropped so the camera stays inside ``camera_zone``, on its side of the line of
action, and every framed face stays in frame.

Moves that translate the camera keep focus on the same world point (a focus puller follows it).
Everything is a pure function of ``(move, base, u, duration_s, seed)``.
"""
from __future__ import annotations

import copy
import math
import zlib
from typing import Any, Mapping, Sequence

from . import framing as fr

MoveError = type("MoveError", (ValueError,), {"__doc__": "Bad camera move or camera event."})

MOVE_TYPES = ("static", "push_in", "pull_out", "dolly_left", "dolly_right", "arc", "crane_up", "crane_down",
              "pan_follow", "broadcast_float", "handheld", "rack_focus", "zoom", "pan_wide", "arc_wide")
WIDE_MOVES = ("pan_wide", "arc_wide")
EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "critically_damped")


# ------------------------------------------------------------------------------------------ easing
def ease(name: str | None, u: float) -> float:
    u = 0.0 if u <= 0 else 1.0 if u >= 1 else float(u)
    n = (name or "ease_in_out").lower()
    if n == "linear":
        return u
    if n == "ease_in":
        return u * u * u
    if n == "ease_out":
        return 1 - (1 - u) ** 3
    if n in ("ease_in_out", "smootherstep", "smooth"):
        return u * u * u * (u * (u * 6 - 15) + 10)
    if n == "critically_damped":
        w = 9.0
        return (1 - (1 + w * u) * math.exp(-w * u)) / (1 - (1 + w) * math.exp(-w))
    raise MoveError(f"unknown easing {name!r}; use one of {', '.join(EASINGS)}")


# -------------------------------------------------------------------------------------- vec helpers
def _add(a, b, k=1.0):
    return [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]]


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _len(a):
    return math.sqrt(_dot(a, a))


def _basis(spec):
    f, r, u = fr.look_basis(spec["position"], spec["target"], 0.0)
    return [float(v) for v in f], [float(v) for v in r], [float(v) for v in u]


def _focus_point(spec):
    f, _, _ = _basis(spec)
    return _add(spec["position"], f, float(spec.get("focus_distance") or _len(_sub(spec["target"], spec["position"]))))


def _refocus(spec, point):
    f, _, _ = _basis(spec)
    spec["focus_distance"] = round(max(0.05, _dot(_sub(point, spec["position"]), f)), 6)


# --------------------------------------------------------------------------------------- noise
def _hash01(seed: int, i: int, k: int) -> float:
    x = (seed * 0x9E3779B1 + i * 0x85EBCA77 + k * 0xC2B2AE3D) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x / 0xFFFFFFFF


def value_noise(t: float, seed: int, channel: int) -> float:
    """Smooth 1-D value noise in -1..1 (smootherstep between seeded lattice values)."""
    i = math.floor(t)
    a = _hash01(seed, i, channel) * 2 - 1
    b = _hash01(seed, i + 1, channel) * 2 - 1
    return a + (b - a) * ease("ease_in_out", t - i)


def fbm(t: float, seed: int, channel: int, octaves: int = 3) -> float:
    s, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
    for o in range(max(1, int(octaves))):
        s += amp * value_noise(t * freq + 17.31 * o, seed + 101 * o, channel)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return s / norm


def _seed_of(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0x7FFFFFFF


# ------------------------------------------------------------------------------------------ moves
def _norm_moves(move) -> list[dict]:
    if move is None:
        return []
    if isinstance(move, str):
        return [] if move in ("none", "static", "") else [{"type": move}]
    if isinstance(move, Mapping):
        if "type" not in move:
            raise MoveError(f"camera move needs a 'type': {dict(move)!r}")
        return [] if move["type"] in ("none", "static") else [dict(move)]
    if isinstance(move, Sequence):
        out: list[dict] = []
        for m in move:
            out += _norm_moves(m)
        return out
    raise MoveError(f"camera move must be a name, an object or a list, got {type(move).__name__}")


def evaluate_move(move, base: Mapping, u: float, *, duration_s: float, seed: int = 0) -> dict:
    """The CamSpec at shot progress ``u`` (0..1) of a move (or list of moves) applied to ``base``."""
    spec = copy.deepcopy(dict(base))
    spec["position"] = [float(v) for v in spec["position"]]
    spec["target"] = [float(v) for v in spec["target"]]
    duration_s = max(1e-6, float(duration_s))
    u = 0.0 if u <= 0 else 1.0 if u >= 1 else float(u)
    t = u * duration_s
    for i, m in enumerate(_norm_moves(move)):
        typ = m["type"]
        if typ not in MOVE_TYPES:
            raise MoveError(f"unknown camera move {typ!r}; use one of {', '.join(MOVE_TYPES)}")
        a, b = float(m.get("start", 0.0)), float(m.get("end", 1.0))
        lu = 1.0 if b <= a else min(1.0, max(0.0, (u - a) / (b - a)))
        e = ease(m.get("ease", "ease_in_out"), lu)
        fp = _focus_point(spec)
        pos, tgt = spec["position"], spec["target"]
        fwd, right, _ = _basis(spec)
        mseed = int(m.get("seed", seed)) + 7919 * i
        if typ in ("push_in", "pull_out"):
            d = _len(_sub(tgt, pos))
            dist = float(m["distance_m"]) if "distance_m" in m else float(m.get("amount", 0.08)) * d
            dist = min(dist, 0.9 * d) * (1 if typ == "push_in" else -1)
            spec["position"] = _add(pos, fwd, dist * e)
            _refocus(spec, fp)
        elif typ in ("dolly_left", "dolly_right"):
            sgn = -1.0 if typ == "dolly_left" else 1.0
            hr = [right[0], right[1], 0.0]
            n = _len(hr) or 1.0
            off = [sgn * float(m.get("distance_m", 0.4)) * e * c / n for c in hr]
            spec["position"] = _add(pos, off)
            if not m.get("keep_target", False):
                spec["target"] = _add(tgt, off)
                fp = _add(fp, off)
            _refocus(spec, fp)
        elif typ == "pan_wide":
            sgn = _direction_sign(m, mseed)
            hr = [right[0], right[1], 0.0]
            n = _len(hr) or 1.0
            off = [sgn * float(m.get("distance_m", 0.5)) * e * c / n for c in hr]
            follow = float(m.get("aim_follow", 0.5))
            spec["position"] = _add(pos, off)
            spec["target"] = _add(tgt, off, follow)
            _refocus(spec, _add(fp, off, follow))
        elif typ == "arc_wide":
            # positive angle = counter-clockwise from above = the camera travels toward its own right
            ang = math.radians(_direction_sign(m, mseed) * float(m.get("angle_deg", 6.0)) * e)
            c, s_ = math.cos(ang), math.sin(ang)
            dx, dy = pos[0] - tgt[0], pos[1] - tgt[1]
            spec["position"] = [tgt[0] + c * dx - s_ * dy, tgt[1] + s_ * dx + c * dy,
                                pos[2] + float(m.get("rise_m", 0.0)) * e]
            _refocus(spec, fp)
        elif typ == "arc":
            ang = math.radians(float(m.get("angle_deg", 12.0)) * e)
            c, s = math.cos(ang), math.sin(ang)
            dx, dy = pos[0] - tgt[0], pos[1] - tgt[1]
            spec["position"] = [tgt[0] + c * dx - s * dy, tgt[1] + s * dx + c * dy, pos[2]]
            _refocus(spec, fp)
        elif typ in ("crane_up", "crane_down"):
            dz = float(m.get("distance_m", 0.35)) * e * (1 if typ == "crane_up" else -1)
            spec["position"] = [pos[0], pos[1], pos[2] + dz]
            spec["target"] = [tgt[0], tgt[1], tgt[2] + dz * float(m.get("target_follow", 0.25))]
            _refocus(spec, fp)
        elif typ == "pan_follow":
            if "to" in m:
                to = [float(v) for v in m["to"]]
            elif "offset" in m:
                to = _add(tgt, [float(v) for v in m["offset"]])
            else:
                raise MoveError("pan_follow needs 'to' [x,y,z] or 'offset' [dx,dy,dz]")
            spec["target"] = [tgt[k] + (to[k] - tgt[k]) * e for k in range(3)]
            if m.get("refocus", True):
                _refocus(spec, [fp[k] + (to[k] - tgt[k]) * e for k in range(3)])
        elif typ == "broadcast_float":
            amp = float(m.get("amplitude_m", 0.012))
            aim = float(m.get("aim_m", 0.005))
            p_lo, p_hi = (float(v) for v in m.get("period_s", [6.0, 10.0]))
            off, aoff = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            for k in range(3):
                for j, w in ((0, 1.0), (1, 0.45)):
                    period = (p_lo + (p_hi - p_lo) * _hash01(mseed, k, 10 + j)) / (1 + 0.6 * j)
                    ph = 2 * math.pi * _hash01(mseed, k, 20 + j)
                    off[k] += w * math.sin(2 * math.pi * t / period + ph)
                    period2 = (p_lo + (p_hi - p_lo) * _hash01(mseed, k, 30 + j)) / (1 + 0.6 * j)
                    aoff[k] += w * math.sin(2 * math.pi * t / period2 + 2 * math.pi * _hash01(mseed, k, 40 + j))
            zk = float(m.get("vertical_scale", 0.5))
            spec["position"] = _add(pos, [amp * off[0] / 1.45, amp * off[1] / 1.45, zk * amp * off[2] / 1.45])
            spec["target"] = _add(tgt, [aim * aoff[0] / 1.45, aim * aoff[1] / 1.45, aim * aoff[2] / 1.45])
            _refocus(spec, fp)
        elif typ == "handheld":
            amp = float(m.get("amplitude_m", 0.012))
            aim = float(m.get("aim_m", 0.012))
            hz = float(m.get("frequency_hz", 0.7))
            octv = int(m.get("octaves", 3))
            tt = t * hz
            spec["position"] = _add(pos, [amp * fbm(tt, mseed, k, octv) for k in range(3)])
            spec["target"] = _add(tgt, [aim * fbm(tt, mseed, 3 + k, octv) for k in range(3)])
            spec["roll_deg"] = float(spec.get("roll_deg", 0.0)) + float(m.get("roll_deg", 0.35)) * fbm(tt, mseed, 6, octv)
            _refocus(spec, fp)
        elif typ == "rack_focus":
            f0 = _focus_dist(m.get("from"), spec, float(spec.get("focus_distance", 1.0)))
            f1 = _focus_dist(m.get("to"), spec, None)
            if f1 is None:
                raise MoveError("rack_focus needs 'to': a distance in metres or a point [x,y,z]")
            spec["focus_distance"] = round(f0 + (f1 - f0) * e, 6)
        elif typ == "zoom":
            l0 = float(spec["lens_mm"])
            l1 = float(m["to_lens_mm"]) if "to_lens_mm" in m else l0 * float(m.get("factor", 1.15))
            # interpolate the field of view (perceptually even), not the focal length
            spec["lens_mm"] = round(1.0 / (1.0 / l0 + (1.0 / l1 - 1.0 / l0) * e), 5)
    spec["position"] = [round(v, 6) for v in spec["position"]]
    spec["target"] = [round(v, 6) for v in spec["target"]]
    return spec


def _direction_sign(m: Mapping, seed: int) -> float:
    """+1 (toward the camera's right) or -1 (left) for a wide move's ``direction`` (``auto`` = seeded)."""
    d = str(m.get("direction", "auto")).lower()
    if d == "right":
        return 1.0
    if d == "left":
        return -1.0
    if d != "auto":
        raise MoveError(f"move direction must be left, right or auto, got {d!r}")
    return 1.0 if _hash01(int(seed), 0, 77) >= 0.5 else -1.0


def _peak_rate(name: str | None) -> float:
    """Peak of d(ease)/du over 0..1 (1.875 for smootherstep): a move's top speed / its mean speed."""
    n = 400
    return max((ease(name, (k + 1) / n) - ease(name, k / n)) * n for k in range(n))


def _view_angle_deg(a: Mapping, b: Mapping) -> float:
    fa, _, _ = _basis(a)
    fb, _, _ = _basis(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(fa, fb)))))


def fit_moves(move, base: Mapping, *, duration_s: float, seed: int = 0, grammar: Mapping | None = None,
              camera_zone: Mapping | None = None, line_of_action=None, subjects: Sequence[Mapping] = (),
              aspect: float = 16 / 9, min_line_offset_m: float | None = None) -> list[dict]:
    """A shot's move list with every ``pan_wide`` / ``arc_wide`` made concrete and safe.

    Each wide move gets the grammar's ``track.moves.<type>`` defaults (the move's own keys win), a seeded
    ``direction`` when ``auto``, a window of ``min(max_s, shot)`` seconds from the cut (a shot shorter than
    ``min_s`` keeps only the float layer), and an amplitude slowed so the *peak* camera speed stays under
    ``max_speed_mps`` and the peak turn of the view under ``max_turn_deg_s``. Then it must keep the camera
    inside ``camera_zone``, on the camera side of the line of action (offset at least
    ``min(min_line_offset_m, base offset)``) and every subject's eye inside the frame: else the direction is
    flipped, then the amplitude halved (twice), else the move is dropped. The grammar entry's ``float``
    (a ``broadcast_float`` layer) is appended. Other moves pass through unchanged."""
    moves_in = _norm_moves(move)
    if not any(m["type"] in WIDE_MOVES for m in moves_in):
        return moves_in
    g = grammar or fr.load_grammar()
    defaults = ((g.get("track") or {}).get("moves")) or {}
    duration_s = max(1e-6, float(duration_s))
    if min_line_offset_m is None:
        min_line_offset_m = float((g.get("defaults") or {}).get("min_line_offset_m", 0.4))
    subs = [fr.normalize_subject(s) for s in subjects if isinstance(s, Mapping) and "eye" in s]
    origin, normal = None, None
    if subs or line_of_action is not None:
        try:
            origin, _ldir, normal = fr._line(line_of_action, subs)
        except fr.FramingError:
            origin, normal = None, None
    eyes = [s["eye"] for s in subs]

    def offset(p):
        return float((p[0] - origin[0]) * normal[0] + (p[1] - origin[1]) * normal[1])

    base_off = offset(base["position"]) if origin is not None else None
    in_frame0 = []
    for q in eyes:
        x, y, z = fr.project(base, q, aspect)
        in_frame0.append(z > 0 and abs(x) <= 1 and abs(y) <= 1)

    def safe(m) -> bool:
        for k in range(9):
            sp = evaluate_move([m], base, k / 8, duration_s=duration_s, seed=seed)
            p = sp["position"]
            if camera_zone:
                lo, hi = camera_zone["min"], camera_zone["max"]
                if any(p[i] < float(lo[i]) - 1e-6 or p[i] > float(hi[i]) + 1e-6 for i in range(3)):
                    return False
            if base_off is not None and offset(p) < min(float(min_line_offset_m), base_off) - 1e-6:
                return False
            for q, was_in in zip(eyes, in_frame0):
                if not was_in:
                    continue
                x, y, z = fr.project(sp, q, aspect)
                if z <= 0 or abs(x) > 0.96 or abs(y) > 0.96:
                    return False
        return True

    out: list[dict] = []
    for i, m in enumerate(moves_in):
        typ = m["type"]
        if typ not in WIDE_MOVES:
            out.append(m)
            continue
        d = {**dict(defaults.get(typ) or {}), **m}
        layer = d.pop("float", None)
        lo_s, hi_s = float(d.pop("min_s", 3.0)), float(d.pop("max_s", 6.0))
        v_max, w_max = float(d.pop("max_speed_mps", 0.2)), float(d.pop("max_turn_deg_s", 3.0))
        d.pop("description", None)
        mseed = int(d.get("seed", seed)) + 7919 * i
        if duration_s + 1e-9 >= lo_s:
            span = min(duration_s, hi_s)
            d["start"], d["end"] = 0.0, round(span / duration_s, 6)
            d.setdefault("ease", "ease_in_out")
            if str(d.get("direction", "auto")).lower() == "auto":
                d["direction"] = "right" if _direction_sign(d, mseed) > 0 else "left"
            amp_key = "distance_m" if typ == "pan_wide" else "angle_deg"
            d[amp_key] = float(d.get(amp_key, 0.5 if typ == "pan_wide" else 6.0))
            peak = _peak_rate(d["ease"]) / span
            end = evaluate_move([dict(d, start=0.0, end=1.0)], base, 1.0, duration_s=duration_s, seed=seed)
            dist = _len(_sub(end["position"], base["position"]))
            turn = _view_angle_deg(base, end)
            scale = min(1.0, v_max / (peak * dist) if dist > 1e-9 else 1.0,
                        w_max / (peak * turn) if turn > 1e-9 else 1.0)
            d[amp_key] = round(d[amp_key] * scale, 6)
            chosen = None
            first = d["direction"]
            for k in (1.0, 0.5, 0.25):
                for direction in (first, "left" if first == "right" else "right"):
                    cand = dict(d, direction=direction, **{amp_key: round(d[amp_key] * k, 6)})
                    if safe(cand):
                        chosen = cand
                        break
                if chosen:
                    break
            if chosen:
                # the caps hold for what is filmed: the move plus its float layer (and any other layer)
                chosen = _cap_with_layers(out, chosen, _norm_moves(layer), base, amp_key, span=span,
                                          duration_s=duration_s, seed=seed, v_max=v_max, w_max=w_max, safe=safe)
                out.append(chosen)
        if layer:
            out += _norm_moves(layer)
    return out


def _peaks(moves, base: Mapping, *, duration_s: float, seed: int, span: float, rate: float = 60.0):
    """(peak camera speed m/s, peak view turn deg/s) of a move list over its first ``span`` seconds."""
    n = max(2, int(math.ceil(span * rate)))
    specs = [evaluate_move(moves, base, min(1.0, k / rate / duration_s), duration_s=duration_s, seed=seed)
             for k in range(n + 1)]
    v = max(_len(_sub(b["position"], a["position"])) * rate for a, b in zip(specs, specs[1:]))
    w = max(_view_angle_deg(a, b) * rate for a, b in zip(specs, specs[1:]))
    return v, w


def _cap_with_layers(prefix: list, m: dict, layers: list, base: Mapping, amp_key: str, *, span: float,
                     duration_s: float, seed: int, v_max: float, w_max: float, safe) -> dict:
    """``m`` with its amplitude lowered until the move as filmed (``prefix + [m] + layers``, the float layer
    included, evaluated with the track's seed) peaks under ``v_max`` / ``w_max``. The fit alone caps the bare
    move; a float layer on top adds a little speed and turn of its own."""
    for _ in range(4):
        v, w = _peaks(list(prefix) + [m] + list(layers), base, duration_s=duration_s, seed=seed, span=span)
        if v <= v_max and w <= w_max:
            return m
        k = 0.995 * min(v_max / v if v > 0 else 1.0, w_max / w if w > 0 else 1.0)
        cand = dict(m, **{amp_key: round(float(m[amp_key]) * k, 6)})
        if not safe(cand):
            return m
        m = cand
    return m


def _focus_dist(v, spec, default):
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v)
    f, _, _ = _basis(spec)
    return max(0.05, _dot(_sub([float(c) for c in v], spec["position"]), f))


# ------------------------------------------------------------------------------------------ tracks
def resolve_shot(event: Mapping, subjects_by_id: Mapping, grammar: Mapping | None = None) -> dict:
    """``{shot_type, subjects: [ids], camera_id, resolved: bool, reason}`` for one camera event.

    Accepts a grammar shot type (``cu_single`` + ``subject``), an alias, or a legacy camera name
    (``med_<id>``, ``cu_<id>``, ``ecu_<id>``, ``two_<a>_<b>``, ``ext_wide``, ``med_wide``, ``insert_<x>``),
    in ``shot`` or ``camera``.
    """
    g = grammar or fr.load_grammar()
    ids = {str(k).lower(): k for k in subjects_by_id}
    actors = [k for k, v in subjects_by_id.items() if isinstance(v, Mapping) and "eye" in v]
    shot = str(event.get("shot") or "").strip()
    cam_name = str(event.get("camera") or "").strip()
    subj = event.get("subject")
    subj_list = [subj] if isinstance(subj, str) else list(subj or [])
    subj_list = [ids.get(str(s).lower(), s) for s in subj_list]

    def finish(st, subs, why=""):
        ok = all(s in subjects_by_id for s in subs) and bool(subs)
        if not ok:
            return {"shot_type": "ext_wide" if st != "ext_wide" else st, "subjects": actors,
                    "camera_id": cam_name or shot or "ext_wide", "resolved": False,
                    "reason": why or f"unknown subject(s) {[s for s in subs if s not in subjects_by_id]} for {st}"}
        return {"shot_type": st, "subjects": list(subs), "camera_id": cam_name or _camera_id(st, subs),
                "resolved": True, "reason": why}

    st = fr.canonical_shot(shot, g)
    if st:
        if st in ("ext_wide", "med_wide", "three_shot") and not subj_list:
            return finish(st, actors if st != "three_shot" else actors[:3])
        if not subj_list:
            parsed = _parse_legacy(cam_name, ids, g) if cam_name else None
            if parsed and parsed[0] == st:
                return finish(st, parsed[1])
            if st == "two_shot":
                return finish(st, actors[:2])
            return finish(st, actors[:1], "no subject given: used the first actor")
        return finish(st, subj_list)
    for name in (shot, cam_name):
        parsed = _parse_legacy(name, ids, g) if name else None
        if parsed:
            st, subs = parsed
            if st in ("ext_wide", "med_wide") and not subs:
                subs = actors
            return finish(st, subs or subj_list)
    legacy_plain = {"wide": "ext_wide", "two": "med_wide"}
    if shot.lower() in legacy_plain:
        return finish(legacy_plain[shot.lower()], actors)
    return {"shot_type": "ext_wide", "subjects": actors, "camera_id": cam_name or shot or "ext_wide",
            "resolved": False, "reason": f"unknown shot {shot or cam_name!r}"}


def _parse_legacy(name: str, ids: Mapping, g: Mapping):
    n = name.strip().lower()
    for prefix, st in g.get("legacy_prefixes") or []:
        if n == prefix or (n.startswith(prefix) and prefix.endswith("_")):
            rest = n[len(prefix):] if prefix.endswith("_") else ""
            if not rest:
                return st, []
            if st == "insert":
                return st, [ids.get(rest, rest)]
            subs = _split_ids(rest, ids)
            if subs is None:
                return st, [rest]
            return st, [ids[s] for s in subs]
    return None


def _split_ids(rest: str, ids: Mapping):
    """Split ``a_b`` (ids may contain underscores) into known ids, longest match first."""
    if rest in ids:
        return [rest]
    parts = rest.split("_")
    for i in range(len(parts) - 1, 0, -1):
        head = "_".join(parts[:i])
        if head in ids:
            tail = _split_ids("_".join(parts[i:]), ids)
            if tail is not None:
                return [head] + tail
    return None


def _camera_id(st: str, subs: Sequence) -> str:
    if st in ("ext_wide", "med_wide"):
        return st
    pre = {"med_single": "med", "mcu_single": "mcu", "cu_single": "cu", "ecu_reaction": "ecu", "two_shot": "two",
           "three_shot": "three", "ots": "ots", "insert": "insert"}.get(st, st)
    return pre + "_" + "_".join(str(s) for s in subs)


def plan_cuts(events: Sequence[Mapping], *, duration: float, grammar: Mapping | None = None) -> list[dict]:
    """The cut list ``[{time, until, event}]`` after the minimum-shot-length rule."""
    g = grammar or fr.load_grammar()
    tr = g.get("track") or {}
    min_s = float(tr.get("min_shot_s", 1.0))
    cams = sorted((e for e in events if isinstance(e, Mapping) and e.get("type", "camera") == "camera"
                   and e.get("time") is not None), key=lambda e: float(e["time"]))
    default = {"type": "camera", "shot": tr.get("default_shot", "ext_wide"), "time": 0.0, "x_default": True}
    cuts: list[dict] = []
    for i, e in enumerate(cams):
        t = max(0.0, float(e["time"]))
        if t >= duration:
            break
        explicit = bool(e.get("explicit") or e.get("force"))
        if not cuts:
            if t < min_s and not explicit:
                t = 0.0  # too early for its own opening shot: the first event opens the show
            elif t > 1e-9:
                cuts.append({"time": 0.0, "event": default})
        elif not explicit and t - cuts[-1]["time"] < min_s - 1e-9:
            t = cuts[-1]["time"] + min_s
            nxt = next((float(c["time"]) for c in cams[i + 1:]), None)
            if (nxt is not None and t >= nxt) or t >= duration:
                continue  # superseded before it could hold the minimum length
        if cuts and t <= cuts[-1]["time"] + 1e-9:
            cuts[-1] = {"time": cuts[-1]["time"], "event": e}  # same instant: the later event wins
            continue
        cuts.append({"time": round(t, 6), "event": e})
    if not cuts:
        cuts.append({"time": 0.0, "event": default})
    for i, c in enumerate(cuts):
        c["until"] = cuts[i + 1]["time"] if i + 1 < len(cuts) else float(duration)
    return cuts


def plan_camera_track(events: Sequence[Mapping], subjects_by_id: Mapping, *, fps: float, duration: float,
                      aspect: float, grammar: Mapping | None = None, line_of_action=None,
                      camera_zone: Mapping | None = None, subjects_at=None,
                      occluders: Sequence[str] | None = None) -> list[dict]:
    """Per-frame cameras for a render doc's camera events.

    Returns ``[{frame, time, camera_id, shot, subjects, cut, spec}]`` for frames ``0..round(duration*fps)-1``.
    A frame at time ``f/fps`` shows the last cut at or before it (hard cuts). Inside a shot the event's
    ``move`` (else the grammar's ``default_move``/``long_move`` for the shot type) runs over the shot's
    length, seeded per camera id. ``subjects_by_id``: ``{id: frame_shot subject}``; props for inserts as
    ``{id: {center, size, normal?}}``.

    ``subjects_at(t0, t1) -> {id: subject}`` (optional): landmarks of the *animated* performance over one
    shot (e.g. the mean of the posed eye/head/chin over ``[t0, t1)``), so framing follows where the heads
    actually are; ids it does not return fall back to ``subjects_by_id``. Shot resolution (which ids a
    camera name means) always uses ``subjects_by_id``.

    ``occluders`` (optional): subject ids (other presenters, desk props) every shot must show wholly or not
    at all; passed to ``frame_shot(avoid=...)`` minus the shot's own subjects.
    """
    if fps <= 0 or duration <= 0:
        raise MoveError("fps and duration must be positive")
    g = grammar or fr.load_grammar()
    tr = g.get("track") or {}
    cuts = plan_cuts(events, duration=duration, grammar=g)
    shots = []
    for c in cuts:
        e = c["event"]
        r = resolve_shot(e, subjects_by_id, g)
        live = dict(subjects_by_id)
        if subjects_at is not None:
            live.update(subjects_at(c["time"], c["until"]) or {})
        subs = [live[s] for s in r["subjects"] if s in live]
        subs = [dict(s, id=s.get("id", k)) for s, k in zip(subs, r["subjects"])]
        over = dict(e.get("framing") or {})
        if not subs:
            raise MoveError(f"camera event at {c['time']}s: no subjects to frame")
        # an occluder "<subject>.<part>" (e.g. a presenter's hand) belongs to that subject: the shot's own
        # subjects' parts are left to the shot's own cut
        avoid = [dict(live[k], id=k) for k in (occluders or ()) if k in live and k not in r["subjects"]
                 and str(k).split(".", 1)[0] not in r["subjects"]]
        base = fr.frame_shot(r["shot_type"], subs, aspect=aspect, rules=g, lens_mm=e.get("lens_mm"),
                             side=e.get("side", "camera"), line_of_action=line_of_action,
                             camera_zone=camera_zone, overrides=over or None, avoid=avoid or None)
        length = c["until"] - c["time"]
        if "move" in e:
            move = e["move"]
        elif length >= float(tr.get("long_shot_s", 4.0)) and r["shot_type"] in (tr.get("long_move") or {}):
            move = tr["long_move"][r["shot_type"]]
        else:
            move = (tr.get("default_move") or {}).get(r["shot_type"], [])
        _norm_moves(move)  # validate early
        if any(m["type"] in WIDE_MOVES for m in _norm_moves(move)):
            move = fit_moves(move, base, duration_s=length, seed=int(e.get("seed", _seed_of(r["camera_id"]))),
                             grammar=g, camera_zone=camera_zone, line_of_action=line_of_action, subjects=subs,
                             aspect=aspect)
        shots.append({"start": c["time"], "end": c["until"], "base": base, "move": move, "res": r,
                      "seed": int(e.get("seed", _seed_of(r["camera_id"])))})
    n = max(1, int(round(duration * fps)))
    out = []
    si = 0
    for f in range(n):
        t = f / fps
        while si + 1 < len(shots) and shots[si + 1]["start"] <= t + 1e-9:
            si += 1
        sh = shots[si]
        length = max(1e-6, sh["end"] - sh["start"])
        u = (t - sh["start"]) / length
        spec = evaluate_move(sh["move"], sh["base"], u, duration_s=length, seed=sh["seed"])
        first = f == 0 or out[-1]["shot_index"] != si
        entry = {"frame": f, "time": round(t, 6), "camera_id": sh["res"]["camera_id"],
                 "shot": sh["res"]["shot_type"], "subjects": sh["res"]["subjects"], "cut": first,
                 "resolved": sh["res"]["resolved"], "shot_index": si, "spec": spec}
        if first:
            entry["move"] = [m["type"] for m in _norm_moves(sh["move"])]
        out.append(entry)
    return out


__all__ = ["evaluate_move", "fit_moves", "plan_camera_track", "plan_cuts", "resolve_shot", "ease", "fbm",
           "value_noise", "MoveError", "MOVE_TYPES", "WIDE_MOVES", "EASINGS"]
