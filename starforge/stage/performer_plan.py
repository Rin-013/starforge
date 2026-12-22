"""Performance planned once per actor (part of ``PerformanceController``): idle, gaze, talking, blinks, expressions."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping

import numpy as np

from . import ik
from .performer_rig import _clamp, _env, _Rig, _seed_int


class PlanningLayers:
    """Idle, gaze, talking, blinks and expressions of ``PerformanceController``."""

    # idle --------------------------------------------------------------------------------------
    def _build_idle(self, r: _Rig):
        rng = random.Random(_seed_int(self.seed, r.id, "idle"))
        idle = self.rules["idle"]
        lo, hi = idle["breath_period_s"]
        self.idle_params[r.id] = {
            "breath_period": lo + (hi - lo) * rng.random(),
            "breath_phase": rng.random() * 2 * math.pi,
            "sway": [(p * (0.85 + 0.3 * rng.random()), rng.random() * 2 * math.pi, w)
                     for p, w in zip(idle["sway_periods_s"], (1.0, 0.55, 0.35))],
            "head": [(p * (0.8 + 0.4 * rng.random()), rng.random() * 2 * math.pi, rng.random() * 2 * math.pi,
                      rng.random() * 2 * math.pi) for p in idle["head_micro_periods_s"]],
            "arm": [(3.1 + 2.0 * rng.random(), rng.random() * 2 * math.pi) for _ in range(4)],
        }

    def _sway(self, r: _Rig, t: float) -> float:
        p = self.idle_params[r.id]
        tot = sum(w for _, _, w in p["sway"])
        return sum(w * math.sin(2 * math.pi * t / per + ph) for per, ph, w in p["sway"]) / tot

    # gaze ------------------------------------------------------------------------------------
    def _speaker_at(self, t: float) -> str | None:
        cur = None
        for l in self.lines:
            st = float(l.get("start", 0))
            if st <= t < st + float(l.get("duration", 0)):
                cur = str(l.get("speaker", "")).lower()
        return cur

    def _gaze_angles(self, r: _Rig, target) -> tuple[float, float] | None:
        if target == "forward":
            return 0.0, 0.0
        pos = self._target_pos(target)
        if pos is None:
            return None
        d = r.to_actor(pos) - r.eye
        if np.linalg.norm(d) < 1e-6:
            return None
        g = self.rules["gaze"]
        yaw = math.degrees(math.atan2(-d[0], d[1]))
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        if isinstance(target, str) and target.lower() in self.by_id and g.get("person_yaw_limit"):
            # presenters "cheat out" toward the audience: a look at a neighbour turns the face at most
            # person_yaw_limit off the lens side, so a listener's close-up stays a 3/4 view, not a profile
            lim = float(g["person_yaw_limit"])
            yaw = _clamp(yaw, -lim, lim)
        return (_clamp(yaw, -g["total_yaw_limit"], g["total_yaw_limit"]),
                _clamp(pitch, -g["total_pitch_limit"], g["total_pitch_limit"]))

    def _build_gaze(self, r: _Rig):
        g = self.rules["gaze"]
        rid = r.id.lower()
        events: list[tuple[float, Any, str]] = []
        explicit = [c for c in self.doc.get("gaze") or [] if isinstance(c, Mapping)
                    and str(c.get("actor", "")).lower() == rid]
        for c in explicit:
            events.append((float(c.get("time", c.get("at", 0.0))), c.get("target"), "cue"))
        # '*listeners' rule 'speaker': an actor with its own gaze cues still follows whoever speaks outside them
        # (a cue holds until its 'until', else until the actor's next cue). Without the rule such an actor kept
        # its last cue's target (or the lens) through everyone else's lines.
        follow = any(isinstance(c, Mapping) and c.get("actor") == "*listeners" and c.get("rule") == "speaker"
                     for c in self.doc.get("gaze") or [])
        spans = []
        if explicit and follow:
            starts = sorted(float(c.get("time", c.get("at", 0.0))) for c in explicit)
            for c in explicit:
                a = float(c.get("time", c.get("at", 0.0)))
                u = c.get("until")
                b = float(u) if isinstance(u, (int, float)) and not isinstance(u, bool) and u > a else                     next((x for x in starts if x > a + 1e-9), float("inf"))
                spans.append((a, b))

        def held(t):
            return any(a - 1e-9 <= t < b for a, b in spans)

        for l in self.lines:
            st = float(l.get("start", 0))
            spk = str(l.get("speaker", "")).lower()
            if spk == rid:
                if not any(abs(e[0] - st) < 0.35 for e in events if e[2] == "cue"):
                    events.append((st, l.get("look_at") or g["default_speaker_target"], "line"))
            elif not explicit:
                events.append((st + g["listener_delay_s"], spk, "listener"))
            elif follow and not held(st + g["listener_delay_s"]):
                events.append((st + g["listener_delay_s"], spk, "listener"))
        for _a, b in spans:          # a cue ends while someone else talks: back to listening to them
            if b == float("inf") or held(b):
                continue
            talking = [l for l in self.lines if float(l.get("start", 0)) <= b < float(l.get("start", 0)) +
                       float(l.get("duration", 0)) and str(l.get("speaker", "")).lower() != rid]
            if talking:
                cur = max(talking, key=lambda l: float(l.get("start", 0)))
                events.append((b, str(cur.get("speaker", "")).lower(), "listener"))
        # gesture gaze overrides (windows)
        windows = []
        for cu in self.cues[r.id]:
            mode = cu.gdef.get("gaze")
            if mode == "target" or (mode == "target_if_given" and cu.target is not None and
                                    cu.target != cu.gdef.get("default_target")):
                if cu.target is not None:
                    windows.append((cu.t_start, cu.t_hold_end + 0.15, cu.target))
        events.sort(key=lambda e: e[0])
        base: list[tuple[float, Any]] = [(-1e9, g["default_idle_target"])]
        for t, tgt, _ in events:
            if self._gaze_angles(r, tgt) is None and tgt not in ("speaker",):
                self._warn("W_STAGE_UNKNOWN_TARGET", f"/gaze/{r.id}", "gaze target has no position; kept previous",
                           got=tgt)
                continue
            base.append((t, tgt))
        base = self._prop_glances(r, base)

        def base_target(t):
            cur = base[0][1]
            for bt, tg in base:
                if bt <= t:
                    cur = tg
            return cur

        change_times = sorted({t for t, _ in base[1:]} | {w[0] for w in windows} | {w[1] for w in windows})

        def target_at(t):
            for w0, w1, tg in windows:
                if w0 <= t < w1:
                    return tg
            return base_target(t)

        def angles_at(t):
            tg = target_at(t)
            if tg == "speaker":
                tg = self._speaker_at(t) or g["default_idle_target"]
            a = self._gaze_angles(r, tg)
            return a if a is not None else (0.0, 0.0)

        y0, p0 = angles_at(-1e8)
        seq = [(-1e9, y0, p0, target_at(-1e8))]
        for ct in change_times:
            y, p = angles_at(ct + 1e-6)
            if abs(y - seq[-1][1]) > 1e-6 or abs(p - seq[-1][2]) > 1e-6:
                seq.append((ct, y, p, target_at(ct + 1e-6)))
        ramp = g["ramp_s"]
        pg = g.get("prop_glance") or {}
        ease = float(pg.get("ease_s", 0.0) or 0.0)
        # per segment: "normal" (people, the lens), "prop" (a full glance at a prop the shot shows, or
        # when no shot says otherwise) or "subtle" (the prop is out of frame in this actor's single)
        modes = []
        for i, s in enumerate(seq):
            if not self._is_prop_target(s[3]):
                modes.append("normal")
                continue
            t_end = seq[i + 1][0] if i + 1 < len(seq) else s[0] + float(pg.get("hold_s", 1.6) or 1.6)
            modes.append("subtle" if self._glance_offscreen(r, s[3], s[0], t_end) else "prop")

        def knots(values, *, eased=True):
            ks = [(-1e9, values[0]), (-1e8, values[0])]
            for i in range(1, len(seq)):
                ct = seq[i][0]
                a, b = values[i - 1], values[i]
                if eased and ease > ramp and (modes[i] != "normal" or modes[i - 1] != "normal"):
                    # into / out of a prop glance: an ease-in-out move (smootherstep) over ease_s, so the
                    # head travels over ~0.5 s instead of snapping (the springs only smooth the corners)
                    n = 8
                    for k in range(n + 1):
                        u = k / n
                        ks.append((ct + ease * u, a + (b - a) * u * u * u * (u * (u * 6 - 15) + 10)))
                else:
                    ks.append((ct, a))
                    ks.append((ct + ramp, b))
            return ks

        yaws = [s[1] for s in seq]
        pitches = [s[2] for s in seq]
        links = {}
        sub = pg.get("subtle") or {}
        for link in ("root", "spine", "chest", "neck", "head"):
            yv, pv = [], []
            for v_y, v_p, mode in zip(yaws, pitches, modes):
                if mode == "subtle":
                    # eye line drop (the eyes take the rest) and a small nod toward the prop
                    if link == "head":
                        nod = float(sub.get("head_pitch_deg", 7.0))
                        ym = float(sub.get("yaw_max_deg", 6.0))
                        yv.append(_clamp(v_y * float(sub.get("yaw_share", 0.12)), -ym, ym))
                        pv.append(_clamp(v_p, -nod, nod) if v_p < 0 else _clamp(v_p * 0.3, 0.0, nod))
                    else:
                        yv.append(0.0)
                        pv.append(0.0)
                    continue
                src = pg if mode == "prop" and pg.get("yaw_shares") else g
                ys = src["yaw_shares"].get(link, 0.0)
                yl = src["yaw_limits"].get(link, 0.0)
                ps = src["pitch_shares"].get(link, 0.0)
                pl = src["pitch_limits"].get(link, 0.0)
                if mode == "prop" and "total_pitch_limit" in pg:
                    v_p = _clamp(v_p, -float(pg["total_pitch_limit"]), float(pg["total_pitch_limit"]))
                yv.append(_clamp(v_y * ys, -yl, yl))
                pv.append(_clamp(v_p * ps, -pl, pl))
            links[link] = (knots(yv), knots(pv))
        # how much of a prop glance is in effect (0..1, eased like the move): the head limiter blends its
        # posture limits with it so a limit never switches in one frame
        prop_w = []
        hold_off = ease + float(pg.get("release_s", 0.6) or 0.0)
        for t_, v_ in knots([0.0 if m == "normal" else 1.0 for m in modes]):
            prop_w.append((t_, v_))
        # the tighter limits are released only after the head has come back (release_s after the ease)
        prop_w = self._delay_falls(prop_w, hold_off)
        subtle = any(m == "subtle" for m in modes)
        # micro-saccades (fast steps), precomputed over the program
        rng = random.Random(_seed_int(self.seed, r.id, "saccade"))
        ms = g["micro_saccade"]
        sacc_y = [(-1e9, 0.0)]
        sacc_p = [(-1e9, 0.0)]
        t = rng.uniform(*ms["interval_s"])
        while t < self.duration + 30:
            vy = rng.uniform(-1, 1) * ms["yaw_deg"]
            vp = rng.uniform(-1, 1) * ms["pitch_deg"]
            sacc_y += [(t, sacc_y[-1][1]), (t + 0.02, vy)]
            sacc_p += [(t, sacc_p[-1][1]), (t + 0.02, vp)]
            t += rng.uniform(*ms["interval_s"])
        self.gaze[r.id] = {"links": links, "total": (knots(yaws, eased=False), knots(pitches, eased=False)),
                           "seq": seq, "modes": modes, "prop_w": prop_w, "subtle": subtle,
                           "sacc": (sacc_y, sacc_p), "target_at": target_at}

    @staticmethod
    def _delay_falls(ks: list, delay: float) -> list:
        """Piecewise-linear 0/1 knots with every falling segment shifted ``delay`` later."""
        if delay <= 0:
            return ks
        out = [ks[0]]
        for (t0, v0), (t1, v1) in zip(ks, ks[1:]):
            if v1 < v0:
                out.append((t0 + delay, v0))
                out.append((t1 + delay, v1))
            else:
                out.append((t1, v1))
        out.sort(key=lambda k: k[0])
        return out

    def _glance_offscreen(self, r: _Rig, target, t0: float, t1: float) -> bool:
        """True when ``glance_hints`` frame this actor in a single over most of the glance ``[t0, t1)`` and
        that framing does not show ``target`` (gaze.prop_glance.subtle.min_overlap of the glance)."""
        hints = self.glance_hints.get(r.id.lower())
        if not hints or not isinstance(target, str):
            return False
        span = max(1e-6, min(t1, t0 + 10.0) - t0)
        frac = float(((self.rules["gaze"].get("prop_glance") or {}).get("subtle") or {}).get("min_overlap", 0.4))
        hidden = 0.0
        for w in hints:
            a, b = max(t0, float(w.get("t0", 0.0))), min(t0 + span, float(w.get("t1", 0.0)))
            if b > a and target.lower() not in {str(v).lower() for v in w.get("visible") or ()}:
                hidden += b - a
        return hidden >= frac * span

    def _is_prop_target(self, tgt) -> bool:
        """A thing (prop, monitor, desk...) rather than the lens or a person."""
        if not isinstance(tgt, str):
            return False
        n = tgt.lower()
        return not (n in ("forward", "speaker") or "camera" in n or n in self.by_id)

    def _prop_glances(self, r: _Rig, base: list) -> list:
        """A presenter who talks *about* a prop does not stare at it for the whole line: during their own
        lines a prop target becomes glances (``gaze.prop_glance.hold_s``) that alternate with the return
        target (the lens) for ``away_s``, so the face stays readable on singles."""
        pg = self.rules["gaze"].get("prop_glance") or {}
        hold, away = float(pg.get("hold_s", 0.0) or 0.0), float(pg.get("away_s", 0.0) or 0.0)
        if hold <= 0 or away <= 0:
            return base
        ret = pg.get("return_target", "camera")
        if self._target_pos(ret) is None:
            return base
        rid = r.id.lower()
        own = [(float(l.get("start", 0)), float(l.get("start", 0)) + float(l.get("duration", 0)))
               for l in self.lines if str(l.get("speaker", "")).lower() == rid]
        out = []
        for i, (t0, tgt) in enumerate(base):
            out.append((t0, tgt))
            if not self._is_prop_target(tgt):
                continue
            t_next = base[i + 1][0] if i + 1 < len(base) else float("inf")
            for a, b in own:
                lo, hi = max(t0, a), min(t_next, b)
                if hi - lo < hold + float(pg.get("min_away_s", 0.8)):
                    continue
                if lo > t0 + 1e-6:      # line starts inside the prop span: glance first, then return
                    out.append((lo, tgt))
                t = lo + hold
                while t < hi - 0.6:
                    out.append((t, ret))
                    t2 = t + away
                    if t2 >= hi - 0.6:
                        break
                    out.append((t2, tgt))
                    t = t2 + hold
                if hi + 1.0 < t_next:    # after the line: back to the prop until the next cue
                    out.append((hi, tgt))
        out.sort(key=lambda e: e[0])
        return out

    # talking -----------------------------------------------------------------------------------
    def _build_talking(self, r: _Rig):
        tk = self.rules["talking"]
        rng = random.Random(_seed_int(self.seed, r.id, "beats"))
        beats = []
        reactions = []
        rid = r.id.lower()
        for l in self.lines:
            st = float(l.get("start", 0))
            dur = float(l.get("duration", 0))
            spk = str(l.get("speaker", "")).lower()
            emph = 1.3 if "!" in str(l.get("text", "")) else 1.0
            if spk == rid:
                t = st + tk["onset_delay_s"]
                k = 0
                while t < st + dur - 0.3:
                    amp = rng.uniform(*tk["beat_pitch_deg"]) * (1.25 if k == 0 else 1.0) * emph
                    roll = rng.uniform(*tk["beat_roll_deg"]) * (1 if rng.random() < 0.5 else -1)
                    yaw = rng.uniform(*tk["beat_yaw_deg"]) * (1 if rng.random() < 0.5 else -1)
                    beats.append((t, amp, roll, yaw))
                    t += rng.uniform(*tk["beat_interval_s"])
                    k += 1
            else:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                reactions.append((st + 0.15 + 0.2 * rng.random(), sign))
        self.beats[r.id] = beats
        self.reactions[r.id] = reactions

    # blinks ------------------------------------------------------------------------------------
    def _build_blinks(self, r: _Rig):
        b = self.rules["blink"]
        rid = r.id.lower()
        doc_blinks = [float(e.get("time", 0)) for e in self.doc.get("expressions") or []
                      if isinstance(e, Mapping) and str(e.get("actor", "")).lower() == rid
                      and str(e.get("expression", "")).lower() == "blink"]
        times: list[float] = []
        if doc_blinks:
            times = list(doc_blinks)
        else:
            rng = random.Random(_seed_int(self.seed, r.id, "blink"))
            t = rng.uniform(*b["first_s"])
            horizon = self.duration + 30.0
            while t < horizon:
                times.append(t)
                if rng.random() < b["double_probability"]:
                    times.append(t + 0.28 + 0.08 * rng.random())
                t += rng.uniform(*b["interval_s"])
        # blinks on large gaze shifts (these win over nearby stochastic blinks)
        seq = self.gaze[r.id]["seq"]
        forced = []
        for i in range(1, len(seq)):
            dy = seq[i][1] - seq[i - 1][1]
            dp = seq[i][2] - seq[i - 1][2]
            if math.hypot(dy, dp) >= b["gaze_shift_deg"]:
                forced.append(seq[i][0] + b["gaze_blink_lead_s"])
        gap = b["min_gap_s"]
        times = [t for t in times if all(abs(t - f) >= gap for f in forced)] + forced
        times.sort()
        merged: list[float] = []
        for t in times:
            if merged and t - merged[-1] < gap:
                if t in forced and merged[-1] not in forced:
                    merged[-1] = t
                continue
            merged.append(t)
        self.blinks[r.id] = merged

    def blink_weight(self, actor_id: str, t: float) -> float:
        b = self.rules["blink"]
        c, h, o = b["close_s"], b["hold_s"], b["open_s"]
        w = 0.0
        for bt in self.blinks.get(actor_id, ()):
            if bt > t:
                break
            tau = t - bt
            if tau < c:
                w = max(w, ik.smoothstep(tau / c))
            elif tau < c + h:
                w = 1.0
            elif tau < c + h + o:
                w = max(w, 1.0 - ik.smoothstep((tau - c - h) / o))
        return float(_clamp(w, 0.0, 1.0))

    # expressions -------------------------------------------------------------------------------
    def _build_expressions(self, r: _Rig):
        ex = self.rules["expressions"]
        rid = r.id.lower()
        spans = []
        cues = [e for e in self.doc.get("expressions") or [] if isinstance(e, Mapping)
                and str(e.get("actor", "")).lower() == rid and str(e.get("expression", "")).lower() != "blink"]
        if cues:
            for e in cues:
                t0 = float(e.get("time", 0))
                t1 = float(e.get("until", t0 + 2.0))
                spans.append((t0, t1, str(e.get("expression", "neutral")).lower(), float(e.get("weight", ex["weight"]))))
        else:
            for l in self.lines:
                if str(l.get("speaker", "")).lower() == rid and l.get("expression"):
                    t0 = float(l.get("start", 0))
                    spans.append((t0, t0 + float(l.get("duration", 0)), str(l["expression"]).lower(), ex["weight"]))
        self.expr_spans[r.id] = spans

    def _expressions(self, r: _Rig, t: float, cues: list) -> dict[str, float]:
        ex = self.rules["expressions"]
        out: dict[str, float] = {}
        fade = ex["fade_s"]
        for t0, t1, name, w in self.expr_spans[r.id]:
            mapped = ex["map"].get(name, name)
            if not mapped:
                continue
            e = _env(t, t0, t1, fade, fade) * w
            if e > 0:
                out[mapped] = max(out.get(mapped, 0.0), e)
        for cu, _ in cues:
            for name, w in (cu.gdef.get("expression") or {}).items():
                e = cu.envelope(t) * float(w)
                if e > 0:
                    out[name] = max(out.get(name, 0.0), e)
        return {k: float(_clamp(v, 0.0, 1.0)) for k, v in out.items()}
