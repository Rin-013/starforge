"""Layered, data-driven performance controller for stage actors (pure: no ``bpy``).

``PerformanceController(actors, doc, *, targets, seed=0, rules=None).evaluate(t)`` returns, per
actor, normalized-humanoid local bone rotations plus root offset/yaw, eye yaw/pitch, expression
weights and a blink weight. ``evaluate`` is a pure function of ``t`` (everything stochastic is
seeded and precomputed in the constructor), so frames can be rendered in any order.

Rotation convention (stage contract)
------------------------------------
Every quaternion ``[w, x, y, z]`` is a bone's rotation relative to its parent, written in the
**actor frame at rest** (+X actor's right, +Y forward, +Z up) with each bone's rest orientation
counting as identity. The world delta of a bone is ``Q_bone = Q_parent * q_bone`` (root yaw
included in ``Q_hips``) and a joint's position is ``p_child = p_parent + R(Q_parent)(J_child -
J_parent)`` with ``J`` the rest joint positions in the actor frame. ``bpy_actor`` converts these to
Blender pose rotations through each bone's rest matrix, so the same quaternion means the same
motion on every avatar regardless of bone roll or VRM version.

Layers, in order: base stance (per seat) -> idle (breathing, weight shift, micro head motion) ->
gestures (``data/gestures.json``: anticipation -> stroke -> hold -> recovery, analytic
spring-damper overshoot with per-joint lag; two-bone IK for hand targets) -> gaze (eyes fast,
head/neck/chest slower and partial, limits, micro-saccades) -> talking (speaker beats, listener
reactions) -> blinks (seeded, plus on large gaze shifts) -> motion clips and poses (``motion.py``).
"""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import ik
from .ik import qconj, qidentity, qmul, qnormalize, qrot, quat_axis_angle, quat_from_rotvec, normalize, vec
from .motion import MotionLayer
from .performer_limbs import LimbPosing
from .performer_plan import PlanningLayers
from .performer_rig import (  # noqa: F401
    _clamp, _Cue, _env, _euler, _mirror_dir, _pulse, _Rig, _seed_int, CANON_ORDER, CANON_PARENT, implemented_gestures,
    load_gesture_library, load_rules, PerformanceError, SIDES, TORSO_BONES)


# ---------------------------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------------------------

class PerformanceController(PlanningLayers, LimbPosing):
    """See module docstring. ``actors``: ``[{id, mark, skeleton, measure?, desk?, eye_mode?}]``."""

    def __init__(self, actors: Sequence[Mapping], doc: Mapping | None, *, targets: Mapping | None = None,
                 seed: int = 0, rules: Mapping | str | Path | None = None,
                 gestures: Mapping | str | Path | None = None, glance_hints: Mapping | None = None):
        """``glance_hints`` (optional): ``{actor_id: [{"t0", "t1", "visible": [prop names]}]}`` - the windows
        in which this actor is framed in a single (med/cu) and which props that framing shows. A prop glance
        inside such a window whose prop is not in frame becomes a subtle glance (eye line drop + small
        nod) instead of a full head turn toward something the viewer cannot see."""
        self.rules = load_rules(rules)
        self.glance_hints = {str(k).lower(): [dict(w) for w in (v or ()) if isinstance(w, Mapping)]
                             for k, v in (glance_hints or {}).items()}
        self.library = gestures if isinstance(gestures, Mapping) and "gestures" in gestures \
            else load_gesture_library(gestures)
        self.doc = doc or {}
        self.seed = int(seed)
        self.warnings: list[dict] = []
        if not actors:
            raise PerformanceError("E_BAD_ARGUMENT", "/actors", "at least one actor is required")
        self.rigs = [_Rig(a, i, self.rules) for i, a in enumerate(actors)]
        self.by_id = {r.id.lower(): r for r in self.rigs}
        if len(self.by_id) != len(self.rigs):
            raise PerformanceError("E_DUPLICATE_ID", "/actors", "actor ids must be unique ignoring case")
        self.targets = {str(k): vec(v) for k, v in (targets or {}).items()}
        for r in self.rigs:
            self.targets.setdefault(r.id, r.to_world(r.eye))
            self.targets.setdefault(r.id.lower(), r.to_world(r.eye))
        self.duration = float(self.doc.get("duration") or 0.0) or self.rules.get("default_duration_s", 60.0)
        self.lines = sorted([l for l in self.doc.get("lines") or [] if isinstance(l, Mapping)],
                            key=lambda l: float(l.get("start", 0.0)))
        self.duration = max(self.duration, max((float(l.get("start", 0)) + float(l.get("duration", 0))
                                                for l in self.lines), default=0.0))
        for r in self.rigs:
            self._setup_desk(r, actors[r.index])
        self.cues: dict[str, list[_Cue]] = {r.id: [] for r in self.rigs}
        self._build_cues()
        self.gaze: dict[str, dict] = {}
        self.blinks: dict[str, list[float]] = {}
        self.beats: dict[str, list[tuple]] = {}
        self.reactions: dict[str, list[tuple]] = {}
        self.expr_spans: dict[str, list[tuple]] = {}
        self.idle_params: dict[str, dict] = {}
        for r in self.rigs:
            self._build_idle(r)
            self._build_gaze(r)
            self._build_talking(r)
            self._build_blinks(r)
            self._build_expressions(r)
        self.motion = MotionLayer(self.doc.get("motion_cues"), self.by_id)

    # -----------------------------------------------------------------------------------------
    # setup
    # -----------------------------------------------------------------------------------------
    def _warn(self, code: str, path: str, message: str, **extra):
        w = {"code": code, "severity": "warning", "path": path, "message": message, **extra}
        if w not in self.warnings:
            self.warnings.append(w)

    def _setup_desk(self, r: _Rig, actor: Mapping):
        seats = self.rules["seats"]
        desk = actor.get("desk") or (r.mark.get("desk") if isinstance(r.mark.get("desk"), Mapping) else None)
        info = None
        if isinstance(desk, Mapping) and "top_z" in desk:
            top = float(desk["top_z"]) - float(r.P[2])  # world -> actor-frame height
            if "near_dist" in desk:
                near = float(desk["near_dist"])
            elif "front_y" in desk:
                # front edge (camera side) in world y; the near edge is one desk depth behind it
                front = r.to_actor([r.P[0], float(desk["front_y"]), 0.0])[1]
                near = front - float(desk.get("depth", 2 * seats["desk_half_depth_m"]))
            else:
                near = 0.2 * r.scale
            info = {"top_z": top, "near": near}
        elif "desk" in self.targets:
            d = r.to_actor(self.targets["desk"])
            info = {"top_z": float(d[2]), "near": float(d[1]) - seats["desk_half_depth_m"]}
        if info is not None:
            lo, hi = seats["desk_height_range_m"]
            ok = (lo * r.scale <= info["top_z"] <= hi * r.scale + 0.5) and \
                 (-0.1 <= info["near"] <= seats["desk_max_distance_m"])
            info["usable"] = bool(ok)
            info["near"] = max(info["near"], 0.08 * r.scale)
        r.desk = info

    def _desk_point(self, r: _Rig, side: str) -> tuple[np.ndarray, bool]:
        seats = self.rules["seats"]
        if r.desk and r.desk.get("usable"):
            top, near, real = r.desk["top_z"], r.desk["near"], True
        else:
            vd = self.rules["virtual_desk"]
            top, near, real = vd["top_z_m"] * r.scale, vd["near_dist_m"] * r.scale, False
        a = r.arm.get(side)
        sx = r.J[a["U"]][0] if a else (0.2 if side == "right" else -0.2)
        inward = seats["desk_hand_inward_m"] * r.scale
        x = sx - math.copysign(inward, sx)
        y = near + seats["desk_hand_inset_m"] * r.scale
        if a is not None:
            # keep the contact reachable: pull it toward the actor, never in front of the near edge
            S = r.J[a["U"]]
            reach = 0.93 * (a["l1"] + a["l2"]) + 0.5 * a["hand_len"]
            dz = S[2] - (top + seats["desk_hand_clearance_m"] * r.scale)
            dx = x - S[0]
            room = reach * reach - dz * dz - dx * dx
            y_max = S[1] + math.sqrt(room) if room > 0 else -1e9
            if y > y_max:
                y = max(near + 0.03 * r.scale, y_max)
        return np.array([x, y, top]), real

    def _desk_lean_deg(self, r: _Rig, side: str) -> float:
        """Forward lean (deg, about the hips) an actor needs so a hand reaches its desk contact.
        Pure function of the rest skeleton; cached."""
        key = (r.id, side)
        cache = self.__dict__.setdefault("_lean_cache", {})
        if key in cache:
            return cache[key]
        a = r.arm.get(side)
        if a is None:
            cache[key] = 0.0
            return 0.0
        T, _ = self._desk_point(r, side)
        Tw = T - np.array([0.0, 0.8 * a["hand_len"], -self.rules["seats"]["desk_hand_clearance_m"] * r.scale])
        S, H = r.J[a["U"]], r.J["hips"]
        reach = 0.97 * (a["l1"] + a["l2"])
        lim = float(self.rules["seats"].get("max_reach_lean_deg", 24.0))
        theta = 0.0
        while theta < lim:
            Sp = H + qrot(quat_axis_angle((1, 0, 0), -math.radians(theta)), S - H)
            if np.linalg.norm(Tw - Sp) <= reach:
                break
            theta += 0.5
        cache[key] = theta
        return theta

    def _resolve_gesture(self, name: str) -> tuple[str, dict] | None:
        lib = self.library
        n = str(name)
        if n in lib["gestures"]:
            return n, lib["gestures"][n]
        if n in lib["aliases"]:
            real = lib["aliases"][n]
            g = copy.deepcopy(lib["gestures"][real])
            if n.endswith("_right"):
                g["side"] = "right"
            elif n.endswith("_left"):
                g["side"] = "left"
            return real, g
        return None

    def _build_cues(self):
        perf = [c for c in self.doc.get("performance") or [] if isinstance(c, Mapping)]
        inten = self.rules["intensity"]
        for i, c in enumerate(perf):
            actor = str(c.get("actor", "")).lower()
            r = self.by_id.get(actor)
            if r is None:
                self._warn("W_STAGE_UNKNOWN_ACTOR", f"/performance/{i}/actor", "cue for an actor not on stage",
                           got=c.get("actor"))
                continue
            self._add_cue(r, c.get("gesture", "idle"), c.get("time", c.get("at", 0.0)), c.get("hold"),
                          c.get("intensity"), c.get("side"), c.get("target"), c.get("count"),
                          f"/performance/{i}")
        for i, l in enumerate(self.lines):
            g = l.get("gesture")
            r = self.by_id.get(str(l.get("speaker", "")).lower())
            if not g or r is None or g == "idle":
                continue
            st = float(l.get("start", 0.0))
            if any(abs(cu.t - st) < 0.35 and cu.name == self._canon_name(g) for cu in self.cues[r.id]):
                continue
            self._add_cue(r, g, st, None, inten["default"], None, l.get("look_at"), None, f"/lines/{i}/gesture")
        # listener nods (only when the plan did not already carry nods for that actor)
        tk = self.rules["talking"]
        for r in self.rigs:
            if any(cu.name == "nod" for cu in self.cues[r.id]):
                continue
            rng = random.Random(_seed_int(self.seed, r.id, "listener_nods"))
            for l in self.lines:
                if str(l.get("speaker", "")).lower() == r.id.lower():
                    continue
                end = float(l.get("start", 0)) + float(l.get("duration", 0))
                if rng.random() < tk["listener_nod_probability"]:
                    t = end + tk["listener_nod_delay_s"] * (0.6 + 0.8 * rng.random())
                    if not any(cu.t_start - 0.2 <= t <= cu.t_end for cu in self.cues[r.id]):
                        self._add_cue(r, "nod", t, 0.4, 0.55 + 0.2 * rng.random(), None, None, 1, "auto:listener_nod")
        for r in self.rigs:
            self.cues[r.id].sort(key=lambda c: (c.t, c.name))

    def _canon_name(self, name) -> str:
        res = self._resolve_gesture(name)
        return res[0] if res else str(name)

    def _add_cue(self, r: _Rig, name, t, hold, intensity, side, target, count, path):
        res = self._resolve_gesture(name)
        if res is None:
            self._warn("W_STAGE_UNKNOWN_GESTURE", path, "gesture not in the stage library; ignored", got=name)
            return
        gname, gdef = res
        inten = self.rules["intensity"]
        intensity = float(inten["default"] if intensity is None else intensity)
        hold = float(self.rules.get("default_hold_s", 0.6) if hold is None else hold)
        tgt = target if target not in (None, "") else gdef.get("default_target")
        if target in (None, "") and tgt is not None and self._target_pos(tgt) is None:
            # a default target this stage does not have (e.g. no screen of that name): the first fallback
            # the stage does have
            tgt = next((alt for alt in gdef.get("fallback_targets") or () if self._target_pos(alt) is not None), tgt)
        if isinstance(tgt, str) and tgt.lower() == r.id.lower():
            # a cue aimed at the actor's own head (e.g. a line whose look_at names its speaker) would fold the
            # arm back into the face: use the gesture's default target instead
            dt = gdef.get("default_target")
            tgt = dt if isinstance(dt, str) and dt.lower() != r.id.lower() else None
        side = side or gdef.get("side", "right")
        if side == "auto":
            side = "right"
            pos = self._target_pos(tgt) if tgt else None
            if pos is not None:
                side = "left" if r.to_actor(pos)[0] < 0 else "right"
        if side not in ("left", "right", "both"):
            side = "right"
        try:
            cnt = int(count) if count is not None else None
        except (TypeError, ValueError):
            cnt = None
        self.cues[r.id].append(_Cue(gname, gdef, float(t), hold, intensity, side, tgt, cnt, path))

    def _target_pos(self, name) -> np.ndarray | None:
        if name is None:
            return None
        if isinstance(name, (list, tuple)) and len(name) == 3:
            return vec(name)
        n = str(name)
        if n in self.targets:
            return self.targets[n]
        if n.lower() in self.targets:
            return self.targets[n.lower()]
        return None

    # -----------------------------------------------------------------------------------------
    # evaluation
    # -----------------------------------------------------------------------------------------
    def _spring(self, group: str, scale=(1.0, 1.0)) -> tuple[float, float, float]:
        sp = self.rules["springs"][group]
        return (2 * math.pi * sp["freq_hz"] * scale[0], _clamp(sp["damping"] * scale[1], 0.2, 0.98),
                sp.get("delay_s", 0.0))

    def _filtered(self, knots, t, group, scale=(1.0, 1.0), clamp_hi=None) -> float:
        w, z, d = self._spring(group, scale)
        v = ik.spring_filter_pwl(knots, t - d, w, z)
        mo = self.rules["max_overshoot"]
        v = _clamp(v, -mo, 1.0 + mo)
        if clamp_hi is not None:
            v = min(v, clamp_hi)
        return v

    def _gaze_filtered(self, r: _Rig, t: float) -> dict:
        g = self.rules["gaze"]
        gz = self.gaze[r.id]
        out = {}
        for link, (ky, kp) in gz["links"].items():
            sp = g["springs"].get(link) or g["springs"]["chest"]
            w, z, d = 2 * math.pi * sp["freq_hz"], sp["damping"], sp["delay_s"]
            out[link] = (ik.spring_filter_pwl(ky, t - d, w, z), ik.spring_filter_pwl(kp, t - d, w, z))
        sp = g["springs"]["eyes"]
        w, z = 2 * math.pi * sp["freq_hz"], sp["damping"]
        ky, kp = gz["total"]
        out["eyes_total"] = (ik.spring_filter_pwl(ky, t, w, z), ik.spring_filter_pwl(kp, t, w, z))
        sy, spp = gz["sacc"]
        # only the steps near t matter; slice for speed
        out["sacc"] = (self._recent_steps(sy, t, w * 2, 0.95), self._recent_steps(spp, t, w * 2, 0.95))
        return out

    @staticmethod
    def _recent_steps(knots, t, w, z) -> float:
        # find the last few knots before t; earlier steps have settled
        idx = 0
        lo, hi = 0, len(knots)
        while lo < hi:
            mid = (lo + hi) // 2
            if knots[mid][0] <= t:
                lo = mid + 1
            else:
                hi = mid
        idx = max(0, lo - 6)
        sub = [(knots[idx][0] - 1.0, knots[idx][1])] + list(knots[idx:lo + 1])
        return ik.spring_filter_pwl(sub, t, w, z)

    def active_cues(self, actor_id: str, t: float) -> list[_Cue]:
        return [c for c in self.cues.get(actor_id, []) if c.active(t)]

    def layer_weights(self, actor_id: str, t: float) -> dict[str, float]:
        """Unfiltered 0..1 blend weights of every layer for ``actor_id`` at ``t`` (for traces/QA)."""
        r = self.by_id[actor_id.lower()]
        speaking = any(str(l.get("speaker", "")).lower() == r.id.lower() and
                       float(l.get("start", 0)) <= t < float(l.get("start", 0)) + float(l.get("duration", 0))
                       for l in self.lines)
        g = 0.0
        for c in self.cues[r.id]:
            g = max(g, c.envelope(t))
        return {"base": 1.0, "idle": 1.0, "gesture": float(_clamp(g, 0, 1)), "gaze": 1.0,
                "talking": 1.0 if speaking else 0.0, "blink": self.blink_weight(r.id, t)}

    def describe(self, t: float) -> dict:
        """Trace data for ``performance_trace.json``."""
        out = {}
        for r in self.rigs:
            gz = self.gaze[r.id]
            tg = gz["target_at"](t)
            out[r.id] = {"gestures": [{"name": c.name, "side": c.side, "target": c.target,
                                       "envelope": round(c.envelope(t), 4)}
                                      for c in self.active_cues(r.id, t) if c.envelope(t) > 0],
                         "gaze_target": tg if isinstance(tg, str) else None,
                         "layers": {k: round(v, 4) for k, v in self.layer_weights(r.id, t).items()}}
        return out

    def evaluate(self, t: float) -> dict:
        t = float(t)
        return {r.id: self.motion.apply(r, t, self._evaluate_actor(r, t)) for r in self.rigs}

    def head_direction(self, actor_id: str, pose: Mapping) -> np.ndarray:
        """World unit vector the face points along for one evaluated actor pose (``evaluate(t)[id]``):
        the actor-frame forward (+Y) carried through the posed hips..head chain and the root yaw."""
        r = self.by_id[str(actor_id).lower()]
        q = {b: np.asarray(v, dtype=float) for b, v in (pose.get("bones") or {}).items()}
        root = pose.get("root") or {}
        Q, _ = r.fk(q, root.get("offset", [0.0, 0.0, 0.0]), float(root.get("yaw_deg", 0.0)), r.head_chain)
        hq = next((Q[b] for b in ("head", "neck", "hips") if b in Q), qidentity())
        d = qrot(hq, np.array([0.0, 1.0, 0.0]))
        w = d[0] * r.right + d[1] * r.fwd + d[2] * r.up
        n = float(np.linalg.norm(w))
        return w / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])

    def head_pitch_deg(self, actor_id: str, pose: Mapping) -> float:
        """Elevation of :meth:`head_direction` above the horizontal (negative = face toward the floor)."""
        d = self.head_direction(actor_id, pose)
        return math.degrees(math.asin(max(-1.0, min(1.0, float(d[2])))))

    # -----------------------------------------------------------------------------------------
    def _evaluate_actor(self, r: _Rig, t: float) -> dict:
        rules = self.rules
        idle = rules["idle"]
        rv: dict[str, np.ndarray] = {b: np.zeros(3) for b in TORSO_BONES}
        shoulder_raise = {"left": 0.0, "right": 0.0}
        root_off = np.zeros(3)
        root_yaw = 0.0
        stance = self.library["base_stances"].get(r.seat) or self.library["base_stances"]["stand"]

        # 1. base stance --------------------------------------------------------------------
        for b, pyr in (stance.get("torso") or {}).items():
            if b in rv:
                rv[b] += _euler(pyr)
        for s in SIDES:
            shoulder_raise[s] += float(stance.get("shoulders", 0.0))
        seats = rules["seats"]
        if r.seat == "desk" and stance.get("desk_arm") and r.desk and r.desk.get("usable"):
            lean = max(self._desk_lean_deg(r, s) for s in SIDES if s in r.arm) if r.arm else 0.0
            if lean <= self.rules["seats"].get("max_rest_lean_deg", 10.0):
                self._add_lean(rv, lean)
        if r.seat == "stool":
            seat_h = float(r.mark.get("seat_height", seats["stool_seat_height_m"] * r.scale))
            hip_target = seat_h + seats["stool_hip_above_seat_m"] * r.scale
            root_off[2] += min(0.0, hip_target - r.J["hips"][2])

        # 2. idle ---------------------------------------------------------------------------
        ip = self.idle_params[r.id]
        br = math.sin(2 * math.pi * t / ip["breath_period"] + ip["breath_phase"])
        brp = 0.5 * (1 + br)
        rv["chest"] += _euler([-idle["breath_chest_deg"] * br * 0.5, 0, 0])
        rv["upperChest"] += _euler([-idle["breath_upper_chest_deg"] * br * 0.5, 0, 0])
        rv["spine"] += _euler([-idle["breath_spine_deg"] * br * 0.5, 0, 0])
        for s in SIDES:
            shoulder_raise[s] += idle["breath_shoulder_deg"] * brp
        sw = self._sway(r, t)
        sway_x = idle["sway_hip_offset_m"] * r.scale * sw
        root_off[0] += sway_x
        rv["hips"] += _euler([0, idle["sway_yaw_deg"] * sw * 0.5, idle["sway_hip_roll_deg"] * sw])
        rv["spine"] += _euler([0, -idle["sway_yaw_deg"] * sw * 0.3, -idle["sway_spine_counter_deg"] * sw])
        rv["chest"] += _euler([0, 0, -idle["sway_chest_counter_deg"] * sw])
        hm = idle["head_micro_deg"]
        hp = ip["head"]
        tot = len(hp)
        mp = sum(math.sin(2 * math.pi * t / per + a) for per, a, _, _ in hp) / tot
        my = sum(math.sin(2 * math.pi * t / (per * 1.3) + b) for per, _, b, _ in hp) / tot
        mr = sum(math.sin(2 * math.pi * t / (per * 0.9) + c) for per, _, _, c in hp) / tot
        rv["head"] += _euler([hm["pitch"] * mp, hm["yaw"] * my, hm["roll"] * mr - idle["sway_head_counter_deg"] * sw])

        # 3. gestures (torso / root / shoulders now; arms after FK) -------------------------
        cues = [(c, self._intensity_scale(c)) for c in self.active_cues(r.id, t)]
        for cu, (arm_scale, add_scale) in cues:
            fs = cu.spring_scale
            for key_name, key, knots in cu.keys:
                if not key:
                    continue
                w_t = self._filtered(knots, t, "torso", fs) * add_scale
                w_r = self._filtered(knots, t, "root", fs) * add_scale
                w_s = self._filtered(knots, t, "shoulder", fs) * add_scale
                w_h = self._filtered(knots, t, "head", fs) * add_scale
                side = cu.side if cu.side in SIDES else "right"
                for b, pyr in (key.get("torso") or {}).items():
                    if b in rv:
                        rv[b] += _euler(pyr, side, w_h if b in ("neck", "head") else w_t)
                lean = 0.0
                for s_ in (SIDES if cu.side == "both" else (cu.side,)):
                    spec = self._arm_spec_for(key, cu, s_) if s_ in SIDES else None
                    if spec and (spec.get("ik") or {}).get("at") == "desk":
                        lean = max(lean, self._desk_lean_deg(r, s_))
                if lean > 0:
                    wl = self._filtered(knots, t, "torso", fs)
                    self._add_lean(rv, lean * _clamp(wl, 0.0, 1.0))
                ro = key.get("root") or {}
                if ro.get("offset"):
                    o = _mirror_dir(ro["offset"], side) * r.scale
                    root_off += o * w_r
                if ro.get("yaw"):
                    root_yaw += float(ro["yaw"]) * (1 if side == "right" else -1) * w_r
                sh = key.get("shoulders")
                if isinstance(sh, Mapping):
                    for k, deg in sh.items():
                        if k == "both":
                            for s in SIDES:
                                shoulder_raise[s] += float(deg) * w_s
                        elif k == "side" and cu.side in SIDES:
                            shoulder_raise[cu.side] += float(deg) * w_s
                        elif k == "side" and cu.side == "both":
                            for s in SIDES:
                                shoulder_raise[s] += float(deg) * w_s
                elif isinstance(sh, (int, float)):
                    for s in SIDES:
                        shoulder_raise[s] += float(sh) * w_s
            # turn toward the target (chest + root share)
            turn = cu.gdef.get("turn")
            if turn and cu.target is not None:
                ga = self._gaze_angles(r, cu.target)
                if ga is not None:
                    knots = cu.keys[-1][2]
                    w = self._filtered(knots, t, "torso", fs)
                    yaw = _clamp(ga[0], -turn.get("max_deg", 30), turn.get("max_deg", 30))
                    rv["chest"] += _euler([0, yaw * turn.get("chest_share", 0.0) * 0.6, 0], "right", w)
                    rv["spine"] += _euler([0, yaw * turn.get("chest_share", 0.0) * 0.4, 0], "right", w)
                    root_yaw += yaw * turn.get("root_share", 0.0) * self._filtered(knots, t, "root", fs)
            # oscillations
            for osc in cu.gdef.get("osc") or []:
                ch = str(osc.get("channel", ""))
                if not (ch.startswith("torso.") or ch == "shoulders" or ch == "root.z"):
                    continue
                v = self._osc_value(cu, osc, t) * add_scale
                if ch.startswith("torso."):
                    b = ch.split(".", 1)[1]
                    if b in rv:
                        ax = osc.get("axis", "pitch")
                        pyr = [v if ax == "pitch" else 0, v if ax == "yaw" else 0, v if ax == "roll" else 0]
                        rv[b] += _euler(pyr, cu.side if cu.side in SIDES else "right")
                elif ch == "shoulders":
                    for s in SIDES:
                        shoulder_raise[s] += v
                else:
                    root_off[2] += v

        # 4. talking ------------------------------------------------------------------------
        tk = rules["talking"]
        for bt, amp, roll, yaw in self.beats[r.id]:
            if bt - 0.01 <= t <= bt + 2.0:
                pv = _pulse(t - bt, tk["beat_rise_s"])
                rv["head"] += _euler([amp * pv, yaw * pv, roll * pv])
                rv["neck"] += _euler([amp * 0.35 * pv, 0, 0])
                rv["chest"] += _euler([amp * 0.15 * pv, 0, 0])
        for l in self.lines:
            if str(l.get("speaker", "")).lower() == r.id.lower():
                st = float(l.get("start", 0))
                e = _env(t, st, st + float(l.get("duration", 0)), tk["speaker_lean_rise_s"], 0.6)
                if e > 0:
                    rv["spine"] += _euler([tk["speaker_lean_deg"] * 0.5 * e, 0, 0])
                    rv["chest"] += _euler([tk["speaker_lean_deg"] * 0.5 * e, 0, 0])
                    rv["neck"] += _euler([-tk["speaker_lean_deg"] * 0.6 * e, 0, 0])
        for rt, sign in self.reactions[r.id]:
            if rt <= t <= rt + 3.0:
                pv = _pulse(t - rt, 0.45)
                root_off[0] += sign * tk["listener_shift_hip_m"] * r.scale * pv
                rv["hips"] += _euler([0, 0, sign * tk["listener_shift_deg"] * pv])
                rv["spine"] += _euler([0, 0, -sign * tk["listener_shift_deg"] * 0.7 * pv])

        # 5. gaze ---------------------------------------------------------------------------
        gz = self._gaze_filtered(r, t)
        gw = 1.0
        for cu, _ in cues:
            if "gaze_weight" in cu.gdef:
                w = _clamp(self._filtered(cu.keys[-1][2], t, "head", cu.spring_scale), 0.0, 1.0)
                gw = min(gw, 1.0 - (1.0 - float(cu.gdef["gaze_weight"])) * w)
        root_yaw += gz["root"][0] * gw
        for link in ("spine", "chest", "neck", "head"):
            if link not in gz or link not in rv:
                continue
            y, p = gz[link]
            rv[link] += _euler([-p * gw, y * gw, 0])

        # 6. torso FK -----------------------------------------------------------------------
        q: dict[str, np.ndarray] = {b: quat_from_rotvec(v) for b, v in rv.items() if b in r.J}
        for s in SIDES:
            sb = f"{s}Shoulder"
            if sb in r.J:
                ang = math.radians(shoulder_raise[s])
                q[sb] = quat_axis_angle((0, 1, 0), -ang if s == "right" else ang)
        # legs: keep thighs world-aligned (cancel hips rotation), compensate sway, seat pose
        self._legs(r, q, root_off, stance)
        Q, pos = r.fk(q, root_off, root_yaw)
        # posture limits on the head (face pitch toward the floor, roll off the vertical), blended toward
        # the tighter prop-glance limits while a glance is in effect
        self._limit_head(r, q, Q, ik.pwl(self.gaze[r.id]["prop_w"], t))

        # 7. arms ---------------------------------------------------------------------------
        for s in SIDES:
            if s not in r.arm:
                continue
            self._arm(r, s, t, q, Q, pos, cues, stance)

        # 8. eyes ---------------------------------------------------------------------------
        Q, _ = r.fk(q, root_off, root_yaw, r.head_chain)
        ey, ep = gz["eyes_total"]
        d = np.array([-math.sin(math.radians(ey)) * math.cos(math.radians(ep)),
                      math.cos(math.radians(ey)) * math.cos(math.radians(ep)),
                      math.sin(math.radians(ep))])
        hd = qrot(qconj(Q["head"]), d)
        g = rules["gaze"]
        eyaw = math.degrees(math.atan2(-hd[0], hd[1])) * gw + gz["sacc"][0]
        epit = math.degrees(math.atan2(hd[2], math.hypot(hd[0], hd[1]))) * gw + gz["sacc"][1]
        eyaw = _clamp(eyaw, -g["eye_yaw_limit"], g["eye_yaw_limit"])
        epit = _clamp(epit, -g["eye_pitch_limit"], g["eye_pitch_limit"])
        if r.has_eye_bones:
            eq = ik.euler_deg_to_quat(-epit, eyaw, 0.0)
            q["leftEye"] = eq
            q["rightEye"] = eq

        bones = {b: [float(x) for x in ik.qcanon(v)] for b, v in q.items() if b in r.J}
        return {
            "bones": bones,
            "root": {"offset": [float(x) for x in root_off], "yaw_deg": float(root_yaw)},
            "eyes": {"yaw": math.radians(eyaw), "pitch": math.radians(epit)},
            "expressions": self._expressions(r, t, cues),
            "blink": self.blink_weight(r.id, t),
        }

    @staticmethod
    def _soft_limit(x: float, lim: float, knee: float = 0.7) -> float:
        """|x| passes through below ``knee*lim`` and saturates smoothly (tanh) toward ``lim``."""
        if lim <= 0:
            return 0.0
        k = knee * lim
        ax = abs(x)
        if ax <= k:
            return x
        return math.copysign(k + (lim - k) * math.tanh((ax - k) / (lim - k)), x)

    @staticmethod
    def _face_angles(Qh: np.ndarray) -> tuple[np.ndarray, float, float]:
        """(forward, elevation deg, roll deg) of a head orientation in the actor frame; roll is the tilt of
        the head's up axis away from the vertical plane through the face direction."""
        d = qrot(Qh, np.array([0.0, 1.0, 0.0]))
        u = qrot(Qh, np.array([0.0, 0.0, 1.0]))
        elev = math.degrees(math.asin(_clamp(float(d[2]), -1.0, 1.0)))
        z = np.array([0.0, 0.0, 1.0])
        u0 = z - float(z @ d) * d
        n0 = float(np.linalg.norm(u0))
        if n0 < 1e-6:
            return d, elev, 0.0
        u0 /= n0
        roll = math.degrees(math.atan2(float(ik.cross(u0, u) @ d), float(u0 @ u)))
        return d, elev, roll

    def _limit_head(self, r: _Rig, q: dict, Q: dict, prop_w: float) -> None:
        """Keep the face off the floor and the head off the shoulder: soft-limit the face's elevation below
        the horizontal (``gaze.max_face_pitch_deg``) and its roll (``gaze.head_roll_max_deg``), tighter during
        a prop glance (``gaze.prop_glance``). Rewrites ``q['head']``/``Q['head']`` in place."""
        if "head" not in Q or "head" not in q:
            return
        g = self.rules["gaze"]
        pg = g.get("prop_glance") or {}
        w = _clamp(float(prop_w), 0.0, 1.0)
        pmax = float(g.get("max_face_pitch_deg", 90.0))
        rmax = float(g.get("head_roll_max_deg", 90.0))
        pmax = pmax + (float(pg.get("max_face_pitch_deg", pmax)) - pmax) * w
        rmax = rmax + (float(pg.get("head_roll_max_deg", rmax)) - rmax) * w
        Qh = Q["head"]
        d, elev, _ = self._face_angles(Qh)
        Qh2, changed = Qh, False
        if elev < 0:
            e2 = -self._soft_limit(-elev, pmax)
            axis = ik.cross(d, np.array([0.0, 0.0, 1.0]))
            if e2 - elev > 1e-4 and np.linalg.norm(axis) > 1e-6:
                Qh2, changed = qmul(quat_axis_angle(normalize(axis), math.radians(e2 - elev)), Qh), True
        d2, _, roll2 = self._face_angles(Qh2)
        r2 = self._soft_limit(roll2, rmax)
        if abs(r2 - roll2) > 1e-4:
            Qh2, changed = qmul(quat_axis_angle(d2, math.radians(r2 - roll2)), Qh2), True
        if not changed:
            return
        par = r.parent.get("head")
        Qp = Q[par] if par in Q else qidentity()
        q["head"] = qnormalize(qmul(qconj(Qp), Qh2))
        Q["head"] = Qh2

    def head_roll_deg(self, actor_id: str, pose: Mapping) -> float:
        """Roll of the head off the vertical (deg, signed) for one evaluated actor pose."""
        r = self.by_id[str(actor_id).lower()]
        q = {b: np.asarray(v, dtype=float) for b, v in (pose.get("bones") or {}).items()}
        root = pose.get("root") or {}
        Q, _ = r.fk(q, root.get("offset", [0.0, 0.0, 0.0]), float(root.get("yaw_deg", 0.0)), r.head_chain)
        if "head" not in Q:
            return 0.0
        return self._face_angles(Q["head"])[2]

    @staticmethod
    def _add_lean(rv: dict, deg: float):
        for b, share in (("hips", 0.35), ("spine", 0.35), ("chest", 0.3), ("neck", -0.3), ("head", -0.25)):
            if b in rv:
                rv[b] += _euler([deg * share, 0, 0])

    def _intensity_scale(self, cu: _Cue) -> tuple[float, float]:
        it = self.rules["intensity"]
        I = float(cu.intensity)
        arm = _clamp(it["arm_floor"] + it["arm_gain"] * I, 0.0, 1.0)
        add = _clamp(I / it["nominal"], it["additive_min"], it["additive_max"])
        return arm, add

    def _osc_value(self, cu: _Cue, osc: Mapping, t: float) -> float:
        freq = float(osc.get("freq", 2.0))
        tau = t - cu.t - float(osc.get("phase", 0.0))
        if tau <= 0:
            return 0.0
        n_cycles = None
        if osc.get("count_param"):
            n_cycles = max(1, cu.count or int(osc.get("default_count", 1)))
        if n_cycles is not None and tau * freq > n_cycles:
            return 0.0
        env = _clamp(ik.pwl(cu.keys[-1][2], t), 0.0, 1.0)
        if n_cycles is not None:
            env = 1.0  # discrete nods: each cycle is complete
        x = 2 * math.pi * freq * tau
        shape = osc.get("shape", "sin")
        if shape == "half":
            v = 0.5 * (1 - math.cos(x))
        elif shape == "abs":
            v = abs(math.sin(x))
        else:
            v = math.sin(x)
        return float(osc.get("amp", 0.0)) * v * env
