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
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import ik
from .motion import MotionLayer
from .ik import (qconj, qidentity, qmul, qnormalize, qrot, qslerp, quat_align, quat_axis_angle,
                 quat_between, quat_from_rotvec, quat_to_rotvec, normalize, vec, vslerp)

DATA_DIR = Path(__file__).with_name("data")
GESTURES_PATH = DATA_DIR / "gestures.json"
RULES_PATH = DATA_DIR / "performance_rules.json"

FINGERS = ("index", "middle", "ring", "little")
SIDES = ("left", "right")

# canonical humanoid parents (nearest *present* ancestor is used at runtime)
CANON_PARENT: dict[str, str | None] = {
    "hips": None, "spine": "hips", "chest": "spine", "upperChest": "chest", "neck": "upperChest",
    "head": "neck", "leftEye": "head", "rightEye": "head", "jaw": "head",
}
for _s in SIDES:
    CANON_PARENT.update({
        f"{_s}Shoulder": "upperChest", f"{_s}UpperArm": f"{_s}Shoulder",
        f"{_s}LowerArm": f"{_s}UpperArm", f"{_s}Hand": f"{_s}LowerArm",
        f"{_s}UpperLeg": "hips", f"{_s}LowerLeg": f"{_s}UpperLeg", f"{_s}Foot": f"{_s}LowerLeg",
        f"{_s}Toes": f"{_s}Foot",
        f"{_s}ThumbMetacarpal": f"{_s}Hand", f"{_s}ThumbProximal": f"{_s}ThumbMetacarpal",
        f"{_s}ThumbIntermediate": f"{_s}ThumbProximal", f"{_s}ThumbDistal": f"{_s}ThumbIntermediate",
    })
    for _f in ("Index", "Middle", "Ring", "Little"):
        CANON_PARENT.update({
            f"{_s}{_f}Proximal": f"{_s}Hand", f"{_s}{_f}Intermediate": f"{_s}{_f}Proximal",
            f"{_s}{_f}Distal": f"{_s}{_f}Intermediate",
        })
CANON_ORDER = list(CANON_PARENT.keys())  # parents always precede children in this order

TORSO_BONES = ("hips", "spine", "chest", "upperChest", "neck", "head")


class PerformanceError(ValueError):
    """Bad controller input (Issue-shaped: ``.issue`` is ``{code, severity, path, message}``)."""

    def __init__(self, code: str, path: str, message: str):
        super().__init__(f"[{code}] {path}: {message}")
        self.issue = {"code": code, "severity": "error", "path": path, "message": message}


# ---------------------------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------------------------

def _deep_merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_rules(rules: Mapping | str | Path | None = None) -> dict:
    """Stage performance rules (``data/performance_rules.json``), optionally deep-merged with a
    dict of overrides or replaced by another JSON file."""
    base = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    if rules is None:
        return base
    if isinstance(rules, (str, Path)):
        return _deep_merge(base, json.loads(Path(rules).read_text(encoding="utf-8")))
    return _deep_merge(base, rules)


def load_gesture_library(path: str | Path | None = None) -> dict:
    """Gesture library with ``like`` inheritance resolved and aliases expanded.

    Returns ``{"gestures": {name: def}, "aliases": {alias: name}, "finger_shapes", "base_stances"}``.
    """
    raw = json.loads(Path(path or GESTURES_PATH).read_text(encoding="utf-8"))
    src = raw["gestures"]
    resolved: dict[str, dict] = {}

    def resolve(name: str, stack: tuple = ()) -> dict:
        if name in resolved:
            return resolved[name]
        if name in stack:
            raise PerformanceError("E_GESTURE_CYCLE", f"/gestures/{name}", "cyclic 'like'")
        g = src[name]
        if "like" in g:
            parent = resolve(g["like"], stack + (name,))
            merged = _deep_merge(parent, {k: v for k, v in g.items() if k not in ("like", "aliases")})
            merged.pop("aliases", None)
            if "aliases" in g:
                merged["aliases"] = g["aliases"]
            resolved[name] = merged
        else:
            resolved[name] = copy.deepcopy(g)
        return resolved[name]

    for n in src:
        resolve(n)
    aliases = {}
    for n, g in resolved.items():
        for a in g.get("aliases", []) or []:
            aliases[a] = n
    return {"gestures": resolved, "aliases": aliases, "finger_shapes": raw["finger_shapes"],
            "base_stances": raw["base_stances"], "raw": raw}


def implemented_gestures(library: Mapping | None = None) -> set[str]:
    lib = library or load_gesture_library()
    return set(lib["gestures"]) | set(lib["aliases"])


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------

def _seed_int(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:15], 16)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _mirror_dir(v: Sequence[float], side: str) -> np.ndarray:
    """Right-arm coords (x = outward) -> actor coords for ``side``."""
    v = vec(v)
    return v if side == "right" else np.array([-v[0], v[1], v[2]])


def _mirror_axial(v: Sequence[float], side: str) -> np.ndarray:
    v = vec(v)
    return v if side == "right" else np.array([v[0], -v[1], -v[2]])


def _euler(pyr: Sequence[float], side: str = "right", scale: float = 1.0) -> np.ndarray:
    p, y, r = (float(pyr[0]) * scale, float(pyr[1]) * scale, float(pyr[2]) * scale)
    if side == "left":
        y, r = -y, -r
    return quat_to_rotvec(ik.euler_deg_to_quat(p, y, r))


def _pulse(tau: float, rise: float) -> float:
    """Gamma-shaped pulse: 0 at tau<=0, peak 1 at tau == rise, decays after."""
    if tau <= 0:
        return 0.0
    x = tau / rise
    return x * math.exp(1.0 - x)


def _env(t: float, t0: float, t1: float, rise: float, fall: float) -> float:
    if t <= t0 - 1e-9 or t >= t1 + fall:
        return 0.0
    a = ik.smoothstep((t - t0) / rise) if rise > 0 else 1.0
    b = 1.0 - ik.smoothstep((t - t1) / fall) if t > t1 else 1.0
    return max(0.0, min(a, b))


# ---------------------------------------------------------------------------------------------
# arm pose representation
# ---------------------------------------------------------------------------------------------

class ArmPose:
    """Blendable arm state: upper/forearm directions (actor frame), forearm twist (rad, about the
    rest forearm axis), wrist residual (local quat), finger curls {finger: [3 deg]} + splay, and
    optional upper-arm orientation quaternion Qu (actor frame) for singularity-free hinge blending."""

    __slots__ = ("d1", "d2", "twist", "wrist", "curls", "Qu")

    def __init__(self, d1, d2, twist, wrist, curls, Qu=None):
        self.d1, self.d2, self.twist, self.wrist, self.curls, self.Qu = d1, d2, twist, wrist, curls, Qu

    def blend(self, other: "ArmPose", wu: float, wf: float, wh: float, wfi: float) -> "ArmPose":
        curls = {}
        for k in self.curls:
            a = np.asarray(self.curls[k], dtype=float)
            b = np.asarray(other.curls.get(k, self.curls[k]), dtype=float)
            curls[k] = a + (b - a) * wfi
        d1 = vslerp(self.d1, other.d1, wu)
        # the forearm rides on the upper arm, then blends the rest of the way: slerping it on its own between
        # near-opposite directions (arm down -> hand to face) swung it back through the body and twisted the arm
        q_carry = quat_between(self.d1, d1)
        carried = qrot(q_carry, self.d2)
        Qu = None
        if self.Qu is not None and other.Qu is not None:
            Qu = qslerp(self.Qu, other.Qu, _clamp(wu, 0.0, 1.0))
        elif self.Qu is not None:
            Qu = qmul(q_carry, self.Qu)
        elif other.Qu is not None:
            Qu = qmul(quat_between(other.d1, d1), other.Qu)
        return ArmPose(d1, vslerp(carried, other.d2, wf),
                       self.twist + (other.twist - self.twist) * wh,
                       qslerp(self.wrist, other.wrist, wh), curls, Qu)


# ---------------------------------------------------------------------------------------------
# per-actor rig model
# ---------------------------------------------------------------------------------------------

class _Rig:
    def __init__(self, actor: Mapping, index: int, rules: dict):
        self.id = str(actor["id"])
        self.index = index
        mark = actor.get("mark") or {}
        self.mark = mark
        self.P = vec(mark.get("position", [0, 0, 0]))
        self.facing = float(mark.get("facing_deg", 0.0))
        f = math.radians(self.facing)
        self.right = np.array([math.cos(f), math.sin(f), 0.0])
        self.fwd = np.array([-math.sin(f), math.cos(f), 0.0])
        self.up = np.array([0.0, 0.0, 1.0])
        self.seat = str(mark.get("seat", "stand"))
        skel = actor.get("skeleton") or {}
        if "hips" not in skel or "head" not in skel:
            raise PerformanceError("E_BAD_ARGUMENT", f"/actors/{index}/skeleton",
                                   "skeleton needs at least hips and head")
        self.J: dict[str, np.ndarray] = {}
        for b, d in skel.items():
            if b in CANON_PARENT and isinstance(d, Mapping) and "head" in d:
                self.J[b] = self.to_actor(d["head"])
        self.bones = [b for b in CANON_ORDER if b in self.J]
        self.parent: dict[str, str | None] = {}
        for b in self.bones:
            p = CANON_PARENT[b]
            while p is not None and p not in self.J:
                p = CANON_PARENT.get(p)
            self.parent[b] = p
        self.head_chain, b = set(), "head"          # hips..head: all the fk a head direction needs
        while b is not None:
            self.head_chain.add(b)
            b = self.parent[b]
        # size
        head_z = self.J["head"][2]
        self.scale = max(0.3, head_z / 1.55)  # head joint of a 1.85 m person ~ 1.55 m
        meas = actor.get("measure") or {}
        self.measure = {k: self.to_actor(v) for k, v in meas.items()
                        if isinstance(v, (list, tuple)) and len(v) == 3}
        if "leftEye" in self.J and "rightEye" in self.J:
            eye = 0.5 * (self.J["leftEye"] + self.J["rightEye"])
        elif "eye" in self.measure:
            eye = self.measure["eye"]
        else:
            eye = self.J["head"] + np.array([0.0, 0.08, 0.09]) * self.scale
        self.eye = eye
        self.eye_offset_head = eye - self.J["head"]
        if "chin" in self.measure:
            self.chin_offset = self.measure["chin"] - self.J["head"]
            self.chin_offset[1] = max(self.chin_offset[1], 0.06 * self.scale)
            self.chin_offset[2] = max(self.chin_offset[2], -0.06 * self.scale)
        else:
            self.chin_offset = np.array([0.0, 0.085, 0.0]) * self.scale
        self.has_eye_bones = "leftEye" in self.J and "rightEye" in self.J
        self.eye_mode = str(actor.get("eye_mode") or ("bones" if self.has_eye_bones else "morph"))
        # arms
        self.arm: dict[str, dict] = {}
        for s in SIDES:
            U, L, H = f"{s}UpperArm", f"{s}LowerArm", f"{s}Hand"
            if not all(b in self.J for b in (U, L, H)):
                continue
            sgn = 1.0 if s == "right" else -1.0
            a0 = normalize(self.J[L] - self.J[U])
            b0 = normalize(self.J[H] - self.J[L])
            mp = self.J.get(f"{s}MiddleProximal")
            ip = self.J.get(f"{s}IndexProximal")
            lp = self.J.get(f"{s}LittleProximal")
            f0 = normalize(mp - self.J[H]) if mp is not None else b0
            hand_len = float(np.linalg.norm(mp - self.J[H])) if mp is not None else 0.08 * self.scale
            n0 = None
            if ip is not None and lp is not None:
                across = ip - lp
                cand = -sgn * ik.cross(f0, normalize(across))
                cand = normalize(ik.project_perp(cand, f0))
                if float(np.dot(cand, [0, 0, -1])) > 0.3:
                    n0 = cand
            if n0 is None:
                n0 = normalize(ik.project_perp(np.array([0.0, 0, -1]), f0), (0, 0, -1))
            thumb_side = normalize(ik.cross(n0, f0) * sgn)  # toward the thumb
            h0 = normalize(ik.cross(a0, ik.project_perp(np.array([0.0, 1, 0]), a0)), (0, 0, sgn))
            fingers = {}
            for fn in ("Index", "Middle", "Ring", "Little"):
                chain = [b for b in (f"{s}{fn}Proximal", f"{s}{fn}Intermediate", f"{s}{fn}Distal") if b in self.J]
                if chain:
                    dirs = []
                    for i, b in enumerate(chain):
                        nxt = self.J[chain[i + 1]] if i + 1 < len(chain) else None
                        dirs.append(normalize(nxt - self.J[b]) if nxt is not None else (dirs[-1] if dirs else f0))
                    fingers[fn.lower()] = (chain, dirs)
            tchain = [b for b in (f"{s}ThumbMetacarpal", f"{s}ThumbProximal", f"{s}ThumbIntermediate", f"{s}ThumbDistal") if b in self.J]
            if tchain:
                dirs = []
                for i, b in enumerate(tchain):
                    nxt = self.J[tchain[i + 1]] if i + 1 < len(tchain) else None
                    dirs.append(normalize(nxt - self.J[b]) if nxt is not None else (dirs[-1] if dirs else f0))
                fingers["thumb"] = (tchain, dirs)
            self.arm[s] = dict(U=U, L=L, H=H, sgn=sgn, a0=a0, b0=b0, f0=f0, n0=n0, h0=h0,
                               thumb_side=thumb_side, hand_len=hand_len,
                               l1=float(np.linalg.norm(self.J[L] - self.J[U])),
                               l2=float(np.linalg.norm(self.J[H] - self.J[L])),
                               fingers=fingers,
                               shoulder=f"{s}Shoulder" if f"{s}Shoulder" in self.J else None)
        self.leg_len = {}
        for s in SIDES:
            ul, ft = f"{s}UpperLeg", f"{s}Foot"
            if ul in self.J and ft in self.J:
                self.leg_len[s] = float(np.linalg.norm(self.J[ul] - self.J[ft]))
        self.desk = None  # filled by the controller

    # frames ---------------------------------------------------------------------------------
    def to_actor(self, p: Sequence[float]) -> np.ndarray:
        d = vec(p) - self.P
        return np.array([float(np.dot(d, self.right)), float(np.dot(d, self.fwd)), float(d[2])])

    def to_world(self, p: Sequence[float]) -> np.ndarray:
        p = vec(p)
        return self.P + p[0] * self.right + p[1] * self.fwd + p[2] * self.up

    # forward kinematics ---------------------------------------------------------------------
    def fk(self, q: Mapping[str, np.ndarray], root_offset, root_yaw_deg: float, upto: set | None = None):
        Ry = ik.rotz(root_yaw_deg)
        off = vec(root_offset)
        Q: dict[str, np.ndarray] = {}
        pos: dict[str, np.ndarray] = {}
        for b in self.bones:
            if upto is not None and b not in upto:
                continue
            p = self.parent[b]
            qb = q.get(b, qidentity())
            if p is None:
                Q[b] = qmul(Ry, qb)
                pos[b] = qrot(Ry, self.J[b]) + off
            else:
                if p not in Q:
                    continue
                Q[b] = qmul(Q[p], qb)
                pos[b] = pos[p] + qrot(Q[p], self.J[b] - self.J[p])
        return Q, pos


# ---------------------------------------------------------------------------------------------
# gesture instances
# ---------------------------------------------------------------------------------------------

class _Cue:
    __slots__ = ("name", "gdef", "t", "hold", "intensity", "side", "target", "count", "t_start",
                 "t_peak", "t_hold_end", "t_end", "keys", "spring_scale", "source")

    def __init__(self, name, gdef, t, hold, intensity, side, target, count, source):
        self.name, self.gdef, self.t, self.hold = name, gdef, float(t), float(hold)
        self.intensity, self.side, self.target, self.count = intensity, side, target, count
        self.source = source
        tm = gdef.get("timing") or {}
        ant = float(tm.get("anticipation", 0.12)) if "anticipation" in (gdef.get("keys") or {}) else 0.0
        stroke = float(tm.get("stroke", 0.25))
        rec = float(tm.get("recovery", 0.5))
        min_hold = float(tm.get("min_hold", 0.3))
        self.t_start = self.t - ant
        self.t_peak = self.t + stroke
        self.t_hold_end = self.t + max(self.hold, stroke + min_hold)
        self.t_end = self.t_hold_end + rec
        keys = []
        kd = gdef.get("keys") or {}
        if "anticipation" in kd and ant > 0:
            keys.append(("anticipation", kd["anticipation"],
                         [(self.t_start, 0.0), (self.t, 1.0), (self.t_peak, 0.0)]))
        keys.append(("stroke", kd.get("stroke") or {},
                     [(self.t, 0.0), (self.t_peak, 1.0), (self.t_hold_end, 1.0), (self.t_end, 0.0)]))
        self.keys = keys
        sp = gdef.get("spring") or {}
        self.spring_scale = (float(sp.get("freq_scale", 1.0)), float(sp.get("damping_scale", 1.0)))

    def active(self, t: float, tail: float = 1.5) -> bool:
        return self.t_start - 1e-6 <= t <= self.t_end + tail

    def envelope(self, t: float) -> float:
        """Unfiltered 0..1 envelope of the whole gesture (for traces and blend-weight checks)."""
        return max(ik.pwl(k[2], t) for k in self.keys)


# ---------------------------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------------------------

class PerformanceController:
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

    # legs ----------------------------------------------------------------------------------
    def _legs(self, r: _Rig, q: dict, root_off: np.ndarray, stance: Mapping):
        hips_q = q.get("hips", qidentity())
        inv_h = qconj(hips_q)
        legs = stance.get("legs")
        for s in SIDES:
            ul, ll, ft = f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"
            if ul not in r.J:
                continue
            if legs:
                W = quat_from_rotvec(_euler(legs.get("upper", [0, 0, 0]), s))
                lower_local = quat_from_rotvec(_euler(legs.get("lower", [0, 0, 0]), s))
            else:
                L = r.leg_len.get(s, 0.9 * r.scale)
                phi = math.asin(_clamp(root_off[0] / L, -0.3, 0.3))
                W = quat_axis_angle((0, 1, 0), phi)
                lower_local = qidentity()
            q[ul] = qmul(inv_h, W)
            if ll in r.J:
                q[ll] = lower_local
            if ft in r.J:
                # keep the foot level: undo thigh + shin world rotation
                q[ft] = qconj(qmul(W, lower_local))

    # arms ----------------------------------------------------------------------------------
    def _frame_q(self, Q: Mapping, which: str) -> np.ndarray:
        for b in ("upperChest", "chest", "spine", "hips"):
            if b in Q:
                return Q[b]
        return qidentity()

    def _arm(self, r: _Rig, side: str, t: float, q: dict, Q: dict, pos: dict, cues, stance):
        a = r.arm[side]
        S = pos[a["U"]]
        Qpar = Q[a["shoulder"]] if a["shoulder"] else Q.get(r.parent[a["U"]], qidentity())
        # actor frame (with root yaw only)
        root_yaw_q = qmul(Q["hips"], qconj(q.get("hips", qidentity())))
        Qf_chest = self._frame_q(Q, "chest")
        frames = {"actor": root_yaw_q, "chest": Qf_chest}
        ctx = dict(r=r, side=side, a=a, S=S, Q=Q, pos=pos, frames=frames)

        base_spec = stance.get("arm") or {}
        if r.seat == "desk" and stance.get("desk_arm") and r.desk and r.desk.get("usable")                 and max(self._desk_lean_deg(r, s) for s in SIDES if s in r.arm) <=                 self.rules["seats"].get("max_rest_lean_deg", 10.0):
            base_spec = stance["desk_arm"]
        base = self._arm_pose_from_spec(ctx, base_spec, None)
        if base is None:
            base = self._arm_pose_from_spec(ctx, self.library["base_stances"]["stand"]["arm"], None)
        # idle drift
        ip = self.idle_params[r.id]["arm"]
        k = 0 if side == "left" else 2
        drift = math.radians(self.rules["idle"]["arm_drift_deg"])
        ax_lat = qrot(root_yaw_q, np.array([1.0, 0, 0]))
        rot1 = quat_axis_angle(ax_lat, -drift * math.sin(2 * math.pi * t / ip[k][0] + ip[k][1]))
        rot2 = quat_axis_angle(ax_lat, -drift * 1.6 * math.sin(2 * math.pi * t / ip[k + 1][0] + ip[k + 1][1]))
        base.d1 = qrot(rot1, base.d1)
        base.d2 = qrot(rot2, qrot(rot1, base.d2))
        if base.Qu is not None:
            base.Qu = qmul(rot1, base.Qu)

        pose = base
        for cu, (arm_scale, add_scale) in cues:
            arm_keys = []
            for key_name, key, knots in cu.keys:
                spec = self._arm_spec_for(key, cu, side)
                if spec is None:
                    continue
                arm_keys.append((key, spec, knots))
            if not arm_keys:
                continue
            fs = cu.spring_scale
            for key, spec, knots in arm_keys:
                target_pose = self._arm_pose_from_spec(ctx, spec, cu)
                if target_pose is None:
                    continue
                contact = bool((spec.get("ik") or {}).get("contact"))
                hi = 1.0 if contact else None
                aw = arm_scale * float(key.get("arm_weight", 1.0))
                wu = self._filtered(knots, t, "upper_arm", fs, hi) * aw
                wf = self._filtered(knots, t, "forearm", fs, hi) * aw
                wh = self._filtered(knots, t, "hand", fs, hi) * aw
                wfi = _clamp(self._filtered(knots, t, "fingers", fs), 0.0, 1.0) * aw
                pose = pose.blend(target_pose, wu, wf, wh, wfi)
            # arm oscillations
            for osc in cu.gdef.get("osc") or []:
                ch = str(osc.get("channel", ""))
                if not ch.startswith("arm."):
                    continue
                if cu.side not in (side, "both"):
                    continue
                v = math.radians(self._osc_value(cu, osc, t) * add_scale)
                if osc.get("twist"):
                    pose.twist += v * a["sgn"]
                    continue
                axis = qrot(Qf_chest, _mirror_axial(osc.get("axis", [1, 0, 0]), side))
                rq = quat_axis_angle(axis, v)
                if ch == "arm.upper":
                    pose.d1 = qrot(rq, pose.d1)
                pose.d2 = qrot(rq, pose.d2)
            # finger sequences (counting)
            seq = cu.gdef.get("fingers_seq")
            if seq and cu.side in (side, "both"):
                n = max(1, min(len(seq), cu.count or 3))
                span = max(0.2, cu.t_hold_end - cu.t_peak)
                k = int(_clamp((t - cu.t_peak) / span * n, 0, n - 1)) if t > cu.t_peak else 0
                shape = self._finger_shape(seq[k])
                if k > 0:
                    # each count flicks over ~0.12 s instead of snapping the fingers in one frame
                    s = ik.smoothstep((t - (cu.t_peak + k * span / n)) / 0.12)
                    prev = self._finger_shape(seq[k - 1])
                    shape = {f: list(np.asarray(prev[f], dtype=float) + (np.asarray(shape[f], dtype=float)
                                                                          - np.asarray(prev[f], dtype=float)) * s)
                             for f in shape}
                wfi = _clamp(ik.pwl(cu.keys[-1][2], t), 0, 1)
                for f in pose.curls:
                    pose.curls[f] = np.asarray(pose.curls[f]) + (np.asarray(shape[f]) - np.asarray(pose.curls[f])) * wfi

        ql, qlow, qh = self._arm_local(r, side, Qpar, pose)
        q[a["U"]] = ql
        q[a["L"]] = qlow
        q[a["H"]] = qh
        self._fingers(r, side, q, pose.curls)

    def _arm_spec_for(self, key: Mapping, cu: _Cue, side: str) -> Mapping | None:
        if cu.side == "both":
            if side == "right" and "arm_r" in key:
                return key["arm_r"]
            if side == "left" and "arm_l" in key:
                return key["arm_l"]
            return key.get("arms")
        if side == cu.side:
            return key.get("arm") or key.get("arms")
        other = key.get("arm_other")
        if other is not None:
            return other
        return key.get("arms")

    def _finger_shape(self, name) -> dict:
        shapes = self.library["finger_shapes"]
        sh = shapes.get(name) or shapes["relaxed"]
        return {f: list(sh.get(f, [0, 0, 0])) for f in (*FINGERS, "thumb")} | {
            "splay": list(sh.get("splay", [0, 0, 0, 0])), "thumb_in": [float(sh.get("thumb_in", 0.0))]}

    def _anchor(self, ctx, at: str, cu: _Cue | None) -> tuple[np.ndarray, np.ndarray] | None:
        """(point, frame quat for offsets) in the actor frame."""
        r, side, Q, pos = ctx["r"], ctx["side"], ctx["Q"], ctx["pos"]
        fr = ctx["frames"]
        if at == "target":
            tp = self._target_pos(cu.target if cu else None)
            if tp is None:
                tp = self._target_pos("camera")
            if tp is None:
                tp = r.to_world(r.eye + np.array([0, 3.0, 0]))
            return r.to_actor(tp), fr["actor"]
        if at == "desk":
            p, _ = self._desk_point(r, side)
            return p, fr["actor"]
        if at == "face":
            return pos["head"] + qrot(Q["head"], r.eye_offset_head), Q["head"]
        if at == "chin":
            return pos["head"] + qrot(Q["head"], r.chin_offset), Q["head"]
        if at in ("midline", "chest"):
            b = "upperChest" if "upperChest" in pos else "chest" if "chest" in pos else "spine"
            return pos[b], fr["chest"]
        if at == "belly":
            b = "spine" if "spine" in pos else "hips"
            return pos[b] + qrot(fr["chest"], np.array([0, 0.13 * r.scale, 0])), fr["chest"]
        if at == "hip":
            ul = f"{side}UpperLeg"
            return (pos[ul] if ul in pos else pos["hips"]), fr["actor"]
        if at == "thigh":
            ul, ll = f"{side}UpperLeg", f"{side}LowerLeg"
            if ul in pos and ll in pos:
                return 0.45 * pos[ul] + 0.55 * pos[ll], fr["actor"]
            return pos["hips"], fr["actor"]
        return None

    def _arm_pose_from_spec(self, ctx, spec: Mapping, cu: _Cue | None) -> ArmPose | None:
        r, side, a, S = ctx["r"], ctx["side"], ctx["a"], ctx["S"]
        armr = self.rules["arm"]
        frame_q = ctx["frames"].get(spec.get("frame", "chest"), ctx["frames"]["chest"])
        hand_spec = spec.get("hand") or {}
        target_world = None
        if cu is not None and cu.target is not None:
            target_world = self._target_pos(cu.target)
        if "ik" in spec:
            iks = spec["ik"]
            anc = self._anchor(ctx, iks.get("at", "target"), cu)
            if anc is None:
                return None
            point, oq = anc
            off = _mirror_dir(iks.get("offset", [0, 0, 0]), side) * r.scale
            point = point + qrot(oq, off)
            L = a["l1"] + a["l2"]
            if iks.get("at") == "target" and not iks.get("contact"):
                d = point - S
                dist = float(np.linalg.norm(d))
                dn = normalize(d, (0, 1, 0))
                dn_chest = qrot(qconj(frame_q), dn)
                if dn_chest[1] < armr["max_back_y"]:
                    dn_chest[1] = armr["max_back_y"]
                    dn = qrot(frame_q, normalize(dn_chest))
                wrist = S + dn * min(dist, float(iks.get("reach", armr["point_reach"])) * L)
                aim_dir = dn
            else:
                if iks.get("standoff"):
                    dn = normalize(point - S, (0, 1, 0))
                    point = point - dn * float(iks["standoff"]) * r.scale
                aim_dir = normalize(point - S, (0, 1, 0))
                # contact point is the palm; the IK end is the wrist
                R_hand = self._hand_abs(ctx, hand_spec, frame_q, point if target_world is None else r.to_actor(target_world), point)
                if R_hand is not None and iks.get("contact"):
                    pc = float(self.rules["arm"].get("palm_center", 0.8)) * a["hand_len"] * a["f0"]
                    thick = 0.016 * r.scale
                    n_now = qrot(R_hand, a["n0"])
                    wrist = point - qrot(R_hand, pc) - n_now * thick
                else:
                    wrist = point
            pole_dir = _mirror_dir(iks.get("pole", [0.55, -0.3, -0.8]), side)
            pole = S + qrot(frame_q, normalize(pole_dir)) * 0.5
            mid, end, _ = ik.solve_two_bone(S, a["l1"], a["l2"], wrist, pole,
                                            max_reach=armr["reach_fraction"])
            d1 = normalize(mid - S)
            d2 = normalize(end - mid)
            hand_ctx_target = r.to_actor(target_world) if target_world is not None else S + aim_dir * 3
            R_hand = self._hand_abs(ctx, hand_spec, frame_q, hand_ctx_target, end)
        else:
            if "upper" not in spec or "fore" not in spec:
                return None
            d1 = qrot(frame_q, normalize(_mirror_dir(spec["upper"], side)))
            d2 = qrot(frame_q, normalize(_mirror_dir(spec["fore"], side)))
            hand_ctx_target = r.to_actor(target_world) if target_world is not None else None
            R_hand = None
            if "palm" in hand_spec or "point_at" in hand_spec:
                wrist_guess = S + d1 * a["l1"] + d2 * a["l2"]
                R_hand = self._hand_abs(ctx, hand_spec, frame_q, hand_ctx_target, wrist_guess)
        hinge = self._hinge_for(a, d1, d2)
        Qu, Ql0 = self._upper_lower(a, d1, d2, hinge=hinge)
        if R_hand is None:
            R_hand = qmul(Ql0, self._hand_rel(a, side, hand_spec))
        q_hand = qmul(qconj(Ql0), R_hand)
        twist_axis = a["b0"]
        swing, tw = ik.swing_twist(q_hand, twist_axis)
        tw_ang = 2 * math.atan2(float(np.dot(tw[1:], twist_axis)), float(tw[0]))
        if tw_ang > math.pi:
            tw_ang -= 2 * math.pi
        share = armr["forearm_twist_share"]
        fore_tw = _clamp(tw_ang * share, -math.radians(armr["max_forearm_twist_deg"]),
                         math.radians(armr["max_forearm_twist_deg"]))
        resid = qmul(quat_axis_angle(twist_axis, -fore_tw), q_hand)
        resid = self._clamp_wrist(a, resid)
        curls = self._finger_shape(spec.get("fingers", "relaxed"))
        return ArmPose(d1, d2, fore_tw, resid, curls, Qu)

    def _clamp_wrist(self, a, q_local):
        armr = self.rules["arm"]
        swing, tw = ik.swing_twist(q_local, a["b0"])
        ang = ik.quat_angle(swing)
        lim = math.radians(armr["max_wrist_swing_deg"])
        if ang > lim:
            swing = ik.qpow(swing, lim / ang)
        tang = ik.quat_angle(tw)
        tl = math.radians(armr["max_wrist_twist_deg"])
        if tang > tl:
            tw = ik.qpow(tw, tl / tang)
        return qnormalize(qmul(swing, tw))

    def _hand_rel(self, a, side, hs: Mapping) -> np.ndarray:
        flex = math.radians(float(hs.get("flex", 0.0)))
        dev = math.radians(float(hs.get("dev", 0.0)))
        twist = math.radians(float(hs.get("twist", 0.0)))
        q_tw = quat_axis_angle(a["b0"], twist * a["sgn"])
        q_fx = quat_axis_angle(ik.cross(a["f0"], a["n0"]), flex)
        q_dv = quat_axis_angle(ik.cross(a["f0"], a["thumb_side"]), dev)
        return qmul(q_tw, qmul(q_fx, q_dv))

    def _hand_abs(self, ctx, hs: Mapping, frame_q, target_actor, wrist) -> np.ndarray | None:
        side, a = ctx["side"], ctx["a"]
        if "palm" not in hs and "point_at" not in hs:
            return None
        palm = qrot(frame_q, normalize(_mirror_dir(hs.get("palm", [0, 0, -1]), side)))
        if hs.get("point_at") and target_actor is not None:
            fingers = normalize(vec(target_actor) - vec(wrist), (0, 1, 0))
        elif "fingers" in hs:
            fingers = qrot(frame_q, normalize(_mirror_dir(hs["fingers"], side)))
        else:
            fingers = normalize(ik.cross(palm, (1, 0, 0)), (0, 1, 0))
        return quat_align(a["f0"], a["n0"], fingers, palm)

    def _hinge_for(self, a, d1, d2):
        armr = self.rules["arm"]
        side_sgn = a["sgn"]
        pit = _mirror_dir(armr["pit_preference"], "right" if side_sgn > 0 else "left")
        pit_perp = ik.project_perp(normalize(pit), d1)
        if np.linalg.norm(pit_perp) < 1e-3:
            pit_perp = ik.project_perp(np.array([0, 0, 1.0]), d1)
        h_pref = normalize(ik.cross(d1, normalize(pit_perp)))
        bend = math.acos(_clamp(float(np.dot(normalize(d1), normalize(d2))), -1, 1))
        cr = ik.cross(d1, d2)
        hb = math.radians(armr["hinge_blend_deg"])
        if np.linalg.norm(cr) > 1e-6:
            h_bend = normalize(cr)
            d1n = normalize(d1)
            phi = math.atan2(float(np.dot(ik.cross(h_pref, h_bend), d1n)), float(np.dot(h_pref, h_bend)))
            w = ik.smoothstep(bend / hb)
            return normalize(qrot(quat_axis_angle(d1n, phi * w), h_pref), h_bend)
        return h_pref

    def _upper_lower(self, a, d1, d2, hinge=None):
        h = None
        if hinge is not None:
            hp = ik.project_perp(hinge, d1)
            if np.linalg.norm(hp) > 1e-6:
                h = normalize(hp)
        if h is None:
            h = self._hinge_for(a, d1, d2)
        Qu = quat_align(a["a0"], a["h0"], d1, h)
        Ql0 = qmul(quat_between(qrot(Qu, a["b0"]), d2), Qu)
        return Qu, Ql0

    def _arm_local(self, r: _Rig, side: str, Qpar, pose: ArmPose):
        a = r.arm[side]
        if pose.Qu is not None:
            Qu = qnormalize(pose.Qu)
            Ql0 = qmul(quat_between(qrot(Qu, a["b0"]), pose.d2), Qu)
        else:
            Qu, Ql0 = self._upper_lower(a, pose.d1, pose.d2)
        Ql = qmul(Ql0, quat_axis_angle(a["b0"], pose.twist))
        ql = qmul(qconj(Qpar), Qu)
        qlow = qmul(qconj(Qu), Ql)
        return qnormalize(ql), qnormalize(qlow), qnormalize(pose.wrist)

    def _fingers(self, r: _Rig, side: str, q: dict, curls: Mapping):
        a = r.arm[side]
        n0 = a["n0"]
        splay = curls.get("splay", [0, 0, 0, 0])
        for fname, (chain, dirs) in a["fingers"].items():
            vals = curls.get(fname, [0, 0, 0])
            for i, b in enumerate(chain[-3:]):
                fdir = dirs[len(chain) - min(3, len(chain)) + i]
                ang = math.radians(float(vals[min(i, 2)]))
                if fname == "thumb":
                    # thumbs fold across the palm toward the little finger
                    axis = normalize(ik.cross(fdir, n0 - 0.5 * a["thumb_side"]), (0, 0, 1))
                    if i == 0:
                        tin = math.radians(float(curls.get("thumb_in", [0.0])[0]))
                        qin = quat_axis_angle(normalize(ik.cross(fdir, a["f0"]), (0, 0, 1)), tin)
                        q[b] = qnormalize(qmul(quat_axis_angle(axis, ang), qin))
                        continue
                else:
                    axis = normalize(ik.cross(fdir, n0), (0, 0, 1))
                qq = quat_axis_angle(axis, ang)
                if i == 0 and fname in FINGERS:
                    # positive splay spreads the finger away from the thumb (about the palm normal)
                    sp = math.radians(float(splay[FINGERS.index(fname)]))
                    qq = qmul(quat_axis_angle(n0, -sp * a["sgn"]), qq)
                q[b] = qnormalize(qq)
