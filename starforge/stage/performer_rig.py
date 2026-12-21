"""What the performance controller works on: rules, gesture library, arm poses, one actor's rig, one gesture."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import ik
from .ik import qidentity, qmul, qrot, qslerp, quat_between, quat_to_rotvec, normalize, vec, vslerp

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
