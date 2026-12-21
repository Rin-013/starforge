# SPDX-License-Identifier: Apache-2.0
"""Motion clips and library poses, laid over the performance (pure: no ``bpy``).

The render doc's ``motion_cues`` (scene ``/tracks/motion``) name a pose of the motion core or a clip. Two kinds of
clip play: a clip of the live stage (``.npz``, ``starforge.live.retarget.Clip``) and a motion cache folder of the
core. Both become one :class:`Motion` in the controller's own convention: each bone's rotation in its parent, the
T-pose as identity, +X the actor's right, +Y forward, +Z up, ``[w, x, y, z]``.

A ``full`` clip also moves the actor: it starts where they stand and faces, and they stay where it leaves them. Its
height comes from the floor: wherever a foot is planted, that foot of this actor touches the floor, so a clip made on
other proportions neither floats nor sinks. Gaze is planned from the mark; an actor who has walked away from it looks
where the clip looks.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from starforge.project import ROOT

from . import ik
from .ik import qconj, qidentity, qmul, qnormalize, qrot, qslerp, quat_axis_angle, smoothstep

HEAD = ("neck", "head")
TORSO = ("spine", "chest", "upperChest", *HEAD)
LEGS = tuple(f"{s}{b}" for s in ("left", "right") for b in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
ARM = ("UpperArm", "LowerArm", "Hand")
BLEND_IN, BLEND_OUT, POSE_HOLD = 0.3, 0.4, 1.0  # seconds, where the cue does not say
# the motion core rests with its arms hanging, the stage with its arms out: the turn from the one to the other
HANG = {"left": quat_axis_angle((0, 1, 0), -math.pi / 2), "right": quat_axis_angle((0, 1, 0), math.pi / 2)}


@dataclass
class Motion:
    bones: tuple[str, ...]
    fps: float
    quats: np.ndarray             # (T, B, 4) wxyz
    root: np.ndarray | None       # (T, 3) the hips' place, metres; None for a pose
    planted: np.ndarray           # (T, 2) left, right foot on the floor

    @property
    def length(self) -> float:
        return (len(self.quats) - 1) / self.fps


def _from_core(names, quats: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """The core's joints (xyzw, arms hanging at rest) as stage bones (wxyz, arms out at rest)."""
    from starforge.core.schema import VRM_BONE_MAP
    bones = tuple(VRM_BONE_MAP[n] for n in names)
    out = np.asarray(quats, float)[..., [3, 0, 1, 2]].copy()
    for b, bone in enumerate(bones):
        side = next((s for s in HANG if bone.startswith(s) and bone[len(s):] in ARM), None)
        if side:
            for q in out.reshape(-1, len(bones), 4):
                own = qmul(q[b], HANG[side])
                q[b] = own if bone.endswith("UpperArm") else qmul(qconj(HANG[side]), own)
    return bones, out


def load_pose(name: str) -> Motion:
    """A pose of the core's library. An arm it touches is posed whole, so a bend left over from a gesture goes."""
    from starforge.core.authoring import POSE_LIBRARY
    from starforge.core.schema import quat_from_euler_xyz
    joints = dict(POSE_LIBRARY[name])
    for side in HANG:
        chain = [f"{side}_{part}" for part in ("upper_arm", "lower_arm", "hand")]
        if any(j in joints for j in chain):
            joints.update({j: joints.get(j, (0.0, 0.0, 0.0)) for j in chain})
    q = np.stack([quat_from_euler_xyz(*angles) for angles in joints.values()])
    bones, quats = _from_core(tuple(joints), q[None])
    return Motion(bones, 1.0, quats, None, np.ones((1, 2), bool))


def clip_path(ref: str, root: Path = ROOT) -> Path:
    """Where a cue's clip is: ``lib:<id>`` through the project's clip library, else a project path."""
    if ref.startswith("lib:"):
        from starforge.registry.capabilities import MOTION_INDEX_REL
        clips = json.loads((root / MOTION_INDEX_REL).read_text(encoding="utf-8"))["clips"]
        ref = (clips[ref[4:]] if isinstance(clips, dict) else next(c for c in clips if c["id"] == ref[4:]))["path"]
    return root / ref


def load_clip(path: Path) -> Motion:
    if path.is_dir():
        from starforge.core.cache_validation import load_motion_cache
        manifest, d = load_motion_cache(path)
        bones, quats = _from_core(manifest["joint_names"], d["joint_local_quat"])
        return Motion(bones, float(manifest["fps"]), quats, np.asarray(d["root_position"], float),
                      np.ones((len(quats), 2), bool))
    from starforge.live.retarget import Clip
    c = Clip.load(path)
    return Motion(c.bones, c.fps, np.asarray(c.quats, float)[..., [3, 0, 1, 2]], np.asarray(c.root, float), c.planted)


def mirrored(m: Motion) -> Motion:
    swap = {b: ("right" + b[4:] if b.startswith("left") else "left" + b[5:] if b.startswith("right") else b)
            for b in m.bones}
    return Motion(tuple(swap[b] for b in m.bones), m.fps, m.quats * [1, 1, -1, -1],
                  None if m.root is None else m.root * [-1, 1, 1], m.planted[:, ::-1])


def _heading(q) -> float:
    """Degrees, turning left positive: which way a body with these hips faces."""
    f = qrot(q, (0.0, 1.0, 0.0))
    return math.degrees(math.atan2(-f[0], f[1]))


class _Cue:
    """One motion cue fitted to one actor's rig."""

    def __init__(self, cue: Mapping, motion: Motion, rig):
        self.t0 = float(cue["time"])
        self.layer = cue.get("layer") or "upper_body"
        m = mirrored(motion) if cue.get("mirror") else motion
        self.m, self.rig = m, rig
        hold = cue.get("hold")
        self.end = self.t0 + m.length + float(hold if hold is not None else POSE_HOLD if m.root is None else 0.0)
        if cue.get("until") is not None:
            self.end = min(self.end, float(cue["until"]))
        self.rise = float(cue["blend_in"] if cue.get("blend_in") is not None else BLEND_IN)
        self.fall = float(cue["blend_out"] if cue.get("blend_out") is not None else BLEND_OUT)
        self.moves = self.layer == "full" and m.root is not None and "hips" in m.bones
        if self.moves:
            hips = m.quats[:, m.bones.index("hips")]
            self.yaw = np.degrees(np.unwrap(np.radians([_heading(q) for q in hips])))
            self._stand()

    def _frame(self, t: float) -> tuple[int, int, float]:
        x = min(max((min(t, self.end) - self.t0) * self.m.fps, 0.0), len(self.m.quats) - 1.0)
        i = int(x)
        return i, min(i + 1, len(self.m.quats) - 1), x - i

    def weight(self, t: float) -> float:
        up = smoothstep((t - self.t0) / self.rise) if self.rise > 0 else float(t >= self.t0)
        down = smoothstep((t - self.end) / self.fall) if self.fall > 0 else float(t > self.end)
        return up * (1.0 - down)

    def pose(self, t: float) -> dict[str, np.ndarray]:
        """The layer's bones at t, on the bones this actor has."""
        i, j, u = self._frame(t)
        return self._bones({b: qslerp(self.m.quats[i, k], self.m.quats[j, k], u) for k, b in enumerate(self.m.bones)})

    def _bones(self, q: dict) -> dict:
        from .controller import CANON_ORDER, CANON_PARENT
        for b in CANON_ORDER:                    # a bone the actor lacks hands its turn on to its children
            if b in q and b not in self.rig.J:
                own = q.pop(b)
                for c in (c for c, p in CANON_PARENT.items() if p == b):
                    q[c] = qmul(own, q[c]) if c in q else own
        wanted = {"full": None, "upper_body": TORSO, "head": HEAD}[self.layer]
        arm_or_hand = lambda b: b.startswith(("left", "right")) and b not in LEGS and not b.endswith("Eye")  # noqa: E731
        q = {b: v for b, v in q.items() if b in self.rig.J and (
            wanted is None or b in wanted or (self.layer == "upper_body" and arm_or_hand(b)))}
        if self.m.root is not None:              # a clip is a whole body: what it has no bone for is straight
            q.update({b: qidentity() for b in (TORSO + LEGS if wanted is None else wanted)
                      if b in self.rig.J and b not in q})
        return q

    def _stand(self) -> None:
        """Fit the clip's path to this actor: how far each frame lifts or lowers them so that a planted foot is on
        their floor, and the travel at which their planted feet stand still."""
        r, m = self.rig, self.m
        feet = [[b for b in (f"{s}Foot", f"{s}Toes") if b in r.J] for s in ("left", "right")]
        chain = {"hips", *(b for b in LEGS if b in r.J)}
        planted = m.planted if m.planted.any() else np.ones_like(m.planted)
        ball, low = np.zeros((len(planted), 2, 2)), np.zeros(len(planted))
        for f in range(len(planted)):
            q = self._bones({b: m.quats[f, k] for k, b in enumerate(m.bones)})
            _, pos = r.fk({b: q[b] for b in chain if b in q}, (0, 0, 0), 0.0, upto=chain)
            for s, bones in enumerate(feet):
                if bones:
                    ball[f, s] = pos[bones[-1]][:2]
            low[f] = min((pos[b][2] - r.J[b][2] for s, bones in enumerate(feet) if planted[f, s] for b in bones),
                         default=0.0)
        on = np.flatnonzero(planted.any(1))
        # their size beside the clip's body: how high the same poses hold the hips of each
        self.scale = float(np.median((r.J["hips"][2] - low[on]) / np.maximum(m.root[on, 2], 0.05)))
        both = planted[1:] & planted[:-1]
        legs = np.diff(ball, axis=0)
        path = np.broadcast_to(np.diff(m.root[:, :2], axis=0)[:, None], legs.shape)
        went = (path[both] ** 2).sum(-1)
        if went.sum() > 1e-4:                    # the middle step by ground covered: a foot rolling off its toes creeps
            per = -(path[both] * legs[both]).sum(-1) / np.maximum(went, 1e-12)
            order = np.argsort(per)
            share = np.cumsum(went[order])
            fit = float(per[order][np.searchsorted(share, share[-1] / 2)])
            if abs(fit / self.scale - 1.0) < 0.3:  # else the clip's own feet glide: they say nothing about size
                self.scale = fit
        z = m.root[:, 2] * self.scale            # in the air the clip's own rise and fall carries them over
        self.lift = z + np.interp(np.arange(len(z)), on, -low[on] - z[on])

    def travel(self, t: float) -> tuple[np.ndarray, float, float]:
        """(ground covered in the frame the actor started in, degrees turned, lift) at t."""
        i, j, u = self._frame(t)
        mix = lambda a: a[i] + (a[j] - a[i]) * u  # noqa: E731
        way = qrot(ik.rotz(-self.yaw[0]), (mix(self.m.root) - self.m.root[0]) * [1, 1, 0]) * self.scale
        return way, float(mix(self.yaw) - self.yaw[0]), float(mix(self.lift))


class MotionLayer:
    """Every motion cue of a render doc over the controller's actors."""

    def __init__(self, cues, rigs: Mapping[str, object], root: Path = ROOT, loaded: Mapping[str, Motion] | None = None):
        self.cues: dict[str, list[_Cue]] = {}
        loaded = dict(loaded or {})
        for cue in sorted(cues or (), key=lambda c: float(c["time"])):
            rig = rigs.get(str(cue["actor"]).lower())
            if rig is None:
                continue
            ref = cue.get("clip") or f"pose:{cue['pose']}"
            if ref not in loaded:
                loaded[ref] = load_clip(clip_path(ref, root)) if cue.get("clip") else load_pose(cue["pose"])
            self.cues.setdefault(rig.id, []).append(_Cue(cue, loaded[ref], rig))

    def apply(self, rig, t: float, pose: dict) -> dict:
        """The controller's pose of one actor at t with the cues laid over it."""
        cues = [c for c in self.cues.get(rig.id, ()) if t >= c.t0]
        if not cues:
            return pose
        bones = {b: np.asarray(q, float) for b, q in pose["bones"].items()}
        off, yaw = np.asarray(pose["root"]["offset"], float), float(pose["root"]["yaw_deg"])
        way, turned = np.zeros(3), 0.0
        for c in cues:
            w = c.weight(t)
            if c.moves:
                step, turn, lift = c.travel(t)
                way, turned = way + qrot(ik.rotz(turned), step), turned + turn
                off = off * (1.0 - w) + np.array([0.0, 0.0, lift]) * w
                yaw *= 1.0 - w
            if w <= 0.0:
                continue
            now = c.pose(t)
            if c.moves:                          # the turn is the actor's; the hips keep only their own sway
                now["hips"] = qmul(ik.rotz(-(c.yaw[0] + turn)), now["hips"])
            for b, q in now.items():
                bones[b] = qslerp(bones.get(b, qidentity()), q, w)
        hips = rig.J["hips"] * [1, 1, 0]
        off = qrot(ik.rotz(turned), off) + way + hips - qrot(ik.rotz(turned), hips)
        return {**pose, "bones": {b: [float(x) for x in ik.qcanon(qnormalize(q))] for b, q in bones.items()},
                "root": {"offset": [float(x) for x in off], "yaw_deg": yaw + turned}}
