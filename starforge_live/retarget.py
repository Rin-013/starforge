# SPDX-License-Identifier: Apache-2.0

"""Retarget a body-model motion (22 SMPL-style joints, local rotation matrices) onto the live rig.

World bone directions are kept: each driven bone gets the source joint's world rotation, corrected by the small
rotation between the two rest poses, so a rig with other proportions strikes the same pose. The hips path is scaled
by the leg-length ratio. Then the feet are cleaned: wherever the source's ball of the foot is low and slow, the
rig's ball is pinned to one floor point and the leg is re-solved by two-bone IK, so a planted foot does not slide.

Source convention: metres, +Y up, +Z front, +X the character's left, floor at y = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starforge_live.footik import max_hips_height, quats_from_matrices, two_bone_ik
from starforge_live.rig import Rig

TO_ENGINE = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])  # source axes -> engine axes
JOINT = {  # live bone -> source joint
    "hips": 0, "spine": 3, "chest": 6, "upperChest": 9, "neck": 12, "head": 15,
    "leftUpperLeg": 1, "leftLowerLeg": 4, "leftFoot": 7, "leftToes": 10,
    "rightUpperLeg": 2, "rightLowerLeg": 5, "rightFoot": 8, "rightToes": 11,
    "leftShoulder": 13, "leftUpperArm": 16, "leftLowerArm": 18, "leftHand": 20,
    "rightShoulder": 14, "rightUpperArm": 17, "rightLowerArm": 19, "rightHand": 21,
}
# bones whose rest direction (toward the named child) is matched to the source's; a hand follows its forearm. Feet
# and toes are not matched: they keep the rig's own build (a heeled boot stays heeled on a barefoot source's motion)
AIMED = {f"{s}{a}": f"{s}{b}" for s in ("left", "right") for a, b in (
    ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"),
    ("Shoulder", "UpperArm"), ("UpperArm", "LowerArm"), ("LowerArm", "Hand"))}
FOLLOW = {f"{s}Hand": f"{s}LowerArm" for s in ("left", "right")}
CONTACT_HEIGHT = 0.035  # the source's ball joint is this close to its standing height (m) ...
CONTACT_SPEED = 0.35  # ... and slower than this (m/s): the foot is planted
EASE = 5  # frames over which a pin's correction fades in before a contact and out after it
REACH = 0.995  # the hips stay low enough that each ankle is within this fraction of the leg's length


@dataclass
class Clip:
    """A motion on the live rig: engine convention, rotations local and rest-relative (the hips row is world)."""

    bones: tuple[str, ...]
    fps: float
    root: np.ndarray  # (T, 3) hips world position
    quats: np.ndarray  # (T, B, 4) xyzw
    planted: np.ndarray  # (T, 2) bool: left, right foot pinned to the floor

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, bones=np.array(self.bones), fps=self.fps, root=self.root, quats=self.quats,
                            planted=self.planted)

    @staticmethod
    def load(path: str | Path) -> Clip:
        d = np.load(path)
        return Clip(tuple(str(b) for b in d["bones"]), float(d["fps"]), d["root"], d["quats"], d["planted"])


def matrices(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) of xyzw unit quaternions (..., 4)."""
    x, y, z, w = (q[..., i].astype(float) for i in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vectors a to b, (..., 3) -> (..., 3, 3)."""
    v = np.cross(a, b)
    c = np.sum(a * b, axis=-1)[..., None, None]
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 0] = -v[..., 2], v[..., 1], v[..., 2]
    k[..., 1, 2], k[..., 2, 0], k[..., 2, 1] = -v[..., 0], -v[..., 1], v[..., 0]
    return np.eye(3) + k + k @ k / (1.0 + c)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[first, last] index pairs of the True runs of a 1-D mask."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def planted_frames(ball: np.ndarray, stand_height: float, fps: float) -> np.ndarray:
    """(T,) bool: the ball of a foot (T, 3; engine) is on the floor. Gaps up to 2 frames are closed, runs under 4 dropped."""
    speed = np.linalg.norm(np.gradient(ball[:, :2], axis=0), axis=1) * fps
    mask = (ball[:, 2] < stand_height + CONTACT_HEIGHT) & (speed < CONTACT_SPEED)
    for a, b in runs(~mask):
        if b - a < 2 and a > 0 and b < len(mask) - 1:
            mask[a:b + 1] = True
    for a, b in runs(mask):
        if b - a < 3:
            mask[a:b + 1] = False
    return mask


def pin(ball: np.ndarray, planted: np.ndarray, floor_z: float) -> np.ndarray:
    """(T, 3) offset that holds the ball on one floor point through each planted run and fades in and out around it."""
    delta, weight = np.zeros_like(ball), np.zeros(len(ball))
    for a, b in runs(planted):
        anchor = np.array([*ball[a:b + 1, :2].mean(axis=0), floor_z])
        for t in range(max(a - EASE, 0), min(b + EASE, len(ball) - 1) + 1):
            edge = min(max(t, a), b)
            x = 1.0 - abs(t - edge) / (EASE + 1.0)
            w = x * x * (3.0 - 2.0 * x)
            if w > weight[t]:
                weight[t], delta[t] = w, w * (anchor - ball[edge])
    return delta


def retarget(rotmat: np.ndarray, transl: np.ndarray, src_rest: np.ndarray, src_parents: np.ndarray, src_floor: float,
             rig: Rig, fps: float = 30.0) -> Clip:
    """The motion on `rig`.

    rotmat (T, >=22, 3, 3) local rotations and transl (T, 3) root translation of the source (the root joint sits at
    its rest position plus transl); src_rest (>=22, 3) its rest joints, src_parents its parent indices, src_floor
    the height of its soles in the rest frame. The source's floor is found from its feet: the lower ball of the
    two is on the ground most of the time.
    """
    n = len(rotmat)
    world = np.empty((n, 22, 3, 3))
    pos = np.empty((n, 22, 3))
    for j in range(22):
        p = src_parents[j]
        world[:, j] = rotmat[:, j] if p < 0 else world[:, p] @ rotmat[:, j]
        pos[:, j] = src_rest[0] + transl if p < 0 else pos[:, p] + np.einsum("tij,j->ti", world[:, p], src_rest[j] - src_rest[p])
    world = TO_ENGINE @ world @ TO_ENGINE.T
    pos = pos @ TO_ENGINE.T
    rest = (src_rest[:22] - [0.0, src_floor, 0.0]) @ TO_ENGINE.T
    balls = [JOINT["leftToes"], JOINT["rightToes"]]
    pos[:, :, 2] -= np.median(pos[:, balls, 2].min(axis=1)) - rest[balls, 2].mean()

    bones = tuple(b for b in rig.names if b in JOINT)
    live = rig.subset(bones)
    source = dict(JOINT)
    if "upperChest" not in bones:
        source["chest"] = JOINT["upperChest"]  # the chest then carries the whole upper back
    rot = {}
    for b in bones:
        r = world[:, source[b]]
        aimed = b if b in AIMED else FOLLOW.get(b)
        if aimed:
            j, c = source[aimed], source[AIMED[aimed]]
            r = r @ between(_unit(live.offsets[live.index(AIMED[aimed])].astype(float)), _unit(rest[c] - rest[j]))
        rot[b] = r

    def leg_length(p: np.ndarray, hip: int, knee: int, ankle: int) -> tuple[float, float]:
        return float(np.linalg.norm(p[knee] - p[hip])), float(np.linalg.norm(p[ankle] - p[knee]))

    upper, lower = leg_length(live.rest_world, *(live.index(f"left{x}") for x in ("UpperLeg", "LowerLeg", "Foot")))
    scale = (upper + lower) / sum(leg_length(rest, 1, 4, 7))
    hips = pos[:, 0] * scale
    hips[:, 2] = live.rest_world[0, 2] + scale * (pos[:, 0, 2] - rest[0, 2])

    planted = np.zeros((n, 2), dtype=bool)
    legs = []
    for side, name in enumerate(("left", "right")):
        up, lo, foot, toes = (live.index(f"{name}{x}") for x in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
        planted[:, side] = planted_frames(pos[:, source[f"{name}Toes"]], rest[source[f"{name}Toes"], 2], fps)
        hip = hips + np.einsum("tij,j->ti", rot["hips"], live.offsets[up])
        ankle = (hip + np.einsum("tij,j->ti", rot[f"{name}UpperLeg"], live.offsets[lo])
                 + np.einsum("tij,j->ti", rot[f"{name}LowerLeg"], live.offsets[foot]))
        to_ball = np.einsum("tij,j->ti", rot[f"{name}Foot"], live.offsets[toes])
        target = ankle + pin(ankle + to_ball, planted[:, side], float(live.rest_world[toes, 2]))
        legs.append((name, up, lo, foot, target))

    # lower the hips where a leg would have to stretch past REACH, spread over neighbouring frames so nothing kinks
    drop = np.zeros(n)
    for name, up, lo, foot, target in legs:
        hip = hips + np.einsum("tij,j->ti", rot["hips"], live.offsets[up])
        limit = np.array([max_hips_height(hips[t, 2], hip[t], target[t], upper + lower, REACH) for t in range(n)])
        drop = np.maximum(drop, hips[:, 2] - limit)
    if drop.max() > 0.0:
        width = 4
        padded = np.pad(drop, width, mode="edge")
        drop = np.array([padded[t:t + 2 * width + 1].max() for t in range(n)])
        kernel = np.hanning(2 * width + 3)[1:-1]
        drop = np.convolve(np.pad(drop, width, mode="edge"), kernel / kernel.sum(), mode="valid")
        hips[:, 2] -= drop

    for name, up, lo, foot, target in legs:
        hip = hips + np.einsum("tij,j->ti", rot["hips"], live.offsets[up])
        front = rot[f"{name}UpperLeg"][:, :, 1]  # the thigh's own front: the knee bends that way
        for t in range(n):
            knee, ankle = two_bone_ik(hip[t], upper, lower, target[t], front[t])
            for bone, child, a, b in ((f"{name}UpperLeg", lo, hip[t], knee), (f"{name}LowerLeg", foot, knee, ankle)):
                was = rot[bone][t] @ _unit(live.offsets[child].astype(float))
                rot[bone][t] = between(was, _unit(b - a)) @ rot[bone][t]

    local = np.stack([rot[b] if live.parents[i] < 0 else np.swapaxes(rot[bones[live.parents[i]]], 1, 2) @ rot[b]
                      for i, b in enumerate(bones)], axis=1)
    return Clip(bones, fps, hips.astype(np.float32), quats_from_matrices(local).astype(np.float32), planted)


def mirrored(clip: Clip) -> Clip:
    """The clip as a mirror shows it (left and right swapped), for a rig whose rest pose is symmetric."""
    other = {"left": "right", "right": "left"}
    swap = [clip.bones.index(next((other[s] + b[len(s):] for s in other if b.startswith(s)), b)) for b in clip.bones]
    return Clip(clip.bones, clip.fps, clip.root * np.array([-1.0, 1.0, 1.0], dtype=clip.root.dtype),
                clip.quats[:, swap] * np.array([1.0, -1.0, -1.0, 1.0], dtype=clip.quats.dtype), clip.planted[:, ::-1].copy())


def joint_positions(clip: Clip, rig: Rig) -> np.ndarray:
    """(T, B, 3) world positions of the clip's bones on `rig` (forward kinematics)."""
    live = rig.subset(clip.bones)
    m = matrices(clip.quats)
    world, pos = [None] * len(clip.bones), [None] * len(clip.bones)
    for i, p in enumerate(live.parents):
        world[i] = m[:, i] if p < 0 else world[p] @ m[:, i]
        pos[i] = clip.root.astype(float) if p < 0 else pos[p] + np.einsum("tij,j->ti", world[p], live.offsets[i])
    return np.stack(pos, axis=1)


def foot_slide(clip: Clip, rig: Rig) -> float:
    """Largest distance (m) the ball of a planted foot moves between two frames."""
    pos = joint_positions(clip, rig)
    worst = 0.0
    for side, name in enumerate(("leftToes", "rightToes")):
        ball = pos[:, clip.bones.index(name)]
        both = clip.planted[1:, side] & clip.planted[:-1, side]
        if both.any():
            worst = max(worst, float(np.linalg.norm(np.diff(ball, axis=0), axis=1)[both].max()))
    return worst
