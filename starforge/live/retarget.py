# SPDX-License-Identifier: Apache-2.0

"""Retarget a body-model motion (22 SMPL-style joints, local rotation matrices) onto the live rig.

World bone directions are kept: each driven bone gets the source joint's world rotation, corrected by the small
rotation between the two rest poses, so a rig with other proportions strikes the same pose. The hips path is scaled
by the leg-length ratio. Then the feet are cleaned: wherever the source's ball of the foot is low and slow, the
rig's ball is pinned to one floor point and the leg is re-solved by two-bone IK, so a planted foot does not slide.

Source convention: metres, +Y up, +Z front, +X the character's left, floor at y = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from starforge.live.footik import MAX_REACH, max_hips_height, quats_from_matrices, two_bone_ik
from starforge.live.rig import Rig

TO_ENGINE = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])  # source axes -> engine axes
JOINT = {  # live bone -> source joint
    "hips": 0, "spine": 3, "chest": 6, "upperChest": 9, "neck": 12, "head": 15,
    "leftUpperLeg": 1, "leftLowerLeg": 4, "leftFoot": 7, "leftToes": 10,
    "rightUpperLeg": 2, "rightLowerLeg": 5, "rightFoot": 8, "rightToes": 11,
    "leftShoulder": 13, "leftUpperArm": 16, "leftLowerArm": 18, "leftHand": 20,
    "rightShoulder": 14, "rightUpperArm": 17, "rightLowerArm": 19, "rightHand": 21,
}
# bones whose rest direction (toward the named child) is matched to the source's; a hand follows its forearm. Feet
# and toes are not matched: they keep the rig's own build (a heeled boot stays heeled on a barefoot source's motion),
# and where the tip of the shoe is known the toes take nothing from the source: they bend as the floor asks
AIMED = {f"{s}{a}": f"{s}{b}" for s in ("left", "right") for a, b in (
    ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"),
    ("Shoulder", "UpperArm"), ("UpperArm", "LowerArm"), ("LowerArm", "Hand"))}
FOLLOW = {f"{s}Hand": f"{s}LowerArm" for s in ("left", "right")}
CONTACT_HEIGHT = 0.035  # the source's ball joint is this close to its standing height (m) ...
CONTACT_SPEED = 0.35  # ... and slower than this (m/s): the foot is planted
EASE = 5  # frames over which a pin's correction fades in before a contact and out after it
OUT = 30  # degrees: the most her arm is swung out at the shoulder to keep her forearm out of her outline
DIP = 0.02  # the hips give this much (m) to keep a foot that is pushing off on the floor; past it the foot has left


@dataclass
class Clip:
    """A motion on the live rig: engine convention, rotations local and rest-relative (the hips row is world)."""

    bones: tuple[str, ...]
    fps: float
    root: np.ndarray  # (T, 3) hips world position
    quats: np.ndarray  # (T, B, 4) xyzw
    planted: np.ndarray  # (T, 2) bool: left, right foot pinned to the floor
    lift: np.ndarray | None = None  # (T, 2) m: how far a pinned ball has rolled up onto its toe; None = nowhere
    finished: bool = False  # it has her living stand, loose arms and fingers already (playback.finished)

    def save(self, path: str | Path) -> None:
        more = {} if self.lift is None else {"lift": self.lift}
        np.savez_compressed(path, bones=np.array(self.bones), fps=self.fps, root=self.root, quats=self.quats,
                            planted=self.planted, finished=self.finished, **more)

    @staticmethod
    def load(path: str | Path) -> Clip:
        d = np.load(path)
        return Clip(tuple(str(b) for b in d["bones"]), float(d["fps"]), d["root"], d["quats"], d["planted"],
                    d["lift"] if "lift" in d.files else None, bool(d["finished"]) if "finished" in d.files else False)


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


def held(planted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every frame, the frame of a planted run it leans on and how much: 1 inside a run, fading over EASE frames
    before and after it, 0 elsewhere."""
    lean, weight = np.arange(len(planted)), np.zeros(len(planted))
    for a, b in runs(planted):
        for t in range(max(a - EASE, 0), min(b + EASE, len(planted) - 1) + 1):
            edge = min(max(t, a), b)
            x = 1.0 - abs(t - edge) / (EASE + 1.0)
            w = x * x * (3.0 - 2.0 * x)
            if w > weight[t]:
                lean[t], weight[t] = edge, w
    return lean, weight


def pin(ball: np.ndarray, planted: np.ndarray, floor_z: float, lift: np.ndarray | None = None) -> np.ndarray:
    """(T, 3) offset that holds the ball on one floor point through each planted run, `lift` (T,) above the floor
    where the foot has rolled onto its toe, and fades in and out around the run. A fading ball is never carried
    lower than both its own height and the run's (a ball that jumps up as its run ends was carried below the floor)."""
    target = ball.astype(float)
    for a, b in runs(planted):
        target[a:b + 1, :2] = ball[a:b + 1, :2].mean(axis=0)
    target[:, 2] = floor_z if lift is None else floor_z + lift
    lean, weight = held(planted)
    out = weight[:, None] * (target[lean] - ball[lean])
    out[:, 2] = np.maximum(out[:, 2], np.minimum(target[lean, 2] - ball[:, 2], 0.0))
    return out


def toe_bend(foot: np.ndarray, tip: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the toes bend up from straight with the foot (radians about the foot's own +X) to keep the tip of the
    shoe out of the floor, and how high the ball can stand over that tip with the shoe straight (m).

    foot (T, 3, 3): world rotation of the foot; tip (3,): toes joint to the shoe's tip at rest; height (T,): the
    ball above its standing height. A flat foot bends nothing; a heel that rises over a ball on the floor bends the
    toes flat; a ball that rises as well rolls the shoe onto its tip, straight at the last.
    """
    down = foot[:, 2, :]  # the tip's height under its joint is c + a cos(bend) + b sin(bend)
    c, a, b = down[:, 0] * tip[0], down[:, 1] * tip[1] + down[:, 2] * tip[2], down[:, 2] * tip[1] - down[:, 1] * tip[2]
    on_floor = tip[2] - height - c
    bend = np.arctan2(b, a) - np.arccos(np.clip(on_floor / np.maximum(np.hypot(a, b), 1e-9), -1.0, 1.0))
    return np.where(a >= on_floor, 0.0, np.maximum(bend, 0.0)), np.maximum(tip[2] - c - a, 0.0)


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
    # her back, as one line from the hips to the head, stands as the source's does, not as her own was built (each
    # back joint alone would not do: the source's spine joint sits 7 cm behind its hips, hers over them)
    low, base, top = (live.rest_world[live.index(b)].astype(float) for b in ("hips", "spine", "head"))
    lean = low + np.linalg.norm(top - low) * _unit(rest[source["head"]] - rest[0])
    upright = between(_unit(top - base), _unit(lean - base))
    rot = {}
    for b in bones:
        r = world[:, source[b]]
        if b in ("spine", "chest", "upperChest", "neck"):
            r = r @ upright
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
    lifts = np.zeros((n, 2), dtype=np.float32)
    legs = []
    for side, name in enumerate(("left", "right")):
        up, lo, foot, toes = (live.index(f"{name}{x}") for x in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
        planted[:, side] = planted_frames(pos[:, source[f"{name}Toes"]], rest[source[f"{name}Toes"], 2], fps)
        hip = hips + np.einsum("tij,j->ti", rot["hips"], live.offsets[up])
        ankle = (hip + np.einsum("tij,j->ti", rot[f"{name}UpperLeg"], live.offsets[lo])
                 + np.einsum("tij,j->ti", rot[f"{name}LowerLeg"], live.offsets[foot]))
        ball = ankle + np.einsum("tij,j->ti", rot[f"{name}Foot"], live.offsets[toes])
        floor_z = float(live.rest_world[toes, 2])
        # a pinned ball is as far off the floor as the source's own is (landing, rolling off); a rig whose foot is
        # shorter than the source's cannot raise its ankle as far over the ball, so it rolls onto the tip of its
        # shoe as well, and where the leg still cannot keep the foot down, the foot has left the floor
        j = source[f"{name}Toes"]
        room = scale * np.maximum(pos[:, j, 2] - rest[j, 2], 0.0)
        if live.toe_tip is not None:
            tip = live.toe_tip[side].astype(float)
            room = np.maximum(room, toe_bend(rot[f"{name}Foot"], tip, np.zeros(n))[1])
        lift = np.clip(ball[:, 2] - floor_z, 0.0, room)
        target = ankle + pin(ball, planted[:, side], floor_z, lift)
        short = [hips[t, 2] - max_hips_height(hips[t, 2], hip[t], target[t], upper + lower, MAX_REACH) for t in range(n)]
        for a, b in runs(planted[:, side]):
            last = b
            while last > a and short[last] > DIP:
                last -= 1
            if last < b:  # what is left of a run cut down to under four frames is no stance at all
                planted[(a if last - a < 3 else last + 1):b + 1, side] = False
        target = ankle + pin(ball, planted[:, side], floor_z, lift)
        if live.toe_tip is not None:
            bend = toe_bend(rot[f"{name}Foot"], tip, target[:, 2] + (ball - ankle)[:, 2] - floor_z)[0]
            bent = np.tile(np.eye(3), (n, 1, 1))
            bent[:, 1, 1] = bent[:, 2, 2] = np.cos(bend)
            bent[:, 2, 1] = np.sin(bend)
            bent[:, 1, 2] = -bent[:, 2, 1]
            rot[f"{name}Toes"] = rot[f"{name}Foot"] @ bent
        lifts[:, side] = np.where(planted[:, side], lift, 0.0)
        legs.append((name, up, lo, foot, target))

    # lower the hips where a leg would have to stretch past what the leg solver reaches, spread over the frames next
    # to it so nothing kinks, and no wider: a step's push must not lower the whole step
    drop = np.zeros(n)
    for name, up, lo, foot, target in legs:
        hip = hips + np.einsum("tij,j->ti", rot["hips"], live.offsets[up])
        limit = np.array([max_hips_height(hips[t, 2], hip[t], target[t], upper + lower, MAX_REACH) for t in range(n)])
        drop = np.maximum(drop, hips[:, 2] - limit)
    if drop.max() > 0.0:
        width = 2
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

    if live.hip_skin is not None:
        for side, sign in (("left", 1.0), ("right", -1.0)):
            swing_out(rot, hips, live, side, sign)

    local = np.stack([rot[b] if live.parents[i] < 0 else np.swapaxes(rot[bones[live.parents[i]]], 1, 2) @ rot[b]
                      for i, b in enumerate(bones)], axis=1)
    return Clip(bones, fps, hips.astype(np.float32), quats_from_matrices(local).astype(np.float32), planted, lifts)


def clear_angle(arm: np.ndarray, body: np.ndarray, front: np.ndarray, sign: float, radius: float, now: float = 0.0,
                hinge: np.ndarray | None = None, share: float = 1.0) -> float:
    """The least angle (radians, whole degrees up to OUT) an arm swung out about `front` needs to keep its points (N, 3)
    `radius` away from the points `body` (M, 3), both from its shoulder; OUT if none is enough. An arm already swung out
    by `now` comes in from there only as far as the way is clear: her outline is a shell, and inside it is clear again.
    With `hinge` (N, 3) each point hangs from there: the hinge is swung out, and the point about it by `share` of that."""
    angles = np.radians(np.arange(OUT + 1.0))

    def swung(p: np.ndarray, by: float) -> np.ndarray:  # Rodrigues about `front` for each angle: (A, N, 3)
        c, s = np.cos(by * sign * angles)[:, None, None], np.sin(by * sign * angles)[:, None, None]
        return c * p + s * np.cross(front, p) + (1.0 - c) * (p @ front)[None, :, None] * front

    out = swung(arm, 1.0) if hinge is None else swung(hinge, 1.0) + swung(arm - hinge, share)
    # Cull points outside the swept forearm's bounds before evaluating
    # 31 angles x 8 samples against a detailed skinned mesh. A point outside
    # by more than the radius on any axis cannot obstruct any sample.
    lo = out.min(axis=(0, 1)) - radius
    hi = out.max(axis=(0, 1)) + radius
    nearby = ((body >= lo) & (body <= hi)).all(axis=1)
    if not nearby.any():
        return 0.0
    body, flat = body[nearby], out.reshape(-1, 3)
    gap = (np.sum(flat * flat, axis=1)[:, None] + np.sum(body * body, axis=1) - 2.0 * flat @ body.T).reshape(len(angles), -1).min(axis=1)
    clear = np.flatnonzero(gap >= radius * radius)
    start = min(round(math.degrees(now)), len(angles) - 1)
    blocked = np.flatnonzero(gap[:start + 1] < radius * radius)
    if len(blocked) and blocked[-1] < start:
        return float(angles[blocked[-1] + 1])
    if not len(blocked):
        return 0.0
    clear = clear[clear > start]
    return float(angles[clear[0]] if len(clear) else angles[-1])


def swing_out(rot: dict[str, np.ndarray], hips: np.ndarray, rig: Rig, side: str, sign: float) -> None:
    """Swing the `side` arm (world rotations in `rot`) out at the shoulder, about her hips' front, by the least angle
    in whole degrees up to OUT that keeps her forearm out of her outline about the hips (rig.hip_skin), eased over
    the frames next to it. `sign` turns the arm away from her (+1 her left)."""
    chain, b = [], rig.index(f"{side}UpperArm")
    while rig.parents[b] >= 0:
        chain.append(b)
        b = int(rig.parents[b])
    shoulder = hips.copy()
    for b in reversed(chain):
        shoulder += np.einsum("tij,j->ti", rot[rig.names[rig.parents[b]]], rig.offsets[b])
    elbow = shoulder + np.einsum("tij,j->ti", rot[f"{side}UpperArm"], rig.offsets[rig.index(f"{side}LowerArm")])
    wrist = elbow + np.einsum("tij,j->ti", rot[f"{side}LowerArm"], rig.offsets[rig.index(f"{side}Hand")])
    skin = rig.hip_skin - rig.rest_world[0]
    need = np.zeros(len(hips))
    for t in range(len(hips)):
        front = rot["hips"][t, :, 1]
        arm = np.linspace(elbow[t], wrist[t], 8) - shoulder[t]
        body = hips[t] - shoulder[t] + skin @ rot["hips"][t].T
        need[t] = clear_angle(arm, body, front, sign, rig.arm_radius)
    if need.max() == 0.0:
        return
    width = 3
    padded = np.pad(need, width, mode="edge")
    need = np.array([padded[t:t + 2 * width + 1].max() for t in range(len(need))])
    kernel = np.hanning(2 * width + 3)[1:-1]
    need = np.convolve(np.pad(need, width, mode="edge"), kernel / kernel.sum(), mode="valid")
    front = rot["hips"][:, :, 1]
    k = np.zeros((len(need), 3, 3))  # cross-product matrices of `front`
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -front[:, 2], front[:, 1], -front[:, 0]
    k -= np.swapaxes(k, 1, 2)
    a = sign * need[:, None, None]
    turn = np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)
    for bone in ("UpperArm", "LowerArm", "Hand"):
        rot[f"{side}{bone}"] = turn @ rot[f"{side}{bone}"]


def mirrored(clip: Clip) -> Clip:
    """The clip as a mirror shows it (left and right swapped), for a rig whose rest pose is symmetric."""
    other = {"left": "right", "right": "left"}
    # Hand captures may carry only the acting hand's fingers. Keep the order of paired
    # tracks and rename a lone track to the other side, so a second mirror is exact.
    index = {bone: i for i, bone in enumerate(clip.bones)}
    reflected = [next((other[s] + b[len(s):] for s in other if b.startswith(s)), b) for b in clip.bones]
    swap = [index.get(b, i) for i, b in enumerate(reflected)]
    bones = tuple(reflected[i] for i in swap)
    return Clip(bones, clip.fps, clip.root * np.array([-1.0, 1.0, 1.0], dtype=clip.root.dtype),
                clip.quats[:, swap] * np.array([1.0, -1.0, -1.0, 1.0], dtype=clip.quats.dtype), clip.planted[:, ::-1].copy(),
                None if clip.lift is None else clip.lift[:, ::-1].copy())


def despiked(clip: Clip, jump: float = 8.0) -> Clip:
    """The clip without its single-frame capture glitches: a frame in which a joint stands more than `jump` degrees
    from halfway between the frame before and the frame after, and further from there than either of those two
    stands from halfway between its own neighbours, and more than `jump` degrees from where the joint's turn over the
    two frames before it leads and from where its turn over the two frames after it leads (the first and last frame
    taken as held beyond the clip), takes that halfway rotation. (A joint that turns steadily, however fast, stands
    halfway between its neighbours in every frame; one that starts or stops turning fast, a knee as its foot lifts or
    lands, stands where its turn on one side leads.)"""
    q = clip.quats.astype(float)
    mid = q[:-2] + q[2:] * np.sign(np.sum(q[:-2] * q[2:], axis=-1, keepdims=True))
    mid /= np.linalg.norm(mid, axis=-1, keepdims=True)
    off = np.zeros(q.shape[:2])
    off[1:-1] = np.degrees(2.0 * np.arccos(np.abs(np.sum(q[1:-1] * mid, axis=-1)).clip(0.0, 1.0)))
    m = matrices(q)
    m = np.concatenate([m[:1], m, m[-1:]])  # m[t + 1] is frame t
    n = len(q)

    def apart(lead: np.ndarray) -> np.ndarray:  # degrees between frames 1 .. n-2 and the rotations `lead`
        cos = (np.sum(m[2:n] * lead, axis=(-2, -1)) - 1.0) / 2.0
        return np.degrees(np.arccos(cos.clip(-1.0, 1.0)))

    before = m[1:n - 1] @ np.swapaxes(m[0:n - 2], -1, -2) @ m[1:n - 1]  # frame t-1 turned on by the turn into it
    after = m[3:n + 1] @ np.swapaxes(m[4:n + 2], -1, -2) @ m[3:n + 1]
    worst = ((off[1:-1] > jump) & (off[1:-1] > off[:-2]) & (off[1:-1] > off[2:])
             & (apart(before) > jump) & (apart(after) > jump))
    q[1:-1][worst] = mid[worst]
    return replace(clip, quats=q.astype(clip.quats.dtype))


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
