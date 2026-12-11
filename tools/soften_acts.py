# SPDX-License-Identifier: Apache-2.0

"""A calmer act table, built from one of acted capture takes.

usage: python -B tools/soften_acts.py IN_ACTS OUT_ACTS IDLE.npz AVATAR.vrm

IN_ACTS is an act table folder (acts.json and its clips, see starforge_live/layers.py); OUT_ACTS, which must not
exist yet, gets the new one. IDLE.npz is one of her idle clips: its first frame is the standing body the acts are
measured and posed on. Acts named in SOFTEN are made calmer from their take; RAISE_HAND is posed instead of taken
(no capture take of a calm raised hand was at hand); any other act is copied as it is.

SOFTEN, per act, on the arm it claims:
1. reach: the shoulder and upper arm turn only REACH of the way from her standing arm (the act's first frame) toward
   the take's;
2. elbow: while the arm is away from where it hangs, the elbow is bent by one more offset (about the elbow's own
   hinge, found from the take's most bent frame) so that its least bend while away is ELBOW degrees, never past
   ELBOW_MAX: no gesture is a straight rod, and the take's own elbow motion (the wave) stays;
3. life: while away, the upper arm and forearm drift by a few degrees on two slow sines;
4. pace: frames where the hand would move faster than VMAX m/s are stretched (the stretch smoothed), which also eases
   the lift and the drop in and out;
5. hand: the act's "hand" (how far her own curl stays, 0 to 1).

RAISE_HAND: her hand raised beside her head, palm forward, elbow bent and pointing out and down. The pose is solved
on her standing body (two-bone reach to a wrist point beside her head). On the way her upper arm turns straight to
its pose while her forearm swings up in front of her (by way of RAISE["fore"]); she holds with a little life and
goes back the same way.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starforge_live.footik import aim, basis, quats_from_matrices, two_bone_ik  # noqa: E402
from starforge_live.retarget import Clip, joint_positions, matrices  # noqa: E402
from starforge_live.rig import Rig, load_rig  # noqa: E402

#        reach  elbow  vmax  hand  life (deg)  description (None: keep)
SOFTEN = {
    "wave": (0.75, 70.0, 0.9, 0.55, 3.0, None),
    "hold_out_hand": (0.55, 75.0, 0.7, 0.4, 2.5, None),
}
ELBOW_MAX = 100.0  # deg: the offset never bends the elbow past this (a hand folded to the shoulder passes her face)
AWAY = 25.0  # deg the upper arm has turned from where it hangs by which the elbow rule and the life are full

RAISE_HAND = "raise_hand"
RAISE = dict(
    wrist=(0.28, -0.10, 0.06),  # m from her head joint, in her chest's frame (out to her side, forward, up): beside
    # her head and a little behind her face, so the hand covers her face neither from the front nor from the side
    pole=(1.0, -0.3, -0.6),  # where the raised elbow points (out, forward, down), in her chest's frame
    fore=(0.6, 0.8, 0.4),  # halfway up her forearm points this way (out, forward, up): it bends up in front of her
    up=1.0,  # s
    hold=0.9,  # s
    down=1.2,  # s
    life=(2.0, 2.5, 5.0),  # deg: upper arm, forearm, hand drift while held
    hand=0.5,
    description="raise a hand for a moment",
)


def qmul(a, b):
    ax, ay, az, aw = (a[..., i] for i in range(4))
    bx, by, bz, bw = (b[..., i] for i in range(4))
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def axis_angle(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis, axis=-1, keepdims=True)
    ang = np.asarray(ang, float)[..., None]
    return np.concatenate([np.sin(ang / 2) * axis, np.cos(ang / 2)], axis=-1)


def slerp(a, b, u):
    b = b * np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    th = np.arccos(np.clip(np.sum(a * b, axis=-1, keepdims=True), -1.0, 1.0))
    sin = np.where(th > 1e-6, np.sin(th), 1.0)
    q = np.where(th > 1e-6, (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / sin, (1 - u) * a + u * b)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def turned(q, ref):
    return np.degrees(2.0 * np.arccos(np.abs(np.sum(q * ref, axis=-1)).clip(0.0, 1.0)))


def positions(c: Clip, idle: Clip, rig: Rig, arm: list[str]):
    """Joint positions of the act over her standing pose (all but the arm bones held at the idle's first frame)."""
    q = np.repeat(idle.quats[:1].astype(float), len(c.quats), 0)
    for b in arm:
        q[:, idle.bones.index(b)] = c.quats[:, c.bones.index(b)]
    v = replace(idle, root=np.repeat(idle.root[:1], len(q), 0), quats=q.astype(np.float32), planted=np.ones((len(q), 2), bool), lift=None)
    return joint_positions(v, rig), idle.bones.index


def elbow_bend(p, ix, s):
    sh, el, ha = (p[:, ix(s + b)] for b in ("UpperArm", "LowerArm", "Hand"))
    u, v = el - sh, ha - el
    return np.degrees(np.arccos(np.clip(np.sum(u * v, -1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1), -1, 1)))


def soften(name: str, c: Clip, side: str, plan, idle: Clip, rig: Rig) -> Clip:
    reach, elbow_min, vmax, _, life, _ = plan
    q = c.quats.astype(float)
    sh, up, lo, ha = (c.bones.index(side + b) for b in ("Shoulder", "UpperArm", "LowerArm", "Hand"))
    arm = [c.bones[k] for k in (sh, up, lo, ha)]
    p0, ix = positions(c, idle, rig, arm)
    bend0 = elbow_bend(p0, ix, side)
    away = smooth(turned(q[:, up], q[:1, up]) / AWAY)
    for k in (sh, up):  # 1. reach
        q[:, k] = slerp(q[:1, k].repeat(len(q), 0), q[:, k], reach)
    fore = rig.offsets[rig.index(side + "Hand")].astype(float)  # 2. elbow
    m_lo = matrices(q[:, lo])
    hinge = np.cross(m_lo[0] @ fore, m_lo[int(np.argmax(bend0))] @ fore)
    bend1 = elbow_bend(*positions(replace(c, quats=q.astype(np.float32)), idle, rig, arm), side)
    held = bend1[away > 0.99] if (away > 0.99).any() else bend1
    extra = np.radians(away * max(elbow_min - float(held.min()), 0.0))
    extra = np.minimum(extra, np.radians(np.maximum(ELBOW_MAX - bend1, 0.0)))
    q[:, lo] = qmul(axis_angle(hinge, extra), q[:, lo])
    t = np.arange(len(q)) / c.fps  # 3. life
    rng = np.random.default_rng(len(name))
    for k, axis in ((up, rng.normal(size=3)), (lo, hinge)):
        drift = np.radians(life) * away * (0.6 * np.sin(2 * np.pi * 0.37 * t + rng.uniform(0, 6.3)) + 0.4 * np.sin(2 * np.pi * 0.71 * t + rng.uniform(0, 6.3)))
        q[:, k] = qmul(axis_angle(axis, drift), q[:, k])
    p2, _ = positions(replace(c, quats=q.astype(np.float32)), idle, rig, arm)  # 4. pace
    v = np.r_[0.0, np.linalg.norm(np.diff(p2[:, ix(side + "Hand")], axis=0), axis=1) * c.fps]
    stretch = np.maximum(v / vmax, 1.0)
    k = np.hanning(9)[1:-1]
    stretch = np.maximum(np.convolve(np.pad(stretch, 3, mode="edge"), k / k.sum(), mode="valid"), 1.0)
    n_new = int(np.ceil(np.cumsum(stretch[1:])[-1])) + 1
    f = np.interp(np.arange(n_new, dtype=float), np.r_[0.0, np.cumsum(stretch[1:])], np.arange(len(q), dtype=float))
    i = np.minimum(f.astype(int), len(q) - 2)
    root = c.root[i] + (f - i)[:, None] * (c.root[i + 1] - c.root[i])
    near = np.rint(f).astype(int)
    return replace(c, root=root.astype(c.root.dtype), quats=slerp(q[i], q[i + 1], (f - i)[:, None, None]).astype(np.float32),
                   planted=c.planted[near].copy(), lift=None if c.lift is None else c.lift[near].copy())


def raise_hand(c: Clip, side: str, idle: Clip, rig: Rig) -> Clip:
    """RAISE_HAND posed on her standing body: frames from where her arm hangs in the idle to the pose and back."""
    sub = rig.subset(idle.bones)
    m = matrices(idle.quats[0].astype(float))
    world = []
    for i, p in enumerate(sub.parents):
        world.append(m[i] if p < 0 else world[p] @ m[i])
    pos = joint_positions(replace(idle, root=idle.root[:1], quats=idle.quats[:1], planted=idle.planted[:1], lift=None), rig)[0]
    ix = idle.bones.index
    chest = world[ix("chest")]
    out = 1.0 if pos[ix(side + "UpperArm"), :] @ chest[:, 0] > pos[ix("head")] @ chest[:, 0] else -1.0  # her side, in x
    frame = chest @ np.diag([out, 1.0, 1.0])  # (out to her side, forward, up)
    s, up_len, lo_len = pos[ix(side + "UpperArm")], *(float(np.linalg.norm(sub.offsets[ix(side + b)])) for b in ("LowerArm", "Hand"))
    rest_dir = {b: rig.offsets[rig.index(side + c_)] / np.linalg.norm(rig.offsets[rig.index(side + c_)]) for b, c_ in
                (("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("Hand", "MiddleProximal"))}
    palm_rest = np.array([0.0, 0.0, -1.0])  # a VRM stands in a T with its palms down
    pole = frame @ np.array(RAISE["pole"])
    w0, w1 = pos[ix(side + "Hand")], pos[ix("head")] + frame @ np.array(RAISE["wrist"])
    palm0, palm1 = world[ix(side + "Hand")] @ palm_rest, frame[:, 1]  # her palm turns from her thigh to the front
    parent = world[ix(side + "Shoulder")]
    t = np.arange(int(round((RAISE["up"] + RAISE["hold"] + RAISE["down"]) * c.fps)) + 1) / c.fps
    e = smooth(t / RAISE["up"]) * (1.0 - smooth((t - RAISE["up"] - RAISE["hold"]) / RAISE["down"]))
    q = np.repeat(c.quats[:1].astype(float), len(t), 0)
    for k, b in enumerate(idle.bones):
        if b in c.bones:
            q[:, c.bones.index(b)] = idle.quats[0, k]
    rng = np.random.default_rng(7)
    axes = [rng.normal(size=3) for _ in range(3)]
    elbow1, wrist1 = two_bone_ik(s, up_len, lo_len, w1, pole)
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    d0, d1 = unit(pos[ix(side + "LowerArm")] - s), unit(elbow1 - s)
    f0, f1 = unit(w0 - pos[ix(side + "LowerArm")]), unit(wrist1 - elbow1)
    fm = unit(frame @ np.array(RAISE["fore"]))
    for f, u in enumerate(e):  # her upper arm turns straight to its pose; her forearm swings up by way of RAISE["fore"]
        upper = unit(d0 + u * (d1 - d0))
        fore = unit((1 - u) ** 2 * f0 + 2 * u * (1 - u) * fm + u * u * f1)
        palm = palm0 + u * (palm1 - palm0)
        w_up = aim(basis(rest_dir["UpperArm"], np.array([0.0, 1.0, 0.0])), upper, fore + 0.5 * (1 - u) * frame[:, 1])  # the
        # elbow bends toward the forearm (and, while the arm is nearly straight, toward her front)
        w_lo = aim(basis(rest_dir["LowerArm"], palm_rest), fore, palm)
        w_ha = aim(basis(rest_dir["Hand"], palm_rest), fore, palm)
        reached = smooth(u / 0.2)  # from where her arm hangs in the idle, so it starts and ends exactly there
        for (b, local), life, axis in zip((("UpperArm", parent.T @ w_up), ("LowerArm", w_up.T @ w_lo), ("Hand", w_lo.T @ w_ha)),
                                          RAISE["life"], axes):
            k = c.bones.index(side + b)
            drift = np.radians(life) * u ** 4 * (0.6 * np.sin(2 * np.pi * 0.37 * t[f] + 1.0) + 0.4 * np.sin(2 * np.pi * 0.71 * t[f] + 4.0))
            q[f, k] = qmul(slerp(q[f, k], quats_from_matrices(local), reached), axis_angle(axis, drift))
    n = len(t)
    return replace(c, root=np.repeat(c.root[:1], n, 0), quats=q.astype(np.float32), planted=np.repeat(c.planted[:1], n, 0),
                   lift=None if c.lift is None else np.repeat(c.lift[:1], n, 0))


def report(name: str, c: Clip, side: str, idle: Clip, rig: Rig) -> str:
    arm = [side + b for b in ("Shoulder", "UpperArm", "LowerArm", "Hand")]
    p, ix = positions(c, idle, rig, arm)
    hand, head = p[:, ix(side + "Hand")], p[:, ix("head")]
    v = np.r_[0.0, np.linalg.norm(np.diff(hand, axis=0), axis=1) * c.fps]
    top = int(np.argmax(hand[:, 2]))
    return (f"{name}: {len(c.quats) / c.fps:.2f} s; hand peak speed {v.max():.2f} m/s; at its highest ({top / c.fps:.2f} s) "
            f"the wrist is {100 * (hand[top, 2] - head[top, 2]):+.0f} cm against her head joint, elbow bent {elbow_bend(p, ix, side)[top]:.0f} deg")


def main(argv: list[str]) -> None:
    src, out, idle_path, avatar = Path(argv[0]), Path(argv[1]), Path(argv[2]), argv[3]
    rig, idle = load_rig(avatar), Clip.load(idle_path)
    table = json.loads((src / "acts.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    for name, e in table.items():
        side = e["channels"][0][4:]
        c = Clip.load(src / e["clip"])
        if name in SOFTEN:
            plan = SOFTEN[name]
            c = soften(name, c, side, plan, idle, rig)
            e = dict(e, hand=plan[3], softened=dict(reach=plan[0], elbow=plan[1], vmax=plan[2], life=plan[4]))
            if plan[5]:
                e["description"] = plan[5]
        elif name == RAISE_HAND:
            c = raise_hand(c, side, idle, rig)
            e = {k: v for k, v in e.items() if k != "take"}
            e.update(hand=RAISE["hand"], description=RAISE["description"], posed="a hand raised beside her head")
        else:
            shutil.copyfile(src / e["clip"], out / e["clip"])
            continue
        c.save(out / e["clip"])
        table[name] = dict(e, seconds=round(len(c.quats) / c.fps, 3))
        print(report(name, c, side, idle, rig))
    (out / "acts.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
