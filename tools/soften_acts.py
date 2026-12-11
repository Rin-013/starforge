# SPDX-License-Identifier: Apache-2.0

"""A calmer act table, built from one of acted capture takes.

usage: python -B tools/soften_acts.py IN_ACTS OUT_ACTS IDLE.npz AVATAR.vrm

IN_ACTS is an act table folder (acts.json and its clips, see starforge_live/layers.py); OUT_ACTS, which must not
exist yet, gets the new one. IDLE.npz is one of her idle clips: its first frame is the standing body the acts are
measured on. Acts named in SOFTEN are made calmer from their take; any other act is copied as it is. A take is cut
into an act table with tools/cut_act.py.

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
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starforge_live.retarget import Clip, joint_positions, matrices  # noqa: E402
from starforge_live.rig import Rig, load_rig  # noqa: E402

#        reach  elbow  vmax  hand  life (deg)  description (None: keep)
SOFTEN = {
    "wave": (0.75, 70.0, 0.9, 0.55, 3.0, None),
    "hold_out_hand": (0.55, 75.0, 0.7, 0.4, 2.5, None),
    "raise_hand": (1.0, 0.0, 1.2, 0.5, 2.0, "raise a hand for a moment"),
}
ELBOW_MAX = 100.0  # deg: the offset never bends the elbow past this (a hand folded to the shoulder passes her face)
AWAY = 25.0  # deg the upper arm has turned from where it hangs by which the elbow rule and the life are full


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
        else:
            shutil.copyfile(src / e["clip"], out / e["clip"])
            continue
        c.save(out / e["clip"])
        table[name] = dict(e, seconds=round(len(c.quats) / c.fps, 3))
        print(report(name, c, side, idle, rig))
    (out / "acts.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
