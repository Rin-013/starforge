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
5. hand: the act's "hand" (how far her own curl stays, 0 to 1);
6. hold (where the plan gives one): the take's apex, the stretch around the wrist's highest frame where it is up HOLD
   of the way from its lowest, keeps only the slow part of the arm's motion there (each arm bone a Hann mean over CALM
   seconds, faded in and out over a quarter of that inside the stretch), so a hand waving at the top holds still with the
   take's own slow drift, and is played slower until it lasts at least `hold` seconds (the slowing eased in and out
   with the pace's); the way up and down are the take's;
7. ends: the take is kept from where its hand starts to move (STIR of its farthest way from its first place) to where
   it has stopped (STIR of its farthest way from its last place): the performer standing still in her own rest before
   and after is left out. Its way up, to where the hand has come HOLD of that way, is "enter", and its way down, from
   the last frame it is HOLD of its way from where it ends, is "leave": the stage fades the act in from her own pose
   over the one and out into her own over the other (layers.py), so the take's route stays and its rest is never hers.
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

#        reach  elbow  vmax  hand  life (deg)  description (None: keep)  hold (s; None: the take's own)
SOFTEN = {
    "wave": (0.75, 70.0, 0.9, 0.55, 3.0, None, None),
    "hold_out_hand": (0.55, 75.0, 0.7, 0.4, 2.5, None, None),
    "raise_hand": (1.0, 0.0, 0.9, 0.5, 0.0, "raise a hand for a moment", 1.6),
}
ELBOW_MAX = 100.0  # deg: the offset never bends the elbow past this (a hand folded to the shoulder passes her face)
AWAY = 25.0  # deg the upper arm has turned from where it hangs by which the elbow rule and the life are full
HOLD, STIR = 0.85, 0.02  # shares of the hand's farthest way from its first (last) place: held, and moving
CALM = 1.0  # s: a held hand keeps only what of its take's motion is slower than this (a wave's to and fro is quicker)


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


def calm(q: np.ndarray, c: Clip, side: str, idle: Clip, rig: Rig, hold: float) -> tuple[np.ndarray, np.ndarray]:
    """The arm of `q` with its apex kept to its slow motion, and how much slower each frame is to be played (6. hold)."""
    bones = [c.bones.index(side + b) for b in ("Shoulder", "UpperArm", "LowerArm", "Hand")]
    p, ix = positions(replace(c, quats=q.astype(np.float32)), idle, rig, [c.bones[k] for k in bones])
    h = p[:, ix(side + "Hand"), 2]
    high = h >= h.min() + HOLD * (h.max() - h.min())
    a = b = int(np.argmax(h))
    while a > 0 and high[a - 1]:
        a -= 1
    while b < len(h) - 1 and high[b + 1]:
        b += 1
    t = np.arange(len(h), dtype=float)
    w = smooth((t - a) / (0.25 * CALM * c.fps)) * smooth((b - t) / (0.25 * CALM * c.fps))
    n = max(int(round(CALM * c.fps)) | 1, 3)
    kernel = np.hanning(n + 2)[1:-1]
    for k in bones:
        r = q[:, k].copy()
        r[1:] *= np.cumprod(np.where(np.sum(r[1:] * r[:-1], -1) < 0.0, -1.0, 1.0))[:, None]  # one side throughout
        mean = np.stack([np.convolve(np.pad(r[:, i], n // 2, mode="edge"), kernel / kernel.sum(), mode="valid") for i in range(4)], -1)
        q[:, k] = slerp(r, mean / np.linalg.norm(mean, axis=-1, keepdims=True), w[:, None])
    slower = 1.0 + w * max(hold * c.fps - (b - a), 0.0) / max(float(w.sum()), 1e-9)
    return q, slower


def soften(name: str, c: Clip, side: str, plan, idle: Clip, rig: Rig) -> Clip:
    reach, elbow_min, vmax, _, life, _, hold = plan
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
    q, slower = calm(q, c, side, idle, rig, hold) if hold else (q, 1.0)  # 6. hold
    p2, _ = positions(replace(c, quats=q.astype(np.float32)), idle, rig, arm)  # 4. pace
    v = np.r_[0.0, np.linalg.norm(np.diff(p2[:, ix(side + "Hand")], axis=0), axis=1) * c.fps]
    stretch = np.maximum(v / vmax, 1.0) * slower
    k = np.hanning(9)[1:-1]
    stretch = np.maximum(np.convolve(np.pad(stretch, 3, mode="edge"), k / k.sum(), mode="valid"), 1.0)
    n_new = int(np.ceil(np.cumsum(stretch[1:])[-1])) + 1
    f = np.interp(np.arange(n_new, dtype=float), np.r_[0.0, np.cumsum(stretch[1:])], np.arange(len(q), dtype=float))
    i = np.minimum(f.astype(int), len(q) - 2)
    root = c.root[i] + (f - i)[:, None] * (c.root[i + 1] - c.root[i])
    near = np.rint(f).astype(int)
    return replace(c, root=root.astype(c.root.dtype), quats=slerp(q[i], q[i + 1], (f - i)[:, None, None]).astype(np.float32),
                   planted=c.planted[near].copy(), lift=None if c.lift is None else c.lift[near].copy())


def held(c: Clip, side: str, idle: Clip, rig: Rig) -> tuple[Clip, float, float]:
    """The take from where its hand starts to move to where it stops, and the seconds of its way up and way down."""
    p, ix = positions(c, idle, rig, [side + b for b in ("Shoulder", "UpperArm", "LowerArm", "Hand")])
    hand = p[:, ix(side + "Hand")]
    rise, fall = np.linalg.norm(hand - hand[0], axis=1), np.linalg.norm(hand - hand[-1], axis=1)
    a, b = int(np.argmax(rise >= HOLD * rise.max())), len(hand) - 1 - int(np.argmax(fall[::-1] >= HOLD * fall.max()))
    stir, still = int(np.argmax(rise >= STIR * rise.max())), len(hand) - 1 - int(np.argmax(fall[::-1] >= STIR * fall.max()))
    cut = replace(c, root=c.root[stir:still + 1], quats=c.quats[stir:still + 1], planted=c.planted[stir:still + 1],
                  lift=None if c.lift is None else c.lift[stir:still + 1])
    return cut, (a - stir) / c.fps, (still - b) / c.fps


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
            c, enter, leave = held(soften(name, c, side, plan, idle, rig), side, idle, rig)
            e = dict(e, hand=plan[3], enter=round(enter, 3), leave=round(leave, 3),
                     softened=dict(reach=plan[0], elbow=plan[1], vmax=plan[2], life=plan[4], hold=plan[6]))
            if plan[5]:
                e["description"] = plan[5]
        else:
            shutil.copyfile(src / e["clip"], out / e["clip"])
            continue
        c.save(out / e["clip"])
        table[name] = dict(e, seconds=round(len(c.quats) / c.fps, 3))
        print(f"{report(name, c, side, idle, rig)}; way in {e['enter']:.2f} s, out {e['leave']:.2f} s")
    (out / "acts.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
