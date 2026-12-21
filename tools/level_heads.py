# SPDX-License-Identifier: Apache-2.0

"""Stand a walk set's takes in her own posture and lift their bowed heads toward level, keeping their own motion.

usage: python -B tools/level_heads.py IN_FOLDER OUT_FOLDER AVATAR.vrm

Every clip (*.npz, a retarget.Clip) of IN_FOLDER is written under the same name into OUT_FOLDER, which must not
exist yet. Two steps, per clip:

1. Posture. Takes recorded on other bodies stand bent their own way (a performer leaning forward as she stands); a
   start played from her upright idle bends her into that within the blend between them, which reads as a bow. So a
   take that stands at its start or its end (both feet planted, hips slower than STILL m/s) is stood in her own
   posture: each bone of TRUNK, from the hips up, has its world pitch moved by one angle for the whole take (frame by
   frame, about the level line square to where it faces, so where it faces and how it tilts sideways stay the take's),
   the angle that makes its pitch over the take's stand what it is in her idle takes (the idle*.npz of IN_FOLDER, all
   their frames); the take's own bending as it moves goes on as it was. A take that never stands is left as it is.
2. Head. Per frame the head's world pitch (where her face's front points, down negative) is split into its slow part
   (a Hann mean over SLOW seconds) and the rest. Where the slow part is lower than LEVEL degrees, her neck is turned
   up about the head's own right axis by the difference (that difference smoothed again over SLOW, so the lift has no
   edge); the quicker nod of her stride, and every frame already at LEVEL or above, is left as it was.

The hips, the legs and the arms never change. Prints per clip the head pitch before and after, and the posture turns.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starforge.live.footik import quats_from_matrices  # noqa: E402
from starforge.live.retarget import Clip, matrices  # noqa: E402
from starforge.live.rig import load_rig  # noqa: E402

LEVEL = -3.0  # degrees: the slow part of her head pitch is lifted to this, never lowered
SLOW = 1.0  # seconds: the window of the slow part
TRUNK = ("spine", "chest", "upperChest", "neck", "head")  # stood in her posture, from the hips up
STILL = 0.1  # m/s: hips slower than this, with both feet planted, stand


def worlds(c: Clip, parents: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    m = matrices(q)
    w: list[np.ndarray] = []
    for i, p in enumerate(parents):
        w.append(m[:, i] if p < 0 else w[p] @ m[:, i])
    return m, w


def pitch(w: np.ndarray) -> np.ndarray:
    """World pitch (degrees, down negative) of the front of bones whose world rotations are `w` (..., 3, 3)."""
    return np.degrees(np.arcsin(np.clip(w[..., 2, 1], -1.0, 1.0)))


def stands(c: Clip) -> np.ndarray:
    """The frames of the stand a take begins with and the one it ends with (none where it moves throughout)."""
    speed = np.linalg.norm(np.gradient(c.root[:, :2].astype(float), axis=0), axis=1) * c.fps
    still = c.planted.all(axis=1) & (speed < STILL)
    out = np.zeros(len(still), dtype=bool)
    if still.all():
        return ~out
    a, b = int(np.argmin(still)), int(np.argmin(still[::-1]))  # how long it stands first, and last
    out[:a] = True
    out[len(still) - b:] = True
    return out


def posture(c: Clip, parents: np.ndarray) -> dict[str, float]:
    """The median world pitch of each TRUNK bone over the take's stands (empty if it never stands)."""
    at = stands(c)
    if not at.any():
        return {}
    w = worlds(c, parents, c.quats.astype(float))[1]
    return {b: float(np.median(pitch(w[c.bones.index(b)][at]))) for b in TRUNK if b in c.bones}


def stood(c: Clip, parents: np.ndarray, hers: dict[str, float]) -> tuple[Clip, dict[str, float]]:
    """The take with each TRUNK bone's world pitch moved by one angle, from the hips up, so that over its stands it
    has her posture `hers`, where each faces and how it tilts sideways kept the take's; and those angles (degrees).
    Unchanged if it never stands."""
    at, q, turned = stands(c), c.quats.astype(float), {}
    if not at.any():
        return c, turned
    w0 = worlds(c, parents, q)[1]
    for b in TRUNK:
        if b not in c.bones or b not in hers:
            continue
        k = c.bones.index(b)
        was = pitch(w0[k])
        turned[b] = hers[b] - float(np.median(was[at]))
        side = np.cross(w0[k][:, :, 1], [0.0, 0.0, 1.0])  # level, square to where it faces: turning about it by +a lifts it
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        p = worlds(c, parents, q)[1][parents[k]]  # its parent as now stood
        q[:, k] = quats_from_matrices(np.swapaxes(p, 1, 2) @ turn(side, np.radians(np.clip(was + turned[b], -89.0, 89.0) - was)) @ w0[k])
    return replace(c, quats=q.astype(c.quats.dtype)), turned


def turn(axis: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Rotation matrices (T, 3, 3) turning by `a` (T, radians) about unit axes `axis` (T, 3)."""
    x, y, z = (axis[:, i, None, None] for i in range(3))
    o = 0.0 * x
    k = np.concatenate([np.concatenate([o, -z, y], 2), np.concatenate([z, o, -x], 2), np.concatenate([-y, x, o], 2)], 1)
    a = a[:, None, None]
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def slow(x: np.ndarray, n: int) -> np.ndarray:
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n // 2, mode="edge"), k / k.sum(), mode="valid")[:len(x)]


def level(c: Clip, parents: np.ndarray) -> tuple[Clip, np.ndarray, np.ndarray]:
    ineck, ihead = c.bones.index("neck"), c.bones.index("head")
    q = c.quats.astype(float)
    m, w = worlds(c, parents, q)
    before = np.degrees(np.arcsin(np.clip(w[ihead][:, 2, 1], -1.0, 1.0)))
    n = max(int(round(SLOW * c.fps)) | 1, 3)
    need = np.radians(slow(np.maximum(LEVEL - slow(before, n), 0.0), n))
    r = turn(w[ihead][:, :, 0], need)  # about the head's right, in the world: turning about it by +a lifts her face
    p = w[parents[ineck]]
    q[:, ineck] = quats_from_matrices(np.swapaxes(p, 1, 2) @ r @ p @ m[:, ineck])
    after = np.degrees(np.arcsin(np.clip(worlds(c, parents, q)[1][ihead][:, 2, 1], -1.0, 1.0)))
    return replace(c, quats=q.astype(c.quats.dtype)), before, after


def main(argv: list[str]) -> None:
    src, out, avatar = Path(argv[0]), Path(argv[1]), argv[2]
    rig = load_rig(avatar)
    idles = [posture(c, rig.subset(c.bones).parents) for c in map(Clip.load, sorted(src.glob("idle*.npz")))]
    hers = {b: float(np.mean([p[b] for p in idles])) for b in TRUNK if idles and all(b in p for p in idles)}
    out.mkdir(parents=True, exist_ok=False)
    for path in sorted(src.glob("*.npz")):
        c = Clip.load(path)
        parents = rig.subset(c.bones).parents
        c, turned = stood(c, parents, hers)
        lifted, before, after = level(c, parents)
        lifted.save(out / path.name)
        print(f"{path.name}: posture turns {' '.join(f'{b} {a:+.1f}' for b, a in turned.items()) or 'none'}; head pitch"
              f" mean {before.mean():+.1f} min {before.min():+.1f} -> mean {after.mean():+.1f} min {after.min():+.1f}"
              f" (neck lifted up to {np.max(after - before):.1f} deg)")


if __name__ == "__main__":
    main(sys.argv[1:])
