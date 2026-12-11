# SPDX-License-Identifier: Apache-2.0

"""Lift a walk set's bowed heads toward level, keeping each head's own small motion.

usage: python -B tools/level_heads.py IN_FOLDER OUT_FOLDER AVATAR.vrm

Every clip (*.npz, a retarget.Clip) of IN_FOLDER is written under the same name into OUT_FOLDER, which must not
exist yet. Per frame the head's world pitch (where her face's front points, down negative) is split into its slow
part (a Hann mean over SLOW seconds) and the rest. Where the slow part is lower than LEVEL degrees, her neck is turned
up about the head's own right axis by the difference (that difference smoothed again over SLOW, so the lift has no
edge); the quicker nod of her stride, and every frame already at LEVEL or above, is left as it was. Nothing but the
neck changes. Prints per clip the head pitch before and after.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starforge_live.footik import quats_from_matrices  # noqa: E402
from starforge_live.retarget import Clip, matrices  # noqa: E402
from starforge_live.rig import load_rig  # noqa: E402

LEVEL = -3.0  # degrees: the slow part of her head pitch is lifted to this, never lowered
SLOW = 1.0  # seconds: the window of the slow part


def worlds(c: Clip, parents: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    m = matrices(q)
    w: list[np.ndarray] = []
    for i, p in enumerate(parents):
        w.append(m[:, i] if p < 0 else w[p] @ m[:, i])
    return m, w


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
    axis = w[ihead][:, :, 0]  # the head's right, in the world: turning about it by +a lifts her face
    x, y, z = (axis[:, i, None, None] for i in range(3))
    o = 0.0 * x
    k = np.concatenate([np.concatenate([o, -z, y], 2), np.concatenate([z, o, -x], 2), np.concatenate([-y, x, o], 2)], 1)
    a = need[:, None, None]
    r = np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)
    p = w[parents[ineck]]
    q[:, ineck] = quats_from_matrices(np.swapaxes(p, 1, 2) @ r @ p @ m[:, ineck])
    after = np.degrees(np.arcsin(np.clip(worlds(c, parents, q)[1][ihead][:, 2, 1], -1.0, 1.0)))
    return replace(c, quats=q.astype(c.quats.dtype)), before, after


def main(argv: list[str]) -> None:
    src, out, avatar = Path(argv[0]), Path(argv[1]), argv[2]
    rig = load_rig(avatar)
    out.mkdir(parents=True, exist_ok=False)
    for path in sorted(src.glob("*.npz")):
        c = Clip.load(path)
        lifted, before, after = level(c, rig.subset(c.bones).parents)
        lifted.save(out / path.name)
        print(f"{path.name}: head pitch mean {before.mean():+.1f} min {before.min():+.1f} -> mean {after.mean():+.1f}"
              f" min {after.min():+.1f} (neck lifted up to {np.max(after - before):.1f} deg)")


if __name__ == "__main__":
    main(sys.argv[1:])
