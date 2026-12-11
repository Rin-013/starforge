# SPDX-License-Identifier: Apache-2.0

"""Add real turning starts from a stand to a walk set, with calm arms.

    python tools/build_starts.py ACCAD_DIR LAFAN1_DIR AVATAR.vrm DATA_IN DATA_OUT

DATA_OUT (a new folder) gets a copy of DATA_IN's matched/, clips/, acts/ and look.json, and in its matched/ six takes
more: each a stand, a start that turns her by itself, and a few steps, with its mirror image. ACCAD_DIR holds the
ACCAD "Female 1" BVH files, LAFAN1_DIR the LAFAN1 ones.

The LAFAN1 performers walk with their elbows bent by 30 to 40 degrees, their upper arms held out and back, their
palms turned back; the ACCAD woman of the walk set lets hers hang. So on the LAFAN1 starts her arms are taken from the
walk set's own takes (DATA_IN's matched/, its starts, walks, turns and stops): at every frame from the take whose legs
stand and move most like the start's then, staying with one take as long as it fits. Her legs, hips and back stay the
start's own.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starforge_live import bvh  # noqa: E402
from starforge_live.retarget import Clip, despiked, joint_positions, matrices, mirrored, retarget  # noqa: E402
from starforge_live.rig import Rig, load_rig  # noqa: E402

# name, set, file, seconds from and to: a stand, the start, a few steps at her pace
STARTS = (("start_accad_b16_l70", "accad", "Female1_B16_WalkTurnChangeDirection.bvh", 6.0, 9.0),
          ("start_lafan_w3s2_r90", "lafan", "walk3_subject2.bvh", 75.9, 79.2),
          ("start_lafan_w3s2_r150", "lafan", "walk3_subject2.bvh", 65.8, 68.6),
          ("start_lafan_w3s1_r180", "lafan", "walk3_subject1.bvh", 227.8, 232.6))
ARMS = tuple(f"{s}{b}" for s in ("left", "right") for b in ("Shoulder", "UpperArm", "LowerArm", "Hand"))
LEGS = tuple(f"{s}{b}" for s in ("left", "right") for b in ("LowerLeg", "Foot", "Toes"))
AHEAD = 0.15  # s: how far on a joint's velocity carries it in the comparison
JUMP = 2.0  # going to another take or frame costs this many times the typical misfit of the best frame
EASE = 5  # frames: the window the borrowed arms are smoothed over, so a change of take does not jump


def _legs(clip: Clip, rig: Rig) -> np.ndarray:
    """(T, F): the knees, ankles and balls of the feet about the hips, and where they and the hips are going, in the
    axes of the hips' own heading."""
    pos = joint_positions(clip, rig)
    front = matrices(clip.quats[:, clip.bones.index("hips")])[:, :2, 1]
    front /= np.linalg.norm(front, axis=1, keepdims=True)
    hips = pos[:, clip.bones.index("hips")]
    rel = pos[:, [clip.bones.index(b) for b in LEGS]] - hips[:, None]
    vel = np.gradient(pos[:, [clip.bones.index(b) for b in LEGS + ("hips",)]], axis=0) * clip.fps * AHEAD
    out = []
    for v in (rel, vel):
        across = v[..., 0] * front[:, None, 1] - v[..., 1] * front[:, None, 0]
        along = v[..., 0] * front[:, None, 0] + v[..., 1] * front[:, None, 1]
        out += [across, along, v[..., 2]]
    return np.concatenate(out, axis=1)


def calm_arms(start: Clip, donors: list[Clip], rig: Rig) -> Clip:
    """`start` with the arms of `donors`: at every frame those of the donor frame whose legs fit best, a run of one
    donor's frames kept as long as no jump fits better by JUMP, smoothed over EASE frames."""
    have = np.concatenate([_legs(d, rig) for d in donors])
    take = np.concatenate([np.full(len(d.root), k) for k, d in enumerate(donors)])
    cost = ((_legs(start, rig)[:, None] - have[None]) ** 2).sum(axis=2)  # (T, N)
    jump = JUMP * float(np.median(cost.min(axis=1)))
    best, back = cost[0].copy(), np.zeros(cost.shape, dtype=int)
    for t in range(1, len(cost)):
        on = np.full(len(have), np.inf)
        on[1:] = np.where(take[1:] == take[:-1], best[:-1], np.inf)  # the next frame of the same take
        anywhere = int(np.argmin(best))
        back[t] = np.where(on <= best[anywhere] + jump, np.arange(len(have)) - 1, anywhere)
        best = cost[t] + np.minimum(on, best[anywhere] + jump)
    pick = [int(np.argmin(best))]
    for t in range(len(cost) - 1, 0, -1):
        pick.append(int(back[t, pick[-1]]))
    pick = pick[::-1]
    frames = np.concatenate([d.quats for d in donors])[pick]  # (T, B, 4) donor bones in donor order
    arms = [start.bones.index(b) for b in ARMS]
    q = frames[:, [donors[0].bones.index(b) for b in ARMS]].astype(float)
    for t in range(1, len(q)):  # one hemisphere, so averaging does not cancel
        q[t] *= np.sign(np.sum(q[t] * q[t - 1], axis=-1, keepdims=True) + 1e-12)
    kernel = np.hanning(EASE + 2)[1:-1]
    padded = np.concatenate([np.repeat(q[:1], EASE // 2, 0), q, np.repeat(q[-1:], EASE // 2, 0)])
    q = sum(w * padded[i:i + len(q)] for i, w in enumerate(kernel / kernel.sum()))
    quats = start.quats.copy()
    quats[:, arms] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return Clip(start.bones, start.fps, start.root, quats, start.planted, start.lift)


def main(accad: Path, lafan: Path, avatar: Path, data_in: Path, data_out: Path) -> None:
    rig = load_rig(str(avatar))
    data_out.mkdir(parents=True, exist_ok=False)
    for part in ("matched", "acts", "clips"):
        if (data_in / part).exists():
            shutil.copytree(data_in / part, data_out / part, ignore=shutil.ignore_patterns("start_*"))
    if (data_in / "look.json").exists():
        shutil.copyfile(data_in / "look.json", data_out / "look.json")
    donors = [Clip.load(p) for p in sorted((data_in / "matched").glob("*.npz"))
              if not p.name.startswith(("idle", "turn_", "start_"))]
    for name, kind, file, a, b in STARTS:
        motion = bvh.read((accad if kind == "accad" else lafan) / file)
        rotmat, transl, rest, parents, floor = bvh.source(motion, bvh.ACCAD if kind == "accad" else bvh.LAFAN1)
        i, j = round(a * motion.fps), round(b * motion.fps)
        clip = despiked(retarget(rotmat[i:j], transl[i:j], rest, parents, floor, rig, motion.fps))
        if kind == "lafan":
            clip = calm_arms(clip, donors, rig)
        clip.save(data_out / "matched" / f"{name}.npz")
        mirrored(clip).save(data_out / "matched" / f"{name}_mirrored.npz")
        print(name, len(clip.root), "frames")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*(Path(p) for p in sys.argv[1:]))
