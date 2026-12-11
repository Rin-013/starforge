# SPDX-License-Identifier: Apache-2.0

"""An act cut from a capture take, put into a copy of an act table.

    python -B tools/cut_act.py IN_ACTS OUT_ACTS NAME TAKE.bvh PROFILE ARM CHANNEL SPANS AVATAR.vrm

OUT_ACTS (a new folder) gets a copy of IN_ACTS (acts.json and its clips) in which act NAME is the take's arm ARM
(left or right) between the seconds SPANS ("a-b", or "a-b,c-d" to leave out the middle of a long hold: each stretch
is cross-faded into the one before over XFADE seconds), played on CHANNEL (arm_left or arm_right; the take is
mirrored when its arm is the other one). PROFILE is a bvh profile's name (BANDAI_NAMCO, ACCAD, INTERACT, ...). The
act keeps NAME's description if IN_ACTS has one; the clip holds the whole retargeted body, of which the stage uses
only the channel's bones. Give the result to soften_acts.py as the acts as captured.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starforge_live import bvh  # noqa: E402
from starforge_live.retarget import Clip, despiked, mirrored, retarget  # noqa: E402
from starforge_live.rig import load_rig  # noqa: E402

XFADE = 0.3  # s


def main(src: Path, out: Path, name: str, take: Path, profile: str, arm: str, channel: str, spans: str, avatar: str) -> None:
    motion = bvh.read(take)
    rotmat, transl, rest, parents, floor = bvh.source(motion, getattr(bvh, profile))
    cut = [tuple(round(float(s) * motion.fps) for s in span.split("-")) for span in spans.split(",")]
    lo, hi = cut[0][0], cut[-1][1]
    clip = despiked(retarget(rotmat[lo:hi], transl[lo:hi], rest, parents, floor, load_rig(avatar), motion.fps))
    if arm != channel[4:]:
        clip = mirrored(clip)
    n = round(XFADE * motion.fps)
    q = clip.quats[cut[0][0] - lo:cut[0][1] - lo].astype(float)
    for a, b in cut[1:]:
        nxt = clip.quats[a - lo:b - lo].astype(float)
        w = (0.5 - 0.5 * np.cos(np.pi * (np.arange(1, n + 1) / (n + 1))))[:, None, None]
        tail, head = q[-n:], nxt[:n] * np.where(np.sum(q[-n:] * nxt[:n], -1, keepdims=True) < 0.0, -1.0, 1.0)
        mix = (1 - w) * tail + w * head
        q = np.concatenate([q[:-n], mix / np.linalg.norm(mix, axis=-1, keepdims=True), nxt[n:]])
    t = len(q)
    clip = Clip(clip.bones, clip.fps, np.repeat(clip.root[:1], t, 0), q.astype(np.float32), np.ones((t, 2), bool), None)
    table = json.loads((src / "acts.json").read_text(encoding="utf-8"))
    entry = table.get(name, {"description": name.replace("_", " ")})
    shutil.copytree(src, out, ignore=lambda _, files: [f for f in files if f == entry.get("clip")])  # its old clip stays out
    clip.save(out / f"{name}.npz")
    table[name] = dict(entry, clip=f"{name}.npz", channels=[channel], take=take.name, seconds=round(t / clip.fps, 3), fps=clip.fps)
    (out / "acts.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"{name}: {t / clip.fps:.2f} s from {take.name} {spans} s, {arm} arm on {channel}")


if __name__ == "__main__":
    if len(sys.argv) != 10:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4], Path(sys.argv[4]), *sys.argv[5:10])
