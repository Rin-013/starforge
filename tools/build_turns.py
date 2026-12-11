# SPDX-License-Identifier: Apache-2.0

"""Real turns on the spot for a walk set, found in recorded takes.

    python tools/build_turns.py AVATAR.vrm DATA_IN DATA_OUT KIND=PATH [KIND=PATH ...]

KIND names a family of BVH files (accad, lafan1 or interact, as starforge_live.bvh reads them) and PATH a BVH file or
a folder of them. DATA_OUT (a new folder) gets a copy of DATA_IN's matched/, clips/, acts/ and look.json without the
turn clips of its matched/, and in their place the recorded turns kept here, each with its mirror image (which turns
her the other way), and set_turns.json: where every one came from and its numbers.

A turn on the spot is found in the raw joints: between two stands (both balls of the feet on the floor and the hips
still for 0.3 s or more), her hips come round TURN or more one way while her middle stays within REACH of where it
stood, and no stand between them lasts STAND or more. Each is then put on her rig with its stands about it and kept
only if, in every frame the walker plays of it, it is calm (her trunk within TRUNK of upright and her head within
HEAD of her hips: a stranger's scene must not ride along) and it is a turn she can stand out of: both feet lift, never both at once (a hop); she
ends with each foot within SPLAY of her hips and the two together within TWIST, as she began; her head does not lag
her turn by more than LAG on average; she does not sink. Where her arms are not calm (ARMS, as
tools/build_starts.py tests them), they are taken from the walk set's own takes, as on the starts there.

Of what is kept, the cleanest are chosen, at most KEEP in each BIN of turn: the least turning of a standing foot on
the floor for every degree she turns (each foot should lift before it changes direction) and the least share of
her turn made while both feet stand.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_starts import calm_arms  # noqa: E402
from starforge_live import bvh  # noqa: E402
from starforge_live.clipwalk import Track  # noqa: E402
from starforge_live.retarget import (TO_ENGINE, Clip, despiked, joint_positions, matrices, mirrored, planted_frames,  # noqa: E402
                                     retarget, runs)
from starforge_live.rig import Rig, load_rig  # noqa: E402

PROFILES = {"accad": bvh.ACCAD, "lafan1": bvh.LAFAN1, "interact": bvh.INTERACT}
TURN, REACH, STAND, STILL = math.radians(25.0), 0.45, 0.6, 0.15  # rad, m, s, m/s
LEAD = 0.8  # s of each stand kept about the turn
TRUNK, HEAD = 25.0, 40.0  # degrees
ARM_DOWN, ELBOW, HAND_OUT, HAND_UP = 50.0, 45.0, 0.40, 0.08  # degrees, degrees, m, m: the calm arm of a plain walk
SPLAY, TWIST, SINK, DRIFT, LAG = 30.0, 15.0, 0.10, 0.35, 5.0  # degrees, degrees, m, m, degrees
BIN, KEEP = 30.0, 3  # degrees, turns


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(u * v, axis=1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1.0, 1.0)))


def _heading(v: np.ndarray) -> np.ndarray:
    """The facing (0 = +Y, positive to her left) of floor vectors (T, >=2), unwrapped."""
    return np.unwrap(np.arctan2(-v[:, 0], v[:, 1]))


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    k = np.hanning(2 * width + 3)[1:-1]
    return np.convolve(np.pad(x, width, mode="edge"), k / k.sum(), mode="valid")


def found(motion: bvh.Motion, profile: bvh.Profile) -> list[tuple[int, int, int, int]]:
    """(a0, a1, b0, b1) for every turn on the spot in the raw joints: the stand before it [a0, a1), the one after
    [b0, b1)."""
    fps = motion.fps
    at = (motion.world()[1] * profile.unit) @ TO_ENGINE.T
    joint = [motion.names.index(n) for n in profile.joints]
    hips = at[:, joint[0]]
    middle = np.stack([_smooth(hips[:, i], 5) for i in (0, 1)], axis=1)
    slow = np.linalg.norm(np.gradient(middle, axis=0), axis=1) * fps < STILL
    across = at[:, joint[2]] - at[:, joint[1]]  # left hip to right hip: her facing is a quarter turn to its left
    yaw = _smooth(_heading(np.stack([-across[:, 1], across[:, 0]], axis=1)), 2)
    planted = np.stack([planted_frames(at[:, joint[b]], float(np.percentile(at[:, joint[b], 2], 5)), fps) for b in bvh.BALLS], axis=1)
    stands = [(a, b + 1) for a, b in runs(planted.all(axis=1) & slow) if b + 1 - a >= 3]
    turns = []  # from each stand, the widest turn to a later one
    for i, (a0, a1) in enumerate(stands):
        if a1 - a0 < 0.3 * fps:
            continue
        best = None
        for b0, b1 in stands[i + 1:]:
            if b0 - a1 > 5 * fps or np.linalg.norm(middle[a1:b0] - middle[a1], axis=1).max() > REACH:
                break
            turn = abs(yaw[b0:b0 + 5].mean() - yaw[a1 - 5:a1].mean())
            if b1 - b0 >= 0.3 * fps and turn >= TURN and (best is None or turn > best[0]):
                best = (turn, (a0, a1, b0, b1))
            if b1 - b0 >= STAND * fps:
                break
        if best:
            turns.append(best)
    out = []  # the widest first, none overlapping another
    for _, t in sorted(turns, reverse=True):
        if all(t[2] <= o[1] or t[1] >= o[2] for o in out):
            out.append(t)
    return sorted(out)


def measured(clip: Clip, rig: Rig) -> dict:
    """A cut turn's numbers on her rig, over the frames the walker plays of it (clipwalk.Track: from just before its
    first step to just after its last)."""
    track = Track.of(clip, rig)
    play = slice(track.first, track.last + 1)
    ix = clip.bones.index
    pos = joint_positions(clip, rig)[play]
    m = matrices(clip.quats[play])
    world = [None] * len(clip.bones)
    for i, p in enumerate(rig.subset(clip.bones).parents):
        world[i] = m[:, i] if p < 0 else world[p] @ m[:, i]
    hips = _heading(world[0][:, :, 1])
    head = _heading(world[ix("head")][:, :, 1])
    feet = [_heading(pos[:, ix(s + "Toes")] - pos[:, ix(s + "Foot")]) for s in ("left", "right")]
    planted, n = clip.planted[play], len(pos)
    up = np.tile([0.0, 0.0, 1.0], (n, 1))
    arms = np.ones(n, dtype=bool)
    for s in ("left", "right"):
        shoulder, elbow, hand, hip = (pos[:, ix(s + b)] for b in ("UpperArm", "LowerArm", "Hand", "UpperLeg"))
        arms &= (_angle(shoulder - elbow, up) <= ARM_DOWN) & (_angle(elbow - shoulder, hand - elbow) <= ELBOW)
        arms &= (np.linalg.norm((hand - hip)[:, :2], axis=1) <= HAND_OUT) & (hand[:, 2] - hip[:, 2] <= HAND_UP)
    turn = float(track.yaw[track.last] - track.yaw[track.first])
    turning = np.flatnonzero(np.abs(np.gradient(hips)) * clip.fps > math.radians(30.0))
    swivel = pre = turned = 0.0
    for k in turning[turning > 0]:
        step = abs(hips[k] - hips[k - 1])
        turned += step
        pre += step if planted[k].all() and planted[k - 1].all() else 0.0
        swivel += sum(abs(feet[s][k] - feet[s][k - 1]) for s in (0, 1) if planted[k, s] and planted[k - 1, s])
    off = [np.angle(np.exp(1j * (f - hips))) for f in feet]
    rest = float(rig.subset(clip.bones).rest_world[0, 2])
    return {"turn": round(math.degrees(turn), 1), "steps": sum(len(runs(~planted[:, s])) for s in (0, 1)),
            "both_lift": bool((~planted).any(axis=0).all()), "airborne": int((~planted).all(axis=1).sum()), "first": track.first_up(),
            "seconds": round(len(turning) / clip.fps, 2), "swivel_per_degree": round(swivel / max(turned, 1e-6), 3),
            "both_standing_share": round(pre / max(turned, 1e-6), 3),
            "stance": [[round(float(np.degrees(o[k]))) for o in off] for k in (0, n - 1)],
            "twist": [round(float(np.degrees(np.angle(np.exp(1j * off[0][k]) + np.exp(1j * off[1][k])))), 1) for k in (0, n - 1)],
            "trunk": float(_angle(pos[:, ix("neck")] - pos[:, ix("hips")], up).max()),
            "head": float(np.degrees(np.abs(np.angle(np.exp(1j * (head - hips))))).max()),
            "head_leads": round(float(np.degrees(np.angle(np.exp(1j * (head - hips)))[turning].mean()) * math.copysign(1.0, turn)), 1)
            if len(turning) else 0.0,
            "arms_calm": bool(arms.all()), "sink": float(rest - clip.root[play, 2].min()),
            "drift": float(np.linalg.norm(clip.root[track.last, :2] - clip.root[track.first, :2]))}


def refused(v: dict) -> list[str]:
    """Why a cut turn is not kept (nothing: it is)."""
    return [why for why, bad in (
        ("trunk", v["trunk"] > TRUNK), ("head", v["head"] > HEAD), ("one foot", not v["both_lift"]), ("hops", v["airborne"] > 0),
        ("splayed", max(abs(a) for s in v["stance"] for a in s) > SPLAY), ("twisted", max(map(abs, v["twist"])) > TWIST),
        ("sinks", v["sink"] > SINK), ("drifts", v["drift"] > DRIFT), ("head lags", v["head_leads"] < -LAG),
        ("too small", abs(v["turn"]) < math.degrees(TURN))) if bad]


def cut(motion: bvh.Motion, profile: bvh.Profile, a0: int, a1: int, b0: int, b1: int, rig: Rig) -> Clip:
    """The turn with up to LEAD of each stand, retargeted with a second of the take either side, glitches mended."""
    lead = int(round(LEAD * motion.fps))
    lo, hi = max(a0, a1 - lead), min(b1, b0 + lead)
    m0, m1 = max(lo - int(motion.fps), 0), min(hi + int(motion.fps), len(motion.rot))
    part = replace(motion, rot=motion.rot[m0:m1], pos=motion.pos[m0:m1])
    clip = despiked(retarget(*bvh.source(part, profile), rig, motion.fps))
    a, b = lo - m0, hi - m0
    return replace(clip, root=clip.root[a:b].copy(), quats=clip.quats[a:b].copy(), planted=clip.planted[a:b].copy(),
                   lift=None if clip.lift is None else clip.lift[a:b].copy())


def main(avatar: Path, data_in: Path, data_out: Path, sources: list[str]) -> None:
    rig = load_rig(str(avatar))
    data_out.mkdir(parents=True, exist_ok=False)
    for part in ("matched", "acts", "clips"):
        if (data_in / part).exists():
            shutil.copytree(data_in / part, data_out / part,
                            ignore=shutil.ignore_patterns("turn_*") if part == "matched" else None)
    if (data_in / "look.json").exists():
        shutil.copyfile(data_in / "look.json", data_out / "look.json")
    donors = [Clip.load(p) for p in sorted((data_in / "matched").glob("*.npz")) if not p.name.startswith(("idle", "turn_"))]
    kept, listing = [], {}
    for source in sources:
        kind, _, where = source.partition("=")
        profile = PROFILES[kind]
        files = sorted(Path(where).glob("*.bvh")) if Path(where).is_dir() else [Path(where)]
        for path in files:
            motion = bvh.read(path)
            if abs(motion.fps - 30.0) > 0.01:
                continue
            for a0, a1, b0, b1 in found(motion, profile):
                clip = cut(motion, profile, a0, a1, b0, b1, rig)
                numbers = measured(clip, rig)
                borrowed = not numbers["arms_calm"]
                if borrowed:
                    clip = calm_arms(clip, donors, rig)
                    numbers = measured(clip, rig)
                why = refused(numbers) + ([] if numbers["arms_calm"] else ["arms"])
                row = {"file": path.name, "seconds_in_take": round(a1 / motion.fps, 2), "frames": [a0, a1, b0, b1],
                       "arms_borrowed": borrowed, "refused": why} | numbers
                listing[f"{path.stem}@{a1}"] = row
                if not why:
                    kept.append((row, clip))
    chosen = {}
    for row, clip in sorted(kept, key=lambda k: k[0]["swivel_per_degree"] + k[0]["both_standing_share"]):
        b = int(abs(row["turn"]) // BIN)
        if chosen.get(b, 0) >= KEEP:
            continue
        chosen[b] = chosen.get(b, 0) + 1
        name = f"{int(round(abs(row['turn']))):03d}_{chosen[b]}"
        own = ("left", "right") if row["turn"] > 0 else ("right", "left")
        clip.save(data_out / "matched" / f"turn_{own[0]}_{name}.npz")
        mirrored(clip).save(data_out / "matched" / f"turn_{own[1]}_{name}.npz")
        row["kept_as"] = [f"turn_{own[0]}_{name}", f"turn_{own[1]}_{name}"]
        print(f"turn_{own[0]}_{name} (and its mirror): {row['file']} at {row['seconds_in_take']} s, {row['turn']:+.0f} degrees, "
              f"{row['steps']} steps, {row['seconds']} s turning, swivel {row['swivel_per_degree']:.2f} per degree, "
              f"{100 * row['both_standing_share']:.0f} % of it on both feet{', arms borrowed' if row['arms_borrowed'] else ''}")
    (data_out / "set_turns.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
    print(f"{len(listing)} turns found, {len(kept)} calm and clean, {sum(chosen.values())} kept")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
