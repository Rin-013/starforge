# SPDX-License-Identifier: Apache-2.0
"""Her standing life (starforge/live/clipwalk.py, ClipController._alive): breath, weight shifts and small steps on a recorded idle,
on the clip controller over the clips recorded from the coded gait (test_live_clipwalk)."""
import math

import numpy as np
from test_live_clipwalk import FPS, ROOM, clips  # noqa: F401  (clips is a fixture)

from starforge.live.clipwalk import ClipController
from starforge.live.retarget import matrices
from starforge.live.standing import BREATHS, LIFT, SHIFT, SWAY

DT = 1.0 / FPS


def stand(rig, clips, seconds, seed=0):
    """Her hips, her feet (toes and ankles) and her chest's pitch (degrees) standing for `seconds`."""
    src = ClipController(rig, ROOM, clips, seed)
    sub = rig.subset(tuple(src.bones))
    ix = [src.bones.index(n) for n in sub.names]
    hips, feet, chest = [], [], []
    for _ in range(int(seconds * FPS)):
        f = src.step(DT)
        m = matrices(f.rotations.astype(float)[ix])
        world, pos = [None] * len(sub.names), [None] * len(sub.names)
        for i, p in enumerate(sub.parents):
            world[i] = m[i] if p < 0 else world[p] @ m[i]
            pos[i] = f.root_position.astype(float) if p < 0 else pos[p] + world[p] @ sub.offsets[i]
        hips.append(pos[0])
        feet.append([pos[sub.index(n)] for n in ("leftToes", "rightToes", "leftFoot", "rightFoot")])
        chest.append(math.degrees(math.asin(world[sub.index("chest")][2, 1])))
    return np.array(hips), np.array(feet), np.array(chest)


def test_she_breathes_and_shifts_her_weight_and_her_feet_stand_still_but_for_small_steps(her_rig, clips, monkeypatch):
    """Against the same idle without the life on it: a foot on the floor stays there; her pelvis shifts across
    by two and a half to five centimetres (and drifts by millimetres), never more; her chest lifts with a breath 12 to 20 times
    a minute, by one to eight degrees top to bottom, a sigh the most (enough to be seen at the close camera). The same seed gives the same body, another seed another."""
    hips, feet, chest = stand(her_rig, clips, 40.0)
    again = stand(her_rig, clips, 40.0)
    other = stand(her_rig, clips, 40.0, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip((hips, feet, chest), again)) and not np.array_equal(hips, other[0])
    monkeypatch.setattr(ClipController, "_alive", lambda self, reel: reel)
    hips0, feet0, chest0 = stand(her_rig, clips, 40.0)
    up = feet[:, :2, 2] - feet[0, :2, 2]
    down = (up[1:] < 1e-4) & (up[:-1] < 1e-4)
    assert np.linalg.norm(np.diff(feet[:, :2, :2], axis=0), axis=-1)[down].max() < 1e-3
    assert up.max() < 1.05 * LIFT and np.abs(feet - feet0)[:, :2, :2].max() < 0.1
    across = np.abs(hips[:, :2] - hips0[:, :2]).max(axis=1)
    print(f"pelvis off the idle's own: at most {100 * across.max():.2f} cm")
    assert 0.009 <= across.max() <= SHIFT[1] + sum(a for a, _ in SWAY) + 1e-3
    breath = chest - chest0
    spec = np.abs(np.fft.rfft(breath - breath.mean()))
    hz = np.fft.rfftfreq(len(breath), DT)[1 + int(np.argmax(spec[1:]))]
    print(f"breath: {60 * hz:.1f} a minute, chest {np.ptp(breath):.2f} degrees top to bottom")
    assert BREATHS[0] - 1.0 <= 60 * hz <= BREATHS[1] + 1.0 and 1.0 < np.ptp(breath) < 8.0


def test_she_never_plays_the_same_idle_twice_running_when_she_has_another(her_rig, clips):
    src = ClipController(her_rig, ROOM, clips | {"idle_2": clips["idle_1"]})
    picks, pick = [src.idle], src._next_idle
    src._next_idle = lambda: picks.append(pick()) or picks[-1]
    for _ in range(int(40.0 * FPS)):
        src.step(DT)
    one = ClipController(her_rig, ROOM, clips)
    assert len(picks) >= 4 and all(a != b for a, b in zip(picks, picks[1:]))
    assert one._next_idle() == one._next_idle() == "idle_1"  # with one idle take, that one


def test_her_fingers_live_index_straighter_than_little_and_closing_as_the_arm_swings_forward(her_rig, clips):
    """Her resting curl is not one pose for ever: over a stand and a walk every finger joint moves a little, never far (a hold of hers curls it by up to some 15 degrees);
    her index is curled less than her little finger; a hand curls more as its arm hangs further forward."""
    src = ClipController(her_rig, ROOM, clips)
    frames = []
    for k in range(int(12.0 * FPS)):
        if k == int(1.0 * FPS):
            src.command({"type": "walk_to", "x": 0.6, "y": 1.8})
        frames.append(src.step(DT).rotations.astype(float))
    rows = [src.bones.index(n) for n in src.bones if any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    q = np.stack(frames)[:, rows]
    moved = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(q * q[:1], axis=-1)), 0.0, 1.0))).max(axis=0)
    print(f"finger joints move {moved.min():.2f} to {moved.max():.2f} degrees")
    assert 0.3 < moved.min() and moved.max() < 20.0
    curl = {n: np.degrees(2.0 * np.arccos(min(abs(src.gait.fingers(0.0, (0.0, 0.0))[k, 3]), 1.0)))
            for k, n in enumerate(b for b in src.bones if b in [src.bones[r] for r in rows])}
    assert curl["rightIndexProximal"] < curl["rightLittleProximal"] and curl["leftIndexIntermediate"] < curl["leftLittleIntermediate"]
    still, ahead = src.gait.fingers(3.0, (0.0, 0.0)), src.gait.fingers(3.0, (0.0, 0.25))
    right = src.gait.finger_side == 1
    assert np.all(np.abs(ahead[right, 3]) < np.abs(still[right, 3])) and np.array_equal(ahead[~right], still[~right])
