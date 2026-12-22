# SPDX-License-Identifier: Apache-2.0

"""A library of whole trips for an avatar's live stage (starforge/live/trips.py), made by NVIDIA's MotionBricks.

    external/MotionBricks/venv/Scripts/python tools/make_trips.py AVATAR.vrm DATA/trips COUNT

Run it in the model's own Python; it loads the model once and asks for trip after trip, about a minute for ten on a
graphics card. The first COUNT asks of an endless list are made; those already in the folder are left alone, so the
library can grow. Every trip goes from a stand to a stand: turns on the spot, a step or two to any side, walks of every
length and direction that end facing any way, bends walked through, small steps where she stands. Only trips to her left
are asked for (the stage plays their mirror images too). What makes one trip differ from the next is asked for as well:
how she stands before and after, and how fast she walks. Of the ways the model gives for one ask, up to WAYS that really
differ are kept, each only if it is walked well (well).
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from starforge.live import walker as walks  # noqa: E402
from starforge.live.playback import Playback  # noqa: E402
from starforge.live.retarget import Clip, joint_positions, matrices, runs  # noqa: E402
from starforge.live.rig import Rig, load_rig  # noqa: E402
from starforge.live.walker import Goal, Stand, Walker, load  # noqa: E402
from starforge.motionbricks import ROOT as MODEL, fitted  # noqa: E402

KINDS = ("far", "face", "step", "bend", "far", "face", "aside", "free", "turn", "face")
PACES = (0.82, 0.9, 1.0, 1.0, 1.08)
WAYS, TRIED, WORSE, APART = 3, 12, 4.0, 0.07  # ways kept of one ask, of so many looked at; none costs this much more than the best; how far two differ (m)
STAY = 1.0  # s she stands on at the end, to rise out of her last step


def asked(i: int) -> tuple[str, str, list[Goal], Stand, float]:
    """Ask number i: its name, the leg she begins on, her goals (metres in her own size), how she stands, her pace."""
    r = random.Random(i)
    kind = KINDS[i % len(KINDS)]
    rad, at = (lambda lo, hi: math.radians(r.uniform(lo, hi))), (lambda far, way: np.array([far * math.sin(way), far * math.cos(way)]))
    if kind == "turn":  # on the spot
        goals = [(np.zeros(2), r.uniform(18.0, 180.0))]
    elif kind == "step":  # she steps where she stands
        goals = [(at(r.uniform(0.0, 0.12), rad(-180.0, 180.0)), r.uniform(-16.0, 16.0))]
    elif kind == "aside":  # a step or two to any side, hardly turned
        goals = [(at(r.uniform(0.22, 0.55), rad(0.0, 180.0)), r.uniform(-60.0, 60.0))]
    elif kind == "free":  # there, and standing as she came
        way = rad(0.0, 175.0)
        goals = [(at(0.35 + 2.2 * r.random() ** 1.4, way), math.degrees(way) + r.uniform(-25.0, 25.0))]
    elif kind == "face":  # there, facing any way
        goals = [(at(0.3 + 1.9 * r.random() ** 1.3, rad(0.0, 180.0)), r.uniform(-180.0, 180.0))]
    elif kind == "far":
        goals = [(at(r.uniform(1.5, 4.9), rad(0.0, 180.0)), r.uniform(-180.0, 180.0) if r.random() < 0.6 else None)]
    else:  # a turn in her stride
        way = rad(-35.0, 60.0)
        on, turn = way + rad(35.0, 120.0) * r.choice((1, 1, -1)), at(r.uniform(0.6, 1.5), way)
        goals = [(turn, None), (turn + at(r.uniform(0.6, 1.8), on), math.degrees(on) + r.uniform(-40.0, 40.0))]
    near = lambda v, by: tuple(x * r.uniform(1.0 - by, 1.0 + by) for x in v)  # noqa: E731
    d = Stand()
    stand = Stand(over=r.uniform(0.035, 0.055), drop=r.uniform(2.5, 5.0), feet=r.uniform(0.15, 0.19), ahead=r.uniform(0.0, 0.085),
                  out=(r.uniform(4.0, 10.0), r.uniform(11.0, 21.0)), curve=near(d.curve, 0.4), away=near(d.away, 0.2),
                  front=(r.uniform(-6.0, 1.0), r.uniform(-2.0, 6.0)), inward=near(d.inward, 0.2),
                  elbow=(r.uniform(12.0, 24.0), r.uniform(16.0, 30.0)))
    return f"{kind}_{i:04d}", r.choice(("left", "right")), [Goal(tuple(p), a, k == len(goals) - 1) for k, (p, a) in enumerate(goals)], \
        stand, r.choice(PACES)


class _Still:
    """standing.Life of nothing: no breath, no weight shift, no step."""

    begin = hands = lambda *a, **k: None
    put = lambda *a, **k: np.zeros((2, 1))  # noqa: E731
    steps = lambda *a: (np.zeros((2, 1)), np.zeros((2, 3, 1)))  # noqa: E731


def on_her(walk: walks.Frames, walker: Walker, rig: Rig) -> Clip:
    """The walk as a clip of her body, her arms loose, risen to a stand at its end (playback.finished without her standing
    life and her fingers: the stage gives her those by its own clock)."""
    clip = fitted({"rot": walk.rot, "root": walk.root, "offsets": walker.offsets, "axes": walker.axes}, rig)
    play = Playback([clip], rig)
    play.settle.life = _Still()
    n = len(clip.root) + round(STAY * clip.fps)
    frames, at = [play.step(1.0 / clip.fps) for _ in range(n)], np.minimum(np.arange(n), len(clip.root) - 1)
    return replace(clip, root=np.stack([f.root_position for f in frames]), finished=True, planted=clip.planted[at],
                   quats=np.stack([f.rotations for f in frames])[:, [play.bones.index(b) for b in clip.bones]],
                   lift=None if clip.lift is None else clip.lift[at])


def well(clip: Clip, rig: Rig, cost: float) -> bool:
    """Whether it is walked well: few faults (walker.Walker.faults), steps under it, no hop, no foot left hanging, no
    legs wide apart, no limb flung, no leg through the other."""
    p, fps = joint_positions(clip, rig), clip.fps
    at = lambda bone: p[:, clip.bones.index(bone)]  # noqa: E731
    fast = np.linalg.norm(np.gradient(at("hips")[:, :2], axis=0), axis=1).max() * fps
    air = [b - a + 1 for s in (0, 1) for a, b in runs(~clip.planted[:, s])]
    turned = np.degrees(2.0 * np.arccos(np.abs(np.sum(clip.quats[1:] * clip.quats[:-1], -1)).clip(0.0, 1.0))).max(0) * fps
    limbs = lambda *names: max(turned[clip.bones.index(s + n)] for s in ("left", "right") for n in names)  # noqa: E731
    share = np.linspace(0.0, 1.0, 9)[:, None, None]
    shins = [at(s + "LowerLeg") + (at(s + "Foot") - at(s + "LowerLeg")) * share for s in ("left", "right")]
    gap = np.linalg.norm(shins[0][:, None] - shins[1][None], axis=-1).min()
    left = matrices(clip.quats[:, clip.bones.index("hips")])[:, :2, 0]
    wide = np.abs(np.sum((at("leftFoot") - at("rightFoot"))[:, :2] * left, 1)) / np.linalg.norm(left, axis=1)
    return bool(cost < 8.0 + 2.5 * len(p) / fps and fast < 1.5 and air and np.linalg.norm(clip.root[-1] - clip.root[0]) / len(air) < 0.75
                and min(air) > 4 and max(air) < 23 and max((b - a + 1 for a, b in runs(~clip.planted.any(1))), default=0) < 3
                and limbs("UpperArm", "LowerArm") < 175.0 and limbs("UpperLeg", "LowerLeg") < 600.0 and gap > 0.045
                and wide.max() < 0.32)


def ways(i: int, net: tuple, strides: dict, rig: Rig) -> Iterator[tuple[str, Clip]]:
    """The trips ask i gives, by name. `strides` keeps the walk of every pace from one ask to the next."""
    name, on, goals, stand, walks.PACE = asked(i)
    walker = Walker(*net, stand)
    walker.strides = strides.setdefault(walks.PACE, [])
    leg = [rig.rest_world[rig.index(f"left{b}")] for b in ("UpperLeg", "LowerLeg", "Foot")]
    scale = walker.leg / (math.dist(leg[0], leg[1]) + math.dist(leg[1], leg[2]))
    still = walker.stand(on)
    walker.go(still, [replace(g, at=(g.at[0] * scale, g.at[1] * scale)) for g in goals])
    tried, made = [], 0
    for way in walker.ways:
        if made == WAYS or len(tried) == TRIED or way.cost > walker.cost + WORSE:
            break
        walk = walker.came(way)
        n = [min(len(walk), len(k)) for k in tried]
        if all(abs(len(walk) - len(k)) > 5 or np.linalg.norm(walk.root[:m] - k.root[:m], axis=1).max() > APART for k, m in zip(tried, n)):
            tried.append(walk)
            clip = on_her(still + walk + walk[np.full(len(still), -1)], walker, rig)
            if well(clip, rig, way.cost):
                yield f"{name}_{made}", clip
                made += 1


def main(avatar: str, out: str, count: str) -> None:
    folder, rig, strides = Path(out), load_rig(avatar), {}
    folder.mkdir(parents=True, exist_ok=True)
    net = load(MODEL)
    for i in range(int(count)):
        if not list(folder.glob(f"{asked(i)[0]}_*.npz")):
            began, made = time.time(), 0
            for name, clip in ways(i, net, strides, rig):
                clip.save(folder / f"{name}.npz")
                made += 1
            print(f"{asked(i)[0]}: {made} trips, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
