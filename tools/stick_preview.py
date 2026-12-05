# SPDX-License-Identifier: Apache-2.0

"""Stick-figure sheets of the live locomotion (matplotlib, no window).

Run with no arguments: loads the avatar named in live.local.json (read only), checks its rig, plays a 12-second
sample (idle, walk to the desk, walk to the centre and turn to face front, idle) in the worktree's room and in any
room passed by path, and writes sheets into out/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starforge_core.schema import forward_kinematics_canonical  # noqa: E402
from starforge_live.locomotion import LocomotionController, load_room  # noqa: E402
from starforge_live.rig import Rig, load_rig  # noqa: E402

LINKS_COLOR = {"left": "tab:blue", "right": "tab:red"}


def run(rig: Rig, room: dict, script: list[tuple[float, dict]], seconds: float, seed: int = 0, fps: float = 60.0):
    """Frames of a controller driven by timed commands; returns (controller, positions (N, J, 3), frames)."""
    ctl = LocomotionController(rig, room, seed)
    frames, todo = [], sorted(script, key=lambda s: s[0])
    for k in range(int(round(seconds * fps))):
        while todo and todo[0][0] <= k / fps:
            ctl.command(todo.pop(0)[1])
        frames.append(ctl.step(1.0 / fps))
    sub = rig.subset(ctl.bones)
    pos, _ = forward_kinematics_canonical(np.stack([f.root_position for f in frames]), np.stack([f.rotations for f in frames]),
                                          sub.parents, sub.offsets)
    return ctl, pos, frames


def _bones(ctl: LocomotionController, rig: Rig) -> list[tuple[int, int, str]]:
    sub = rig.subset(ctl.bones)
    out = []
    for j, p in enumerate(sub.parents):
        n = sub.names[j]
        if p >= 0 and not any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Little")):
            out.append((int(p), j, "left" if n.startswith("left") else "right" if n.startswith("right") else "c"))
    return out


def draw_sheet(ctl: LocomotionController, rig: Rig, pos: np.ndarray, frames, room: dict, out: Path, title: str) -> None:
    """Top view of the room with traces, local side and front strips of poses, and height curves."""
    names = ctl.bones
    ix = {n: i for i, n in enumerate(names)}
    links = _bones(ctl, rig)
    n = len(pos)
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1.0, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    lo, hi = room["walkable"]["min"], room["walkable"]["max"]
    ax.add_patch(plt.Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], fill=False, ls="--", color="gray"))
    for o in room["obstacles"]:
        ax.add_patch(plt.Rectangle(o["min"], o["max"][0] - o["min"][0], o["max"][1] - o["min"][1], color="0.8"))
    for name, s in room["spots"].items():
        ax.plot(*s["pos"], "k+")
        ax.annotate(name, s["pos"], fontsize=7)
    ax.plot(pos[:, 0, 0], pos[:, 0, 1], "k-", lw=0.8, label="hips")
    for side in ("left", "right"):
        ax.plot(pos[:, ix[side + "Toes"], 0], pos[:, ix[side + "Toes"], 1], ".", ms=1, color=LINKS_COLOR[side])
    ax.set_aspect("equal")
    ax.set_title("top (room)")

    ax = fig.add_subplot(gs[0, 1:])
    t = np.array([f.time for f in frames])
    ax.plot(t, pos[:, 0, 2] - pos[0, 0, 2], "k", label="hips z - start")
    for side in ("left", "right"):
        ax.plot(t, pos[:, ix[side + "Foot"], 2] - pos[0, ix[side + "Foot"], 2], color=LINKS_COLOR[side], label=side + " ankle z")
        ax.plot(t, pos[:, ix[side + "Toes"], 2] - pos[0, ix[side + "Toes"], 2], ":", color=LINKS_COLOR[side], label=side + " ball z")
    ax.plot(t, np.linalg.norm(np.gradient(pos[:, 0, :2], axis=0), axis=1) * 60.0 / 10.0, "g", lw=0.7, label="hips speed / 10")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    ax.set_title("heights (m) over time (s)")

    # poses in her own frame (x = her right, y = her front), side and front views, spread over the clip
    picks = np.linspace(0, n - 1, 24).astype(int)
    for row, (view, title_v) in enumerate((((1, 2), "side (her front to the right)"), ((0, 2), "front (her right to the right)"))):
        ax = fig.add_subplot(gs[1 + row, :])
        for k, f in enumerate(picks):
            hips_rot_q = frames[f].rotations[0]
            x, y, z, w = hips_rot_q
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = np.cos(-yaw), np.sin(-yaw)
            p = pos[f] - np.array([pos[f, 0, 0], pos[f, 0, 1], 0.0])
            p = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], 1)
            off = k * 0.7
            for a, b, side in links:
                ax.plot([p[a, view[0]] + off, p[b, view[0]] + off], [p[a, 2], p[b, 2]], color=LINKS_COLOR.get(side, "k"), lw=1.2)
            ax.annotate(f"{frames[f].time:.1f}", (off, -0.06), fontsize=6, ha="center")
        ax.axhline(0.0, color="gray", lw=0.5)
        ax.set_aspect("equal")
        ax.set_title(title_v)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def draw_cycle(ctl: LocomotionController, rig: Rig, pos: np.ndarray, t0: float, out: Path) -> None:
    """Ten large poses 0.1 s apart from t0 (a steady straight walk), side and front, in her direction of travel."""
    links = _bones(ctl, rig)
    picks = np.arange(int(t0 * 60), int((t0 + 1.0) * 60), 6)
    fwd = pos[picks[-1], 0, :2] - pos[picks[0], 0, :2]
    fwd /= np.linalg.norm(fwd)
    right = np.array([fwd[1], -fwd[0]])
    fig, axs = plt.subplots(2, 1, figsize=(16, 9))
    for k, f in enumerate(picks):
        rel = pos[f, :, :2] - pos[f, 0, :2]
        for ax, h in ((axs[0], rel @ fwd), (axs[1], rel @ right)):
            for a, b, side in links:
                ax.plot([h[a] + k * 0.6, h[b] + k * 0.6], [pos[f, a, 2], pos[f, b, 2]], color=LINKS_COLOR.get(side, "k"), lw=2)
    for ax, title in zip(axs, ("side, her front to the right, one cycle, 0.1 s apart", "front, her right to the right")):
        ax.set_aspect("equal")
        ax.axhline(0.0, color="gray", lw=0.5)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main() -> None:
    local = json.loads((ROOT / "live.local.json").read_text(encoding="utf-8"))
    rig = load_rig(local["avatar"])
    w = {n: rig.rest_world[i] for i, n in enumerate(rig.names)}
    assert w["leftHand"][0] < 0 < w["rightHand"][0], "her left hand must be at -X"
    assert w["leftToes"][1] > w["leftFoot"][1] and w["rightToes"][1] > w["rightFoot"][1], "toes must be in front of the ankles"
    assert w["head"][2] > w["hips"][2] and abs(w["hips"][2] - 0.952) < 0.01, "hips about 0.952 m up, head above"
    print(f"rig: VRM {rig.vrm_version}, {len(rig.names)} bones, hips {w['hips'][2]:.3f} m, head {w['head'][2]:.3f} m")
    script = [(1.5, {"type": "go", "spot": "desk"}), (6.0, {"type": "go", "spot": "centre"})]
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    walk = load_room()
    ctl, pos, _ = run(rig, walk, [(0.2, {"type": "walk_to", "x": walk["walkable"]["max"][0] - 0.2, "y": walk["walkable"]["max"][1] - 0.2})], 4.0)
    draw_cycle(ctl, rig, pos, 2.3, out / "avatar_cycle.png")
    rooms = [("room", walk)] + [(Path(p).stem, load_room(p)) for p in sys.argv[1:]]
    for tag, room in rooms:
        ctl, pos, frames = run(rig, room, script, 12.0)
        draw_sheet(ctl, rig, pos, frames, room, out / f"avatar_sample_{tag}.png", f"real rig, 12 s sample, {tag}")
        print(tag, "end hips", np.round(frames[-1].root_position, 3), "yaw", round(float(np.degrees(ctl.yaw)), 1))


if __name__ == "__main__":
    main()
