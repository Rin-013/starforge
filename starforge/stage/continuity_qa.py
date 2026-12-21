# SPDX-License-Identifier: Apache-2.0
"""Read-only animation continuity QA gate for Starforge Stage v2 (pure Python, no bpy).

Measures:
  1. Bone swing and twist separately (swing-twist decomposition around each bone's
     longitudinal axis), catching upper-arm twist pops (> 15 deg/frame) and total
     angular-velocity pops (> 360 deg/s).
  2. Desk-plane hand penetrations ONLY when the hand is forward over the desk footprint.
  3. Quaternion antipodal sign flips (informational only; bpy_actor.py handles sign alignment).
  4. Cross-segment seam deltas tagged with shot / transition context.

Supports --gate mode (exits non-zero on acceptance gate failure).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SKIP_BONES = frozenset({"leftEye", "rightEye", "jaw"})
UPPER_ARM_BONES = frozenset({"leftUpperArm", "rightUpperArm"})


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _qnorm(q: Sequence[float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_swing_twist_deg(
    q0: Sequence[float],
    q1: Sequence[float],
    axis: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, bool]:
    """Return (total_deg, swing_deg, twist_deg, sign_flipped) from q0 to q1 around `axis`."""
    a = _qnorm(q0)
    b = _qnorm(q1)
    dot = float(np.dot(a, b))
    flipped = dot < -1e-6
    if dot < 0.0:
        b = -b
        dot = -dot
    total_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))

    # Relative rotation in local frame: q_rel = q0^-1 * q1
    q_rel = _qmul(_qconj(a), b)
    if q_rel[0] < 0.0:
        q_rel = -q_rel

    ax = np.asarray(axis, dtype=np.float64)
    ax_n = float(np.linalg.norm(ax))
    ax = ax / ax_n if ax_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Project vector part of q_rel onto axis -> twist quaternion
    proj = float(np.dot(q_rel[1:], ax)) * ax
    q_twist = np.array([q_rel[0], proj[0], proj[1], proj[2]], dtype=np.float64)
    tn = float(np.linalg.norm(q_twist))
    if tn > 1e-12:
        q_twist = q_twist / tn
    else:
        q_twist = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    q_swing = _qmul(q_rel, _qconj(q_twist))
    twist_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(float(q_twist[0]))))))
    swing_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(float(q_swing[0]))))))
    return total_deg, swing_deg, twist_deg, flipped


def _bone_axis(bone: str, bone_axes: Mapping[str, Sequence[float]] | None = None) -> tuple[float, float, float]:
    if bone_axes and bone in bone_axes:
        v = bone_axes[bone]
        return (float(v[0]), float(v[1]), float(v[2]))
    if "Left" in bone or bone.startswith("left"):
        if "Arm" in bone or "Hand" in bone:
            return (-1.0, 0.0, 0.0)
    if "Right" in bone or bone.startswith("right"):
        if "Arm" in bone or "Hand" in bone:
            return (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0)


def analyze_pose_frames(
    frames: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    fps: float = 30.0,
    max_ang_vel_deg_s: float = 360.0,
    max_upper_arm_twist_deg: float = 15.0,
    max_root_jump_m: float = 0.04,
    skip_bones: frozenset[str] = DEFAULT_SKIP_BONES,
    bone_axes_by_actor: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Analyze a sequence of evaluated poses with swing/twist separation."""
    n = len(frames)
    if n < 2:
        return {
            "frames": n,
            "fps": fps,
            "pop_count": 0,
            "upper_arm_pop_count": 0,
            "upper_arm_twist_pop_count": 0,
            "quat_sign_flips_info": 0,
            "root_jump_count": 0,
            "max_ang_vel_deg_s": 0.0,
            "max_upper_arm_twist_deg": 0.0,
            "max_upper_arm_twist_deg_s": 0.0,
            "max_root_jump_m": 0.0,
            "top_pops": [],
            "top_upper_arm_twists": [],
            "root_jumps": [],
        }

    pops: list[dict[str, Any]] = []
    ua_pops = 0
    ua_twist_pops: list[dict[str, Any]] = []
    root_jumps: list[dict[str, Any]] = []
    sign_flips = 0
    max_vel = 0.0
    max_ua_twist_deg = 0.0
    max_rj = 0.0

    for f in range(1, n):
        prev_all = frames[f - 1]
        cur_all = frames[f]
        for aid, cur in cur_all.items():
            prev = prev_all.get(aid)
            if prev is None:
                continue
            axes_map = (bone_axes_by_actor or {}).get(aid)

            r0 = np.asarray((prev.get("root") or {}).get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            r1 = np.asarray((cur.get("root") or {}).get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            rj = float(np.linalg.norm(r1 - r0))
            if rj > max_rj:
                max_rj = rj
            if rj > max_root_jump_m:
                root_jumps.append({
                    "frame": f,
                    "time_s": round(f / fps, 3),
                    "actor": aid,
                    "jump_m": round(rj, 4),
                })

            b0 = prev.get("bones") or {}
            b1 = cur.get("bones") or {}
            for bone, q1 in b1.items():
                if bone in skip_bones or bone not in b0:
                    continue
                ax = _bone_axis(bone, axes_map)
                tot_deg, sw_deg, tw_deg, flipped = quat_swing_twist_deg(b0[bone], q1, ax)
                if flipped:
                    sign_flips += 1
                vel = tot_deg * fps
                if vel > max_vel:
                    max_vel = vel
                if bone in UPPER_ARM_BONES:
                    if tw_deg > max_ua_twist_deg:
                        max_ua_twist_deg = tw_deg
                    if tw_deg > max_upper_arm_twist_deg:
                        ua_twist_pops.append({
                            "frame": f,
                            "time_s": round(f / fps, 3),
                            "actor": aid,
                            "bone": bone,
                            "twist_deg": round(tw_deg, 2),
                            "swing_deg": round(sw_deg, 2),
                            "total_deg": round(tot_deg, 2),
                            "twist_vel_deg_s": round(tw_deg * fps, 1),
                        })
                if vel > max_ang_vel_deg_s:
                    if bone in UPPER_ARM_BONES:
                        ua_pops += 1
                    pops.append({
                        "frame": f,
                        "time_s": round(f / fps, 3),
                        "actor": aid,
                        "bone": bone,
                        "total_deg": round(tot_deg, 2),
                        "swing_deg": round(sw_deg, 2),
                        "twist_deg": round(tw_deg, 2),
                        "ang_vel_deg_s": round(vel, 1),
                    })

    pops.sort(key=lambda x: x["ang_vel_deg_s"], reverse=True)
    ua_twist_pops.sort(key=lambda x: x["twist_deg"], reverse=True)
    root_jumps.sort(key=lambda x: x["jump_m"], reverse=True)
    return {
        "frames": n,
        "fps": fps,
        "pop_count": len(pops),
        "upper_arm_pop_count": ua_pops,
        "upper_arm_twist_pop_count": len(ua_twist_pops),
        "quat_sign_flips_info": sign_flips,
        "root_jump_count": len(root_jumps),
        "max_ang_vel_deg_s": round(max_vel, 1),
        "max_upper_arm_twist_deg": round(max_ua_twist_deg, 2),
        "max_upper_arm_twist_deg_s": round(max_ua_twist_deg * fps, 1),
        "max_root_jump_m": round(max_rj, 4),
        "top_pops": pops[:top_k],
        "top_upper_arm_twists": ua_twist_pops[:top_k],
        "root_jumps": root_jumps[:top_k],
    }


def analyze_controller_sequence(
    ctrl: Any,
    duration_s: float,
    *,
    fps: float = 30.0,
    max_ang_vel_deg_s: float = 360.0,
    max_upper_arm_twist_deg: float = 15.0,
    max_root_jump_m: float = 0.04,
    desk_clearance_tol_m: float = 0.005,
    skip_bones: frozenset[str] = DEFAULT_SKIP_BONES,
) -> dict[str, Any]:
    """Evaluate PerformanceController across [0, duration_s] with swing/twist and desk-footprint checks."""
    n_frames = max(2, int(round(duration_s * fps)) + 1)
    poses: list[dict[str, Any]] = []
    desk_clips: list[dict[str, Any]] = []
    min_desk_margin_m: float | None = None

    # Extract true per-actor rest bone axes from each rig
    bone_axes_by_actor: dict[str, dict[str, list[float]]] = {}
    for r in getattr(ctrl, "rigs", ()):
        axes: dict[str, list[float]] = {}
        for side in ("left", "right"):
            arm = getattr(r, "arm", {}).get(side)
            if arm:
                axes[f"{side}UpperArm"] = list(arm["a0"])
                axes[f"{side}LowerArm"] = list(arm["b0"])
        bone_axes_by_actor[r.id] = axes

    for f in range(n_frames):
        t = f / fps
        p = ctrl.evaluate(t)
        poses.append(p)
        for r in getattr(ctrl, "rigs", ()):
            desk = getattr(r, "desk", None) or {}
            if not desk.get("usable") or "top_z" not in desk:
                continue
            top_z = float(desk["top_z"])
            near_d = float(desk.get("near_dist", 0.35))
            ap = p.get(r.id) or {}
            q = {b: np.asarray(v, dtype=float) for b, v in (ap.get("bones") or {}).items()}
            root = ap.get("root") or {}
            _, actor_j = r.fk(q, root.get("offset", [0.0, 0.0, 0.0]), float(root.get("yaw_deg", 0.0)))
            for hand_b in ("leftHand", "rightHand"):
                if hand_b not in actor_j:
                    continue
                h_pos = actor_j[hand_b]
                # Only count desk clips when the hand is actually forward over the desk footprint (+Y is actor forward)
                if float(h_pos[1]) < (near_d - 0.05):
                    continue
                hz = float(h_pos[2])
                margin = hz - top_z
                if min_desk_margin_m is None or margin < min_desk_margin_m:
                    min_desk_margin_m = margin
                if margin < -desk_clearance_tol_m:
                    desk_clips.append({
                        "frame": f,
                        "time_s": round(t, 3),
                        "actor": r.id,
                        "bone": hand_b,
                        "penetration_m": round(-margin, 4),
                    })

    res = analyze_pose_frames(
        poses,
        fps=fps,
        max_ang_vel_deg_s=max_ang_vel_deg_s,
        max_upper_arm_twist_deg=max_upper_arm_twist_deg,
        max_root_jump_m=max_root_jump_m,
        skip_bones=skip_bones,
        bone_axes_by_actor=bone_axes_by_actor,
    )
    res["duration_s"] = round(duration_s, 3)
    res["desk_clip_count"] = len(desk_clips)
    res["min_desk_margin_m"] = round(min_desk_margin_m, 4) if min_desk_margin_m is not None else None
    res["top_desk_clips"] = sorted(desk_clips, key=lambda x: x["penetration_m"], reverse=True)[:10]
    res["first_pose"] = poses[0]
    res["last_pose"] = poses[-1]
    return res


def analyze_segment_seam(
    end_poses: Mapping[str, Mapping[str, Any]],
    start_poses: Mapping[str, Mapping[str, Any]],
    *,
    max_seam_deg: float = 8.0,
    max_root_seam_m: float = 0.02,
    skip_bones: frozenset[str] = DEFAULT_SKIP_BONES,
    from_shot: str | None = None,
    to_shot: str | None = None,
    transition: str = "cut",
) -> dict[str, Any]:
    """Compare last frame of segment N vs first frame of segment N+1, tagged with shot/transition."""
    jumps: list[dict[str, Any]] = []
    max_deg = 0.0
    max_root = 0.0

    for aid, end_p in end_poses.items():
        start_p = start_poses.get(aid)
        if start_p is None:
            continue
        r0 = np.asarray((end_p.get("root") or {}).get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        r1 = np.asarray((start_p.get("root") or {}).get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        rd = float(np.linalg.norm(r1 - r0))
        if rd > max_root:
            max_root = rd
        b0 = end_p.get("bones") or {}
        b1 = start_p.get("bones") or {}
        for bone, q1 in b1.items():
            if bone in skip_bones or bone not in b0:
                continue
            tot, sw, tw, _ = quat_swing_twist_deg(b0[bone], q1, _bone_axis(bone))
            if tot > max_deg:
                max_deg = tot
            if tot > max_seam_deg:
                jumps.append({
                    "actor": aid,
                    "bone": bone,
                    "total_deg": round(tot, 2),
                    "swing_deg": round(sw, 2),
                    "twist_deg": round(tw, 2),
                })

    jumps.sort(key=lambda x: x["total_deg"], reverse=True)
    return {
        "transition": transition,
        "from_shot": from_shot,
        "to_shot": to_shot,
        "seam_jump_count": len(jumps),
        "max_seam_deg": round(max_deg, 2),
        "max_root_seam_m": round(max_root, 4),
        "top_jumps": jumps[:10],
    }


def _default_humanoid_skeleton(
    mark: Mapping[str, Any] | None = None,
    height_m: float = 1.85,
) -> dict[str, Any]:
    """World-space normalized humanoid rest skeleton placed at `mark` (matching bpy_actor.skeleton)."""
    s = height_m / 1.85
    m = mark or {}
    pos = np.asarray(m.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
    yaw = math.radians(float(m.get("facing_deg", 0.0)))
    right = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    fwd = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    local_joints = {
        "hips": [0.0, 0.0, 0.96 * s],
        "spine": [0.0, 0.0, 1.08 * s],
        "chest": [0.0, 0.0, 1.24 * s],
        "upperChest": [0.0, 0.0, 1.38 * s],
        "neck": [0.0, 0.0, 1.50 * s],
        "head": [0.0, 0.0, 1.60 * s],
        "leftShoulder": [-0.07 * s, 0.0, 1.44 * s],
        "leftUpperArm": [-0.18 * s, 0.0, 1.42 * s],
        "leftLowerArm": [-0.46 * s, 0.0, 1.42 * s],
        "leftHand": [-0.72 * s, 0.0, 1.42 * s],
        "rightShoulder": [0.07 * s, 0.0, 1.44 * s],
        "rightUpperArm": [0.18 * s, 0.0, 1.42 * s],
        "rightLowerArm": [0.46 * s, 0.0, 1.42 * s],
        "rightHand": [0.72 * s, 0.0, 1.42 * s],
        "leftUpperLeg": [-0.10 * s, 0.0, 0.92 * s],
        "leftLowerLeg": [-0.10 * s, 0.0, 0.48 * s],
        "leftFoot": [-0.10 * s, 0.0, 0.08 * s],
        "rightUpperLeg": [0.10 * s, 0.0, 0.92 * s],
        "rightLowerLeg": [0.10 * s, 0.0, 0.48 * s],
        "rightFoot": [0.10 * s, 0.0, 0.08 * s],
    }
    out = {}
    for k, (lx, ly, lz) in local_joints.items():
        w = pos + lx * right + ly * fwd + lz * up
        out[k] = {"head": [float(w[0]), float(w[1]), float(w[2])]}
    return out


def _segment_name(p: Path, doc: Mapping[str, Any]) -> str:
    if p.stem not in ("render", "scene", "scene.final", "scene.resolved"):
        return p.stem
    sid = str(doc.get("scene_id") or doc.get("id") or "")
    if sid:
        return sid
    return p.parent.name


def evaluate_scene_file(
    scene_path: Path,
    *,
    set_path: Path,
    fps: float = 30.0,
    segment_name: str | None = None,
    max_upper_arm_twist_deg: float = 15.0,
) -> dict[str, Any]:
    """Run read-only PerformanceController continuity QA on one scene/render JSON."""
    from starforge.stage.controller import PerformanceController

    doc = json.loads(scene_path.read_text(encoding="utf-8"))
    set_doc = json.loads(set_path.read_text(encoding="utf-8"))
    marks = set_doc.get("marks") or {}
    mark_order = list(marks.keys())

    # Find desk height from set.json if present
    desk_top_z = 1.05
    for mod in set_doc.get("modules") or []:
        if mod.get("type") == "desk":
            desk_top_z = float(mod.get("height", 1.05))
            break

    dur = float(doc.get("duration") or 0.0)
    if dur <= 0.0:
        lines = doc.get("lines") or []
        if lines:
            dur = max(float(l.get("end", l.get("start", 0.0)) or 0.0) for l in lines) + 1.0
        else:
            dur = 10.0

    raw_cast = (doc.get("stage") or {}).get("cast") or doc.get("cast") or [
        {"id": "actor_0", "mark": "seat_left"},
        {"id": "actor_1", "mark": "seat_center"},
        {"id": "actor_2", "mark": "seat_right"},
    ]
    actors = []
    for i, c in enumerate(raw_cast):
        aid = str(c.get("id", f"actor_{i}")).lower()
        mname = c.get("mark") or (mark_order[i] if i < len(mark_order) else None)
        mark = dict(marks.get(mname) or {"position": [0.0, -1.0, 0.0], "facing_deg": 0.0, "seat": "desk"})
        # Match pass_animation: an anchor desk uses desk stance when desk is present
        if mark.get("seat") == "stand" and any(m.get("type") == "desk" for m in (set_doc.get("modules") or [])):
            mark["seat"] = "desk"
        pos = mark.get("position", [0.0, -1.0, 0.0])
        skel = _default_humanoid_skeleton(mark)
        actors.append({
            "id": aid,
            "mark": mark,
            "skeleton": skel,
            "measure": {
                "eye": [pos[0], pos[1], 1.66],
                "head_top": [pos[0], pos[1], 1.85],
                "chin": [pos[0], pos[1], 1.54],
                "hip": [pos[0], pos[1], 0.96],
            },
            "desk": {"top_z": desk_top_z, "near_dist": 0.42},
        })

    targets = {
        "camera": [0.0, 2.6, 1.45],
        "replay": [-4.5, -0.45, 2.0],
    }
    seed = int(doc.get("seed", 0) or 0)
    ctrl = PerformanceController(actors, doc, targets=targets, seed=seed)
    res = analyze_controller_sequence(
        ctrl,
        dur,
        fps=fps,
        max_upper_arm_twist_deg=max_upper_arm_twist_deg,
    )
    res["segment"] = segment_name or _segment_name(scene_path, doc)
    res["seed"] = seed
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Starforge animation continuity QA gate")
    parser.add_argument("--set", dest="set_path", required=True, help="Path to set.json")
    parser.add_argument("--scenes", nargs="+", required=True, help="Ordered scene/render JSON paths")
    parser.add_argument("--names", nargs="*", help="Optional explicit segment names matching --scenes")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-upper-arm-twist-deg", type=float, default=15.0)
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if continuity gate fails")
    parser.add_argument("--out", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    set_path = Path(args.set_path)
    segments = []
    seams = []
    prev_end = None
    prev_name = None

    for idx, sp in enumerate(args.scenes):
        p = Path(sp)
        explicit_name = args.names[idx] if (args.names and idx < len(args.names)) else None
        res = evaluate_scene_file(
            p,
            set_path=set_path,
            fps=args.fps,
            segment_name=explicit_name,
            max_upper_arm_twist_deg=args.max_upper_arm_twist_deg,
        )
        first_p = res.pop("first_pose")
        last_p = res.pop("last_pose")
        segments.append(res)
        if prev_end is not None:
            seam = analyze_segment_seam(prev_end, first_p, transition="segment_cut")
            seam["from"] = prev_name
            seam["to"] = res["segment"]
            seams.append(seam)
        prev_end = last_p
        prev_name = res["segment"]

    max_ua_twist = max((s["max_upper_arm_twist_deg"] for s in segments), default=0.0)
    total_ua_twist_pops = sum(s["upper_arm_twist_pop_count"] for s in segments)
    gate_pass = (max_ua_twist <= args.max_upper_arm_twist_deg and total_ua_twist_pops == 0)

    report = {
        "schema": "starforge.continuity_qa/2",
        "gate": {
            "max_upper_arm_twist_deg_limit": args.max_upper_arm_twist_deg,
            "pass": gate_pass,
        },
        "segments": segments,
        "seams": seams,
        "totals": {
            "total_frames": sum(s["frames"] for s in segments),
            "total_pops": sum(s["pop_count"] for s in segments),
            "total_upper_arm_pops": sum(s["upper_arm_pop_count"] for s in segments),
            "total_upper_arm_twist_pops": total_ua_twist_pops,
            "total_quat_sign_flips_info": sum(s["quat_sign_flips_info"] for s in segments),
            "total_root_jumps": sum(s["root_jump_count"] for s in segments),
            "total_desk_clips": sum(s["desk_clip_count"] for s in segments),
            "max_ang_vel_deg_s": max((s["max_ang_vel_deg_s"] for s in segments), default=0.0),
            "max_upper_arm_twist_deg": max_ua_twist,
            "max_upper_arm_twist_deg_s": round(max_ua_twist * args.fps, 1),
            "max_seam_deg": max((s["max_seam_deg"] for s in seams), default=0.0),
        },
    }
    text = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)
    return 0 if (not args.gate or gate_pass) else 2


if __name__ == "__main__":
    raise SystemExit(main())
