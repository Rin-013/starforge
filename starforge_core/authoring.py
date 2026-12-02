# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Data-driven artist & AI-agent motion authoring core (`SF-ENGINE-V2`).

Features:
- 18+ canonical poses loaded from `poses.json` (including mirrored poses like `point_left`).
- Per-cue anticipation, hold, and settle envelopes.
- Quaternion spring-damper integration in SO(3) (unit-norm guaranteed, zero gimbal lock).
- Layered composition: `upper_body` and `head` layers over continuous procedural `idle`.
- Gaze `target_pos` -> vestibulo-ocular head/eye yaw+pitch coupling.
- Machine-readable `StarforgeSpecError` matching `starforge.issue/1` (`code`, `path`,
  `message`, `got`, `did_you_mean`, `fix`).
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .schema import (
    CANONICAL_JOINT_NAMES,
    CANONICAL_REST_POSITIONS,
    JOINT_INDEX,
    MotionClip,
    quat_from_euler_xyz,
    quat_mul,
    quat_normalize,
)

# ---------------------------------------------------------------------------
# Issue-shaped Spec Error (starforge.issue/1 compatible)
# ---------------------------------------------------------------------------


class StarforgeSpecError(ValueError):
    """Structured specification error convertible directly to a starforge.issue/1 dict."""

    def __init__(
        self,
        code: str,
        path: str,
        message: str,
        *,
        got: Any = None,
        allowed_ref: str | None = None,
        did_you_mean: list[str] | None = None,
        fix: list[dict[str, Any]] | None = None,
        severity: str = "error",
    ) -> None:
        super().__init__(f"[{code}] {path}: {message}")
        self.code = code
        self.severity = severity
        self.path = path
        self.message = message
        self.got = got
        self.allowed_ref = allowed_ref
        self.did_you_mean = list(did_you_mean) if did_you_mean else []
        self.fix = list(fix) if fix else []

    @property
    def auto_fixable(self) -> bool:
        return len(self.did_you_mean) == 1 and len(self.fix) > 0

    def to_issue(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "path": self.path,
            "message": self.message,
            "got": self.got,
            "allowed_ref": self.allowed_ref,
            "did_you_mean": list(self.did_you_mean),
            "auto_fixable": self.auto_fixable,
            "fix": list(self.fix),
        }


# ---------------------------------------------------------------------------
# Data-Driven Pose Library (poses.json + Mirroring)
# ---------------------------------------------------------------------------


def _mirror_joint_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def _mirror_euler_xyz(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    # Right-handed Z-up (+X right, +Y front, +Z up): mirroring across YZ plane
    # preserves X-pitch, negates Y-roll and Z-yaw.
    return (float(xyz[0]), -float(xyz[1]), -float(xyz[2]))


def _load_pose_catalog() -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, dict[str, Any]]]:
    data_path = Path(__file__).with_name("poses.json")
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    raw_poses: dict[str, dict[str, Any]] = raw["poses"]

    library: dict[str, dict[str, tuple[float, float, float]]] = {}
    catalog: dict[str, dict[str, Any]] = {}

    # Pass 1: direct poses
    for name, entry in raw_poses.items():
        if "joints" in entry:
            joints = {
                jname: (float(vals[0]), float(vals[1]), float(vals[2]))
                for jname, vals in entry["joints"].items()
            }
            library[name] = joints
            catalog[name] = {
                "name": name,
                "layer": str(entry.get("layer", "upper_body")),
                "description": str(entry.get("description", "")),
                "joints": sorted(joints.keys()),
            }

    # Pass 2: mirrored poses
    for name, entry in raw_poses.items():
        if "mirror_of" in entry:
            src_name = str(entry["mirror_of"])
            src_joints = library[src_name]
            mirrored = {
                _mirror_joint_name(jname): _mirror_euler_xyz(vals)
                for jname, vals in src_joints.items()
            }
            library[name] = mirrored
            catalog[name] = {
                "name": name,
                "layer": str(entry.get("layer", catalog[src_name]["layer"])),
                "description": str(entry.get("description", f"Mirrored from {src_name}")),
                "mirror_of": src_name,
                "joints": sorted(mirrored.keys()),
            }

    return library, catalog


POSE_LIBRARY, POSE_CATALOG = _load_pose_catalog()


def list_poses() -> list[str]:
    """Return sorted canonical pose names available to AI agents and authoring specs."""
    return sorted(POSE_LIBRARY.keys())


def get_pose_catalog() -> dict[str, dict[str, Any]]:
    """Return pose metadata (layer, description, affected joints) keyed by pose name."""
    return {k: dict(v) for k, v in POSE_CATALOG.items()}


# ---------------------------------------------------------------------------
# Quaternion Math & SO(3) Spring-Damper Integration
# ---------------------------------------------------------------------------


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def _quat_log_rotvec(q_err: np.ndarray) -> np.ndarray:
    """Convert unit error quaternion (xyzw) to shortest-arc rotation vector (rad)."""
    q = quat_normalize(q_err)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    sin_half = float(np.linalg.norm(v))
    if sin_half < 1e-6:
        return 2.0 * v
    angle = 2.0 * math.atan2(sin_half, float(np.clip(q[3], -1.0, 1.0)))
    return (angle / sin_half) * v


def _quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rv))
    if angle < 1e-7:
        return np.array([0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2], 1.0], dtype=np.float32)
    half = 0.5 * angle
    s = math.sin(half) / angle
    return np.array([rv[0] * s, rv[1] * s, rv[2] * s, math.cos(half)], dtype=np.float32)


def _simulate_quat_spring(
    target_quats: np.ndarray,
    dt: float,
    omega: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Integrate a semi-implicit second-order spring-damper in SO(3) for [N, 4] xyzw quats."""
    n = target_quats.shape[0]
    out = np.zeros((n, 4), dtype=np.float32)
    out[0] = quat_normalize(target_quats[0])
    ang_vel = np.zeros(3, dtype=np.float32)
    substeps = 4
    sub_dt = dt / substeps

    for i in range(1, n):
        q = out[i - 1].copy()
        q_tgt = quat_normalize(target_quats[i])
        w = float(omega[i])
        z = float(zeta[i])
        for _ in range(substeps):
            q_err = quat_mul(q_tgt, _quat_conj(q))
            err_rv = _quat_log_rotvec(q_err)
            ang_acc = (w * w) * err_rv - (2.0 * z * w) * ang_vel
            ang_vel = ang_vel + ang_acc * sub_dt
            dq = _quat_from_rotvec(ang_vel * sub_dt)
            q = quat_normalize(quat_mul(dq, q))
        out[i] = q
    return out


def _gaze_angles_from_target(
    actor_pos: Sequence[float],
    target_pos: Sequence[float],
    head_height: float = 1.45,
) -> tuple[float, float]:
    """Compute clamped (gaze_yaw, gaze_pitch) in radians toward a 3D target (Z-up, +Y front)."""
    dx = float(target_pos[0]) - float(actor_pos[0])
    dy = float(target_pos[1]) - float(actor_pos[1])
    dz = float(target_pos[2]) - (float(actor_pos[2]) + head_height)
    horiz = max(math.hypot(dx, dy), 1e-4)
    # Forward is +Y, left is -X, right is +X -> yaw>0 turns left (-X)
    yaw = math.atan2(-dx, dy)
    pitch = math.atan2(-dz, horiz)
    return (float(np.clip(yaw, -1.05, 1.05)), float(np.clip(pitch, -0.65, 0.65)))


# ---------------------------------------------------------------------------
# Public Authoring APIs: author_from_spec (I4) + legacy author_motion_clip
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeatCue:
    """Artist-authored sparse keyframe cue."""

    time: float
    pose: str
    gaze_yaw: float = 0.0  # radians (+left / -right)
    gaze_pitch: float = 0.0  # radians (+down / -up)
    stiffness: float = 11.0  # spring natural frequency (rad/s)
    damping_ratio: float = 0.72  # <1.0 gives crisp anticipation/overshoot
    desk_contact: float = 0.0
    hold_sec: float = 0.45
    anticipation_sec: float = 0.12
    settle_sec: float = 0.35
    target_pos: tuple[float, float, float] | None = None


def _validate_pose_name(pose_name: str, json_path: str) -> None:
    if pose_name not in POSE_LIBRARY:
        suggestions = difflib.get_close_matches(pose_name, list_poses(), n=3, cutoff=0.45)
        fix = [{"op": "replace", "path": json_path, "value": suggestions[0]}] if len(suggestions) == 1 else []
        raise StarforgeSpecError(
            code="E_UNKNOWN_GESTURE",
            path=json_path,
            message=f"Unknown pose {pose_name!r}. Valid poses: {', '.join(list_poses())}",
            got=pose_name,
            allowed_ref="starforge://capabilities#/poses",
            did_you_mean=suggestions,
            fix=fix,
        )


def author_from_spec(
    spec: dict[str, Any],
    fps: float = 24.0,
    seed: int = 0,
) -> MotionClip:
    """Synthesize a canonical MotionClip from a data-driven AI authoring spec (I4).

    Spec schema:
    - duration: float > 0 (seconds)
    - actor_pos: optional [x, y, z] world position (default [0, 0, 0])
    - cues: list of {time, pose, hold_sec?, anticipation_sec?, settle_sec?,
                     stiffness?, damping_ratio?, gaze_yaw?, gaze_pitch?,
                     target_pos?, desk_contact?}
    - idle: optional {breathing_hz?, breathing_amp?, blink_rate_hz?}
    """
    if not isinstance(spec, dict):
        raise StarforgeSpecError("E_BAD_ARGUMENT", "", "Spec must be a dict", got=type(spec).__name__)

    duration = float(spec.get("duration", 0.0))
    if not math.isfinite(duration) or duration <= 0.0:
        raise StarforgeSpecError("E_BAD_ARGUMENT", "/duration", "duration must be a positive finite number", got=duration)
    if not math.isfinite(fps) or fps <= 0.0:
        raise StarforgeSpecError("E_BAD_ARGUMENT", "/fps", "fps must be a positive finite number", got=fps)

    actor_pos = spec.get("actor_pos", (0.0, 0.0, 0.0))
    cues_raw = spec.get("cues", [])
    if not isinstance(cues_raw, list):
        raise StarforgeSpecError("E_BAD_ARGUMENT", "/cues", "cues must be a list", got=type(cues_raw).__name__)

    parsed_cues: list[BeatCue] = []
    for idx, raw in enumerate(cues_raw):
        if not isinstance(raw, dict):
            raise StarforgeSpecError("E_BAD_ARGUMENT", f"/cues/{idx}", "Each cue must be an object", got=type(raw).__name__)
        pose = str(raw.get("pose", "neutral"))
        _validate_pose_name(pose, f"/cues/{idx}/pose")

        t_val = float(raw.get("time", 0.0))
        target_pos_raw = raw.get("target_pos")
        target_pos = None
        gaze_yaw = float(raw.get("gaze_yaw", 0.0))
        gaze_pitch = float(raw.get("gaze_pitch", 0.0))
        if target_pos_raw is not None:
            if not isinstance(target_pos_raw, (list, tuple)) or len(target_pos_raw) != 3:
                raise StarforgeSpecError(
                    "E_BAD_ARGUMENT",
                    f"/cues/{idx}/target_pos",
                    "target_pos must be a 3-element [x, y, z] sequence",
                    got=target_pos_raw,
                )
            target_pos = (float(target_pos_raw[0]), float(target_pos_raw[1]), float(target_pos_raw[2]))
            gaze_yaw, gaze_pitch = _gaze_angles_from_target(actor_pos, target_pos)

        parsed_cues.append(
            BeatCue(
                time=t_val,
                pose=pose,
                gaze_yaw=gaze_yaw,
                gaze_pitch=gaze_pitch,
                stiffness=float(raw.get("stiffness", 11.0)),
                damping_ratio=float(raw.get("damping_ratio", 0.72)),
                desk_contact=float(raw.get("desk_contact", 0.0)),
                hold_sec=max(float(raw.get("hold_sec", 0.45)), 0.0),
                anticipation_sec=max(float(raw.get("anticipation_sec", 0.12)), 0.0),
                settle_sec=max(float(raw.get("settle_sec", 0.35)), 0.0),
                target_pos=target_pos,
            )
        )

    idle_cfg = spec.get("idle", {}) or {}
    breathing_hz = float(idle_cfg.get("breathing_hz", 0.28))
    breathing_amp = float(idle_cfg.get("breathing_amp", 0.03))
    blink_rate_hz = float(idle_cfg.get("blink_rate_hz", 0.32))

    num_frames = max(int(round(duration * fps)) + 1, 2)
    times = np.linspace(0.0, duration, num_frames, dtype=np.float32)
    dt = float(times[1] - times[0])
    num_joints = len(CANONICAL_JOINT_NAMES)

    # Layer 0: continuous procedural idle (neutral baseline + breathing + micro-sway)
    neutral = POSE_LIBRARY["neutral"]
    base_euler = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    for jname, angles in neutral.items():
        base_euler[:, JOINT_INDEX[jname], :] = angles

    breath = np.sin(2.0 * math.pi * breathing_hz * times)
    sway = np.sin(2.0 * math.pi * 0.13 * times + 0.4)
    base_euler[:, JOINT_INDEX["chest"], 0] += breathing_amp * breath
    base_euler[:, JOINT_INDEX["spine"], 2] += 0.015 * sway
    base_euler[:, JOINT_INDEX["left_shoulder"], 1] += (0.5 * breathing_amp) * breath
    base_euler[:, JOINT_INDEX["right_shoulder"], 1] -= (0.5 * breathing_amp) * breath

    # Layer 1 (upper_body) & Layer 2 (head) additive deltas with anticipation/hold/settle
    upper_delta = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    head_delta = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    omega = np.full(num_frames, 11.0, dtype=np.float32)
    zeta = np.full(num_frames, 0.72, dtype=np.float32)
    gaze_yaw_arr = np.zeros(num_frames, dtype=np.float32)
    gaze_pitch_arr = np.zeros(num_frames, dtype=np.float32)
    desk_contact = np.zeros(num_frames, dtype=np.float32)

    ordered_cues = sorted(parsed_cues, key=lambda c: c.time)
    for cue in ordered_cues:
        pose_dict = POSE_LIBRARY[cue.pose]
        layer = POSE_CATALOG[cue.pose]["layer"]
        target_layer = head_delta if layer == "head" else upper_delta

        t0 = cue.time
        t_ant = t0 - cue.anticipation_sec
        t_hold_end = t0 + cue.hold_sec
        t_settle_end = t_hold_end + cue.settle_sec

        for fi, t_now in enumerate(times):
            t_f = float(t_now)
            w_env = 0.0
            if cue.anticipation_sec > 1e-5 and t_ant <= t_f < t0:
                u = (t_f - t_ant) / cue.anticipation_sec
                w_env = -0.18 * math.sin(math.pi * u)
            elif t0 <= t_f <= t_hold_end:
                w_env = 1.0
            elif cue.settle_sec > 1e-5 and t_hold_end < t_f <= t_settle_end:
                u = (t_f - t_hold_end) / cue.settle_sec
                w_env = 0.5 * (1.0 + math.cos(math.pi * u))

            if abs(w_env) > 1e-6:
                omega[fi] = cue.stiffness
                zeta[fi] = cue.damping_ratio
                for jname, angles in pose_dict.items():
                    jidx = JOINT_INDEX[jname]
                    ref = neutral.get(jname, (0.0, 0.0, 0.0))
                    delta = (angles[0] - ref[0], angles[1] - ref[1], angles[2] - ref[2])
                    target_layer[fi, jidx, 0] += w_env * delta[0]
                    target_layer[fi, jidx, 1] += w_env * delta[1]
                    target_layer[fi, jidx, 2] += w_env * delta[2]

            if t_f >= t0:
                gaze_yaw_arr[fi] = cue.gaze_yaw
                gaze_pitch_arr[fi] = cue.gaze_pitch
                if t_f <= t_hold_end:
                    desk_contact[fi] = max(desk_contact[fi], cue.desk_contact)

    # Compose idle + upper_body + head + vestibulo-ocular gaze coupling
    composed_euler = base_euler + upper_delta + head_delta
    composed_euler[:, JOINT_INDEX["neck"], 2] += 0.25 * gaze_yaw_arr
    composed_euler[:, JOINT_INDEX["head"], 2] += 0.45 * gaze_yaw_arr
    composed_euler[:, JOINT_INDEX["head"], 0] += 0.45 * gaze_pitch_arr
    composed_euler[:, JOINT_INDEX["left_eye"], 2] += 0.30 * gaze_yaw_arr
    composed_euler[:, JOINT_INDEX["right_eye"], 2] += 0.30 * gaze_yaw_arr
    composed_euler[:, JOINT_INDEX["left_eye"], 0] += 0.35 * gaze_pitch_arr
    composed_euler[:, JOINT_INDEX["right_eye"], 0] += 0.35 * gaze_pitch_arr

    # Convert composed Euler targets to quaternions and integrate with SO(3) quaternion spring
    joint_quats = np.zeros((num_frames, num_joints, 4), dtype=np.float32)
    joint_quats[:, :, 3] = 1.0
    for jidx in range(num_joints):
        e = composed_euler[:, jidx, :]
        if np.max(np.abs(e)) < 1e-6:
            continue
        tgt_q = np.stack(
            [quat_from_euler_xyz(float(e[fi, 0]), float(e[fi, 1]), float(e[fi, 2])) for fi in range(num_frames)],
            axis=0,
        )
        joint_quats[:, jidx, :] = _simulate_quat_spring(tgt_q, dt, omega, zeta)

    # Root pelvis subtle breathing shift
    root_pos = np.tile(CANONICAL_REST_POSITIONS[0], (num_frames, 1)).astype(np.float32)
    root_pos[:, 2] += 0.008 * breath

    # Deterministic stochastic blinks + speaking energy channel
    rng = np.random.default_rng(seed)
    blink = np.zeros(num_frames, dtype=np.float32)
    t_cursor = float(rng.uniform(0.6, 2.2))
    while t_cursor < duration - 0.15:
        for fi, t_f in enumerate(times):
            d = abs(float(t_f) - t_cursor)
            if d < 0.09:
                blink[fi] = max(blink[fi], float(math.cos(0.5 * math.pi * d / 0.09)))
        t_cursor += float(rng.uniform(1.8, max(2.2, 1.0 / max(blink_rate_hz, 0.05))))

    expressions = np.stack([blink, np.zeros(num_frames, dtype=np.float32)], axis=-1).astype(np.float32)
    contacts = np.stack(
        [
            np.ones(num_frames, dtype=np.float32),
            np.ones(num_frames, dtype=np.float32),
            desk_contact,
            desk_contact,
        ],
        axis=-1,
    ).astype(np.float32)

    return MotionClip(
        fps=float(fps),
        times=times,
        root_position=root_pos,
        joint_local_quat=joint_quats,
        expression_names=("blink", "speak_energy"),
        expressions=expressions,
        contact_names=("left_foot", "right_foot", "left_hand_desk", "right_hand_desk"),
        contacts=contacts,
        metadata={
            "source": "starforge_core.author_from_spec",
            "seed": int(seed),
            "num_cues": len(ordered_cues),
            "poses_used": sorted({c.pose for c in ordered_cues}),
        },
    )


def author_motion_clip(
    cues: list[BeatCue],
    duration: float = 10.0,
    fps: float = 24.0,
    seed: int = 0,
) -> MotionClip:
    """Backward-compatible wrapper delegating BeatCue lists to author_from_spec."""
    spec = {
        "duration": float(duration),
        "cues": [
            {
                "time": c.time,
                "pose": c.pose,
                "gaze_yaw": c.gaze_yaw,
                "gaze_pitch": c.gaze_pitch,
                "stiffness": c.stiffness,
                "damping_ratio": c.damping_ratio,
                "desk_contact": c.desk_contact,
                "hold_sec": c.hold_sec,
                "anticipation_sec": c.anticipation_sec,
                "settle_sec": c.settle_sec,
                "target_pos": list(c.target_pos) if c.target_pos is not None else None,
            }
            for c in cues
        ],
    }
    return author_from_spec(spec, fps=fps, seed=seed)
