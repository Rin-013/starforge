# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Clean-room artist-driven sparse-keyframe motion authoring.

Inspired by Disney Research's artist-driven motion rig concepts: artists specify
sparse semantic beat cues (gestures, gaze targets, energy), and second-order
spring-damper dynamics synthesize smooth anticipation, overshoot, follow-through,
breathing, and vestibulo-ocular eye/head coupling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import (
    CANONICAL_JOINT_NAMES,
    CANONICAL_REST_POSITIONS,
    JOINT_INDEX,
    MotionClip,
    quat_from_euler_xyz,
)

# Reusable semantic upper-body pose library: joint_name -> (rx, ry, rz) radians
# Coordinate frame: +X right, +Y front, +Z up.
POSE_LIBRARY: dict[str, dict[str, tuple[float, float, float]]] = {
    "neutral": {
        "spine": (0.02, 0.0, 0.0),
        "chest": (0.02, 0.0, 0.0),
        "left_upper_arm": (0.10, 0.16, 0.05),
        "left_lower_arm": (0.28, 0.0, 0.0),
        "right_upper_arm": (0.10, -0.16, -0.05),
        "right_lower_arm": (0.28, 0.0, 0.0),
    },
    "lean_in": {
        "spine": (0.16, 0.0, 0.0),
        "chest": (0.12, 0.0, 0.0),
        "neck": (-0.08, 0.0, 0.0),
        "head": (-0.06, 0.0, 0.0),
        "left_upper_arm": (0.45, 0.14, 0.10),
        "left_lower_arm": (0.75, 0.0, 0.0),
        "right_upper_arm": (0.45, -0.14, -0.10),
        "right_lower_arm": (0.75, 0.0, 0.0),
    },
    "point_right": {
        "spine": (0.06, 0.0, -0.10),
        "chest": (0.05, 0.0, -0.14),
        "head": (0.0, 0.0, -0.12),
        "right_shoulder": (0.0, 0.0, -0.10),
        "right_upper_arm": (1.25, -0.18, -0.18),
        "right_lower_arm": (0.18, 0.0, 0.0),
        "right_hand": (0.0, 0.0, 0.0),
        "left_upper_arm": (0.18, 0.22, 0.08),
        "left_lower_arm": (0.45, 0.0, 0.0),
    },
    "slam_desk": {
        "spine": (0.24, 0.0, 0.0),
        "chest": (0.18, 0.0, 0.0),
        "head": (-0.12, 0.0, 0.0),
        "left_upper_arm": (0.85, 0.12, 0.12),
        "left_lower_arm": (0.55, 0.0, 0.0),
        "right_upper_arm": (0.85, -0.12, -0.12),
        "right_lower_arm": (0.55, 0.0, 0.0),
    },
    "arms_up": {
        "spine": (-0.06, 0.0, 0.0),
        "chest": (-0.08, 0.0, 0.0),
        "head": (-0.10, 0.0, 0.0),
        "left_shoulder": (0.0, 0.15, 0.0),
        "left_upper_arm": (1.85, 0.45, 0.25),
        "left_lower_arm": (0.40, 0.0, 0.0),
        "right_shoulder": (0.0, -0.15, 0.0),
        "right_upper_arm": (1.85, -0.45, -0.25),
        "right_lower_arm": (0.40, 0.0, 0.0),
    },
    "shrug": {
        "spine": (0.04, 0.0, 0.0),
        "head": (0.05, 0.14, 0.05),
        "left_shoulder": (0.0, 0.20, 0.0),
        "left_upper_arm": (0.45, 0.42, 0.20),
        "left_lower_arm": (1.15, 0.0, -0.25),
        "right_shoulder": (0.0, -0.20, 0.0),
        "right_upper_arm": (0.45, -0.42, -0.20),
        "right_lower_arm": (1.15, 0.0, 0.25),
    },
}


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


def _simulate_spring_series(
    targets: np.ndarray,
    dt: float,
    omega: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Integrate a semi-implicit second-order spring-damper over target array [N, D]."""
    n, d = targets.shape
    pos = np.zeros((n, d), dtype=np.float32)
    vel = np.zeros((n, d), dtype=np.float32)
    pos[0] = targets[0]
    substeps = 4
    sub_dt = dt / substeps
    for i in range(1, n):
        p = pos[i - 1].copy()
        v = vel[i - 1].copy()
        tgt = targets[i]
        w = float(omega[i])
        z = float(zeta[i])
        for _ in range(substeps):
            acc = (w * w) * (tgt - p) - (2.0 * z * w) * v
            v = v + acc * sub_dt
            p = p + v * sub_dt
        pos[i] = p
        vel[i] = v
    return pos


def author_motion_clip(
    cues: list[BeatCue],
    duration: float = 10.0,
    fps: float = 24.0,
    seed: int = 42,
) -> MotionClip:
    """Synthesize a smooth, biological MotionClip from sparse artist BeatCues."""
    assert len(cues) > 0, "Provide at least one BeatCue"
    cues_sorted = sorted(cues, key=lambda c: c.time)
    n_frames = int(round(duration * fps)) + 1
    times = np.linspace(0.0, duration, n_frames, dtype=np.float32)
    dt = 1.0 / fps
    n_joints = len(CANONICAL_JOINT_NAMES)

    # Target Euler angles [N, J, 3]
    target_euler = np.zeros((n_frames, n_joints, 3), dtype=np.float32)
    omega = np.full(n_frames, 11.0, dtype=np.float32)
    zeta = np.full(n_frames, 0.72, dtype=np.float32)
    gaze_yaw_tgt = np.zeros(n_frames, dtype=np.float32)
    gaze_pitch_tgt = np.zeros(n_frames, dtype=np.float32)
    desk_contact = np.zeros(n_frames, dtype=np.float32)

    for i, t in enumerate(times):
        active = cues_sorted[0]
        for cue in cues_sorted:
            if t >= cue.time:
                active = cue
            else:
                break
        pose_map = POSE_LIBRARY[active.pose]
        for jname, euler in pose_map.items():
            target_euler[i, JOINT_INDEX[jname]] = euler
        omega[i] = active.stiffness
        zeta[i] = active.damping_ratio
        gaze_yaw_tgt[i] = active.gaze_yaw
        gaze_pitch_tgt[i] = active.gaze_pitch
        desk_contact[i] = active.desk_contact

    # Spring-damper integration for natural overshoot & follow-through
    flat_euler = _simulate_spring_series(target_euler.reshape(n_frames, -1), dt, omega, zeta)
    euler = flat_euler.reshape(n_frames, n_joints, 3)

    # Biological micro-breathing on chest & spine
    breath = np.sin(2.0 * np.pi * 0.27 * times).astype(np.float32)
    euler[:, JOINT_INDEX["chest"], 0] += 0.025 * breath
    euler[:, JOINT_INDEX["spine"], 1] += 0.012 * np.sin(2.0 * np.pi * 0.16 * times)

    # Vestibulo-ocular coupling: eyes snap fast (omega=28), head follows slower (omega=8)
    eye_yaw = _simulate_spring_series(gaze_yaw_tgt[:, None], dt, np.full(n_frames, 28.0), np.full(n_frames, 0.95))[:, 0]
    eye_pitch = _simulate_spring_series(gaze_pitch_tgt[:, None], dt, np.full(n_frames, 28.0), np.full(n_frames, 0.95))[:, 0]
    head_yaw = _simulate_spring_series(gaze_yaw_tgt[:, None] * 0.72, dt, np.full(n_frames, 8.0), np.full(n_frames, 0.80))[:, 0]
    head_pitch = _simulate_spring_series(gaze_pitch_tgt[:, None] * 0.68, dt, np.full(n_frames, 8.0), np.full(n_frames, 0.80))[:, 0]

    euler[:, JOINT_INDEX["head"], 2] += head_yaw
    euler[:, JOINT_INDEX["head"], 0] += head_pitch
    # Residual eye rotation relative to head
    for eye_name in ("left_eye", "right_eye"):
        euler[:, JOINT_INDEX[eye_name], 2] += np.clip(eye_yaw - head_yaw, -0.35, 0.35)
        euler[:, JOINT_INDEX[eye_name], 0] += np.clip(eye_pitch - head_pitch, -0.25, 0.25)

    # Convert Euler angles to unit xyzw local quaternions
    quats = quat_from_euler_xyz(euler[..., 0], euler[..., 1], euler[..., 2])

    # Root trajectory: subtle vertical breathing & lateral weight shift
    root_pos = np.broadcast_to(CANONICAL_REST_POSITIONS[0], (n_frames, 3)).copy()
    root_pos[:, 0] += 0.015 * np.sin(2.0 * np.pi * 0.20 * times)
    root_pos[:, 2] += 0.008 * breath

    # Expressions: procedural blink pulses + vowel/energy envelopes (deterministic)
    rng = np.random.default_rng(seed)
    blink = np.zeros(n_frames, dtype=np.float32)
    t_blink = 1.1
    while t_blink < duration - 0.3:
        mask = np.abs(times - t_blink) < 0.09
        blink[mask] = np.maximum(blink[mask], np.cos((times[mask] - t_blink) / 0.09 * (0.5 * np.pi)))
        t_blink += float(rng.uniform(2.4, 4.2))
    # Subtle animated mouth-open / joy demo channels
    mouth_a = np.clip(0.35 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.2 * times) * np.sin(2.0 * np.pi * 0.35 * times)), 0.0, 1.0).astype(np.float32)
    expressions = np.stack([blink, mouth_a], axis=-1).astype(np.float32)

    contacts = np.stack(
        [
            np.ones(n_frames, dtype=np.float32),  # left_foot_planted
            np.ones(n_frames, dtype=np.float32),  # right_foot_planted
            desk_contact,
        ],
        axis=-1,
    )

    return MotionClip(
        fps=fps,
        times=times,
        root_position=root_pos,
        joint_local_quat=quats,
        expressions=expressions,
        expression_names=("blink", "a"),
        contacts=contacts,
        contact_names=("left_foot_planted", "right_foot_planted", "desk_impact"),
        source_embodiment="artist_motion_rig_v1",
        metadata={"authoring_cues": len(cues_sorted), "seed": seed},
    )
