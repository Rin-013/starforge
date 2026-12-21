# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Canonical embodiment-agnostic skeleton schema and NPZ+JSON motion cache I/O.

Designed for bidirectional transfer between Newton articulated robots (URDF/MJCF/procedural)
and VTuber avatars (VRM 0.x / 1.0 in Blender or real-time engines).

Conventions (explicitly serialized in motion_manifest.json):
- Units: seconds, meters
- Coordinate frame: right-handed, +Z up, +Y front (+X right)
- Quaternions: xyzw order, unit-normalized, rest-relative local joint rotations
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1.0.0"

# 21-joint canonical humanoid hierarchy (parent index -1 for root)
# Rest positions are in meters, right-handed Z-up / +Y front, standing upright.
CANONICAL_JOINT_SPECS: tuple[tuple[str, int, tuple[float, float, float], str], ...] = (
    ("hips", -1, (0.00, 0.00, 0.92), "hips"),
    ("spine", 0, (0.00, 0.00, 0.12), "spine"),
    ("chest", 1, (0.00, 0.00, 0.16), "chest"),
    ("neck", 2, (0.00, 0.00, 0.18), "neck"),
    ("head", 3, (0.00, 0.00, 0.10), "head"),
    ("left_eye", 4, (-0.032, 0.08, 0.06), "leftEye"),
    ("right_eye", 4, (0.032, 0.08, 0.06), "rightEye"),
    ("left_shoulder", 2, (-0.08, 0.00, 0.14), "leftShoulder"),
    ("left_upper_arm", 7, (-0.10, 0.00, 0.00), "leftUpperArm"),
    ("left_lower_arm", 8, (0.00, 0.00, -0.27), "leftLowerArm"),
    ("left_hand", 9, (0.00, 0.00, -0.25), "leftHand"),
    ("right_shoulder", 2, (0.08, 0.00, 0.14), "rightShoulder"),
    ("right_upper_arm", 11, (0.10, 0.00, 0.00), "rightUpperArm"),
    ("right_lower_arm", 12, (0.00, 0.00, -0.27), "rightLowerArm"),
    ("right_hand", 13, (0.00, 0.00, -0.25), "rightHand"),
    ("left_upper_leg", 0, (-0.10, 0.00, -0.05), "leftUpperLeg"),
    ("left_lower_leg", 15, (0.00, 0.00, -0.42), "leftLowerLeg"),
    ("left_foot", 16, (0.00, 0.00, -0.40), "leftFoot"),
    ("right_upper_leg", 0, (0.10, 0.00, -0.05), "rightUpperLeg"),
    ("right_lower_leg", 18, (0.00, 0.00, -0.42), "rightLowerLeg"),
    ("right_foot", 19, (0.00, 0.00, -0.40), "rightFoot"),
)

CANONICAL_JOINT_NAMES: tuple[str, ...] = tuple(spec[0] for spec in CANONICAL_JOINT_SPECS)
CANONICAL_PARENT_INDICES: np.ndarray = np.array([spec[1] for spec in CANONICAL_JOINT_SPECS], dtype=np.int32)
CANONICAL_REST_POSITIONS: np.ndarray = np.array([spec[2] for spec in CANONICAL_JOINT_SPECS], dtype=np.float32)
CANONICAL_REST_QUATS: np.ndarray = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(CANONICAL_JOINT_SPECS), 1))
VRM_BONE_MAP: dict[str, str] = {spec[0]: spec[3] for spec in CANONICAL_JOINT_SPECS}
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINT_NAMES)}


# ---------------------------------------------------------------------------
# Pure-NumPy quaternion helpers (xyzw order, matching NVIDIA Warp / Newton)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize xyzw quaternion(s) along the last axis."""
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-8, norm, 1.0)
    out = q / safe
    # Replace degenerate zero quaternions with identity [0, 0, 0, 1]
    deg = (norm <= 1e-8).squeeze(-1)
    if np.any(deg):
        out = out.copy()
        out[deg] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions a * b."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    ).astype(np.float32)


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Inverse of unit xyzw quaternion(s)."""
    q = np.asarray(q, dtype=np.float32)
    return np.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], axis=-1)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float | np.ndarray) -> np.ndarray:
    """Construct xyzw quaternion from axis vector and angle in radians."""
    axis = np.asarray(axis, dtype=np.float32)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
    half = 0.5 * np.asarray(angle_rad, dtype=np.float32)
    s = np.sin(half)
    c = np.cos(half)
    if np.ndim(half) == 0:
        return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float32)
    return np.stack([axis[0] * s, axis[1] * s, axis[2] * s, c], axis=-1).astype(np.float32)


def quat_from_euler_xyz(rx: float | np.ndarray, ry: float | np.ndarray, rz: float | np.ndarray) -> np.ndarray:
    """Intrinsic/extrinsic XYZ Euler angles (radians) -> xyzw quaternion (Rz * Ry * Rx)."""
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), rx)
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), ry)
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), rz)
    return quat_normalize(quat_mul(qz, quat_mul(qy, qx)))


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) v by unit xyzw quaternion(s) q."""
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def forward_kinematics_canonical(
    root_position: np.ndarray,
    joint_local_quat: np.ndarray,
    parent_indices: np.ndarray = CANONICAL_PARENT_INDICES,
    rest_positions: np.ndarray = CANONICAL_REST_POSITIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space joint positions [N, J, 3] and orientations [N, J, 4] (xyzw)."""
    n_frames, n_joints, _ = joint_local_quat.shape
    world_pos = np.zeros((n_frames, n_joints, 3), dtype=np.float32)
    world_rot = np.zeros((n_frames, n_joints, 4), dtype=np.float32)
    for j in range(n_joints):
        p = int(parent_indices[j])
        if p < 0:
            world_pos[:, j] = root_position
            world_rot[:, j] = quat_normalize(joint_local_quat[:, j])
        else:
            offset = np.broadcast_to(rest_positions[j], (n_frames, 3))
            world_pos[:, j] = world_pos[:, p] + quat_rotate_vec(world_rot[:, p], offset)
            world_rot[:, j] = quat_normalize(quat_mul(world_rot[:, p], joint_local_quat[:, j]))
    return world_pos, world_rot


@dataclass
class MotionClip:
    """Embodiment-agnostic motion clip adhering to the NPZ+JSON renderer interface."""

    fps: float
    times: np.ndarray  # [N] float32 seconds
    root_position: np.ndarray  # [N, 3] float32 meters
    joint_local_quat: np.ndarray  # [N, J, 4] float32 xyzw rest-relative local
    joint_names: tuple[str, ...] = CANONICAL_JOINT_NAMES
    parent_indices: np.ndarray = field(default_factory=lambda: CANONICAL_PARENT_INDICES.copy())
    rest_positions: np.ndarray = field(default_factory=lambda: CANONICAL_REST_POSITIONS.copy())
    rest_quats: np.ndarray = field(default_factory=lambda: CANONICAL_REST_QUATS.copy())
    expressions: np.ndarray | None = None  # [N, E] float32 in [0, 1]
    expression_names: tuple[str, ...] = ()
    contacts: np.ndarray | None = None  # [N, C] float32 in [0, 1]
    contact_names: tuple[str, ...] = ()
    source_embodiment: str = "canonical_procedural"
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.times)
        j = len(self.joint_names)
        assert n > 0, "MotionClip must have at least 1 frame"
        assert self.root_position.shape == (n, 3), f"Expected root_position ({n}, 3), got {self.root_position.shape}"
        assert self.joint_local_quat.shape == (n, j, 4), f"Expected joint_local_quat ({n}, {j}, 4), got {self.joint_local_quat.shape}"
        assert self.parent_indices.shape == (j,), "parent_indices length mismatch"
        assert self.rest_positions.shape == (j, 3), "rest_positions shape mismatch"
        assert self.rest_quats.shape == (j, 4), "rest_quats shape mismatch"
        assert np.all(np.isfinite(self.times)), "Non-finite times"
        assert np.all(np.isfinite(self.root_position)), "Non-finite root_position"
        assert np.all(np.isfinite(self.joint_local_quat)), "Non-finite joint_local_quat"
        norms = np.linalg.norm(self.joint_local_quat, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-3), f"Quaternions not unit-normalized (min={norms.min()}, max={norms.max()})"
        if self.expressions is not None:
            assert self.expressions.shape == (n, len(self.expression_names)), "expressions shape mismatch"
        if self.contacts is not None:
            assert self.contacts.shape == (n, len(self.contact_names)), "contacts shape mismatch"


def save_motion_cache(clip: MotionClip, out_dir: str | Path) -> tuple[Path, Path]:
    """Serialize MotionClip to motion_cache.npz + motion_manifest.json."""
    clip.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "motion_cache.npz"
    manifest_path = out / "motion_manifest.json"

    arrays: dict[str, np.ndarray] = {
        "times": clip.times.astype(np.float32),
        "root_position": clip.root_position.astype(np.float32),
        "joint_local_quat": quat_normalize(clip.joint_local_quat).astype(np.float32),
        "parent_indices": clip.parent_indices.astype(np.int32),
        "rest_positions": clip.rest_positions.astype(np.float32),
        "rest_quats": clip.rest_quats.astype(np.float32),
    }
    if clip.expressions is not None:
        arrays["expressions"] = clip.expressions.astype(np.float32)
    if clip.contacts is not None:
        arrays["contacts"] = clip.contacts.astype(np.float32)
    np.savez_compressed(npz_path, **arrays)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "fps": float(clip.fps),
        "num_frames": int(len(clip.times)),
        "duration_seconds": float(clip.times[-1] - clip.times[0]) if len(clip.times) > 1 else 0.0,
        "units": {"time": "seconds", "length": "meters"},
        "coordinate_frame": {"handedness": "right", "up": "+Z", "front": "+Y", "right": "+X"},
        "quat_order": "xyzw",
        "rotation_semantics": "rest_relative_local",
        "source_embodiment": clip.source_embodiment,
        "npz_file": npz_path.name,
        "joint_names": list(clip.joint_names),
        "parent_indices": [int(x) for x in clip.parent_indices],
        "vrm_bone_map": {name: VRM_BONE_MAP[name] for name in clip.joint_names if name in VRM_BONE_MAP},
        "expression_names": list(clip.expression_names),
        "contact_names": list(clip.contact_names),
        "metadata": clip.metadata,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return npz_path, manifest_path


def load_motion_cache(in_dir: str | Path) -> MotionClip:
    """Load and validate MotionClip from a directory containing motion_manifest.json + motion_cache.npz."""
    in_path = Path(in_dir)
    manifest = json.loads((in_path / "motion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["quat_order"] == "xyzw", f"Unsupported quat_order: {manifest['quat_order']}"
    assert manifest["rotation_semantics"] == "rest_relative_local", "Unexpected rotation_semantics"
    data = np.load(in_path / manifest["npz_file"])
    clip = MotionClip(
        fps=float(manifest["fps"]),
        times=data["times"],
        root_position=data["root_position"],
        joint_local_quat=data["joint_local_quat"],
        joint_names=tuple(manifest["joint_names"]),
        parent_indices=data["parent_indices"],
        rest_positions=data["rest_positions"],
        rest_quats=data["rest_quats"],
        expressions=data["expressions"] if "expressions" in data else None,
        expression_names=tuple(manifest.get("expression_names", ())),
        contacts=data["contacts"] if "contacts" in data else None,
        contact_names=tuple(manifest.get("contact_names", ())),
        source_embodiment=str(manifest.get("source_embodiment", "unknown")),
        metadata=dict(manifest.get("metadata", {})),
    )
    clip.validate()
    return clip
