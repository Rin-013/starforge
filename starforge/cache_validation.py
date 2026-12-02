"""Strict, read-only NPZ + JSON ingestion for the private Starforge renderer.

No Newton or Blender imports. Paths must stay inside the supplied project root.
Unsupported conventions fail explicitly rather than rendering plausible wrong poses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _inside(path: Path, root: Path) -> Path:
    # Check each component before following any junction/symlink.
    path = Path(path.absolute())
    _require(path.is_relative_to(root), f"Path outside project: {path}")
    cursor = root
    for part in path.relative_to(root).parts:
        _require(part not in ("..", "."), "Relative traversal is unsupported")
        cursor = cursor / part
        _require(cursor.resolve().is_relative_to(root), f"External link: {cursor}")
    return path


def _names(value, label, *, nonempty=False):
    _require(isinstance(value, list), f"{label} must be a list")
    _require(all(isinstance(x, str) and x for x in value), f"Invalid {label}")
    _require(len(set(value)) == len(value), f"Duplicate {label}")
    _require(not nonempty or bool(value), f"Empty {label}")
    return value


def validate_motion_cache(manifest: dict, arrays: dict) -> None:
    """Validate the supported v1 contract; never mutate caller data."""
    _require(manifest.get("schema_version") == "1.0.0", "Unsupported schema_version")
    _require(manifest.get("quat_order") == "xyzw", "Expected xyzw quaternions")
    _require(manifest.get("rotation_semantics") == "rest_relative_local", "Expected rest_relative_local")
    _require(manifest.get("units") == {"time": "seconds", "length": "meters"}, "Unsupported units")
    _require(manifest.get("coordinate_frame") == {
        "handedness": "right", "up": "+Z", "front": "+Y", "right": "+X"
    }, "Unsupported coordinate_frame")
    fps = manifest.get("fps")
    _require(isinstance(fps, (int, float)) and not isinstance(fps, bool)
             and np.isfinite(fps) and fps > 0, "Invalid fps")
    n = manifest.get("num_frames")
    _require(type(n) is int and n > 0, "Invalid num_frames")
    joints = _names(manifest.get("joint_names"), "joint_names", nonempty=True)
    j = len(joints)
    shapes = {"times": (n,), "root_position": (n, 3),
              "joint_local_quat": (n, j, 4), "parent_indices": (j,),
              "rest_positions": (j, 3), "rest_quats": (j, 4)}
    for name, shape in shapes.items():
        _require(name in arrays, f"Missing array: {name}")
        a = np.asarray(arrays[name])
        _require(a.shape == shape, f"Invalid shape for {name}: {a.shape}, expected {shape}")
        _require(a.dtype.kind in "fiu", f"Non-numeric array: {name}")
        _require(np.isfinite(a).all(), f"Non-finite {name}")
    parents = arrays["parent_indices"]
    _require(parents.dtype.kind in "iu", "parent_indices must be integers")
    _require(parents[0] == -1 and all(0 <= int(parents[i]) < i for i in range(1, j)),
             "Hierarchy requires one root and parents before children")
    _require(manifest.get("parent_indices") == parents.tolist(), "Manifest/NPZ hierarchy mismatch")
    for name in ("joint_local_quat", "rest_quats"):
        _require(np.allclose(np.linalg.norm(arrays[name], axis=-1), 1, atol=1e-3, rtol=0),
                 f"Non-unit {name}")
    times = arrays["times"]
    _require(abs(float(times[0])) <= 1e-5, "Timeline must start at zero")
    _require(np.allclose(times, np.arange(n) / fps, atol=1e-5, rtol=1e-6),
             "Timestamps do not match frame rate")
    duration = manifest.get("duration_seconds")
    _require(isinstance(duration, (int, float)) and np.isfinite(duration)
             and abs(duration - float(times[-1])) <= 1e-4, "Duration mismatch")
    mapping = manifest.get("vrm_bone_map")
    _require(isinstance(mapping, dict) and all(k in joints and isinstance(v, str) and v
             for k, v in mapping.items()), "Invalid vrm_bone_map")
    _require(len(set(mapping.values())) == len(mapping), "Duplicate VRM bone targets")
    for array_name, names_key in (("expressions", "expression_names"), ("contacts", "contact_names")):
        names = _names(manifest.get(names_key, []), names_key)
        if array_name not in arrays:
            _require(not names, f"Missing {array_name} for named channels")
            continue
        a = arrays[array_name]
        _require(a.shape == (n, len(names)), f"Invalid {array_name} shape")
        _require(a.dtype.kind in "fiu" and np.isfinite(a).all(), f"Invalid {array_name} values")
        _require(((a >= 0) & (a <= 1)).all(), f"{array_name} outside [0, 1]")


def load_motion_cache(cache_dir: str | Path, *, project_root: str | Path = ROOT):
    """Return (manifest, detached arrays), closing the NPZ handle before returning."""
    root = Path(project_root).absolute()
    directory = Path(cache_dir)
    if not directory.is_absolute():
        directory = root / directory
    directory = _inside(directory, root)
    manifest_path = _inside(directory / "motion_manifest.json", root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(isinstance(manifest, dict), "Manifest must be an object")
    filename = manifest.get("npz_file")
    _require(isinstance(filename, str) and bool(filename)
             and "/" not in filename and "\\" not in filename and ":" not in filename
             and filename not in (".", ".."), "npz_file must be a local filename")
    npz_path = _inside(directory / filename, root)
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    validate_motion_cache(manifest, arrays)
    return manifest, arrays
