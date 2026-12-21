# SPDX-License-Identifier: Apache-2.0
"""Prop asset manifest schema, provenance tracking, and binary PLY/GLB validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

PROP_SCHEMA_VERSION = "1.0.0"
TRELLIS_MODEL_ID = "microsoft/TRELLIS-image-large"
TRELLIS_MODEL_LICENSE = "MIT"


@dataclass(frozen=True)
class PropProvenance:
    """Rights and model lineage for a generated 3D prop."""

    source_image: str
    source_license: str
    source_credit: str
    generator_model: str = TRELLIS_MODEL_ID
    generator_license: str = TRELLIS_MODEL_LICENSE
    seed: int = 42


@dataclass
class PropAssetManifest:
    """Portable manifest describing a generated Gaussian Splat + PBR mesh prop."""

    prop_id: str
    provenance: PropProvenance
    gaussian_ply: str
    mesh_glb: str
    schema_version: str = PROP_SCHEMA_VERSION
    coordinate_frame: str = "Z-up, +Y front, metres"
    unity_conversion: str = "x_u=x, y_u=z, z_u=y (Y-up, +Z front, left-handed)"
    scale_meters: float = 0.45
    pivot: str = "bottom_center"
    splat_count: int = 0
    sha256: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PropAssetManifest:
        prov_raw = data.get("provenance")
        if not isinstance(prov_raw, dict):
            raise ValueError("Missing or invalid 'provenance' object in prop manifest")
        prov = PropProvenance(
            source_image=str(prov_raw["source_image"]),
            source_license=str(prov_raw["source_license"]),
            source_credit=str(prov_raw["source_credit"]),
            generator_model=str(prov_raw.get("generator_model", TRELLIS_MODEL_ID)),
            generator_license=str(prov_raw.get("generator_license", TRELLIS_MODEL_LICENSE)),
            seed=int(prov_raw.get("seed", 42)),
        )
        return cls(
            prop_id=str(data["prop_id"]),
            provenance=prov,
            gaussian_ply=str(data["gaussian_ply"]),
            mesh_glb=str(data["mesh_glb"]),
            schema_version=str(data.get("schema_version", PROP_SCHEMA_VERSION)),
            coordinate_frame=str(data.get("coordinate_frame", "Z-up, +Y front, metres")),
            unity_conversion=str(
                data.get("unity_conversion", "x_u=x, y_u=z, z_u=y (Y-up, +Z front, left-handed)")
            ),
            scale_meters=float(data.get("scale_meters", 0.45)),
            pivot=str(data.get("pivot", "bottom_center")),
            splat_count=int(data.get("splat_count", 0)),
            sha256=dict(data.get("sha256", {})),
            metadata=dict(data.get("metadata", {})),
        )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_ply_header(path: Path) -> dict[str, Any]:
    """Validate a PLY Gaussian Splat header and return vertex count + format."""
    if not path.is_file():
        raise FileNotFoundError(f"PLY file not found: {path}")
    raw = path.read_bytes()
    if not raw.startswith(b"ply\n") and not raw.startswith(b"ply\r\n"):
        raise ValueError(f"Invalid PLY magic header in {path}")
    end_marker = b"end_header\n"
    idx = raw.find(end_marker)
    if idx < 0:
        end_marker = b"end_header\r\n"
        idx = raw.find(end_marker)
    if idx < 0:
        raise ValueError(f"Missing end_header in PLY file {path}")
    header_text = raw[:idx].decode("ascii", errors="strict")
    fmt = None
    vertex_count = 0
    properties: list[str] = []
    for line in header_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) == 3 and parts[1] == "vertex":
            vertex_count = int(parts[2])
        elif parts[0] == "property" and len(parts) >= 3:
            properties.append(parts[-1])
    if fmt is None:
        raise ValueError(f"PLY header missing format declaration: {path}")
    if vertex_count <= 0:
        raise ValueError(f"PLY file has zero vertices: {path}")
    payload_bytes = len(raw) - (idx + len(end_marker))
    if payload_bytes <= 0:
        raise ValueError(f"PLY file has empty vertex payload: {path}")
    return {
        "format": fmt,
        "vertex_count": vertex_count,
        "properties": properties,
        "payload_bytes": payload_bytes,
    }


def validate_glb_header(path: Path) -> dict[str, Any]:
    """Validate a binary glTF 2.0 (.glb) header and JSON chunk."""
    if not path.is_file():
        raise FileNotFoundError(f"GLB file not found: {path}")
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file truncated (<20 bytes): {path}")
    magic, version, total_len, chunk_len, chunk_type = struct.unpack("<4sIIII", raw[:20])
    if magic != b"glTF":
        raise ValueError(f"Invalid GLB magic {magic!r} in {path}")
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version} in {path}")
    if total_len != len(raw):
        raise ValueError(f"GLB declared length {total_len} != actual {len(raw)} in {path}")
    if chunk_type != 0x4E4F534A:
        raise ValueError(f"First GLB chunk is not JSON in {path}")
    if 20 + chunk_len > len(raw):
        raise ValueError(f"GLB JSON chunk overflows file length in {path}")
    doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    if doc.get("asset", {}).get("version") != "2.0":
        raise ValueError(f"GLB JSON asset.version is not '2.0' in {path}")
    return {
        "version": version,
        "total_bytes": total_len,
        "meshes": len(doc.get("meshes", [])),
        "nodes": len(doc.get("nodes", [])),
    }


def _check_safe_relative(rel: str, root: Path) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe non-relative prop path: {rel!r}")
    resolved = (root / p).resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Prop path escapes bundle directory: {rel!r}") from exc
    return resolved


def save_prop_manifest(manifest: PropAssetManifest, bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    out_path = bundle_dir / "prop_manifest.json"
    out_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_path


def load_prop_manifest(bundle_dir: Path) -> PropAssetManifest:
    manifest_path = bundle_dir / "prop_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prop_manifest.json not found in {bundle_dir}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return PropAssetManifest.from_dict(data)


def validate_prop_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Validate prop_manifest.json, PLY splat, GLB mesh, and SHA-256 checksums."""
    manifest = load_prop_manifest(bundle_dir)
    if not manifest.prop_id.strip():
        raise ValueError("prop_id must be non-empty")
    if not manifest.provenance.source_license.strip():
        raise ValueError("provenance.source_license must be declared")
    if manifest.scale_meters <= 0.0:
        raise ValueError(f"scale_meters must be positive, got {manifest.scale_meters}")

    ply_path = _check_safe_relative(manifest.gaussian_ply, bundle_dir)
    glb_path = _check_safe_relative(manifest.mesh_glb, bundle_dir)
    ply_info = validate_ply_header(ply_path)
    glb_info = validate_glb_header(glb_path)

    for rel_key, expected_hash in manifest.sha256.items():
        target = _check_safe_relative(rel_key, bundle_dir)
        actual_hash = compute_sha256(target)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_key}: expected {expected_hash}, got {actual_hash}")

    return {
        "prop_id": manifest.prop_id,
        "ply": ply_info,
        "glb": glb_info,
        "license": manifest.provenance.source_license,
        "generator_license": manifest.provenance.generator_license,
    }
