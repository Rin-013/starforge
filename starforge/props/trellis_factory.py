# SPDX-License-Identifier: Apache-2.0
"""Offline TRELLIS 3D Gaussian Splat + PBR Mesh prop generator.

Uses microsoft/TRELLIS-image-large (MIT License) stored locally under
`local-models/TRELLIS/` (git-ignored) to convert cleared reference photographs
into photorealistic 3D Gaussian Splats (.ply) and PBR meshes (.glb).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

from .manifest import (
    TRELLIS_MODEL_ID,
    TRELLIS_MODEL_LICENSE,
    PropAssetManifest,
    PropProvenance,
    compute_sha256,
    save_prop_manifest,
    validate_prop_bundle,
)


@dataclass(frozen=True)
class TrellisConfig:
    """Runtime configuration for local TRELLIS inference."""

    weights_dir: Path = Path("local-models") / "TRELLIS"
    model_id: str = TRELLIS_MODEL_ID
    seed: int = 42
    sparse_steps: int = 12
    slat_steps: int = 12
    texture_size: int = 1024
    simplify_ratio: float = 0.95
    device: str = "cuda:0"


def download_trellis_weights(
    weights_dir: Path = Path("local-models") / "TRELLIS",
    model_id: str = TRELLIS_MODEL_ID,
) -> Path:
    """Download microsoft/TRELLIS-image-large (MIT) locally into weights_dir."""
    from huggingface_hub import snapshot_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(weights_dir),
        local_dir_use_symlinks=False,
    )
    license_record = weights_dir / "LICENSE_RECORD.json"
    license_record.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "license": TRELLIS_MODEL_LICENSE,
                "commercial_use": True,
                "local_dir": str(weights_dir.as_posix()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return weights_dir


def generate_prop_from_image(
    image_path: Path,
    out_dir: Path,
    prop_id: str,
    source_license: str,
    source_credit: str,
    scale_meters: float = 0.45,
    config: TrellisConfig | None = None,
) -> PropAssetManifest:
    """Generate a .ply Gaussian Splat and .glb PBR mesh via local TRELLIS-image-large.

    Requires the local TRELLIS runtime (PyTorch CUDA + trellis package) and
    downloaded weights under `config.weights_dir`.
    """
    cfg = config or TrellisConfig()
    if not image_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {image_path}")
    if not cfg.weights_dir.exists():
        raise FileNotFoundError(
            f"TRELLIS weights not found at {cfg.weights_dir}. "
            "Run download_trellis_weights() first."
        )

    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGBA")

    pipeline = TrellisImageTo3DPipeline.from_pretrained(str(cfg.weights_dir))
    pipeline.to(cfg.device)
    outputs = pipeline.run(
        image,
        seed=cfg.seed,
        sparse_structure_sampler_params={"steps": cfg.sparse_steps, "cfg_strength": 7.5},
        slat_sampler_params={"steps": cfg.slat_steps, "cfg_strength": 3.0},
    )

    ply_name = f"{prop_id}.ply"
    glb_name = f"{prop_id}.glb"
    ply_path = out_dir / ply_name
    glb_path = out_dir / glb_name

    gaussian = outputs["gaussian"][0]
    gaussian.save_ply(str(ply_path))

    glb = postprocessing_utils.to_glb(
        gaussian,
        outputs["mesh"][0],
        simplify=cfg.simplify_ratio,
        texture_size=cfg.texture_size,
    )
    glb.export(str(glb_path))

    splat_count = int(getattr(gaussian, "_xyz", []).shape[0]) if hasattr(gaussian, "_xyz") else 0
    rel_image = image_path.as_posix()
    try:
        rel_image = image_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_image = image_path.name

    manifest = PropAssetManifest(
        prop_id=prop_id,
        provenance=PropProvenance(
            source_image=rel_image,
            source_license=source_license,
            source_credit=source_credit,
            generator_model=cfg.model_id,
            generator_license=TRELLIS_MODEL_LICENSE,
            seed=cfg.seed,
        ),
        gaussian_ply=ply_name,
        mesh_glb=glb_name,
        scale_meters=scale_meters,
        splat_count=splat_count,
        sha256={
            ply_name: compute_sha256(ply_path),
            glb_name: compute_sha256(glb_path),
        },
        metadata={
            "sparse_steps": cfg.sparse_steps,
            "slat_steps": cfg.slat_steps,
            "texture_size": cfg.texture_size,
        },
    )
    save_prop_manifest(manifest, out_dir)
    validate_prop_bundle(out_dir)
    return manifest


def _write_minimal_gaussian_ply(path: Path, points: list[tuple[float, float, float]]) -> None:
    """Write a valid binary_little_endian 3D Gaussian Splat PLY for testing."""
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(points)}",
            "property float x",
            "property float y",
            "property float z",
            "property float f_dc_0",
            "property float f_dc_1",
            "property float f_dc_2",
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header",
            "",
        ]
    ).encode("ascii")
    chunks = [header]
    for x, y, z in points:
        chunks.append(
            struct.pack(
                "<14f",
                x, y, z,
                0.65, 0.52, 0.25,  # warm metallic DC color
                2.2,               # logit opacity (~0.90)
                -3.5, -3.5, -3.5,  # log scale
                1.0, 0.0, 0.0, 0.0,  # identity quaternion
            )
        )
    path.write_bytes(b"".join(chunks))


def _write_minimal_glb(path: Path) -> None:
    """Write a minimal valid glTF 2.0 binary (.glb) container for testing."""
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "starforge.props"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "PropRoot", "mesh": 0}],
        "meshes": [{"name": "PropMesh", "primitives": []}],
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total_len = 20 + len(json_bytes)
    header = struct.pack("<4sIIII", b"glTF", 2, total_len, len(json_bytes), 0x4E4F534A)
    path.write_bytes(header + json_bytes)


def synthesize_test_prop(
    out_dir: Path,
    prop_id: str = "demo_prop",
    source_image: str = "synthetic/demo_prop.png",
    source_license: str = "CC0-1.0",
    source_credit: str = "Synthetic unit-test prop",
    scale_meters: float = 0.45,
) -> PropAssetManifest:
    """Generate a valid lightweight PLY + GLB + manifest bundle without GPU weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ply_name = f"{prop_id}.ply"
    glb_name = f"{prop_id}.glb"
    ply_path = out_dir / ply_name
    glb_path = out_dir / glb_name

    points = [
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.15),
        (-0.1, 0.0, 0.15),
        (0.0, 0.08, 0.30),
        (0.0, -0.08, 0.30),
        (0.0, 0.0, 0.45),
    ]
    _write_minimal_gaussian_ply(ply_path, points)
    _write_minimal_glb(glb_path)

    manifest = PropAssetManifest(
        prop_id=prop_id,
        provenance=PropProvenance(
            source_image=source_image,
            source_license=source_license,
            source_credit=source_credit,
            generator_model="synthetic-test",
            generator_license="Apache-2.0",
            seed=0,
        ),
        gaussian_ply=ply_name,
        mesh_glb=glb_name,
        scale_meters=scale_meters,
        splat_count=len(points),
        sha256={
            ply_name: compute_sha256(ply_path),
            glb_name: compute_sha256(glb_path),
        },
        metadata={"synthetic": True},
    )
    save_prop_manifest(manifest, out_dir)
    validate_prop_bundle(out_dir)
    return manifest
