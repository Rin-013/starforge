# SPDX-License-Identifier: Apache-2.0
"""Show-agnostic 3D prop & Gaussian Splat factory for Starforge Engine.

Converts cleared 2D reference photos into photorealistic 3D Gaussian Splats (.ply)
and PBR meshes (.glb) with strict provenance, license, and binary-header validation.
"""

from .manifest import (
    PROP_SCHEMA_VERSION,
    TRELLIS_MODEL_ID,
    TRELLIS_MODEL_LICENSE,
    PropAssetManifest,
    PropProvenance,
    load_prop_manifest,
    save_prop_manifest,
    validate_glb_header,
    validate_ply_header,
    validate_prop_bundle,
)
from .trellis_factory import (
    TrellisConfig,
    download_trellis_weights,
    generate_prop_from_image,
    synthesize_test_prop,
)

__all__ = [
    "PROP_SCHEMA_VERSION",
    "TRELLIS_MODEL_ID",
    "TRELLIS_MODEL_LICENSE",
    "PropAssetManifest",
    "PropProvenance",
    "TrellisConfig",
    "download_trellis_weights",
    "generate_prop_from_image",
    "load_prop_manifest",
    "save_prop_manifest",
    "synthesize_test_prop",
    "validate_glb_header",
    "validate_ply_header",
    "validate_prop_bundle",
]
