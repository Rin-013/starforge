# SPDX-License-Identifier: Apache-2.0
"""Unit tests for starforge.props (show-agnostic 3D/Gaussian Splat prop factory)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from starforge.props import (
    TRELLIS_MODEL_ID,
    TRELLIS_MODEL_LICENSE,
    TrellisConfig,
    generate_prop_from_image,
    load_prop_manifest,
    synthesize_test_prop,
    validate_glb_header,
    validate_ply_header,
    validate_prop_bundle,
)


class TestStarforgeProps(unittest.TestCase):
    def test_synthesize_and_validate_prop_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "vintage_prop"
            manifest = synthesize_test_prop(
                out_dir=bundle,
                prop_id="vintage_prop",
                source_image="cleared/vintage_prop.jpg",
                source_license="Public Domain",
                source_credit="Archival Catalog 1914",
                scale_meters=0.42,
            )
            self.assertEqual(manifest.prop_id, "vintage_prop")
            self.assertEqual(manifest.splat_count, 6)

            reloaded = load_prop_manifest(bundle)
            self.assertEqual(reloaded.provenance.source_license, "Public Domain")
            self.assertAlmostEqual(reloaded.scale_meters, 0.42)

            report = validate_prop_bundle(bundle)
            self.assertEqual(report["ply"]["format"], "binary_little_endian")
            self.assertEqual(report["ply"]["vertex_count"], 6)
            self.assertIn("f_dc_0", report["ply"]["properties"])
            self.assertEqual(report["glb"]["version"], 2)
            self.assertEqual(report["glb"]["meshes"], 1)

    def test_detects_corrupt_checksum_and_bad_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tampered"
            synthesize_test_prop(out_dir=bundle, prop_id="tampered")
            ply_path = bundle / "tampered.ply"
            ply_path.write_bytes(ply_path.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                validate_prop_bundle(bundle)

            bad_ply = Path(tmp) / "bad.ply"
            bad_ply.write_bytes(b"NOT_A_PLY")
            with self.assertRaises(ValueError):
                validate_ply_header(bad_ply)

            bad_glb = Path(tmp) / "bad.glb"
            bad_glb.write_bytes(b"NOPE" + b"\x00" * 24)
            with self.assertRaises(ValueError):
                validate_glb_header(bad_glb)

    def test_rejects_path_traversal_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "escape"
            synthesize_test_prop(out_dir=bundle, prop_id="escape")
            mpath = bundle / "prop_manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["gaussian_ply"] = "../outside.ply"
            mpath.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_prop_bundle(bundle)

    def test_missing_weights_raises_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "ref.png"
            img.write_bytes(b"fake")
            cfg = TrellisConfig(weights_dir=Path(tmp) / "missing_weights")
            self.assertEqual(cfg.model_id, TRELLIS_MODEL_ID)
            self.assertEqual(TRELLIS_MODEL_LICENSE, "MIT")
            with self.assertRaises(FileNotFoundError):
                generate_prop_from_image(
                    image_path=img,
                    out_dir=Path(tmp) / "out",
                    prop_id="test_prop",
                    source_license="CC0-1.0",
                    source_credit="Test",
                    config=cfg,
                )


if __name__ == "__main__":
    unittest.main()
