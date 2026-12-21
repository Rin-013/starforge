# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for `python -m starforge.props`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .trellis_factory import (
    TrellisConfig,
    download_trellis_weights,
    generate_prop_from_image,
    synthesize_test_prop,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Starforge 3D Prop / Gaussian Splat Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download microsoft/TRELLIS-image-large (MIT) weights locally")
    dl.add_argument("--weights-dir", type=Path, default=Path("local-models") / "TRELLIS")

    gen = sub.add_parser("generate", help="Generate .ply Gaussian Splat + .glb PBR mesh from a reference photo")
    gen.add_argument("--image", type=Path, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--id", required=True)
    gen.add_argument("--license", required=True)
    gen.add_argument("--credit", required=True)
    gen.add_argument("--scale-meters", type=float, default=0.45)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--weights-dir", type=Path, default=Path("local-models") / "TRELLIS")

    syn = sub.add_parser("synthesize-test", help="Write a lightweight valid PLY+GLB+manifest test bundle")
    syn.add_argument("--out", type=Path, required=True)
    syn.add_argument("--id", default="demo_prop")

    args = parser.parse_args(argv)
    if args.cmd == "download":
        path = download_trellis_weights(weights_dir=args.weights_dir)
        print(f"Downloaded TRELLIS weights to {path}")
        return 0
    if args.cmd == "generate":
        cfg = TrellisConfig(weights_dir=args.weights_dir, seed=args.seed)
        manifest = generate_prop_from_image(
            image_path=args.image,
            out_dir=args.out,
            prop_id=args.id,
            source_license=args.license,
            source_credit=args.credit,
            scale_meters=args.scale_meters,
            config=cfg,
        )
        print(f"Generated prop '{manifest.prop_id}' ({manifest.splat_count} splats) in {args.out}")
        return 0
    if args.cmd == "synthesize-test":
        manifest = synthesize_test_prop(out_dir=args.out, prop_id=args.id)
        print(f"Synthesized test prop '{manifest.prop_id}' in {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
