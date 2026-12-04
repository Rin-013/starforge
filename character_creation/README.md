# Starforge Character Creation Lab

A zero-cost-first, modular model and wardrobe pipeline for original anime-style VRM characters. This directory is independent of the existing Apache-2.0 engine core. No third-party model binaries, shaders, private designs or paid research files are committed.

## Start here

**Local implementation agents: read [HANDOFF.md](HANDOFF.md) first.** It defines the pilot, budget, workstreams and acceptance gates.

- [catalog.json](catalog.json): 122 curated entries with source, license caveats, acquisition policy and purpose.
- [acquire.py](acquire.py): list/filter sources; explicitly fetch selected public Git projects or CC0 texture maps into an external local cache. Nothing is installed or executed automatically.
- [PIPELINE.md](PIPELINE.md): character construction, garment taxonomy, fitting, material and physics experiments, quality gates.

From repository root, with Python 3.10+ and Git installed:

```sh
python character_creation/acquire.py list
python character_creation/acquire.py list --category wardrobe
python character_creation/acquire.py fetch satin georgette
python character_creation/acquire.py fetch liltoon pbd univrm
```

Default destination: ~/.cache/starforge/character_creation (outside the public repository). Use --cache with an absolute path before the subcommand if desired. Git downloads record the resolved commit; texture downloads record SHA-256 and source URL. Manual entries print their official source and require a human license check. Inspect downloads before running any third-party tool. API calls: Powered by [Poly Haven](https://polyhaven.com/), [API terms](https://github.com/Poly-Haven/Public-API/blob/master/ToS.md).

## Expanded acquisition sweep

- GarmentCode (MIT): programmable sewing patterns and draping. Start with its code; dataset and body assets have separate terms.
- Open+Pattern (CC BY 4.0): vintage sewing patterns, with attribution.
- Mint: 59 advertised CC0 clothing/accessory GLBs; standalone meshes, not fitted garments.
- Broadside: advertises 1,754 CC0 VRMs; verify provenance per model before production.
- Backlace: Unity shader reference for fabric, stockings, SDF faces, eye parallax and hair.
- HairMesh: stylized locks from curves (Blender 5.1+); AMD TressFX: GPU strands.
- Museum collections: garment scans, corsets, boots and ornamental references; review per-object rights.

25 catalog entries support explicit automated acquisition. To list them, run the CLI or inspect the method field in catalog.json. The rest are source links requiring manual acquisition or review. No remote downloads have been executed here.

## Wardrobe and ornament shortlist (third sweep)

- [Quaternius fantasy outfits](https://quaternius.com/packs/modularcharacteroutfitsfantasy.html): free subset of a CC0 modular kit with 12 outfits and 62 parts in the full pack; use for modular construction, not as an AAA-detail target.
- [Khronos Corset](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Corset/README.md): official CC0 GLB, credited to UX3D; isolate garment from mannequin.
- [MyGen3D fashion collection](https://mygen3d.com/hs_collection.php?cat=fashion): museum garment scans; confirm original license and retopologize.
- [Ink/Stitch](https://inkstitch.org/) + [Blender Embroidery Importer](https://extensions.blender.org/add-ons/embroidery-importer/): original SVG motif to stitch curves to raised thread geometry. For gold ornaments, import original or cleared SVG, bevel/extrude curves, conform to surface, and retain separate metal material.
- [Elastic Clothing Fit](https://github.com/VRC-Staples/Elastic-Clothing-Fit) + [Robust Weight Transfer](https://github.com/sentfromspacevr/robust-weight-transfer): fit clothing and refine skinning without destroying the silhouette or dynamics groups. Review terms first.
- [Anime SDF Gen](https://github.com/xht8723/Anime-SDF-Gen): author face-shadow threshold textures from original art. [SDF Face Shadow Baker](https://github.com/ReefSnax/blender-sdf-face-shadow-baker): generate masks from original geometry.
- [CurioMesh](https://github.com/CurioCrafter/CurioMesh), [OpenRetopo](https://github.com/Guillermode20/OpenRetopo), [Instant Meshes](https://github.com/wjakob/instant-meshes): quad retopology candidates, especially useful for garment scans and footwear. Validate edge flow around joints.

New catalog entries carry a source_checked date indicating public source discovery, not an executed download or complete legal audit. Use `list --category ornament` and `list --category topology` for the new categories.

## Style conversion

See [STYLE_CONVERSION.md](STYLE_CONVERSION.md) for free local texture stylization, public geometry research, and a rig-preserving experiment plan. Verify checkpoint licenses before commercial use.

## First sprint (no purchases)

1. Install MPFB2 and its CC0 system pack separately in Blender 4.5; collect legal garments, shoes, hair and base meshes into the local library.
2. Try OpenSew for tailored corsets, panel skirts, sleeves and shorts. Verify tool compatibility against Blender 4.5 before switching versions. Cloth Lab examples may require Blender 5.2+.
3. Download CC0 satin and georgette textures, build material swatches and original reusable metal trim.
4. Study lilToon/Poiyomi as external Unity references, not as direct Blender substitutes. Use original meshes and texture maps; no extracted commercial game models.
5. Benchmark Newton cloth and contact deformation, then test on a single skirt/sleeve before full-body integration.

## License and clean-room policy

Catalog policies:
- asset: upstream indicates an open asset license; confirm actual file and provenance before production.
- external-tool: use separately under its own terms; do not assume code, weights, examples and outputs share a license.
- review: manual evaluation, no automated downloads or production use until approved.
- reference: public research link only, never auto-download or mirror.

The public repository remains Apache-2.0 for original Starforge code. Store all upstream downloads externally; preserve original license texts, notices, version and hashes. Free price is not permission to redistribute or use commercially. No gated sources, no game rips, no marketplace bulk scraping. CC BY requires credit; GPL tools may run separately, but GPL code must not be casually incorporated into Apache core. VRM metadata and underlying asset licenses both require review.

Sakura Rabbit: public project descriptions are useful for research; Patreon/FANBOX/Payhip source access is not established as free and redistribution is restricted. The linked FANBOX post was inaccessible in this research pass. Do not download gated files or copy their implementation into the public repo. Use public literature and independently documented implementations.

This catalog is a starting collection, not an exhaustive archive. Marketplace entries and local compatibility have not been tested. No third-party binaries are currently included.
