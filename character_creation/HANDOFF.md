# Local agent handoff — character creation

## Mission
Improve the existing Daybreak, Eclipse and Cloud models to high-end anime game character quality, with original geometry and a reusable wardrobe pipeline. The WuWa visual benchmark is a quality reference, not a source of assets. This is a local implementation sprint, not a request to collect more links.

Budget: $0 in new purchases, no paid APIs, no new foundation-model training, no gated downloads. Use existing local assets first. Ask the owner before spending money or making any irreversible change.

## Phase 0 — baseline and safety
- Read root README, this directory's README, PIPELINE.md, STYLE_CONVERSION.md and catalog.json. Inventory actual private character source files and current Blender/export scripts. Do not infer paths or reconstruct missing files.
- Create a separate local worktree/branch and preserve original .blend/VRM/GLB files. Never overwrite original meshes, weights, or expression shape keys. Keep private files and third-party sources outside the public repo; do not commit downloads, screenshots of private work, credentials or model weights.
- Record installed Blender version, GPU/driver/CUDA/Python versions, current exporter, and available disk. Expected target: RTX 5080 and RTX 5060 Ti, each 16 GB; confirm locally. VRAM is not pooled automatically. Keep experimental dependencies isolated; do not change the production environment.
- Render consistent front, side, rear, three-quarter, face and garment close-ups for the baseline. Save camera, light, pose and color management settings for repeatable comparison.

## Workstreams (parallel where independent)
| Stream | First deliverable | Candidate resources |
|---|---|---|
| A — acquisition and licensing | Local manifest of 5–10 legally usable pieces; inspect actual topology | Quaternius fantasy, Khronos Corset, MPFB2, Mint; catalog wardrobe category |
| B — garment construction | Daybreak corset, layered skirt and sleeves, with real seam/panel geometry | GarmentCode, OpenSew, existing Blender modifiers |
| C — ornaments and materials | Raised gold trim, clasp, satin bow, leather boot swatch | CC0 satin/georgette/velvet, original SVG curves, Ink/Stitch |
| D — fitting and rigging | Fit and weight one new garment without changing body or facial rig | Elastic Clothing Fit, Robust Weight Transfer, Blender Data Transfer |
| E — style conversion | Baseline vs. texture-only stylized sample, on same original mesh | StableGen or Texturizer; then Paint3D if suitable |
| F — shaders and physics | Standalone stress/wrinkle or anisotropic fabric test | Newton, PBD, lilToon/Backlace references; original implementation |

Do not spawn dozens of agents on overlapping file edits. Give each stream an isolated branch or output directory and integrate only reviewed deliverables. A/B/C/D are on the critical path; E/F run as bounded experiments and cannot block the first improved outfit.

## Acquisition
From the repo root:
```sh
python character_creation/acquire.py list --category wardrobe
python character_creation/acquire.py list --category stylization
python character_creation/acquire.py fetch satin georgette velvet garmentcode
```
Run list and a small fetch first. No remote fetch has been tested by the author of this handoff. Review exact upstream licenses (code, checkpoints, assets, outputs), file type and provenance before import. Use separate external cache, pin versions, preserve notices. A free download is not automatically commercially usable or redistributable. Do not bypass access restrictions. Public research code without a license is reference-only. Do not install every item in the 122-entry catalog. Log inaccessible, obsolete or incompatible candidates instead of repeatedly retrying them.

## Integration priorities
1. Daybreak as the pilot: retain face/hair identity and body rig. Replace or refine garment geometry (structured corset, layered skirt, sleeves, bows, boots and gold trim). Choose one visible component first and get it right.
2. Compare baseline, geometry-only change, materials-only change and combined result under identical cameras/lighting. Keep changes that improve the actual silhouette and construction, not just make the screenshot brighter.
3. Only after a successful pilot, adapt proven garment modules to Eclipse (tailored shorts, shoulder feathers, boots and panels), then Cloud. Respect their individual designs.
4. Extract reusable components into a local modular library. Store fit landmarks, garment layer, material slots, deformation settings, thumbnail and license record per component.
5. Export and validate with existing Starforge runtime and VRM validators. Retain original source scene; custom Blender shader effects may need engine-native fallback.

## Acceptance gates
- Owner/artist review of matched before/after renders: convincing seams, overlapping panels, fabric thickness, folds, cuffs, buckles and separate metal/fabric response. Do not claim AAA quality solely from automated metrics.
- Texture-only converter must preserve vertex order, faces, UV correspondence, skin weights, joint hierarchy and expression targets. Compare hashes or arrays where applicable; visual test neutral and expression poses. Geometry experiments may move vertices but must validate morph deltas, skinning, contact and topology explicitly.
- Pose suite: neutral, arm raise, elbow flex, seated pose, stride, turn and facial expressions. No new obvious garment/body clipping or broken expressions. Record unresolved intersections; do not hide failures with a single camera angle.
- VRM/GLB loads successfully in target runtime; motion and expression tests pass. Run existing test suite and record exact command, version and output. Track vertex/triangle counts, textures/materials, GPU memory and measured render/frame time against baseline; do not invent FPS claims.
- License/provenance manifest complete for every new component; no unreviewed assets in public commits.

## Deliverables to owner
One working Daybreak outfit prototype; source scene and export stored privately; matched before/after contact sheet; per-asset provenance; reproducible commands; rig/export test results; timings and memory usage; short list of failed approaches and remaining issues. Commit only original, reviewable code and docs to Starforge. Summarize which of the other characters can reuse each component. If the pilot cannot be completed, return the best working partial improvement and concrete blocker instead of silently substituting a new character.

## Stop conditions
No purchases, no custom training, no commercial game rips, no copying gated Sakura Rabbit sources, no changing system drivers or production toolchain without approval. If an experiment needs more VRAM, prefer documented offload or a lighter model before requesting a new GPU. Do not turn a texture-generation demo into a whole-model replacement. Stop expanding the catalog until a visible, tested garment improvement exists.
