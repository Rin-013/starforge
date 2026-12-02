# Starforge Engine

**License:** Apache-2.0  
**Companion Physics Fork:** [`Rin-013/newton`](https://github.com/Rin-013/newton) (`feat/vtuber-robot-motion-rig`)

**Starforge Engine** is an open-source, embodiment-agnostic **Robot ↔ VTuber 3D animation, real-time studio lighting, visual cinematography, and prop pipeline** designed to bridge GPU physics ([Newton](https://github.com/newton-physics/newton)), VRM 0.x / 1.0 avatars, and real-time renderers (Blender 4.5 EEVEE Next, Unity, OpenUSD/UE5).

---

## Core Modules (`starforge_core/`)

| Module | Capability |
|---|---|
| `starforge_core.schema` | 21-joint canonical humanoid skeleton (`24 fps`, metres/seconds, right-handed `Z-up / +Y front`, `xyzw` unit quaternions), VRM bone map, and `motion_cache.npz` + `motion_manifest.json` I/O. |
| `starforge_core.authoring` | Artist-driven sparse-keyframe spring-damper motion authoring (anticipation, overshoot, breathing, vestibulo-ocular eye/head coupling, stochastic blinks). |
| `starforge_core.lighting` | Clean-room real-time studio lighting core: Planckian Kelvin colorimetry, analytical Disney Principled BRDF evaluation, analytical LTC rectangular area-light integration, decoupled light-transport inverse solver, 4 studio presets, and `lighting_rig.json` I/O. |
| `starforge_core.cinematographer` | Local visual frame composition critic (exposure, clipping, rule-of-thirds eye-line, headroom) + beat-aware shot-direction policy (`shot_plan.json` + cinematography QA metrics + online preference updates). |
| `starforge_core.cache_validation` | Strict zero-Newton-dependency `motion_cache.npz` + `motion_manifest.json` validator (path containment, hierarchy/unit-quaternion/frame/channel checks). |
| `starforge_core.vrm_validation` | Strict VRM 0.x (`extensions.VRM`) and VRM 1.0 (`extensions.VRMC_vrm`) GLB header, studio bone profile, commercial usage declaration, and expression normalization validator. |
| `starforge_core.rhubarb_adapter` | Pure-Python adapter mapping MIT Rhubarb Lip Sync JSON cues (`A–H, X`) onto canonical VRM vowel channels (`a, e, i, o, u`) while preserving body motion and blinks. |
| `starforge_core.expressions` | Spec-based VRM 0.x/1.0 facial expression mixer (`isBinary`, category overrides/blocks, shared morph summation, zero-reset emission). |

## Quickstart

```bash
pip install -e .
pytest -v
```

## Public-Repo Hygiene & Licensing
- All code in this repository is **Apache-2.0** clean-room.
- Optional third-party offline models (e.g., `Qwen3-VL`, `HY-Motion-1.0`, `TRELLIS`) and private show assets are **never** bundled in this repository.
- See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full attribution.
