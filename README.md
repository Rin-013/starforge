# Starforge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Repository](https://img.shields.io/badge/GitHub-Rin--013%2Fstarforge-181717.svg)](https://github.com/Rin-013/starforge)

**Starforge** is one animation engine built for AI agents to drive: a show is a versioned document, and scripting, storyboards, performance, cameras, lighting, rendering, keying, editing and checks are tools over it (command line and MCP). It stands on Blender 4.5 (EEVEE Next), [Newton](https://github.com/newton-physics/newton), [CorridorKey](https://github.com/nikopueringer/CorridorKey2.0) and open models, and it also runs a real-time stage for a VRM avatar.

**Start here:** [Driving Starforge from an AI agent](docs/mcp.md) · [The stage's contract](starforge/stage/CONTRACT.md) · [The live stage](docs/live.md)

**Companion Physics Fork:** [`Rin-013/newton`](https://github.com/Rin-013/newton) (`feat/vtuber-robot-motion-rig`)

---

## Studio Build Demo (Stage v2)

The reel and stills below were rendered with the stage renderer in this repository.

<p align="center">
  <img src="docs/media/starforge_demo.gif" alt="Starforge Stage v2 Broadcast Studio Demo — 3D set pan, unified lighting, and live VRM performance" width="760">
</p>

### Showcase Stills

| 3D Broadcast Newsroom Set | 3D Review Studio Set |
|---|---|
| ![Broadcast Newsroom Set](docs/media/set_newsroom_wide.png) | ![Review Studio Set](docs/media/set_review_studio_wide.png) |
| Procedural broadcast stage, glossy floor reflections, overhead truss & softboxes, and integrated replay wall. | Multi-camera review set with practical lighting, display screen, and desk props. |

| Lighting-Last Unified Pass | VRM Performance & Framing |
|---|---|
| ![Lit Three-Host Newsroom](docs/media/cast_newsroom_lit.png) | ![VRM Close-Up Framing](docs/media/vrm_closeup_vesper.png) |
| Three CC0 VRM hosts lit in the same pass as the set — key, fill, rim, and practicals affect both characters and architecture. | Expressive VRM 0.x/1.0 close-up with rule-of-thirds eye-line, rim separation, and shallow depth of field. |

| Beat-Aware Gesture & Blocking | Macro Prop Insert & Depth of Field |
|---|---|
| ![VRM Gesture Blocking](docs/media/vrm_gesture_calder.png) | ![Macro Prop Insert](docs/media/prop_insert_closeup.png) |
| Script-driven desk gestures (`point_screen`, `open_palm`, `lean_in`) with beat-aware camera blocking. | Macro prop insert shot with specular brass highlights and studio bokeh. |

### What it does
- **3D Broadcast Sets:** Procedural multi-camera sets with studio architecture, glossy floors, trusses, practicals, and props.
- **Lighting-Last Pipeline:** Lighting and camera passes run after cast & set assembly so studio rigs affect both characters and environment uniformly.
- **Camera Framing & Moves:** Wides, mediums, close-ups, macro prop inserts, and smooth panning/tracking moves guided by composition metrics.
- **VRM Performance:** VRM 0.x / 1.0 lip-sync, facial expression mixing, stochastic blinks, vestibulo-ocular head/eye coupling, and beat-aware gestures.
- **Replay Screen:** Live frame-sequence playback on in-set broadcast screens (`starforge.replay_frames/1`).
- **Storyboard Previs:** One drawn panel per shot and an animatic, for review before any render.

---

## Core Modules (`starforge/core/`)

| Module | Capability |
|---|---|
| `starforge.core.schema` | 21-joint canonical humanoid skeleton (`24 fps`, metres/seconds, right-handed `Z-up / +Y front`, `xyzw` unit quaternions), VRM bone map, and `motion_cache.npz` + `motion_manifest.json` I/O. |
| `starforge.core.authoring` | Artist-driven sparse-keyframe spring-damper motion authoring (`author_from_spec`, 18 data-driven poses in `poses.json`, anticipation, overshoot, breathing, vestibulo-ocular eye/head coupling, stochastic blinks). |
| `starforge.core.lighting` | Clean-room real-time studio lighting core: Planckian Kelvin colorimetry, analytical Disney Principled BRDF evaluation, analytical LTC rectangular area-light integration, decoupled light-transport inverse solver, 4 studio presets, and `lighting_rig.json` I/O. |
| `starforge.core.cinematographer` | Local visual frame composition critic (exposure, clipping, rule-of-thirds eye-line, headroom) + beat-aware shot-direction policy (`shot_plan.json` + cinematography QA metrics + online preference updates). |
| `starforge.core.cache_validation` | Strict zero-Newton-dependency `motion_cache.npz` + `motion_manifest.json` validator (path containment, hierarchy/unit-quaternion/frame/channel checks). |
| `starforge.core.vrm_validation` | Strict VRM 0.x (`extensions.VRM`) and VRM 1.0 (`extensions.VRMC_vrm`) GLB header, studio bone profile, commercial usage declaration, and expression normalization validator. |
| `starforge.core.rhubarb_adapter` | Pure-Python adapter mapping MIT Rhubarb Lip Sync JSON cues (`A–H, X`) onto canonical VRM vowel channels (`a, e, i, o, u`) while preserving body motion and blinks. |
| `starforge.core.expressions` | Spec-based VRM 0.x/1.0 facial expression mixer (`isBinary`, category overrides/blocks, shared morph summation, zero-reset emission). |

## Character Creation Lab

The [Character Creation Lab](character_creation/README.md) contains a free-first resource catalog, local acquisition CLI, modular wardrobe workflow and technical-art R&D plan for original VRM characters. Third-party downloads remain outside the public repository.

## Quickstart

```bash
git clone https://github.com/Rin-013/starforge.git
cd starforge
pip install -e ".[studio,live,dev]"
pytest -v
python -m starforge doctor
```

`pytest tests/studio` runs only the studio pipeline tests, on a small invented project (`tests/studio/project`) that every test process copies to its own temporary folder. They can therefore run at once: `ls -S tests/studio/test_*.py | xargs -P 6 -n 3 python -m pytest -q`.

## Credits, Hygiene & Licensing
Starforge stands on other people's work. [NOTICE](NOTICE) lists all of it with links and terms; the main ones:

| Part | Made by | Licence |
|---|---|---|
| [Blender](https://www.blender.org) | Blender Foundation and contributors | GPL-3.0, run as a separate program |
| [Newton](https://github.com/newton-physics/newton) | The Newton developers | Apache-2.0 |
| [CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0) | Niko Pueringer and Corridor Digital; model by Zachary Harris | Corridor Key Licence: free to use, not to sell or repackage |
| [MotionBricks](https://github.com/NVlabs/motionbricks) ([paper](https://doi.org/10.1145/3811334)) | NVIDIA (Wang et al., 2026); trained on Bones RigPlay 1 by Bones Studio | Code Apache-2.0, parts of it changed in `starforge/live/walker.py`; model NVIDIA Open Model Agreement, not bundled |
| [three.js](https://github.com/mrdoob/three.js), [three-vrm](https://github.com/pixiv/three-vrm) | three.js authors; pixiv Inc. | MIT, bundled |
| [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) | Daniel S. Wolf | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | SYSTRAN; Whisper by OpenAI | MIT |

- **Engine Code:** **Apache-2.0**, see [LICENSE](LICENSE).
- **Demo Avatars:** The VRM characters shown in the studio demo stills and GIF are CC0 1.0 avatars by **[Polygonal Mind](https://www.polygonalmind.com/)** (no avatar binaries are bundled in this repository).
- **Clean-Room Boundary:** Optional third-party offline models and private show assets (scripts, audio, VRMs, credentials) are **never** bundled in this repository.
