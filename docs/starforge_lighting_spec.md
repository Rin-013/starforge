# Starforge Engine `SF-03` — Disney Research Real-Time Lighting Specification

**Lead:** Starforge Engine Contributors  
**Scope:** Clean-room Apache-2.0 real-time studio lighting core in `starforge/lighting.py` + Blender 4.5 EEVEE Next / real-time renderer integration contract.  
**Hardware Target:** Windows x86-64 · RTX 5080 (16 GB) + RTX 5060 Ti (16 GB) · `$0` budget.

---

## 1. Research Synthesis (Disney Research & Modern Real-Time Lighting)

Our baseline studio (`production/v3/studio_scene.py`) uses three untinted white `DISK` area softboxes plus a low-strength HDRI (`0.18`), with no color-temperature separation, no rim/hair separation, no volumetric beams, and no beat-reactive lighting states.

To close the gap toward broadcast-grade real-time animation while staying 100% Apache-2.0 clean-room, `SF-03` distills four key pillars from Disney Research Studios and physically-based real-time graphics:

| Technique | Research Lineage | Starforge Clean-Room Implementation | EEVEE Next / Real-Time Benefit |
|---|---|---|---|
| **Disney Principled BRDF** | Brent Burley (WDAS, 2012/2015) | `evaluate_principled_brdf()` — Burley diffuse retro-reflection (`F_D90`), GGX/GTR2 specular + Smith masking-shadowing, clearcoat, grazing sheen | Accurate analytical preview & contrast verification on VRM skin/cloth/metal materials |
| **Linearly Transformed Cosines (LTC)** | Heitz, Dupuy, Hill & Neubelt (SIGGRAPH 2016) | `evaluate_rect_area_light_ltc()` — analytical rectangular area light integration via clipped polygon edge form-factor + roughness/view LTC transform | Noise-free softbox shading & soft highlights at interactive framerates |
| **Decoupled Light-Transport & Differentiable Relighting** | *Neural Render Proxies for Interactive and Differentiable Lighting* (Disney Research Studios, 2026) | `optimize_studio_lighting()` — decouples scene geometry/visibility transport matrix $T$ from light emission $e$, solving $\min_{e \ge 0} \|T e - y_{\text{target}}\|^2 + \lambda \|e - e_0\|^2$ in <2 ms | Artists/agents specify target face luminance & key-to-fill ratios (e.g., `3:1`), and Starforge solves optimal light wattages automatically |
| **Real-Time GI & Volumetric Studio Beams** | NRC / ReSTIR GI + participating media | `EEVEENextSettings` + `VolumetricSettings` (anisotropy $g \in [0.4, 0.75]$, low-density studio haze) serialized in `lighting_rig.json` | Subtle desk bounce, rim separation, and comedic spotlight beams during dramatic reveals |

> **Public Repo Hygiene:** `starforge/lighting.py` is 100% original Apache-2.0 code with zero proprietary plugins, zero external weights, and zero private show paths/assets.

---

## 2. Studio Lighting Presets & Beat-Reactive Moods

Starforge defines four canonical broadcast presets in `STUDIO_LIGHTING_PRESETS`, parameterized by Kelvin color temperature (converted via Planckian locus to linear sRGB) and right-handed **Z-up / +Y front** coordinates (matching `schema.py`):

1. **`broadcast_neutral`** (Default talk-show baseline):
   - **Key Softbox (5200K):** Front-left 45°, 2.4 m × 1.6 m rectangular softbox, balanced skin warmth.
   - **Fill Panel (6600K):** Front-right broad soft fill, cool sky tint, ~3:1 key-to-fill ratio on host faces.
   - **Rim / Hair Strip (3800K):** Back-high strip light creating crisp warm silhouette separation on VRM hair/shoulders.
   - **Desk Practical Accent (3200K):** Subtle warm tungsten accent highlighting the hero fan / control dial.
2. **`dramatic_reveal`** (Verdict / "The Real Fan" / Patent Drawer):
   - Tighter key-to-fill contrast (~6:1), cooler background HDRI (`0.08`), boosted hero spotlight with volumetric beam (`density = 0.008`, `anisotropy = 0.65`).
3. **`chaos_overdrive`** (Setting 4 fan launch / emergency flicker):
   - High-contrast cool/amber split with deterministic harmonic flicker modulation during chaos beats.
4. **`warm_archival`** (1970s meteorology / Patent Drawer history):
   - Warm 4200K key, golden 3000K rim, soft vintage atmospheric haze (`density = 0.006`).

---

## 3. Blender 4.5 EEVEE Next Integration Contract (`lighting_rig.json`)

`save_lighting_rig()` writes a portable JSON contract consumable by `production/v3/studio_scene.py` (or USD/Unreal):
- `schema_version`: `"1.0.0"`
- `coordinate_frame`: `"right_handed_z_up_y_front"`
- `world`: `{hdri_strength, ambient_rgb}`
- `eevee_next`: `{use_raytracing, gi_diffuse_bounces, shadow_resolution_scale, clamping_indirect}`
- `volumetrics`: `{enabled, density, anisotropy, scattering_rgb}`
- `lights[]`: `{name, kind ("AREA"|"SPOT"), shape ("RECTANGLE"|"DISK"), position[3], target[3], size_xy[2], power_watts, kelvin, color_rgb[3], spread_deg, volumetric_weight}`
- `mood_keyframes[]`: optional timed preset transitions evaluated with smoothstep blending via `evaluate_lighting_at_time()`.
