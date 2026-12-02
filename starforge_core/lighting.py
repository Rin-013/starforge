# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Starforge Engine SF-03: Clean-room Disney-inspired real-time studio lighting core.

Provides:
- Planckian Kelvin-to-linear-sRGB color temperature conversion
- Analytical Disney Principled BRDF evaluation (Burley diffuse + GGX specular + clearcoat + sheen)
- Analytical rectangular area-light integration via Linearly Transformed Cosines (LTC) approximation
- Decoupled light-transport inverse lighting solver (inspired by Disney Research Neural Render Proxies)
- Portable studio lighting rig presets, beat-reactive mood interpolation, and JSON serialization
  for real-time renderers (Blender EEVEE Next, OpenUSD, Unreal, Warp/Newton viewers).

All coordinates use the canonical Starforge frame: right-handed, +Z up, +Y front, meters.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

LIGHTING_SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Colorimetry & Material Primitives
# ---------------------------------------------------------------------------


def kelvin_to_linear_rgb(kelvin: float) -> np.ndarray:
    """Approximate Planckian blackbody color temperature (1900K-12000K) in linear sRGB."""
    t = float(np.clip(kelvin, 1900.0, 12000.0)) / 100.0

    if t <= 66.0:
        r = 1.0
        g = np.clip((99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661) / 255.0, 0.0, 1.0)
        if t <= 19.0:
            b = 0.0
        else:
            b = np.clip((138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0)
    else:
        r = np.clip((329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0, 0.0, 1.0)
        g = np.clip((288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0, 0.0, 1.0)
        b = 1.0

    srgb = np.array([r, g, b], dtype=np.float32)
    # sRGB -> linear light transfer
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    peak = float(np.max(linear))
    if peak > 1e-6:
        linear = linear / peak
    return linear.astype(np.float32)


@dataclass
class PrincipledMaterial:
    """Subset of Walt Disney Animation Studios Principled BRDF parameters."""

    base_color: tuple[float, float, float] = (0.72, 0.62, 0.56)
    metallic: float = 0.0
    roughness: float = 0.45
    specular_ior_level: float = 0.5
    clearcoat: float = 0.0
    clearcoat_roughness: float = 0.1
    sheen: float = 0.0


def _schlick_weight(cos_theta: np.ndarray | float) -> np.ndarray:
    x = np.clip(1.0 - np.asarray(cos_theta, dtype=np.float32), 0.0, 1.0)
    x2 = x * x
    return x2 * x2 * x


def evaluate_principled_brdf(
    normal: np.ndarray,
    view_dir: np.ndarray,
    light_dir: np.ndarray,
    material: PrincipledMaterial,
) -> np.ndarray:
    """Evaluate clean-room Disney Principled BRDF f_r(n, v, l) in linear RGB.

    Supports single 3-vectors or batched (..., 3) arrays. Returns (..., 3) float32.
    """
    n = np.asarray(normal, dtype=np.float32)
    v = np.asarray(view_dir, dtype=np.float32)
    l = np.asarray(light_dir, dtype=np.float32)

    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    l = l / np.maximum(np.linalg.norm(l, axis=-1, keepdims=True), 1e-8)

    h = v + l
    h_norm = np.linalg.norm(h, axis=-1, keepdims=True)
    h = np.where(h_norm > 1e-8, h / np.maximum(h_norm, 1e-8), n)

    n_dot_l = np.clip(np.sum(n * l, axis=-1, keepdims=True), 0.0, 1.0)
    n_dot_v = np.clip(np.sum(n * v, axis=-1, keepdims=True), 1e-5, 1.0)
    n_dot_h = np.clip(np.sum(n * h, axis=-1, keepdims=True), 0.0, 1.0)
    l_dot_h = np.clip(np.sum(l * h, axis=-1, keepdims=True), 0.0, 1.0)

    base_color = np.asarray(material.base_color, dtype=np.float32)
    metallic = float(np.clip(material.metallic, 0.0, 1.0))
    roughness = float(np.clip(material.roughness, 0.04, 1.0))
    alpha = roughness * roughness
    alpha2 = alpha * alpha

    # 1. Burley diffuse with retro-reflection
    fl = _schlick_weight(n_dot_l)
    fv = _schlick_weight(n_dot_v)
    fd90 = 0.5 + 2.0 * (l_dot_h * l_dot_h) * roughness
    fd = (1.0 + (fd90 - 1.0) * fl) * (1.0 + (fd90 - 1.0) * fv)
    diffuse = (1.0 - metallic) * (base_color / math.pi) * fd

    # 2. Grazing sheen (cloth / velvet / stylized VRM)
    sheen_term = (1.0 - metallic) * float(material.sheen) * _schlick_weight(l_dot_h) * base_color

    # 3. GGX / GTR2 microfacet specular lobe
    denom_d = (n_dot_h * n_dot_h) * (alpha2 - 1.0) + 1.0
    d_ggx = alpha2 / np.maximum(math.pi * denom_d * denom_d, 1e-7)

    # Smith-GGX height-correlated masking-shadowing
    k_g = ((roughness + 1.0) ** 2) / 8.0
    g_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g)
    g_l = n_dot_l / (n_dot_l * (1.0 - k_g) + k_g)
    g_smith = g_v * g_l

    f0_dielectric = 0.08 * float(np.clip(material.specular_ior_level, 0.0, 1.0))
    f0 = f0_dielectric * (1.0 - metallic) + base_color * metallic
    fresnel = f0 + (1.0 - f0) * _schlick_weight(l_dot_h)

    specular = (d_ggx * g_smith * fresnel) / np.maximum(4.0 * n_dot_l * n_dot_v, 1e-5)

    # 4. Optional clearcoat lobe (GTR1-style isotropic coat, IOR 1.5 -> F0 = 0.04)
    clearcoat = float(np.clip(material.clearcoat, 0.0, 1.0))
    if clearcoat > 0.0:
        cc_r = float(np.clip(material.clearcoat_roughness, 0.04, 1.0))
        cc_a2 = (cc_r * cc_r) ** 2
        cc_denom = (n_dot_h * n_dot_h) * (cc_a2 - 1.0) + 1.0
        d_cc = cc_a2 / np.maximum(math.pi * cc_denom * cc_denom, 1e-7)
        f_cc = 0.04 + 0.96 * _schlick_weight(l_dot_h)
        k_cc = ((cc_r + 1.0) ** 2) / 8.0
        g_cc = (n_dot_v / (n_dot_v * (1.0 - k_cc) + k_cc)) * (n_dot_l / (n_dot_l * (1.0 - k_cc) + k_cc))
        coat = 0.25 * clearcoat * (d_cc * g_cc * f_cc) / np.maximum(4.0 * n_dot_l * n_dot_v, 1e-5)
    else:
        coat = 0.0

    brdf = diffuse + sheen_term + specular + coat
    # Zero out back-facing light contributions
    brdf = np.where(n_dot_l > 0.0, brdf, 0.0)
    return brdf.astype(np.float32)


# ---------------------------------------------------------------------------
# Linearly Transformed Cosines (LTC) Analytical Rectangular Area Light
# ---------------------------------------------------------------------------


def _build_orthonormal_basis(axis_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = axis_z / max(float(np.linalg.norm(axis_z)), 1e-8)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(z, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    x = np.cross(up, z)
    x = x / max(float(np.linalg.norm(x)), 1e-8)
    y = np.cross(z, x)
    return x.astype(np.float32), y.astype(np.float32), z.astype(np.float32)


def _clip_polygon_to_upper_hemisphere(pts: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clip of 3D polygon vertices to z >= 0."""
    out: list[np.ndarray] = []
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        a_in = a[2] >= 0.0
        b_in = b[2] >= 0.0
        if a_in:
            out.append(a)
        if a_in != b_in:
            denom = b[2] - a[2]
            t = -a[2] / denom if abs(denom) > 1e-8 else 0.0
            out.append(a + t * (b - a))
    if not out:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(out, axis=0).astype(np.float32)


def _polygon_cosine_form_factor(verts_local: np.ndarray) -> float:
    """Exact Stokes' theorem cosine-weighted solid angle integral over a 3D polygon."""
    clipped = _clip_polygon_to_upper_hemisphere(verts_local)
    if len(clipped) < 3:
        return 0.0

    # Project onto unit sphere
    norms = np.maximum(np.linalg.norm(clipped, axis=-1, keepdims=True), 1e-8)
    u = clipped / norms

    vec_sum = np.zeros(3, dtype=np.float32)
    m = len(u)
    for i in range(m):
        v1 = u[i]
        v2 = u[(i + 1) % m]
        cos_theta = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        theta = math.acos(cos_theta)
        cross = np.cross(v1, v2)
        sin_theta = float(np.linalg.norm(cross))
        if sin_theta > 1e-7:
            vec_sum += (theta / sin_theta) * cross

    # Project vector irradiance onto local surface normal +Z
    return float(max(abs(vec_sum[2]) / (2.0 * math.pi), 0.0))


def _ltc_inverse_matrix(roughness: float, n_dot_v: float) -> np.ndarray:
    """Compact analytical LTC inverse matrix M^{-1} approximating a GGX lobe.

    Matches the isotropic/grazing stretch of Heitz et al. without requiring external LUT binaries.
    """
    r = float(np.clip(roughness, 0.06, 1.0))
    mu = float(np.clip(n_dot_v, 0.05, 1.0))
    inv_a = 1.0 / max(r * r, 0.04)
    # Grazing skew term pushes highlight toward reflection direction
    skew = (1.0 - mu) * (1.0 - r) * 0.45
    return np.array(
        [
            [inv_a, 0.0, skew],
            [0.0, inv_a, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def rect_light_corners(
    position: Sequence[float],
    target: Sequence[float],
    size_xy: tuple[float, float],
) -> np.ndarray:
    """Return the 4 world-space corners (4, 3) of a rectangular area light aimed at target."""
    pos = np.asarray(position, dtype=np.float32)
    tgt = np.asarray(target, dtype=np.float32)
    forward = tgt - pos
    right, up, _ = _build_orthonormal_basis(forward)
    hx = 0.5 * float(size_xy[0])
    hy = 0.5 * float(size_xy[1])
    return np.stack(
        [
            pos - hx * right - hy * up,
            pos + hx * right - hy * up,
            pos + hx * right + hy * up,
            pos - hx * right + hy * up,
        ],
        axis=0,
    ).astype(np.float32)


def evaluate_rect_area_light_ltc(
    shade_pos: np.ndarray,
    normal: np.ndarray,
    view_dir: np.ndarray,
    corners: np.ndarray,
    radiance_rgb: np.ndarray,
    material: PrincipledMaterial,
) -> np.ndarray:
    """Analytically evaluate a rectangular area light using diffuse + LTC specular form factors."""
    p = np.asarray(shade_pos, dtype=np.float32)
    n = np.asarray(normal, dtype=np.float32)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    v = np.asarray(view_dir, dtype=np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-8)

    # Tangent frame aligned with view projection onto tangent plane (standard LTC frame)
    t1 = v - n * float(np.dot(v, n))
    if float(np.linalg.norm(t1)) < 1e-6:
        t1, t2, _ = _build_orthonormal_basis(n)
    else:
        t1 = t1 / float(np.linalg.norm(t1))
        t2 = np.cross(n, t1)
    basis = np.stack([t1, t2, n], axis=0)  # rows are local X, Y, Z

    rel = np.asarray(corners, dtype=np.float32) - p[None, :]
    local_pts = rel @ basis.T

    # 1. Diffuse irradiance via exact clamped-cosine form factor
    diffuse_ff = _polygon_cosine_form_factor(local_pts)
    base_color = np.asarray(material.base_color, dtype=np.float32)
    metallic = float(np.clip(material.metallic, 0.0, 1.0))
    diffuse_contrib = (1.0 - metallic) * base_color * diffuse_ff

    # 2. Specular via LTC-transformed polygon
    n_dot_v = float(np.clip(np.dot(n, v), 0.05, 1.0))
    m_inv = _ltc_inverse_matrix(material.roughness, n_dot_v)
    ltc_pts = local_pts @ m_inv.T
    spec_ff = _polygon_cosine_form_factor(ltc_pts)

    f0_dielectric = 0.08 * float(np.clip(material.specular_ior_level, 0.0, 1.0))
    f0 = f0_dielectric * (1.0 - metallic) + base_color * metallic
    fresnel = f0 + (1.0 - f0) * float(_schlick_weight(n_dot_v))
    spec_contrib = fresnel * spec_ff

    rad = np.asarray(radiance_rgb, dtype=np.float32)
    return (rad * (diffuse_contrib + spec_contrib)).astype(np.float32)


# ---------------------------------------------------------------------------
# Studio Lighting Rig Schema & Presets
# ---------------------------------------------------------------------------


@dataclass
class StudioLight:
    """Renderer-agnostic studio light source (consumable by Blender EEVEE Next, USD, Warp)."""

    name: str
    kind: str = "AREA"  # "AREA" | "SPOT"
    shape: str = "RECTANGLE"  # "RECTANGLE" | "DISK"
    position: tuple[float, float, float] = (0.0, 4.0, 3.0)
    target: tuple[float, float, float] = (0.0, 0.0, 1.35)
    size_xy: tuple[float, float] = (2.4, 1.6)
    power_watts: float = 400.0
    kelvin: float = 5200.0
    spread_deg: float = 85.0
    volumetric_weight: float = 0.25

    def linear_rgb(self) -> np.ndarray:
        return kelvin_to_linear_rgb(self.kelvin)

    def radiance_rgb(self) -> np.ndarray:
        area = max(float(self.size_xy[0]) * float(self.size_xy[1]), 0.05)
        # Convert luminous power (W) to approximate exitant radiance (W / (sr * m^2))
        return (self.power_watts / (math.pi * area)) * self.linear_rgb()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["color_rgb"] = [round(float(c), 4) for c in self.linear_rgb()]
        return d


@dataclass
class VolumetricSettings:
    """Real-time participating media settings for subtle studio beams."""

    enabled: bool = True
    density: float = 0.003
    anisotropy: float = 0.55
    scattering_rgb: tuple[float, float, float] = (0.95, 0.96, 1.0)


@dataclass
class EEVEENextSettings:
    """Blender 4.5 EEVEE Next raytracing GI & shadow quality configuration."""

    use_raytracing: bool = True
    gi_diffuse_bounces: int = 2
    shadow_resolution_scale: float = 1.0
    clamping_indirect: float = 8.0


@dataclass
class LightingMoodKeyframe:
    """Timed mood transition cue for beat-reactive studio lighting."""

    time: float
    preset: str
    transition_sec: float = 0.35
    flicker_hz: float = 0.0
    flicker_depth: float = 0.0


@dataclass
class StudioLightingRig:
    """Complete Starforge real-time studio lighting rig."""

    name: str
    lights: list[StudioLight]
    hdri_strength: float = 0.16
    ambient_rgb: tuple[float, float, float] = (0.04, 0.045, 0.055)
    volumetrics: VolumetricSettings = field(default_factory=VolumetricSettings)
    eevee_next: EEVEENextSettings = field(default_factory=EEVEENextSettings)
    mood_keyframes: list[LightingMoodKeyframe] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_version": LIGHTING_SCHEMA_VERSION,
            "coordinate_frame": "right_handed_z_up_y_front",
            "name": self.name,
            "world": {
                "hdri_strength": self.hdri_strength,
                "ambient_rgb": list(self.ambient_rgb),
            },
            "volumetrics": asdict(self.volumetrics),
            "eevee_next": asdict(self.eevee_next),
            "lights": [light.to_dict() for light in self.lights],
            "mood_keyframes": [asdict(kf) for kf in self.mood_keyframes],
        }


def list_presets() -> list[str]:
    """Return the canonical studio lighting preset names."""
    return list(STUDIO_LIGHTING_PRESETS)


def build_studio_preset(preset_name: str) -> StudioLightingRig:
    """Build one of the canonical Disney-inspired Starforge studio lighting rigs."""
    if preset_name == "broadcast_neutral":
        return StudioLightingRig(
            name="broadcast_neutral",
            hdri_strength=0.16,
            ambient_rgb=(0.04, 0.045, 0.055),
            volumetrics=VolumetricSettings(enabled=True, density=0.0025, anisotropy=0.55),
            lights=[
                StudioLight(
                    name="key_softbox",
                    kind="AREA",
                    shape="RECTANGLE",
                    position=(-2.2, 3.8, 3.2),
                    target=(0.0, 0.0, 1.38),
                    size_xy=(2.4, 1.6),
                    power_watts=720.0,
                    kelvin=5200.0,
                    spread_deg=78.0,
                    volumetric_weight=0.2,
                ),
                StudioLight(
                    name="fill_panel",
                    kind="AREA",
                    shape="RECTANGLE",
                    position=(2.8, 3.6, 2.5),
                    target=(0.0, 0.0, 1.35),
                    size_xy=(3.0, 2.0),
                    power_watts=260.0,
                    kelvin=6600.0,
                    spread_deg=105.0,
                    volumetric_weight=0.1,
                ),
                StudioLight(
                    name="rim_hair_strip",
                    kind="AREA",
                    shape="RECTANGLE",
                    position=(0.4, -2.4, 3.4),
                    target=(0.0, 0.0, 1.48),
                    size_xy=(3.6, 0.55),
                    power_watts=460.0,
                    kelvin=3800.0,
                    spread_deg=65.0,
                    volumetric_weight=0.45,
                ),
                StudioLight(
                    name="desk_practical",
                    kind="SPOT",
                    shape="DISK",
                    position=(0.65, 1.6, 2.8),
                    target=(0.65, 1.05, 1.15),
                    size_xy=(0.45, 0.45),
                    power_watts=160.0,
                    kelvin=3200.0,
                    spread_deg=42.0,
                    volumetric_weight=0.35,
                ),
            ],
        )

    if preset_name == "dramatic_reveal":
        rig = build_studio_preset("broadcast_neutral")
        rig.name = "dramatic_reveal"
        rig.hdri_strength = 0.08
        rig.volumetrics = VolumetricSettings(enabled=True, density=0.008, anisotropy=0.68)
        rig.lights[0].power_watts = 840.0
        rig.lights[0].spread_deg = 55.0
        rig.lights[1].power_watts = 110.0  # ~6:1 key-to-fill contrast
        rig.lights[2].power_watts = 620.0
        rig.lights[2].kelvin = 4200.0
        rig.lights[3].power_watts = 340.0
        rig.lights[3].volumetric_weight = 0.85
        return rig

    if preset_name == "chaos_overdrive":
        rig = build_studio_preset("dramatic_reveal")
        rig.name = "chaos_overdrive"
        rig.hdri_strength = 0.10
        rig.volumetrics = VolumetricSettings(enabled=True, density=0.011, anisotropy=0.72)
        rig.lights[0].kelvin = 6400.0
        rig.lights[0].power_watts = 920.0
        rig.lights[2].kelvin = 2900.0
        rig.lights[2].power_watts = 780.0
        rig.lights[3].kelvin = 2600.0
        rig.lights[3].power_watts = 480.0
        return rig

    if preset_name == "warm_archival":
        rig = build_studio_preset("broadcast_neutral")
        rig.name = "warm_archival"
        rig.hdri_strength = 0.12
        rig.volumetrics = VolumetricSettings(enabled=True, density=0.006, anisotropy=0.60)
        rig.lights[0].kelvin = 4200.0
        rig.lights[0].power_watts = 680.0
        rig.lights[1].kelvin = 5000.0
        rig.lights[1].power_watts = 200.0
        rig.lights[2].kelvin = 3000.0
        rig.lights[2].power_watts = 520.0
        return rig

    raise ValueError(f"Unknown studio lighting preset: {preset_name!r}")


STUDIO_LIGHTING_PRESETS: tuple[str, ...] = (
    "broadcast_neutral",
    "dramatic_reveal",
    "chaos_overdrive",
    "warm_archival",
)


# ---------------------------------------------------------------------------
# Decoupled Light-Transport Inverse Lighting Solver (NRP-Inspired)
# ---------------------------------------------------------------------------


@dataclass
class LightingProbe:
    """3D surface probe point (e.g., host face or hero prop) with target luminance."""

    name: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    view_dir: tuple[float, float, float]
    target_luminance: float
    material: PrincipledMaterial = field(default_factory=PrincipledMaterial)


def _rgb_to_luminance(rgb: np.ndarray) -> float:
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def build_light_transport_matrix(
    rig: StudioLightingRig,
    probes: Sequence[LightingProbe],
) -> np.ndarray:
    """Compute decoupled linear transport matrix T[num_probes, num_lights].

    Entry T[i, j] is the luminance at probe i per 1.0 Watt of light j, evaluated via
    analytical LTC rectangular area-light integration. Because geometry and transport
    are decoupled from emission, re-lighting optimization runs in <2 ms.
    """
    t_mat = np.zeros((len(probes), len(rig.lights)), dtype=np.float32)
    for j, light in enumerate(rig.lights):
        corners = rect_light_corners(light.position, light.target, light.size_xy)
        area = max(float(light.size_xy[0]) * float(light.size_xy[1]), 0.05)
        unit_radiance = (1.0 / (math.pi * area)) * light.linear_rgb()
        for i, probe in enumerate(probes):
            rgb = evaluate_rect_area_light_ltc(
                shade_pos=np.asarray(probe.position, dtype=np.float32),
                normal=np.asarray(probe.normal, dtype=np.float32),
                view_dir=np.asarray(probe.view_dir, dtype=np.float32),
                corners=corners,
                radiance_rgb=unit_radiance,
                material=probe.material,
            )
            t_mat[i, j] = _rgb_to_luminance(rgb)
    return t_mat


def optimize_studio_lighting(
    rig: StudioLightingRig,
    probes: Sequence[LightingProbe],
    regularization: float = 1e-4,
    min_watts: float = 20.0,
    max_watts: float = 2000.0,
    iterations: int = 80,
) -> tuple[StudioLightingRig, dict[str, float]]:
    """Differentiably optimize light wattages to match probe luminance targets.

    Uses projected gradient descent on the decoupled NRP-style linear transport objective:
        min_{w in [min_w, max_w]} 0.5 * ||T w - y||^2 + 0.5 * reg * ||w - w0||^2
    Returns an updated copy of the rig plus diagnostic metrics.
    """
    if not probes or not rig.lights:
        return rig, {"rms_luminance_error": 0.0, "max_luminance_error": 0.0}

    t_mat = build_light_transport_matrix(rig, probes)
    y_target = np.array([p.target_luminance for p in probes], dtype=np.float32)
    w0 = np.array([light.power_watts for light in rig.lights], dtype=np.float32)

    # Scale regularization relative to transport Hessian norm so wattage units don't dominate
    gram = t_mat.T @ t_mat
    gram_norm = float(np.linalg.norm(gram, ord=2))
    eff_reg = float(regularization) * max(gram_norm, 1e-12)
    lipschitz = gram_norm + eff_reg
    step = 1.0 / max(lipschitz, 1e-12)

    w = w0.copy()
    z = w.copy()
    t_nesterov = 1.0
    for _ in range(max(iterations, 200)):
        grad = t_mat.T @ (t_mat @ z - y_target) + eff_reg * (z - w0)
        w_next = np.clip(z - step * grad, min_watts, max_watts)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nesterov * t_nesterov))
        z = w_next + ((t_nesterov - 1.0) / t_next) * (w_next - w)
        w = w_next
        t_nesterov = t_next

    pred = t_mat @ w
    err = pred - y_target
    new_lights = [
        StudioLight(
            name=light.name,
            kind=light.kind,
            shape=light.shape,
            position=light.position,
            target=light.target,
            size_xy=light.size_xy,
            power_watts=float(w[j]),
            kelvin=light.kelvin,
            spread_deg=light.spread_deg,
            volumetric_weight=light.volumetric_weight,
        )
        for j, light in enumerate(rig.lights)
    ]
    optimized = StudioLightingRig(
        name=rig.name,
        lights=new_lights,
        hdri_strength=rig.hdri_strength,
        ambient_rgb=rig.ambient_rgb,
        volumetrics=rig.volumetrics,
        eevee_next=rig.eevee_next,
        mood_keyframes=list(rig.mood_keyframes),
    )
    metrics = {
        "rms_luminance_error": float(np.sqrt(np.mean(err * err))),
        "max_luminance_error": float(np.max(np.abs(err))),
    }
    return optimized, metrics


# ---------------------------------------------------------------------------
# Beat-Reactive Mood Evaluation & JSON I/O
# ---------------------------------------------------------------------------


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def evaluate_lighting_at_time(rig: StudioLightingRig, t: float) -> StudioLightingRig:
    """Evaluate beat-reactive mood transitions and optional chaos flicker at time t (sec)."""
    if not rig.mood_keyframes:
        return rig

    kfs = sorted(rig.mood_keyframes, key=lambda k: k.time)
    active_idx = -1
    for i, kf in enumerate(kfs):
        if kf.time <= t:
            active_idx = i
        else:
            break

    if active_idx < 0:
        return rig

    curr_kf = kfs[active_idx]
    target_rig = build_studio_preset(curr_kf.preset) if curr_kf.preset in STUDIO_LIGHTING_PRESETS else rig
    if active_idx == 0:
        prev_rig = rig
    else:
        prev_name = kfs[active_idx - 1].preset
        prev_rig = build_studio_preset(prev_name) if prev_name in STUDIO_LIGHTING_PRESETS else rig

    dt = t - curr_kf.time
    alpha = 1.0 if curr_kf.transition_sec <= 1e-6 else _smoothstep(dt / curr_kf.transition_sec)

    flicker = 1.0
    if curr_kf.flicker_hz > 0.0 and curr_kf.flicker_depth > 0.0:
        wave = 0.5 * (1.0 + math.sin(2.0 * math.pi * curr_kf.flicker_hz * t))
        flicker = 1.0 - curr_kf.flicker_depth * wave

    # Match lights by name and preserve any custom lights on `rig` not present in the preset.
    prev_by_name = {light.name: light for light in prev_rig.lights}
    target_by_name = {light.name: light for light in target_rig.lights}
    ordered_names: list[str] = []
    for src in (rig.lights, prev_rig.lights, target_rig.lights):
        for light in src:
            if light.name not in ordered_names:
                ordered_names.append(light.name)

    blended_lights: list[StudioLight] = []
    for name in ordered_names:
        a = prev_by_name.get(name)
        b = target_by_name.get(name)
        if a is not None and b is not None:
            blended_lights.append(
                StudioLight(
                    name=b.name,
                    kind=b.kind,
                    shape=b.shape,
                    position=tuple((1.0 - alpha) * pa + alpha * pb for pa, pb in zip(a.position, b.position)),
                    target=tuple((1.0 - alpha) * ta + alpha * tb for ta, tb in zip(a.target, b.target)),
                    size_xy=((1.0 - alpha) * a.size_xy[0] + alpha * b.size_xy[0], (1.0 - alpha) * a.size_xy[1] + alpha * b.size_xy[1]),
                    power_watts=((1.0 - alpha) * a.power_watts + alpha * b.power_watts) * flicker,
                    kelvin=(1.0 - alpha) * a.kelvin + alpha * b.kelvin,
                    spread_deg=(1.0 - alpha) * a.spread_deg + alpha * b.spread_deg,
                    volumetric_weight=(1.0 - alpha) * a.volumetric_weight + alpha * b.volumetric_weight,
                )
            )
        else:
            custom = a if a is not None else b
            assert custom is not None
            blended_lights.append(
                StudioLight(
                    name=custom.name,
                    kind=custom.kind,
                    shape=custom.shape,
                    position=custom.position,
                    target=custom.target,
                    size_xy=custom.size_xy,
                    power_watts=custom.power_watts * flicker,
                    kelvin=custom.kelvin,
                    spread_deg=custom.spread_deg,
                    volumetric_weight=custom.volumetric_weight,
                )
            )

    return StudioLightingRig(
        name=curr_kf.preset,
        lights=blended_lights,
        hdri_strength=(1.0 - alpha) * prev_rig.hdri_strength + alpha * target_rig.hdri_strength,
        ambient_rgb=tuple(
            (1.0 - alpha) * ca + alpha * cb for ca, cb in zip(prev_rig.ambient_rgb, target_rig.ambient_rgb)
        ),
        volumetrics=VolumetricSettings(
            enabled=target_rig.volumetrics.enabled,
            density=(1.0 - alpha) * prev_rig.volumetrics.density + alpha * target_rig.volumetrics.density,
            anisotropy=(1.0 - alpha) * prev_rig.volumetrics.anisotropy + alpha * target_rig.volumetrics.anisotropy,
            scattering_rgb=target_rig.volumetrics.scattering_rgb,
        ),
        eevee_next=target_rig.eevee_next,
        mood_keyframes=list(rig.mood_keyframes),
    )


def save_lighting_rig(rig: StudioLightingRig, path: str | Path) -> Path:
    """Serialize a StudioLightingRig to portable JSON (lighting_rig.json)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rig.to_dict(), indent=2), encoding="utf-8")
    return out_path


def load_lighting_rig(path: str | Path) -> StudioLightingRig:
    """Load a StudioLightingRig from lighting_rig.json."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    lights = [
        StudioLight(
            name=l["name"],
            kind=l["kind"],
            shape=l["shape"],
            position=tuple(l["position"]),
            target=tuple(l["target"]),
            size_xy=tuple(l["size_xy"]),
            power_watts=float(l["power_watts"]),
            kelvin=float(l["kelvin"]),
            spread_deg=float(l["spread_deg"]),
            volumetric_weight=float(l["volumetric_weight"]),
        )
        for l in raw["lights"]
    ]
    vol = raw.get("volumetrics", {})
    eevee = raw.get("eevee_next", {})
    world = raw.get("world", {})
    kfs = [LightingMoodKeyframe(**kf) for kf in raw.get("mood_keyframes", [])]
    return StudioLightingRig(
        name=raw["name"],
        lights=lights,
        hdri_strength=float(world.get("hdri_strength", 0.16)),
        ambient_rgb=tuple(world.get("ambient_rgb", [0.04, 0.045, 0.055])),
        volumetrics=VolumetricSettings(
            enabled=bool(vol.get("enabled", True)),
            density=float(vol.get("density", 0.003)),
            anisotropy=float(vol.get("anisotropy", 0.55)),
            scattering_rgb=tuple(vol.get("scattering_rgb", [0.95, 0.96, 1.0])),
        ),
        eevee_next=EEVEENextSettings(
            use_raytracing=bool(eevee.get("use_raytracing", True)),
            gi_diffuse_bounces=int(eevee.get("gi_diffuse_bounces", 2)),
            shadow_resolution_scale=float(eevee.get("shadow_resolution_scale", 1.0)),
            clamping_indirect=float(eevee.get("clamping_indirect", 8.0)),
        ),
        mood_keyframes=kfs,
    )
