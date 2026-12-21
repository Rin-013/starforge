"""Starforge motion-graphics lighting: flat artwork -> lit, bevelled, physically shaded layers.

Pipeline (per layer):
  alpha --distance transform--> bevel height --> per-pixel normals (screen space: x right, y up, z out)
  studio rig (starforge.core.lighting: Kelvin softboxes, presets, timed moods) --> screen-space lights
  Principled BRDF (Burley diffuse + GGX specular, from the core) per light, plus a studio
  reflection term (soft softbox bands + an animatable light sweep) for metals
  --> linear HDR --> filmic tonemap (+ optional bloom) --> sRGB, original alpha preserved.

The BRDF, Kelvin conversion and rig presets come from ``starforge.component('studio_lighting')``
(starforge.core.lighting, numpy only); this module only adds the 2.5D image plumbing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

import starforge

_CORE = None


def core():
    global _CORE
    if _CORE is None:
        _CORE = starforge.component("studio_lighting")
    return _CORE


# -- materials ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    metallic: float = 0.0
    roughness: float = 0.5
    specular: float = 0.5        # dielectric specular level (Principled 'specular_ior_level')
    clearcoat: float = 0.0
    tint: tuple | None = None    # metals: fixed base colour (linear); None = use the artwork colour

METAL_GOLD = Material(metallic=1.0, roughness=0.28, tint=None)
SATIN_NAVY = Material(metallic=0.0, roughness=0.42, specular=0.55, clearcoat=0.35)
MATTE_WHITE = Material(metallic=0.0, roughness=0.6, specular=0.35)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


# -- geometry ------------------------------------------------------------------------------------
def height_from_alpha(alpha: np.ndarray, bevel_px: float, profile: str = "round") -> np.ndarray:
    """Bevel height (0..1) rising from each shape's edge over ``bevel_px`` pixels."""
    a = alpha.astype(np.float32)
    if a.max() > 1.0:
        a = a / 255.0
    mask = (a > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    u = np.clip(dist / max(bevel_px, 1e-3), 0.0, 1.0)
    if profile == "round":
        h = np.sqrt(np.clip(1.0 - (1.0 - u) ** 2, 0.0, 1.0))
    elif profile == "chamfer":
        h = u
    else:  # 'cushion' - soft pillow
        h = 0.5 - 0.5 * np.cos(np.pi * u)
    return cv2.GaussianBlur(h.astype(np.float32), (0, 0), 0.7)


def normals_from_height(h: np.ndarray, depth_px: float) -> np.ndarray:
    """Screen-space normals (x right, y up, z toward the viewer) from an image-space height map."""
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8.0   # image y points down
    n = np.dstack([-gx * depth_px, gy * depth_px, np.ones_like(h)])
    return (n / np.linalg.norm(n, axis=2, keepdims=True)).astype(np.float32)


# -- lights -------------------------------------------------------------------------------------
@dataclass
class LightSet:
    directions: list = field(default_factory=list)   # unit screen-space vectors
    colors: list = field(default_factory=list)       # linear RGB radiance (key ~ 1.0)
    ambient: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.055, 0.065], np.float32))

    @classmethod
    def from_preset(cls, preset: str = "broadcast_neutral", *, t: float | None = None, yaw_deg: float = 0.0,
                    exposure: float = 1.0) -> "LightSet":
        """Studio rig (Z-up, camera on +Y looking -Y) mapped to screen space; key light normalized to 1."""
        L = core()
        rig = L.build_studio_preset(preset)
        if t is not None:
            rig = L.evaluate_lighting_at_time(rig, t)
        key = max(l.power_watts for l in rig.lights) or 1.0
        ls = cls(ambient=np.asarray(rig.ambient_rgb, np.float32) * 1.4)
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        for l in rig.lights:
            d = np.asarray(l.position, np.float32) - np.asarray(l.target, np.float32)
            x, y, z = -d[0], d[2], d[1]                  # screen right = world -X, up = Z, toward viewer = Y
            x, z = c * x + s * z, -s * x + c * z         # optional yaw (animated light orbit)
            v = np.array([x, y, z], np.float32)
            ls.directions.append(v / np.linalg.norm(v))
            ls.colors.append(np.asarray(l.linear_rgb(), np.float32) * (l.power_watts / key))
        # normalize: a flat, camera-facing surface receives ~exposure x its albedo, so designed brand colours
        # survive and lighting only adds form (bevel falloff, rim, highlights)
        flat = sum(col * max(0.0, float(dv[2])) for dv, col in zip(ls.directions, ls.colors))
        norm = float(np.max(flat)) if np.max(flat) > 0 else 1.0
        ls.colors = [col * exposure / norm for col in ls.colors]
        ls.ambient = ls.ambient * 0.5
        return ls


# -- shading ------------------------------------------------------------------------------------
def _brdf(N, L_dir, base, mat: Material, spec_level: float):
    m = core().PrincipledMaterial(base_color=tuple(float(x) for x in base), metallic=mat.metallic,
                                  roughness=mat.roughness, specular_ior_level=spec_level,
                                  clearcoat=mat.clearcoat)
    return core().evaluate_principled_brdf(N, np.array([0.0, 0.0, 1.0], np.float32), L_dir, m)


def _env_reflection(N: np.ndarray, sweep: float | None, sweep_angle_deg: float, sweep_width: float) -> np.ndarray:
    """Studio 'environment' seen in mirror reflections: two soft softbox bands + an optional moving sweep."""
    V = np.array([0.0, 0.0, 1.0], np.float32)
    ndv = np.clip(N[..., 2:3], 0, 1)
    R = 2 * ndv * N - V
    env = 0.55 * np.exp(-((R[..., 1] - 0.55) ** 2) / 0.05) + 0.25 * np.exp(-((R[..., 0] + 0.6) ** 2) / 0.08)
    env += 0.08  # dim studio
    if sweep is not None:
        a = math.radians(sweep_angle_deg)
        coord = R[..., 0] * math.cos(a) + R[..., 1] * math.sin(a)
        env += 2.6 * np.exp(-((coord - sweep) ** 2) / (2 * sweep_width ** 2))
    return env[..., None].astype(np.float32)


def shade(albedo_srgb: np.ndarray, alpha: np.ndarray, mat: Material, lights: LightSet, *, bevel_px: float = 6.0,
          depth_px: float = 3.0, profile: str = "round", sweep: float | None = None, sweep_angle_deg: float = 25.0,
          sweep_width: float = 0.12, normals: np.ndarray | None = None) -> np.ndarray:
    """Linear HDR radiance for one layer (albedo in sRGB 0..1, alpha 0..1)."""
    albedo = srgb_to_linear(albedo_srgb)
    N = normals if normals is not None else normals_from_height(height_from_alpha(alpha, bevel_px, profile), depth_px)
    out = np.zeros_like(albedo)
    metal = mat.metallic >= 0.5
    base = np.asarray(mat.tint, np.float32) if (metal and mat.tint is not None) else None
    if metal and base is None:  # use the artwork's mean colour as the metal's F0 (keeps text/edges consistent)
        w = alpha[..., None] if alpha.max() <= 1 else alpha[..., None] / 255.0
        base = (albedo * w).sum((0, 1)) / max(1e-6, float(w.sum()))
    for d, col in zip(lights.directions, lights.colors):
        ndl = np.clip((N * d).sum(-1, keepdims=True), 0, 1)
        if metal:
            f = _brdf(N, d, base, mat, mat.specular)
            out += f * col * ndl * math.pi * (albedo / np.maximum(base, 1e-4)).clip(0.25, 4.0)
        else:
            diffuse = _brdf(N, d, (1.0, 1.0, 1.0), mat, 0.0)          # diffuse lobe only
            spec = _brdf(N, d, (0.0, 0.0, 0.0), mat, mat.specular)     # specular lobe only
            out += (albedo * diffuse + spec) * col * ndl * math.pi
    out += albedo * lights.ambient * (0.35 if metal else 1.0)
    env = _env_reflection(N, sweep, sweep_angle_deg, sweep_width)
    if metal:
        out += env * albedo * (1.0 - 0.6 * mat.roughness)
    else:
        fres = 0.04 + 0.96 * (1 - np.clip(N[..., 2:3], 0, 1)) ** 5
        out += env * fres * mat.specular * (1.0 - mat.roughness) * 0.8
    return out.astype(np.float32)


def tonemap(lin: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """ACES-fitted filmic curve -> sRGB 0..1."""
    x = lin * exposure
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    return linear_to_srgb(y)


def soft_clip(lin: np.ndarray, knee: float = 0.82) -> np.ndarray:
    """Identity below ``knee``; smooth highlight roll-off above it. Keeps brand colours exact -> sRGB 0..1."""
    x = np.maximum(lin, 0.0)
    w = 1.0 - knee
    y = np.where(x < knee, x, knee + w * np.tanh((x - knee) / w))
    return linear_to_srgb(y)


def bloom(rgb01: np.ndarray, threshold: float = 0.78, sigma: float = 14.0, strength: float = 0.35) -> np.ndarray:
    lum = rgb01.max(-1, keepdims=True)
    bright = rgb01 * np.clip((lum - threshold) / (1 - threshold + 1e-6), 0, 1)
    glow = cv2.GaussianBlur(bright, (0, 0), sigma) + 0.5 * cv2.GaussianBlur(bright, (0, 0), sigma * 3)
    return np.clip(1 - (1 - rgb01) * (1 - glow * strength), 0, 1)


def shine_band(shape, pos: float, angle_deg: float = 25.0, width: float = 0.12) -> np.ndarray:
    """Broadcast light-sweep: a soft diagonal band; ``pos`` 0..1 travels across the graphic (<0 / >1 = offscreen)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle_deg)
    u = (xx * math.cos(a) + yy * math.sin(a))
    u = (u - u.min()) / max(1e-6, float(u.max() - u.min()))
    return np.exp(-((u - pos) ** 2) / (2 * width ** 2)).astype(np.float32)


def _metal_mask(sprite: np.ndarray, bevel_px: float) -> np.ndarray:
    hsv = cv2.cvtColor(np.ascontiguousarray(sprite[..., :3]), cv2.COLOR_RGB2HSV)
    gold = ((hsv[..., 0] >= 12) & (hsv[..., 0] <= 30) & (hsv[..., 1] > 70) & (hsv[..., 2] > 110)).astype(np.uint8)
    k = max(3, int(round(bevel_px)))  # solid gold shapes only; thin text strokes stay flat print
    return cv2.morphologyEx(gold, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))


def _relief_ratio(N: np.ndarray, rgb: np.ndarray, a: np.ndarray, mat: Material, lights: LightSet,
                  additive: bool) -> tuple[np.ndarray, np.ndarray]:
    """Shade only pixels whose normal is tilted (flat pixels have zero relief by construction)."""
    idx = np.nonzero(N[..., 2] < 0.99995)
    if idx[0].size == 0:
        return idx, np.zeros((0, 3) if additive else (0,), np.float32)
    n = N[idx][:, None, :]
    c = rgb[idx][:, None, :]
    aa = a[idx][:, None]
    flat = np.zeros_like(n)
    flat[..., 2] = 1.0
    lit, base = shade(c, aa, mat, lights, normals=n), shade(c, aa, mat, lights, normals=flat)
    if additive:
        return idx, (lit - base)[:, 0, :]
    w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    return idx, ((lit @ w) / np.maximum(base @ w, 1e-5))[:, 0]


def light_sprite(sprite: np.ndarray, *, lights: LightSet | None = None, metal_mask: np.ndarray | None = None,
                 base: Material = SATIN_NAVY, metal: Material = METAL_GOLD, bevel_px: float = 5.0,
                 depth_px: float = 2.5, exposure: float = 1.0, sweep: float | None = None,
                 sweep_angle_deg: float = 25.0, sweep_width: float = 0.12, relief: float = 1.0,
                 return_mask: bool = False):
    """Light an RGBA uint8 graphic as *relief*: flat areas keep their exact designed colour; the studio rig
    adds only what the surface form creates (bevel falloff, rim and edge highlights). Solid gold-hued
    plates (or ``metal_mask``) shade as metal with a hue-preserving ratio. ``sweep`` (0..1) adds the
    broadcast light-sweep; for animation, light once and call :func:`apply_shine` per frame instead."""
    lights = lights or LightSet.from_preset("broadcast_neutral", exposure=exposure)
    rgb = sprite[..., :3].astype(np.float32) / 255.0
    a = sprite[..., 3].astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)
    N = normals_from_height(height_from_alpha(a, bevel_px, "round"), depth_px)
    out = lin.copy()
    idx, d = _relief_ratio(N, rgb, a, base, lights, additive=True)
    out[idx] += relief * d
    mm = (_metal_mask(sprite, bevel_px) if metal_mask is None else metal_mask.astype(np.uint8))
    plate = np.zeros(a.shape, np.float32)
    if mm.any():
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(mm)
        cv2.drawContours(solid, cnts, -1, 1, thickness=cv2.FILLED)      # plate incl. cut-out lettering
        plate = solid.astype(np.float32) * a
        Nm = normals_from_height(height_from_alpha(plate, max(1.5, bevel_px * 0.6), "round"), depth_px * 1.5)
        idx, r = _relief_ratio(Nm, rgb, a, metal, lights, additive=False)
        ratio = np.ones(a.shape, np.float32)
        ratio[idx] = 1.0 + relief * (np.clip(r, 0.45, 1.7) - 1.0)        # hue-preserving brighten/darken
        w = plate[..., None]
        out = out * (1 - w) + (lin * ratio[..., None]) * w
    res = sprite.copy()
    res[..., :3] = np.clip(soft_clip(out) * 255 + 0.5, 0, 255).astype(np.uint8)
    if sweep is not None:
        res = apply_shine(res, plate, sweep, sweep_angle_deg, sweep_width)
    return (res, plate) if return_mask else res


def apply_shine(lit: np.ndarray, plate: np.ndarray, pos: float, angle_deg: float = 25.0, width: float = 0.12,
                strength: float = 0.9) -> np.ndarray:
    """Cheap per-frame light sweep over the metal ``plate`` of an already-lit sprite."""
    if pos is None or not plate.any() or pos < -3 * width or pos > 1 + 3 * width:
        return lit
    band = shine_band(plate.shape, pos, angle_deg, width) * plate
    ys, xs = np.nonzero(band > 1e-3)
    if ys.size == 0:
        return lit
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lin = srgb_to_linear(lit[y0:y1, x0:x1, :3].astype(np.float32) / 255.0)
    lin = lin * (1.0 + strength * band[y0:y1, x0:x1, None])
    res = lit.copy()
    res[y0:y1, x0:x1, :3] = np.clip(soft_clip(lin) * 255 + 0.5, 0, 255).astype(np.uint8)
    return res
