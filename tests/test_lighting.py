# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Starforge Engine SF-03 real-time studio lighting core."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from starforge_core.lighting import (
    STUDIO_LIGHTING_PRESETS,
    LightingMoodKeyframe,
    LightingProbe,
    PrincipledMaterial,
    build_studio_preset,
    evaluate_lighting_at_time,
    evaluate_principled_brdf,
    evaluate_rect_area_light_ltc,
    kelvin_to_linear_rgb,
    load_lighting_rig,
    optimize_studio_lighting,
    rect_light_corners,
    save_lighting_rig,
)


def test_kelvin_temperature_ordering():
    warm = kelvin_to_linear_rgb(2800.0)
    neutral = kelvin_to_linear_rgb(5600.0)
    cool = kelvin_to_linear_rgb(9000.0)

    assert warm[0] > warm[2], "2800K must be warmer (more red than blue)"
    assert cool[2] > cool[0], "9000K must be cooler (more blue than red)"
    assert np.all(neutral > 0.5) and np.all(neutral <= 1.0)


def test_principled_brdf_energy_and_grazing():
    n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    v = np.array([0.0, 0.3, 0.95], dtype=np.float32)
    l_front = np.array([0.0, -0.3, 0.95], dtype=np.float32)
    l_back = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    mat_smooth = PrincipledMaterial(roughness=0.15, clearcoat=0.5)
    mat_rough = PrincipledMaterial(roughness=0.85, sheen=0.4)

    val_smooth = evaluate_principled_brdf(n, v, l_front, mat_smooth)
    val_rough = evaluate_principled_brdf(n, v, l_front, mat_rough)
    val_back = evaluate_principled_brdf(n, v, l_back, mat_smooth)

    assert np.all(val_smooth > 0.0)
    assert np.all(val_rough > 0.0)
    assert float(np.mean(val_smooth)) > float(np.mean(val_rough)), "Smooth surface should have stronger specular peak"
    assert np.allclose(val_back, 0.0), "Back-facing light must contribute zero"


def test_ltc_rect_area_light_and_nrp_inverse_solver():
    rig = build_studio_preset("broadcast_neutral")
    # Evaluate LTC area light directly on a front-facing host face probe
    key = rig.lights[0]
    corners = rect_light_corners(key.position, key.target, key.size_xy)
    irrad = evaluate_rect_area_light_ltc(
        shade_pos=np.array([0.0, 0.0, 1.45], dtype=np.float32),
        normal=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        view_dir=np.array([0.0, 1.0, 0.1], dtype=np.float32),
        corners=corners,
        radiance_rgb=key.radiance_rgb(),
        material=PrincipledMaterial(),
    )
    assert np.all(irrad > 0.0)

    # NRP-inspired decoupled inverse lighting optimization for 3 host faces
    probes = [
        LightingProbe("vesper_face", (-1.1, 0.0, 1.45), (0.0, 1.0, 0.0), (0.0, 1.0, 0.1), target_luminance=1.2),
        LightingProbe("calder_face", (0.0, 0.0, 1.45), (0.0, 1.0, 0.0), (0.0, 1.0, 0.1), target_luminance=1.25),
        LightingProbe("ambrose_face", (1.1, 0.0, 1.45), (0.0, 1.0, 0.0), (0.0, 1.0, 0.1), target_luminance=1.2),
    ]
    opt_rig, metrics = optimize_studio_lighting(rig, probes)
    assert metrics["rms_luminance_error"] < 0.05
    assert all(20.0 <= l.power_watts <= 2000.0 for l in opt_rig.lights)


def test_lighting_mood_transitions_and_json_roundtrip(tmp_path: Path):
    for name in STUDIO_LIGHTING_PRESETS:
        preset = build_studio_preset(name)
        assert len(preset.lights) == 4

    rig = build_studio_preset("broadcast_neutral")
    rig.mood_keyframes = [
        LightingMoodKeyframe(time=2.0, preset="dramatic_reveal", transition_sec=1.0),
        LightingMoodKeyframe(time=5.0, preset="chaos_overdrive", transition_sec=0.5, flicker_hz=8.0, flicker_depth=0.25),
    ]

    mid = evaluate_lighting_at_time(rig, 2.5)
    assert 0.08 < mid.hdri_strength < 0.16, "Mid-transition HDRI strength should smoothly blend"

    chaos = evaluate_lighting_at_time(rig, 5.6)
    assert chaos.name == "chaos_overdrive"

    out_json = save_lighting_rig(rig, tmp_path / "lighting_rig.json")
    loaded = load_lighting_rig(out_json)
    assert loaded.name == rig.name
    assert len(loaded.lights) == len(rig.lights)
    assert len(loaded.mood_keyframes) == 2
