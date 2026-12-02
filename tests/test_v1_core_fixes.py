# SPDX-License-Identifier: Apache-2.0
"""Regression tests for SF-ENGINE-V1-CORE fixes and numpy-only packaging."""

from __future__ import annotations

import sys

from starforge_core.cinematographer import DialogueBeat, VisualCinematographer
from starforge_core.lighting import (
    LightingMoodKeyframe,
    StudioLight,
    StudioLightingRig,
    build_studio_preset,
    evaluate_lighting_at_time,
    list_presets,
)


def test_starforge_core_imports_without_warp() -> None:
    import starforge_core  # noqa: F401

    assert "warp" not in sys.modules


def test_anti_whiplash_preserves_preset_and_target_actor() -> None:
    director = VisualCinematographer(min_shot_sec=1.5)
    beats = [
        DialogueBeat(time=0.0, duration_sec=2.0, speaker="host_a", other_actors=("host_b",), intensity=0.5),
        # Rapid 0.4s follow-up from a different speaker, non-urgent -> anti-whiplash holds host_a's shot
        DialogueBeat(time=0.4, duration_sec=1.0, speaker="host_b", other_actors=("host_a",), intensity=0.3),
    ]
    decisions = director.direct_sequence(beats)
    assert decisions[1].rationale == "anti_whiplash_hold"
    assert decisions[1].shot_type == decisions[0].shot_type
    assert decisions[1].preset_name == decisions[0].preset_name
    assert decisions[1].target_actor == decisions[0].target_actor


def test_reestablishes_wide_when_no_prior_wide() -> None:
    director = VisualCinematographer(reestablish_interval_sec=10.0)
    # No establishing wide at t=0; by t=15.0 time_since_wide should be >= 10.0
    beats = [
        DialogueBeat(time=0.0, duration_sec=4.0, speaker="host_a", intensity=0.7),
        DialogueBeat(time=15.0, duration_sec=4.0, speaker="host_b", intensity=0.2),
    ]
    feats = director.extract_features(beats[1], time_since_wide=15.0, consecutive_same_shot=1)
    assert feats[7] == 1.0  # reestablish feature fires
    decisions = director.direct_sequence(beats)
    assert any(d.shot_type in ("ext_wide", "med_wide") for d in decisions)


def test_decisions_are_sorted_even_with_unsorted_beats_and_reactions() -> None:
    director = VisualCinematographer()
    beats = [
        DialogueBeat(time=6.0, duration_sec=2.0, speaker="host_b", other_actors=("host_a",), is_punchline=True),
        DialogueBeat(time=0.0, duration_sec=3.0, speaker="host_a", other_actors=("host_b",), is_establishing=True),
        DialogueBeat(time=3.0, duration_sec=2.5, speaker="host_a", other_actors=("host_b",), is_punchline=True),
    ]
    decisions = director.direct_sequence(beats)
    times = [d.time for d in decisions]
    assert times == sorted(times)


def test_evaluate_lighting_at_time_preserves_custom_rig_lights() -> None:
    base = build_studio_preset("broadcast_neutral")
    custom_accent = StudioLight(
        name="custom_desk_neon",
        kind="AREA",
        shape="RECTANGLE",
        position=(0.0, 2.0, 1.0),
        target=(0.0, 0.0, 1.0),
        size_xy=(0.8, 0.2),
        power_watts=120.0,
        kelvin=4500.0,
    )
    rig = StudioLightingRig(
        name="custom_studio",
        lights=[*base.lights, custom_accent],
        mood_keyframes=[LightingMoodKeyframe(time=2.0, preset="dramatic_reveal", transition_sec=1.0)],
    )
    evaluated = evaluate_lighting_at_time(rig, t=3.5)
    names = [light.name for light in evaluated.lights]
    assert "custom_desk_neon" in names
    assert len(names) == len(base.lights) + 1
    assert set(list_presets()) >= {"broadcast_neutral", "dramatic_reveal", "chaos_overdrive", "warm_archival"}
