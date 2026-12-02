# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Starforge Engine SF-04 local Visual Cinematographer Agent."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from starforge_core.cinematographer import (
    DialogueBeat,
    SubjectBox,
    VisualCinematographer,
    analyze_frame_composition,
    load_shot_plan,
    save_shot_plan,
    score_shot_plan,
)


def test_frame_composition_critic_prefers_well_exposed_thirds():
    # Well-exposed studio frame with healthy contrast
    rng = np.random.default_rng(42)
    good_frame = np.clip(0.48 + 0.16 * rng.standard_normal((108, 192, 3)), 0.05, 0.92).astype(np.float32)
    good_box = SubjectBox("vesper", x_min=0.22, y_min=0.14, x_max=0.46, y_max=0.64)

    # Severely blown-out frame with clipped head
    bad_frame = np.full((108, 192, 3), 0.99, dtype=np.float32)
    bad_box = SubjectBox("vesper", x_min=0.02, y_min=0.00, x_max=0.20, y_max=0.25)

    good_metrics = analyze_frame_composition(good_frame, [good_box])
    bad_metrics = analyze_frame_composition(bad_frame, [bad_box])

    assert good_metrics.overall_score > 0.75
    assert bad_metrics.overall_score < 0.35
    assert good_metrics.headroom_score > bad_metrics.headroom_score


def test_cinematographer_directs_beats_with_reaction_holds_and_prop_inserts(tmp_path: Path):
    beats = [
        DialogueBeat(time=0.0, duration_sec=3.0, speaker="vesper", other_actors=("calder", "ambrose"), is_establishing=True),
        DialogueBeat(time=3.0, duration_sec=4.0, speaker="ambrose", other_actors=("vesper", "calder"), intensity=0.45),
        DialogueBeat(time=7.0, duration_sec=2.5, speaker="calder", other_actors=("vesper",), overlap_count=1, intensity=0.7),
        DialogueBeat(time=9.5, duration_sec=2.2, speaker="vesper", other_actors=("calder",), prop_focus="dial", intensity=0.65),
        DialogueBeat(
            time=11.7,
            duration_sec=2.4,
            speaker="ambrose",
            other_actors=("vesper",),
            is_punchline=True,
            intensity=0.9,
            mood="dramatic_reveal",
        ),
    ]

    agent = VisualCinematographer()
    decisions = agent.direct_sequence(beats)

    # Opening establishing wide, overlap two-shot, prop insert, and post-punchline reaction hold
    assert decisions[0].shot_type in ("ext_wide", "med_wide")
    assert any(d.shot_type == "two_shot" for d in decisions)
    assert any(d.shot_type == "insert_prop" and d.preset_name == "insert_dial" for d in decisions)
    assert any(d.is_reaction_hold and d.target_actor == "vesper" for d in decisions)

    qa = score_shot_plan(decisions)
    assert qa["shot_variety_entropy"] > 1.5
    assert qa["reaction_hold_count"] == 1.0

    plan_path = save_shot_plan(decisions, tmp_path / "shot_plan.json", qa)
    loaded_decisions, loaded_qa = load_shot_plan(plan_path)
    assert len(loaded_decisions) == len(decisions)
    assert loaded_qa["reaction_hold_count"] == 1.0


def test_cinematographer_online_preference_update():
    agent = VisualCinematographer()
    beat = DialogueBeat(time=5.0, duration_sec=2.5, speaker="calder", intensity=0.6)
    feats = agent.extract_features(beat, time_since_wide=4.0, consecutive_same_shot=1, frame_quality=0.85)

    p_before = float(agent.score_shots(feats)[4])  # cu_single
    for _ in range(10):
        agent.update_policy_weights(feats, "cu_single", reward=1.0, learning_rate=0.1)
    p_after = float(agent.score_shots(feats)[4])

    assert p_after > p_before, "Positive preference feedback must increase probability of chosen shot"
