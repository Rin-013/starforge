# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Starforge Engine SF-04: Clean-room local Visual Cinematographer Agent.

Combines:
1. Visual frame composition critic (exposure, clipping, rule-of-thirds eye-line, headroom)
2. Beat-aware cinematography policy with comedic reaction holds, overlap two-shots,
   periodic wide re-establishment, and anti-whiplash cut pacing
3. Online contextual-bandit / preference weight updates for local adaptation
4. Portable JSON shot-plan serialization & quantitative cinematography QA metrics
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

CINEMATOGRAPHER_SCHEMA_VERSION = "1.0.0"

SHOT_TYPES: tuple[str, ...] = (
    "ext_wide",
    "med_wide",
    "two_shot",
    "med_single",
    "cu_single",
    "ecu_reaction",
    "insert_prop",
)

SHOT_DEFAULT_LENS_MM: dict[str, float] = {
    "ext_wide": 40.0,
    "med_wide": 48.0,
    "two_shot": 55.0,
    "med_single": 58.0,
    "cu_single": 72.0,
    "ecu_reaction": 85.0,
    "insert_prop": 58.0,
}


# ---------------------------------------------------------------------------
# Visual Frame Composition Critic
# ---------------------------------------------------------------------------


@dataclass
class SubjectBox:
    """Normalized [0, 1] bounding box for a detected/projected subject (e.g., host head)."""

    name: str
    x_min: float
    y_min: float  # 0 = top of frame, 1 = bottom of frame
    x_max: float
    y_max: float

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def eye_y(self) -> float:
        # Eyes sit ~38% down from top of head bounding box
        return self.y_min + 0.38 * (self.y_max - self.y_min)


@dataclass
class FrameCompositionMetrics:
    """Quantitative visual cinematography critique for a single rendered RGB frame."""

    mean_luminance: float
    contrast_std: float
    highlight_clip_ratio: float
    shadow_clip_ratio: float
    exposure_score: float
    eyeline_thirds_score: float
    headroom_score: float
    overall_score: float


def analyze_frame_composition(
    rgb_frame: np.ndarray,
    subject_boxes: Sequence[SubjectBox] = (),
) -> FrameCompositionMetrics:
    """Evaluate visual composition & exposure balance on an (H, W, 3) RGB frame.

    Accepts uint8 [0..255] or float32 [0..1] RGB arrays.
    """
    arr = np.asarray(rgb_frame, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame, got shape {arr.shape}")
    if float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr[..., :3], 0.0, 1.0)

    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mean_lum = float(np.mean(lum))
    contrast_std = float(np.std(lum))
    highlight_clip = float(np.mean(lum > 0.97))
    shadow_clip = float(np.mean(lum < 0.03))

    # Exposure score peaks near broadcast mid-luminance (~0.48) with healthy contrast (~0.18)
    lum_err = abs(mean_lum - 0.48) / 0.48
    contrast_ok = min(contrast_std / 0.14, 1.0)
    clip_penalty = min((highlight_clip + shadow_clip) * 2.5, 0.8)
    exposure_score = float(np.clip((1.0 - 0.85 * lum_err) * (0.5 + 0.5 * contrast_ok) - clip_penalty, 0.0, 1.0))

    if subject_boxes:
        eye_scores: list[float] = []
        headroom_scores: list[float] = []
        for box in subject_boxes:
            # Upper rule-of-thirds eye-line target is y = 0.33
            eye_dist = abs(box.eye_y - 0.33)
            # Horizontal alignment prefers center or thirds (1/3, 1/2, 2/3)
            horiz_dist = min(abs(box.center_x - 1.0 / 3.0), abs(box.center_x - 0.5), abs(box.center_x - 2.0 / 3.0))
            eye_scores.append(float(np.clip(1.0 - 2.2 * eye_dist - 1.2 * horiz_dist, 0.0, 1.0)))

            # Ideal headroom: top of head between 0.08 and 0.22 of frame height
            if 0.08 <= box.y_min <= 0.22:
                hr = 1.0
            elif box.y_min < 0.08:
                hr = max(0.0, 1.0 - (0.08 - box.y_min) / 0.08)
            else:
                hr = max(0.0, 1.0 - (box.y_min - 0.22) / 0.28)
            headroom_scores.append(float(hr))

        eyeline_score = float(np.mean(eye_scores))
        headroom_score = float(np.mean(headroom_scores))
    else:
        eyeline_score = 0.75
        headroom_score = 0.75

    overall = float(np.clip(0.40 * exposure_score + 0.35 * eyeline_score + 0.25 * headroom_score, 0.0, 1.0))
    return FrameCompositionMetrics(
        mean_luminance=mean_lum,
        contrast_std=contrast_std,
        highlight_clip_ratio=highlight_clip,
        shadow_clip_ratio=shadow_clip,
        exposure_score=exposure_score,
        eyeline_thirds_score=eyeline_score,
        headroom_score=headroom_score,
        overall_score=overall,
    )


# ---------------------------------------------------------------------------
# Dialogue Beat & Cinematography Policy
# ---------------------------------------------------------------------------


@dataclass
class DialogueBeat:
    """High-level narrative/audio beat consumed by the Visual Cinematographer."""

    time: float
    duration_sec: float
    speaker: str
    other_actors: tuple[str, ...] = ()
    overlap_count: int = 0
    intensity: float = 0.5  # [0, 1]
    is_punchline: bool = False
    is_establishing: bool = False
    prop_focus: str | None = None
    mood: str = "broadcast_neutral"


@dataclass
class CameraDecision:
    """Directed camera cut & lighting mood decision."""

    time: float
    duration_sec: float
    shot_type: str
    preset_name: str
    target_actor: str
    lens_mm: float
    lighting_mood: str
    is_reaction_hold: bool = False
    confidence: float = 0.85
    rationale: str = ""


class VisualCinematographer:
    """Compact, locally adaptable cinematography policy & critic (SF-04)."""

    def __init__(
        self,
        min_shot_sec: float = 1.15,
        reestablish_interval_sec: float = 18.0,
        reaction_hold_sec: float = 0.42,
    ) -> None:
        self.min_shot_sec = float(min_shot_sec)
        self.reestablish_interval_sec = float(reestablish_interval_sec)
        self.reaction_hold_sec = float(reaction_hold_sec)

        # Learnable policy weight matrix W[num_shots, 10] initialized with clean editorial priors.
        # Features: [bias, is_estab, has_overlap, intensity, is_punchline, has_prop,
        #            long_beat, needs_reestab, repeat_penalty, frame_quality]
        self.weights = np.array(
            [
                # bias  estab  ovlp  inten punch prop  long  reest  rep   fqual
                [0.10,  2.80,  0.10, 0.00, 0.00, 0.00, 0.00, 1.40, -0.40, 0.20],  # ext_wide
                [0.25,  1.20,  0.40, 0.10, 0.00, 0.00, 0.20, 2.20, -0.45, 0.30],  # med_wide
                [0.20,  0.00,  2.60, 0.35, 0.15, 0.00, 0.15, 0.10, -0.35, 0.30],  # two_shot
                [0.85, -0.60, -0.50, 0.30, 0.15, -0.5, 0.70, -0.4, -0.30, 0.40],  # med_single
                [0.35, -0.90, -0.60, 1.40, 1.50, -0.4, 0.20, -0.5, -0.45, 0.45],  # cu_single
                [0.05, -1.00,  0.20, 1.10, 1.85, -0.5, -0.3, -0.6, -0.60, 0.35],  # ecu_reaction
                [0.00, -0.80, -0.20, 0.40, 0.30, 3.60, 0.00, -0.4, -0.35, 0.25],  # insert_prop
            ],
            dtype=np.float32,
        )

    def extract_features(
        self,
        beat: DialogueBeat,
        time_since_wide: float,
        consecutive_same_shot: int,
        frame_quality: float = 0.8,
    ) -> np.ndarray:
        return np.array(
            [
                1.0,
                1.0 if beat.is_establishing else 0.0,
                1.0 if beat.overlap_count > 0 else 0.0,
                float(np.clip(beat.intensity, 0.0, 1.0)),
                1.0 if beat.is_punchline else 0.0,
                1.0 if beat.prop_focus else 0.0,
                1.0 if beat.duration_sec >= 3.5 else 0.0,
                1.0 if time_since_wide >= self.reestablish_interval_sec else 0.0,
                float(min(consecutive_same_shot, 4)) / 4.0,
                float(np.clip(frame_quality, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def score_shots(self, features: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities over SHOT_TYPES."""
        logits = self.weights @ features
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        return (probs / np.sum(probs)).astype(np.float32)

    def update_policy_weights(
        self,
        features: np.ndarray,
        chosen_shot: str,
        reward: float,
        learning_rate: float = 0.05,
    ) -> None:
        """Online policy-gradient / preference weight update from local QA feedback."""
        if chosen_shot not in SHOT_TYPES:
            raise ValueError(f"Unknown shot type: {chosen_shot!r}")
        idx = SHOT_TYPES.index(chosen_shot)
        probs = self.score_shots(features)
        # Advantage step: push chosen action proportional to signed reward in [-1, 1]
        grad = -probs[:, None] * features[None, :]
        grad[idx] += features
        self.weights = (self.weights + float(learning_rate) * float(reward) * grad).astype(np.float32)

    def _resolve_preset_name(self, shot_type: str, beat: DialogueBeat) -> str:
        speaker = beat.speaker.lower()
        if shot_type == "ext_wide":
            return "ext_wide"
        if shot_type == "med_wide":
            return "med_wide"
        if shot_type == "two_shot":
            partner = beat.other_actors[0].lower() if beat.other_actors else "partner"
            return f"two_{speaker}_{partner}"
        if shot_type == "med_single":
            return f"med_{speaker}"
        if shot_type == "cu_single":
            return f"cu_{speaker}"
        if shot_type == "ecu_reaction":
            return f"ecu_{speaker}"
        if shot_type == "insert_prop":
            prop = (beat.prop_focus or "fan").lower()
            return f"insert_{prop}"
        return "med_wide"

    def direct_sequence(
        self,
        beats: Sequence[DialogueBeat],
        frame_metrics: Sequence[FrameCompositionMetrics | None] | None = None,
    ) -> list[CameraDecision]:
        """Autonomously direct a full dialogue sequence into camera & lighting decisions."""
        decisions: list[CameraDecision] = []
        last_wide_t = -999.0
        prev_shot = ""
        consecutive_same = 0

        indexed_beats = sorted(enumerate(beats), key=lambda item: float(item[1].time))
        for orig_idx, beat in indexed_beats:
            fm = frame_metrics[orig_idx] if (frame_metrics is not None and orig_idx < len(frame_metrics)) else None
            f_qual = fm.overall_score if fm is not None else 0.82
            time_since_wide = beat.time - last_wide_t if last_wide_t > -500.0 else float(beat.time)

            feats = self.extract_features(beat, time_since_wide, consecutive_same, f_qual)
            probs = self.score_shots(feats)
            best_idx = int(np.argmax(probs))
            shot_type = SHOT_TYPES[best_idx]
            conf = float(probs[best_idx])

            # Anti-whiplash guard: hold previous shot, preset, and target if prior cut was very short
            held_whiplash = False
            if (
                decisions
                and (beat.time - decisions[-1].time) < self.min_shot_sec
                and not beat.is_punchline
                and not beat.prop_focus
                and beat.overlap_count == 0
            ):
                shot_type = decisions[-1].shot_type
                preset = decisions[-1].preset_name
                target_actor = decisions[-1].target_actor
                rationale = "anti_whiplash_hold"
                held_whiplash = True
            else:
                rationale = (
                    "prop_insert"
                    if beat.prop_focus and shot_type == "insert_prop"
                    else "overlap_two_shot"
                    if beat.overlap_count > 0 and shot_type == "two_shot"
                    else "establishing_wide"
                    if beat.is_establishing and shot_type in ("ext_wide", "med_wide")
                    else "punchline_tight"
                    if beat.is_punchline and shot_type in ("cu_single", "ecu_reaction")
                    else "policy_selected"
                )

            if shot_type in ("ext_wide", "med_wide"):
                last_wide_t = beat.time
            if shot_type == prev_shot:
                consecutive_same += 1
            else:
                consecutive_same = 1
                prev_shot = shot_type

            if not held_whiplash:
                preset = self._resolve_preset_name(shot_type, beat)
                target_actor = beat.speaker.lower()
            decisions.append(
                CameraDecision(
                    time=float(beat.time),
                    duration_sec=float(beat.duration_sec),
                    shot_type=shot_type,
                    preset_name=preset,
                    target_actor=target_actor,
                    lens_mm=SHOT_DEFAULT_LENS_MM[shot_type],
                    lighting_mood=beat.mood,
                    is_reaction_hold=False,
                    confidence=conf,
                    rationale=rationale,
                )
            )

            # Comedic reaction hold: after a punchline, cut briefly to a reacting co-host
            if beat.is_punchline and beat.other_actors and beat.duration_sec >= 0.8:
                reactor = beat.other_actors[0].lower()
                hold_start = float(beat.time + max(beat.duration_sec - self.reaction_hold_sec, 0.25))
                decisions.append(
                    CameraDecision(
                        time=hold_start,
                        duration_sec=self.reaction_hold_sec,
                        shot_type="ecu_reaction",
                        preset_name=f"ecu_{reactor}",
                        target_actor=reactor,
                        lens_mm=SHOT_DEFAULT_LENS_MM["ecu_reaction"],
                        lighting_mood=beat.mood,
                        is_reaction_hold=True,
                        confidence=0.90,
                        rationale="post_punchline_reaction_hold",
                    )
                )

        decisions.sort(key=lambda d: (d.time, 1 if d.is_reaction_hold else 0))
        return decisions


def score_shot_plan(
    decisions: Sequence[CameraDecision],
    min_shot_sec: float = 1.15,
    frame_metrics: Sequence[FrameCompositionMetrics] = (),
) -> dict[str, float]:
    """Compute quantitative cinematography QA metrics for a directed shot plan."""
    if not decisions:
        return {
            "num_cuts": 0.0,
            "avg_shot_sec": 0.0,
            "shot_variety_entropy": 0.0,
            "reaction_hold_count": 0.0,
            "whiplash_cut_count": 0.0,
            "mean_framing_score": 0.0,
        }

    counts: dict[str, int] = {}
    whiplash = 0
    reaction_holds = 0
    durations: list[float] = []

    for i, d in enumerate(decisions):
        counts[d.shot_type] = counts.get(d.shot_type, 0) + 1
        if d.is_reaction_hold:
            reaction_holds += 1
        if i + 1 < len(decisions):
            dt = max(decisions[i + 1].time - d.time, 0.0)
        else:
            dt = d.duration_sec
        durations.append(dt)
        if not d.is_reaction_hold and dt < min_shot_sec:
            whiplash += 1

    total = float(len(decisions))
    entropy = 0.0
    for c in counts.values():
        p = c / total
        if p > 0.0:
            entropy -= p * math.log2(p)

    mean_framing = float(np.mean([m.overall_score for m in frame_metrics])) if frame_metrics else 0.85
    return {
        "num_cuts": float(len(decisions)),
        "avg_shot_sec": float(np.mean(durations)),
        "shot_variety_entropy": float(entropy),
        "reaction_hold_count": float(reaction_holds),
        "whiplash_cut_count": float(whiplash),
        "mean_framing_score": mean_framing,
    }


def save_shot_plan(
    decisions: Sequence[CameraDecision],
    path: str | Path,
    qa_summary: dict[str, float] | None = None,
) -> Path:
    """Serialize directed camera decisions to portable JSON (shot_plan.json)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CINEMATOGRAPHER_SCHEMA_VERSION,
        "decisions": [asdict(d) for d in decisions],
        "qa_summary": qa_summary or score_shot_plan(decisions),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_shot_plan(path: str | Path) -> tuple[list[CameraDecision], dict[str, float]]:
    """Load directed camera decisions and QA summary from shot_plan.json."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    decisions = [CameraDecision(**d) for d in raw["decisions"]]
    return decisions, raw.get("qa_summary", {})
