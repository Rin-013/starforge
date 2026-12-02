# Starforge Engine `SF-04` — Local Visual Cinematographer Agent Specification

**Lead:** Starforge Engine Contributors  
**Scope:** Clean-room Apache-2.0 visual cinematography critic & shot-direction policy in `starforge/cinematographer.py` + local GPU training plan.  
**Budget & Licensing:** `$0` spend · 100% Apache-2.0 clean-room · Zero non-commercial datasets (trained strictly on our own rendered studio frames, Newton synthetic renders, and 3-host QA preference labels).

---

## 1. Objective

Replace hand-coded camera rules (`if len(active_lines) == 1: cut to speaker`) with a compact, local **Visual Cinematographer Agent** that evaluates both **visual frame composition** and **narrative/comedic beat structure** to autonomously direct:
1. **Shot Size & Framing:** `ext_wide`, `med_wide`, `two_shot`, `med_single`, `cu_single`, `ecu_reaction`, `insert_prop`.
2. **Comedic Cut Timing:** Post-punchline **reaction holds** (`0.35–0.55 s` on the reacting host), overlap two-shots during rapid cross-talk, and anti-whiplash cut pacing (`min_shot_sec >= 1.1 s` unless triggered by an explicit physical gag/interruption).
3. **Visual Composition & Lighting Feedback:** Scores rendered RGB frames for exposure balance, highlight/shadow clipping, rule-of-thirds eye-line alignment, headroom clearance, and triggers lighting/framing corrections automatically.

---

## 2. Two-Stage Local Architecture (RTX 5080 + RTX 5060 Ti 16 GB)

### Stage 1 — Deterministic Visual Critic + Learnable Linear-Policy Core (Shipped Today)
Implemented in `external/newton/newton/motion_rig/cinematographer.py` with zero heavy runtime dependencies (pure `numpy`):
- **`analyze_frame_composition(rgb_frame, subject_boxes)`**: Evaluates rendered `(H, W, 3)` frames in milliseconds:
  - Luminance exposure balance (target mid-gray ~0.42–0.58) & contrast spread.
  - Highlight clipping (`> 0.97`) and crushed-shadow (`< 0.03`) ratios.
  - Rule-of-thirds eye-line score (horizontal thirds + upper-third eye-line `y ≈ 0.33`).
  - Headroom clearance (penalizes clipped heads `top < 0.05` or excessive dead space `top > 0.32`).
- **`VisualCinematographer`**:
  - Extracts a compact 10-dimensional beat + visual context vector (monologue duration, overlap count, comedic punchline flag, intensity, prop-focus flag, previous shot repeat count, time since wide re-establish, framing quality).
  - Evaluates a learnable policy scoring matrix $W \in \mathbb{R}^{|\mathcal{A}| \times 10}$ + bias $b$, enforces editorial constraints (anti-whiplash guard, periodic wide re-establishment, reaction-hold insertion), and emits portable `CameraDecision` events (`shot_plan.json`).
  - Supports online preference updates via `update_policy_weights()` (REINFORCE / contextual-bandit step from host QA scores).

### Stage 2 — Compact Local Neural Vision-Policy Model (Dual-GPU Training Plan)
Once `SF-02` (Blender VRM adapter) and 2–3 episodes produce ~5,000–15,000 labeled studio frames:
- **GPU Allocation:**
  - **RTX 5080 (16 GB):** Renders fast 480p EEVEE Next / Warp preview frames + runs online policy training (BF16).
  - **RTX 5060 Ti (16 GB):** Hosts the frozen visual feature extractor + runs automated visual QA scoring in parallel.
- **Model Footprint (< 12M parameters, < 1.5 GB VRAM at inference, > 120 FPS):**
  - **Visual Backbone:** Lightweight 4-stage Depthwise-Separable CNN / Tiny ViT (`224×126` 16:9 input) outputting a 128-d frame embedding.
  - **Temporal Director Head:** 2-layer causal GRU (`hidden=128`) fusing `[frame_embedding, beat_context, previous_shot_onehot]` → action logits over the 7 canonical shot types + continuous `[focal_length_delta, hold_sec, lighting_mood_id]`.
- **Training Signal (100% Proprietary/Own Data):**
  - Supervised warm-start from Stage 1 expert policy + Pilot `v3d` director shot list.
  - Preference fine-tuning (DPO / Bradley-Terry reward) from studio QA reviews.

---

## 3. Blender `production/v3/studio_scene.py` Integration Contract (`shot_plan.json`)

`save_shot_plan()` emits a JSON timeline directly compatible with `studio_scene.py` camera events:
- `schema_version`: `"1.0.0"`
- `decisions[]`: `{time, duration_sec, shot_type, preset_name, target_actor, lens_mm, lighting_mood, is_reaction_hold, confidence, rationale}`
- `qa_summary`: `{num_cuts, avg_shot_sec, shot_variety_entropy, reaction_hold_count, whiplash_cut_count, mean_framing_score}`
