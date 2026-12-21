"""Planning stages that turn a scene into performance data.

    from starforge.plan import plan_performance, propose_performance
    plan_performance(scene, seed=0)    # {proposed, patch, stats, issues}; apply=True adds the patched scene

* :mod:`starforge.plan.performance`  auto-performance planner: beat gestures, head tilts, listener
  nods, gaze and blinks from speech timing, written as editable ``"auto": true`` track entries.
  Rules are data: ``starforge/plan/performance_rules.json``.
* :mod:`starforge.plan.pipeline`     ``plan_shots`` stages (tts, timing, words, visemes, performance, shots,
  lighting, compile) with content-hash caching; run through ``starforge.api.plan_shots`` as a job.
* :mod:`starforge.plan.shots`        camera locks + the default shot policy (``shot_rules.json``).
  Render profiles (sizes, limits, time model) are data: ``render_profiles.json``.

Importing this package imports no renderer, numpy, warp, torch, bpy or newton.
"""
from __future__ import annotations

from .performance import KINDS, RULES_PATH, PlanError, load_rules, plan_performance, propose_performance

__all__ = ["plan_performance", "propose_performance", "load_rules", "PlanError", "KINDS", "RULES_PATH"]
