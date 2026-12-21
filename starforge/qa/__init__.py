"""Data-level quality gates: ``run_qa`` -> ``starforge.qa/1``.

    from starforge import qa
    doc = qa.run(scene_dict, mix=Path("output/.../mix.wav"))      # starforge.qa/1 dict
    qa.catalogue()                                                 # starforge/qa/gates.json

Gates read data only (scene JSON, line WAVs, viseme files, a mix or an assembled file); none needs
the renderer or pixels. Each gate returns ``{id, status: pass|warn|fail|skipped, measured,
threshold, message, fix_hint, path?, issues[]}``; Issues are ``starforge.issue/1`` (stable code
from ``starforge/schemas/issue_codes.json``, JSON Pointer into the scene, did_you_mean, RFC 6902
fix when one exists). The tool front doors are ``starforge.api.run_qa``, ``python -m starforge qa``
and the MCP tool ``run_qa``.

Importing this package is cheap (no numpy, soundfile, av); the gates load them when they run.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

SCHEMA_ID = "starforge.qa/1"
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
ASSEMBLE_PATH = Path(__file__).resolve().parents[1] / "edit" / "assemble.py"
PLAN_RULES_PATH = Path(__file__).resolve().parents[1] / "plan" / "performance_rules.json"
STATUSES = ("pass", "warn", "fail", "skipped")

__all__ = ["run", "catalogue", "gate_ids", "implemented_ids", "assembler_audio_defaults", "planner_rules",
           "threshold_value", "SCHEMA_ID", "GATES_PATH", "STATUSES"]


def catalogue() -> list[dict]:
    """Gate entries from gates.json, in run order (cheap to expensive)."""
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))["gates"]


def gate_ids() -> list[str]:
    return [g["id"] for g in catalogue()]


def implemented_ids() -> list[str]:
    return [g["id"] for g in catalogue() if g.get("status") == "implemented"]


def assembler_audio_defaults() -> dict:
    """``AUDIO_DEFAULTS`` of starforge.edit.assemble, read from source without importing it (no av/cv2)."""
    try:
        tree = ast.parse(ASSEMBLE_PATH.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "AUDIO_DEFAULTS" for t in node.targets):
            try:
                return dict(ast.literal_eval(node.value))
            except ValueError:
                return {}
    return {}


def planner_rules() -> dict:
    """``starforge/plan/performance_rules.json`` (read as data; the planner is not imported)."""
    try:
        return json.loads(PLAN_RULES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def threshold_value(v, audio: dict | None = None, rules: dict | None = None):
    """Resolve a catalogue threshold value: ``$assembler.<key>`` -> starforge.edit AUDIO_DEFAULTS,
    ``$plan.<dotted.key>`` -> performance_rules.json (so a gate always equals what the stage targets),
    anything else unchanged. Unknown references resolve to None."""
    if isinstance(v, str) and v.startswith("$assembler."):
        return (assembler_audio_defaults() if audio is None else audio).get(v.split(".", 1)[1])
    if isinstance(v, str) and v.startswith("$plan."):
        node = planner_rules() if rules is None else rules
        for part in v.split(".")[1:]:
            node = node.get(part) if isinstance(node, dict) else None
        return node
    return v


def run(*args, **kwargs) -> dict:
    """Run gates; see :func:`starforge.qa.gates.run`."""
    from .gates import run as _run
    return _run(*args, **kwargs)
