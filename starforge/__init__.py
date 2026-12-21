"""Starforge: one animation engine, made for AI agents to drive.

A show is data in a project folder (``shows/<show_id>/``, ``presenters/``, ``shared_assets/``, ``output/``); nothing
in this package names one. ``starforge.project`` says where the engine is and where the project is.

    spec, validate, registry    the scene document, its checks, and what the project offers
    plan, storyboard            speech, performance, shots; one drawn panel per shot
    core                        skeleton, poses, VRM and motion-cache formats, lighting maths, cinematography
    stage, render, jobs         sets, actors, lights, cameras; Blender runs; the job ledger and card locks
    replay, telestrator, broadcast, captions, lighting, props, corridorkey    pictures around and inside the frame
    voice, lipsync, edit, qa    speech takes, mouth shapes, the finished cut, the checks on it
    live                        a real-time stage for one avatar
    motion_tools, motionbricks  clips: from poses, from captures, and walks from goals

Agents reach all of it through ``starforge.api`` (command line: ``python -m starforge``; MCP: ``... mcp``).
"""
from __future__ import annotations

import importlib
from pathlib import Path

from starforge.project import ENGINE, ROOT

# name -> (kind, module)
COMPONENTS: dict[str, tuple[str, str]] = {name: ("pkg", target) for name, target in {
    "replay": "starforge.replay",
    "telestrator": "starforge.telestrator",
    "broadcast": "starforge.broadcast",
    "ingest": "starforge.ingest",
    "lighting": "starforge.lighting",
    "studio_lighting": "starforge.core.lighting",
    "captions": "starforge.captions",
    "edit": "starforge.edit",
    "expressions": "starforge.core.expressions",
    "vrm_validation": "starforge.core.vrm_validation",
    "cache_validation": "starforge.core.cache_validation",
    "lipsync_rhubarb": "starforge.core.rhubarb_adapter",
}.items()}


def component(name: str):
    """The module behind a component name."""
    return importlib.import_module(COMPONENTS[name][1])


def component_path(name: str) -> Path:
    """Its folder, or its file when it is a single module."""
    p = ENGINE.parent / COMPONENTS[name][1].replace(".", "/")
    return p if p.is_dir() else p.with_suffix(".py")
