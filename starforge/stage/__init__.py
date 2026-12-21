"""Starforge Stage v2: a data-driven 3D broadcast studio (sets, lights, cameras, performance).

See ``starforge/stage/CONTRACT.md``. Pure modules import under plain Python; ``bpy_*`` modules
import only inside Blender. Importing this package is cheap and never imports ``bpy``.
"""
from __future__ import annotations

import importlib

__version__ = "2.0.0"

_LAZY = {"load_set": "set_spec", "set_anchors": "set_spec", "SetSpecError": "set_spec"}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'starforge.stage' has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
