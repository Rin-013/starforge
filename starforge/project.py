# SPDX-License-Identifier: Apache-2.0

"""Two places, never confused: ENGINE is this package; ROOT is the project being made with it.

The project is env ``STARFORGE_PROJECT``, else the nearest folder at or above the working directory that holds
``shows/registry.json``, else the working directory. Everything read or written by path (shows, presenters,
output, tools, model weights) is relative to ROOT; the engine's own data is relative to ENGINE.
"""
from __future__ import annotations

import os
from pathlib import Path

ENGINE = Path(__file__).resolve().parent


def find_root() -> Path:
    named = os.environ.get("STARFORGE_PROJECT", "").strip()
    if named:
        return Path(named).resolve()
    here = Path.cwd().resolve()
    return next((p for p in (here, *here.parents) if (p / "shows" / "registry.json").is_file()), here)


ROOT = find_root()
