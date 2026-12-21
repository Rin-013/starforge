"""Episode editing: frame-accurate assembly of a JSON rundown into a finished, chaptered mp4.

    from starforge.edit import assemble, validate_rundown
    python -m starforge.edit.assemble rundown.json out.mp4
"""
from __future__ import annotations

import sys

__all__ = ["assemble", "validate_rundown", "check_rundown", "measure_loudness", "ValidationError", "SCHEMA_VERSION"]

# While ``python -m starforge.edit.assemble`` locates its module, sys.argv[0] is "-m". Importing the
# submodule eagerly then would make runpy execute it twice (and warn), so defer in that one case.
if sys.argv[:1] != ["-m"]:
    from .assemble import (SCHEMA_VERSION, ValidationError, assemble, check_rundown,  # noqa: F401
                           measure_loudness, validate_rundown)
else:  # pragma: no cover - exercised only by the CLI entry point
    def __getattr__(name: str):
        if name in __all__:
            import importlib
            return getattr(importlib.import_module(__name__ + ".assemble"), name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
