"""Capability registry: what exists in the studio and what an agent may use, as data.

    from starforge.registry import describe, list_assets
    caps = describe()                       # starforge.capabilities/1 (validates against
                                            # starforge/schemas/capabilities.schema.json)
    list_assets("gesture", query="lean")    # one kind, filtered
    python -m starforge.registry describe [--show ID] [--section NAME]
    python -m starforge.registry list KIND [--show ID] [--query TEXT]

Importing this package never imports a component (no warp, torch, bpy or newton): component
metadata is static data in ``components.json``, VRMs are parsed from their GLB JSON chunk, and the
only component loaded at describe time is the numpy-only ``studio_lighting`` core.
"""
from __future__ import annotations

from .capabilities import (  # noqa: F401
    ASSET_KINDS,
    SCHEMA,
    SCHEMA_PATH,
    SECTIONS,
    RegistryError,
    describe,
    engine_version,
    list_assets,
)

__all__ = ["describe", "list_assets", "RegistryError", "SCHEMA", "SCHEMA_PATH", "SECTIONS", "ASSET_KINDS",
           "engine_version"]
