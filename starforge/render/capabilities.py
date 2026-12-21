"""Render backend capabilities: what each backend can play from a ``starforge.render/1`` doc (pure, no bpy).

Data: ``starforge/render/backend_caps.json`` (``starforge.backend_caps/1``), one entry per backend of
:data:`starforge.render.BACKENDS`:

* ``renderer``          the renderer id (``studio_blender`` is the legacy vocabulary's ``renderer``);
* ``omit_doc_fields``   whole doc fields (``expressions``, ``lighting.preset`` ...) the backend does not play,
                        with the scene pointer they come from;
* ``omit_entry_fields`` per-entry fields it ignores (``performance``: cue fields, ``camera``: camera-event
                        fields), mapped to the scene field name;
* ``warn_doc_fields``   doc fields the backend does not show but that stay in the doc (nothing draws them yet):
                        warned, never omitted (broadcast graphics are composited after the render by
                        ``starforge.broadcast.composite``, so they are not listed);
* ``replay_programs``   ``{"plays": "frames"}`` when a set screen plays a replay only as an exported frame bundle
                        (``tracks.replay[].frames``); a program without one is warned;
* ``omit_events``       event types it does not play because another stage delivers them (sfx: the mix);
* ``look_targets``      line ``look_at`` targets it can play (``{actor}`` = any cast id), absent = any;
* ``line_expressions``  ``vocab.expression_map`` when line moods must map to a non-null renderer preset.

The compile stage (:func:`starforge.spec.compile.to_render_doc` with ``backend=``) omits what the target backend
cannot play and reports each omission as a ``W_BACKEND_UNSUPPORTED`` warning pointing into the scene, so a
strict plan is not refused for tracks the backend simply does not implement. Gesture names and other event
types stay in the doc: the backend's strict preflight refuses those with a fix.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

CAPS_PATH = Path(__file__).with_name("backend_caps.json")


@lru_cache(maxsize=1)
def _load() -> dict:
    doc = json.loads(CAPS_PATH.read_text(encoding="utf-8"))
    if doc.get("schema") != "starforge.backend_caps/1" or not isinstance(doc.get("backends"), dict):
        raise ValueError(f"{CAPS_PATH.name}: not a starforge.backend_caps/1 document")
    return doc


def backends() -> list[str]:
    return list(_load()["backends"])


def backend_caps(backend: str) -> dict:
    """The capability entry of ``backend`` (``legacy`` | ``stage``); KeyError for an unknown backend."""
    return copy.deepcopy(_load()["backends"][backend])


def backend_for_renderer(renderer: Any) -> str | None:
    """``legacy`` for a vocabulary whose ``renderer`` is ``studio_blender`` (etc.), else None."""
    for name, entry in _load()["backends"].items():
        if renderer and entry.get("renderer") == renderer:
            return name
    return None


def caps_sha() -> str:
    """Content hash of the capability table (cache keys of plans compiled against it)."""
    import hashlib
    return hashlib.sha256(CAPS_PATH.read_bytes()).hexdigest()


def doc_field(doc: Mapping, dotted: str) -> Any:
    cur: Any = doc
    for part in dotted.split("."):
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(part)
    return cur


def drop_doc_field(doc: dict, dotted: str) -> None:
    """Empty a dotted doc field in place (lists -> [], others -> None), keeping the key so readers that
    index it keep working."""
    *head, last = dotted.split(".")
    cur: Any = doc
    for part in head:
        cur = cur.get(part) if isinstance(cur, dict) else None
    if isinstance(cur, dict) and last in cur:
        cur[last] = [] if isinstance(cur[last], list) else None


__all__ = ["CAPS_PATH", "backends", "backend_caps", "backend_for_renderer", "caps_sha", "doc_field",
           "drop_doc_field"]
