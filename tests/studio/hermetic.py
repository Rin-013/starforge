"""Hermetic studio state for the starforge tests (not a test module).

A project's data changes while the suite stays fixed: avatar variants are approved in
``presenters/*/profile.json`` after QA, and a show's ``stage.renderer`` may be switched. Tests that depend
on that data pin it here instead of reading it:

* presenter profiles: env ``STARFORGE_PRESENTERS_DIR`` (``starforge.registry.capabilities.ENV_PRESENTERS``)
  points the registry at ``fixtures/presenters/<set>/<id>/profile.json``.
  ``baseline``: every presenter has one approved variant ``v1``.
  ``with_candidate``: the baseline plus ``cy@v1_vrm1`` (the VRM 1.0 roundtrip, :data:`CANDIDATE_VRM`)
  with profile status ``candidate``, which is listed but never final-renderable.
  The env pin reaches CLI / MCP / job subprocesses too.
* loose avatars: env ``STARFORGE_AVATAR_SCAN`` (``starforge.registry.capabilities.ENV_AVATAR_SCAN``). The registry
  also lists every unregistered ``*.vrm`` under ``shared_assets/avatars/`` by file stem, and people keep adding
  work-in-progress VRMs there (e.g. ``vrm_v2/*_sports_v1.vrm``), which would add avatar ids and ``did_you_mean``
  candidates. A presenter pin therefore also pins the scan to :data:`FROZEN_LOOSE_AVATARS`, the v1 set
  (``ada_body``, ``cy_body``, ``spare_body``, ``bo_body``; ``test_registry`` asserts exactly these four), unless
  ``loose_avatars=`` says otherwise (a studio dir, ``"none"``, or :data:`LIVE` for no scan pin).
* renderer backend: env ``STARFORGE_RENDERER`` (``starforge.render.RENDERER_ENV``) pins ``legacy`` or
  ``stage`` for tests that are about one backend rather than about a show's configured default.

Use :func:`pin` as a context manager, or ``start()`` it in ``setUpModule`` and ``stop()`` it in
``tearDownModule`` so the pin never leaks into other test modules of the same process.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT
FIX = ROOT / "fixtures"
PRESENTERS_ENV = "STARFORGE_PRESENTERS_DIR"     # == starforge.registry.capabilities.ENV_PRESENTERS
RENDERER_ENV = "STARFORGE_RENDERER"             # == starforge.render.RENDERER_ENV
AVATAR_SCAN_ENV = "STARFORGE_AVATAR_SCAN"        # == starforge.registry.capabilities.ENV_AVATAR_SCAN
PRESENTER_SETS = ("baseline", "with_candidate")
FROZEN_LOOSE_AVATARS = "shared_assets/avatars/vrm"
LIVE = object()   # loose_avatars=LIVE: leave the scan unpinned
_UNSET = object()

CANDIDATE_VRM = "shared_assets/avatars/vrm_v2/cy_body_vrm1_roundtrip.vrm"
CANDIDATE_ID = "cy@v1_vrm1"
APPROVED_ID = "cy@v1"


def presenters_dir(name: str) -> Path:
    if name not in PRESENTER_SETS:
        raise ValueError(f"unknown fixture presenter set {name!r}; known: {PRESENTER_SETS}")
    return FIX / "presenters" / name


def pin(presenters: str | None = None, renderer: str | None = None, loose_avatars=_UNSET) -> mock._patch:
    """``mock.patch.dict(os.environ, ...)`` pinning a fixture presenter set (plus the loose-avatar scan, see the
    module doc) and/or a renderer backend."""
    env = {}
    if presenters is not None:
        env[PRESENTERS_ENV] = str(presenters_dir(presenters))
        if loose_avatars is _UNSET:
            loose_avatars = FROZEN_LOOSE_AVATARS
    if loose_avatars is not _UNSET and loose_avatars is not LIVE:
        if loose_avatars != "none" and not (ROOT / loose_avatars).is_dir():
            raise ValueError(f"loose_avatars must be a studio dir or 'none', got {loose_avatars!r}")
        env[AVATAR_SCAN_ENV] = str(loose_avatars)
    if renderer is not None:
        if renderer not in ("legacy", "stage"):
            raise ValueError(f"renderer must be legacy or stage, got {renderer!r}")
        env[RENDERER_ENV] = renderer
    return mock.patch.dict(os.environ, env)


def show_config(show_id: str) -> dict:
    """A show's live config, read straight from ``shows/registry.json`` -> its ``config`` file."""
    reg = json.loads((ROOT / "shows" / "registry.json").read_text(encoding="utf-8"))["shows"]
    return json.loads((ROOT / reg[show_id]["config"]).read_text(encoding="utf-8"))


def live_show_backend(show_id: str) -> str:
    """The backend a show's live config selects (``stage.renderer``; the engine default ``legacy`` when unset),
    read from the JSON independently of ``starforge.render``, for tests about show defaults: they read the
    expectation instead of hard-coding it, so a show can be switched without breaking the suite."""
    return (show_config(show_id).get("stage") or {}).get("renderer") or "legacy"
