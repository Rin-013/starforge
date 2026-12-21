"""Starforge Storyboard: approve shots before the shot list goes to final render.

From a planned scene (``plan_shots`` render doc) the storyboard builds:

* a shot table (``starforge.storyboard/1``, :mod:`.table`): shot number, timing, shot type and subjects, the
  camera move read from the stage camera planner (:mod:`.camera`), dialogue, gestures, broadcast graphics with
  their measured screen rectangles (:mod:`.graphics_plan`) and replay inserts;
* panels: fast Workbench clay + outline stills rendered by ``starforge/render/stage_storyboard.py`` (the stage
  backend's own set, actors, poses and camera track), one per static shot and two (start, end) per moving shot,
  cached by content hash; schematic line drawings when Blender is not available;
* pages (3 x 2 captioned panels per 1920x1080 page plus a shot list) and a PDF (:mod:`.compose`);
* an animatic MP4 with the voice mix and burned-in timecode (:mod:`.animatic`);
* a review loop: per-shot notes with RFC 6902 scene patches (:mod:`.notes`), applied through ``patch_scene``
  with ``if_rev``, after which only changed panels re-render (:mod:`.run`).

Front doors: ``starforge.api.storyboard``, ``python -m starforge storyboard <scene> --json`` and the MCP tool
``storyboard``. Pure Python (numpy, Pillow); importing this package imports no renderer and no bpy.
"""
from __future__ import annotations

__all__ = ["table", "camera", "graphics_plan", "compose", "animatic", "notes", "run"]
