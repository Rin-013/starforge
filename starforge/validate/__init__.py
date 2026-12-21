"""Validation with machine-readable Issues and JSON-Patch fixes.

    from starforge.validate import validate_scene, apply_fixes, Issue
    issues = validate_scene(doc, level="plan")          # list[Issue]; never raises for bad input
    fixed, applied, skipped = apply_fixes(doc, issues)  # applies auto_fixable patches only

Every Issue has a stable ``code`` (catalogue: ``starforge/schemas/issue_codes.json``), a JSON
Pointer ``path``, a human ``message`` and, when the engine can tell, ``did_you_mean`` and an RFC
6902 ``fix``. ``starforge.validate.jsonpatch`` is the dependency-free patch implementation.
Importing this package never imports a renderer, numpy, warp, torch, bpy or newton.
"""
from __future__ import annotations

from .issues import CODES_PATH, Issue, as_issues, catalogue, counts, make, problems_to_issues, suggest, to_dicts
from .jsonpatch import PatchError, apply_patch, resolve_pointer
from .scene import LEVELS, apply_fixes, has_errors, validate_scene

__all__ = ["validate_scene", "apply_fixes", "has_errors", "Issue", "make", "suggest", "as_issues", "to_dicts",
           "counts", "problems_to_issues", "catalogue", "CODES_PATH", "LEVELS", "apply_patch", "resolve_pointer",
           "PatchError"]
