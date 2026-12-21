"""Machine-readable lip-sync errors (the Issue shape of starforge.validate).

Every failure an agent can hit carries a stable ``code``, a JSON Pointer ``path`` into the
call's arguments (``/wav``, ``/text``, ``/backend``, ``/fps``...), a human ``message`` and,
when the engine can tell, ``did_you_mean`` plus a JSON Patch ``fix`` (RFC 6902) against the
same argument object. No bare KeyError/OSError reaches the caller.
"""
from __future__ import annotations

from typing import Any

# exit codes shared with the CLI (0 ok, 2 invalid input, 4 runtime missing; 1 backend failure)
EXIT_OK, EXIT_BACKEND_FAILED, EXIT_INVALID, EXIT_RUNTIME_MISSING = 0, 1, 2, 4

ISSUE_CODES: dict[str, str] = {
    "E_LIPSYNC_WAV_NOT_FOUND": "The audio file does not exist.",
    "E_LIPSYNC_WAV_UNREADABLE": "The audio file exists but is not readable audio (WAV/OGG/FLAC).",
    "E_LIPSYNC_WAV_EMPTY": "The audio file has no samples.",
    "E_LIPSYNC_BAD_TEXT": "The transcript is not a string.",
    "E_LIPSYNC_BAD_FPS": "frames_fps must be an integer from 1 to 240.",
    "E_LIPSYNC_BAD_LINE_ID": "line_id must be a non-empty string without whitespace.",
    "E_LIPSYNC_UNKNOWN_BACKEND": "The lip-sync backend name is not known.",
    "E_LIPSYNC_BACKEND_MISSING": "The backend executable is not installed in the studio.",
    "E_LIPSYNC_BACKEND_FAILED": "The backend ran but reported an error or produced no result.",
    "E_LIPSYNC_BAD_OUTPUT": "The backend output could not be parsed or failed sanity checks.",
    "E_LIPSYNC_MAP_INVALID": "The viseme mapping table is malformed.",
    "E_VISEMES_SCHEMA": "A starforge.visemes/1 document does not match its JSON Schema.",
    "W_LIPSYNC_BACKEND_WARNING": "The backend logged a warning (for example an unknown dialog word).",
}


def issue(code: str, message: str, *, path: str = "", severity: str | None = None, got: Any = None,
          did_you_mean: list[str] | None = None, fix: list[dict] | None = None) -> dict:
    """One Issue dict: {code, severity, path, message, got?, did_you_mean?, fix?, auto_fixable}."""
    out: dict[str, Any] = {"code": code, "severity": severity or ("warning" if code.startswith("W_") else "error"),
                           "path": path, "message": message}
    if got is not None:
        out["got"] = got
    if did_you_mean:
        out["did_you_mean"] = list(did_you_mean)
    if fix:
        out["fix"] = fix
    out["auto_fixable"] = bool(fix) and bool(did_you_mean) and len(did_you_mean) == 1
    return out


class LipsyncError(Exception):
    """Raised by starforge.lipsync; ``.issues`` is a non-empty list of Issue dicts."""

    def __init__(self, code: str, message: str, *, path: str = "", exit_code: int = EXIT_INVALID, **kw):
        self.issues = [issue(code, message, path=path, **kw)]
        self.code = code
        self.message = message
        self.path = path
        self.exit_code = exit_code
        super().__init__(f"{code}: {message}")

    def to_dict(self) -> dict:
        return {"ok": False, "issues": self.issues}
