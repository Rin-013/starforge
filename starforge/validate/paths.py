"""Path policy for every file an agent names: inside the studio, checked *before* touching the disk.

``inside(arg, root)``    the absolute path for a project-relative (or absolute-inside) argument, or
                         ``None`` when it leaves ``root``. The containment test is lexical
                         (``os.path.normpath``) and runs before :meth:`Path.resolve`, because on Windows
                         ``resolve`` opens the file: a UNC path (``//host/share/x``) would start an SMB
                         connection to that host. UNC, device (``\\\\?\\``, ``\\\\.\\``) and other-drive
                         paths are refused without any filesystem call.
``write_problem(p, root, allowed)``  why ``p`` may not be written (``None`` = allowed). Agents write only
                         under the writable roots (default ``output/``); engine code, show data,
                         presenters, shared assets, production, external code, tests and top-level
                         dot-files are protected (``E_PATH_PROTECTED``).
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path, PurePath
from typing import Any, Iterable

DEFAULT_WRITABLE = ("output",)
PROTECTED = ("shows", "presenters", "shared_assets", "production", "external", "starforge", "tests", "tools",
             "config", "local-llm")


def _is_unc_or_device(s: str) -> bool:
    s2 = s.replace("/", "\\")
    return s2.startswith("\\\\")


def lexical(arg: Any, root: Path) -> str | None:
    """Normalised absolute path string for ``arg`` under ``root`` without any filesystem access."""
    if not isinstance(arg, (str, os.PathLike)):
        return None
    s = os.fspath(arg)
    if not s or "\x00" in s or _is_unc_or_device(s):
        return None
    root_s = os.path.normpath(str(root))
    pp = PurePath(s)
    if pp.drive and os.path.normcase(pp.drive) != os.path.normcase(PurePath(root_s).drive):
        return None
    joined = os.path.normpath(os.path.join(root_s, s))
    if _is_unc_or_device(joined):
        return None
    a, b = os.path.normcase(joined), os.path.normcase(root_s)
    if a != b and not a.startswith(b.rstrip("\\/") + os.sep):
        return None
    return joined


def inside(arg: Any, root: Path) -> Path | None:
    """Resolved path inside ``root`` (lexical check first, then a symlink-aware re-check), else None."""
    lex = lexical(arg, root)
    if lex is None:
        return None
    p = Path(lex).resolve()
    try:
        p.relative_to(Path(root).resolve())
    except ValueError:
        return None
    return p


def write_problem(p: Path, root: Path, writable: Iterable[str] = DEFAULT_WRITABLE) -> str | None:
    """Reason a write to ``p`` (already inside ``root``) is refused, or None when it is allowed."""
    try:
        rel = p.resolve().relative_to(Path(root).resolve())
    except ValueError:
        return "outside the studio folder"
    parts = rel.parts
    if not parts:
        return "the studio root itself"
    top = parts[0]
    if len(parts) == 1:
        return "a file at the top of the studio folder"
    if top.startswith(".") or top.lower() in PROTECTED:
        return f"inside the protected folder {top!r}"
    allowed = [w.strip("/\\") for w in writable if isinstance(w, str) and w.strip("/\\")]
    rel_posix = rel.as_posix().lower()
    if not any(rel_posix == w.lower() or rel_posix.startswith(w.lower().rstrip("/") + "/") for w in allowed):
        return f"outside the writable folders {allowed}"
    return None


def nearby_files(missing: Path, root: Path, pattern: str = "*", *, limit: int = 3000,
                 max_visit: int = 20000) -> list[str]:
    """Project-relative files under the closest existing ancestor of ``missing`` (breadth first, so the
    same folder comes first), filtered by ``pattern`` (fnmatch; several alternatives separated by '|',
    e.g. ``"*.mp4|*.mov"``); did_you_mean ranks them. Never leaves ``root`` and never lists the studio
    root itself."""
    pats = [x.strip().lower() for x in str(pattern).split("|") if x.strip()] or ["*"]
    root = Path(root)
    anc = missing.parent
    while anc != root and anc != anc.parent and not anc.is_dir():
        anc = anc.parent
    if anc == root or root not in anc.parents:
        return []
    out: list[str] = []
    queue, visited = [anc], 0
    while queue and len(out) < limit and visited < max_visit:
        d = queue.pop(0)
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for q in entries:
            visited += 1
            try:
                if q.is_dir():
                    if not q.name.startswith("."):
                        queue.append(q)
                elif any(fnmatch.fnmatch(q.name.lower(), pat) for pat in pats):
                    out.append(q.relative_to(root).as_posix())
            except OSError:
                continue
    return out


__all__ = ["inside", "lexical", "write_problem", "nearby_files", "DEFAULT_WRITABLE", "PROTECTED"]
