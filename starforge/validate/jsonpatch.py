"""Minimal RFC 6901 JSON Pointer + RFC 6902 JSON Patch (add, remove, replace, move, copy, test).

    from starforge.validate.jsonpatch import apply_patch, resolve_pointer, PatchError
    new = apply_patch(doc, [{"op": "replace", "path": "/tracks/gestures/0/gesture", "value": "nod"}])

``apply_patch`` never mutates its input: it works on a deep copy and is all-or-nothing (a failing
operation raises :class:`PatchError` and the caller's document is untouched). ``PatchError`` carries
an Issue dict whose ``path`` points into the *patch* (``/3/path`` = the 4th operation's path).
"""
from __future__ import annotations

import copy
from typing import Any

OPS = ("add", "remove", "replace", "move", "copy", "test")
_MISSING = object()


class PatchError(ValueError):
    """A patch operation failed. ``issue`` is an Issue dict (code E_PATCH_*), ``index`` the op index."""

    def __init__(self, code: str, message: str, *, index: int | None = None, field: str = "", got: Any = None):
        self.code = code
        self.index = index
        path = "" if index is None else f"/{index}" + (f"/{field}" if field else "")
        self.issue = {"code": code, "severity": "error", "path": path, "message": message, "auto_fixable": False,
                      "source": "starforge.validate.jsonpatch"}
        if got is not None:
            self.issue["got"] = got
        super().__init__(f"{code} at {path or '/'}: {message}")


def escape(token: Any) -> str:
    """Escape one reference token (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return str(token).replace("~", "~0").replace("/", "~1")


def pointer(parts) -> str:
    """JSON Pointer from a sequence of keys / indexes."""
    return "".join("/" + escape(p) for p in parts)


def split_pointer(ptr: str) -> list[str]:
    """Reference tokens of a JSON Pointer ('' = whole document). Raises ValueError on bad syntax."""
    if not isinstance(ptr, str):
        raise ValueError(f"JSON Pointer must be a string, got {type(ptr).__name__}")
    if ptr == "":
        return []
    if not ptr.startswith("/"):
        raise ValueError(f"JSON Pointer {ptr!r} must be empty or start with '/'")
    return [t.replace("~1", "/").replace("~0", "~") for t in ptr[1:].split("/")]


def _index(container: list, token: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise KeyError(f"{token!r} is not an array index")
    i = int(token)
    if i > len(container) or (i == len(container) and not allow_end):
        raise KeyError(f"index {i} is out of range (length {len(container)})")
    return i


def resolve_pointer(doc: Any, ptr: str, default: Any = _MISSING) -> Any:
    """The value at ``ptr``. Raises KeyError when absent unless ``default`` is given."""
    node = doc
    try:
        for tok in split_pointer(ptr):
            if isinstance(node, dict):
                node = node[tok]
            elif isinstance(node, list):
                node = node[_index(node, tok, allow_end=False)]
            else:
                raise KeyError(f"cannot descend into {type(node).__name__} at {tok!r}")
    except (KeyError, ValueError) as e:
        if default is not _MISSING:
            return default
        raise KeyError(f"{ptr!r}: {e}") from None
    return node


def _parent(doc: Any, ptr: str) -> tuple[Any, str]:
    toks = split_pointer(ptr)
    if not toks:
        raise KeyError("the whole document has no parent")
    parent = resolve_pointer(doc, pointer_from_tokens(toks[:-1]))
    if not isinstance(parent, (dict, list)):
        raise KeyError(f"parent of {ptr!r} is a {type(parent).__name__}, not an object or array")
    return parent, toks[-1]


def pointer_from_tokens(toks: list[str]) -> str:
    return "".join("/" + escape(t) for t in toks)


def _add(doc: Any, ptr: str, value: Any) -> Any:
    if ptr == "":
        return value
    parent, tok = _parent(doc, ptr)
    if isinstance(parent, dict):
        parent[tok] = value
    else:
        parent.insert(_index(parent, tok, allow_end=True), value)
    return doc


def _remove(doc: Any, ptr: str) -> tuple[Any, Any]:
    if ptr == "":
        raise KeyError("cannot remove the whole document")
    parent, tok = _parent(doc, ptr)
    if isinstance(parent, dict):
        if tok not in parent:
            raise KeyError(f"{ptr!r} does not exist")
        return doc, parent.pop(tok)
    return doc, parent.pop(_index(parent, tok, allow_end=False))


def apply_op(doc: Any, op: dict, index: int | None = None) -> Any:
    """Apply one operation in place (returns the possibly-replaced root)."""
    if not isinstance(op, dict):
        raise PatchError("E_PATCH_INVALID", "each patch operation must be an object", index=index)
    name = op.get("op")
    if name not in OPS:
        import difflib
        dym = difflib.get_close_matches(str(name), OPS, n=1)
        raise PatchError("E_PATCH_INVALID", f"unknown op {name!r}; allowed {list(OPS)}"
                         + (f"; did you mean {dym[0]!r}?" if dym else ""), index=index, field="op", got=name)
    path = op.get("path")
    if not isinstance(path, str):
        raise PatchError("E_PATCH_INVALID", "'path' must be a JSON Pointer string", index=index, field="path", got=path)
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchError("E_PATCH_INVALID", f"'{name}' needs a 'value'", index=index, field="value")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise PatchError("E_PATCH_INVALID", f"'{name}' needs a 'from' JSON Pointer", index=index, field="from")
    try:
        if name == "add":
            return _add(doc, path, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(doc, path)[0]
        if name == "replace":
            resolve_pointer(doc, path)
            if path == "":
                return copy.deepcopy(op["value"])
            doc, _ = _remove(doc, path)
            return _add(doc, path, copy.deepcopy(op["value"]))
        if name == "move":
            src = op["from"]
            if path != src and path.startswith(src + "/"):
                raise KeyError(f"cannot move {src!r} into its own child {path!r}")
            doc, value = _remove(doc, src)
            return _add(doc, path, value)
        if name == "copy":
            return _add(doc, path, copy.deepcopy(resolve_pointer(doc, op["from"])))
        # test
        actual = resolve_pointer(doc, path)
        if actual != op["value"] or isinstance(actual, bool) != isinstance(op["value"], bool):
            raise PatchError("E_PATCH_TEST_FAILED", f"test failed at {path!r}: expected {op['value']!r}, "
                             f"found {actual!r}", index=index, field="value", got=actual)
        return doc
    except PatchError:
        raise
    except (KeyError, ValueError, IndexError) as e:
        msg = e.args[0] if e.args else str(e)
        raise PatchError("E_PATCH_PATH", f"{name} {path!r} failed: {msg}", index=index, field="path",
                         got=path) from None


def apply_patch(doc: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch to a deep copy of ``doc``; all-or-nothing. Raises :class:`PatchError`."""
    if not isinstance(patch, list):
        raise PatchError("E_PATCH_INVALID", "a JSON Patch is a list of operations", got=type(patch).__name__)
    out = copy.deepcopy(doc)
    for i, op in enumerate(patch):
        out = apply_op(out, op, i)
    return out


__all__ = ["apply_patch", "apply_op", "resolve_pointer", "split_pointer", "pointer", "escape", "PatchError", "OPS"]
