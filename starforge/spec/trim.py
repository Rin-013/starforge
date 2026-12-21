"""Cut a scene down to a run of its lines (tool ``trim_scene``), keeping everything that belongs to them.

    new, report = trim_lines(scene, first="s2t1", last="s1c1")

Times stay on the original program clock (line ``timing`` and numeric track times are not shifted), so
imported line audio and the original ``audio.mix`` still line up; plan_shots cuts a mix that is longer
than the trimmed scene (``W_PLAN_MIX_TRIMMED``). A track entry, marker or lighting mood is kept when every
line it refers to (directly or through markers) is kept and its start falls inside the kept window; the
camera shot that is active when the window opens is carried in at the window start, so the first frame
is framed as before. ``duration`` becomes the end of the last kept line plus ``tail`` seconds.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

from . import timeref as _tr

TAIL_S = 1.0
LEAD_S = 0.5


class TrimError(ValueError):
    def __init__(self, message: str, path: str = "", got: Any = None, did_you_mean: list | None = None):
        super().__init__(message)
        self.path, self.got, self.did_you_mean = path, got, did_you_mean


def _lines_of(ref: Any, markers: Mapping, seen: tuple = ()) -> set | None:
    """Line ids a time ref depends on (through markers too); None when it cannot be parsed."""
    try:
        r = _tr.parse(ref)
    except _tr.TimeRefError:
        return None
    if r.kind == "line":
        return {r.line}
    if r.kind == "marker":
        if r.marker in seen or r.marker not in markers:
            return None
        m = markers[r.marker]
        at = m.get("at") if isinstance(m, Mapping) else m
        return _lines_of(at, markers, seen + (r.marker,))
    return set()


def trim_lines(doc: Mapping, *, first: str | None = None, last: str | None = None, lines: list | None = None,
               tail: float = TAIL_S) -> tuple[dict, dict]:
    """(trimmed scene, report {kept_lines, window, duration, dropped: {container: n}, carried})."""
    src = [ln for ln in doc.get("lines") or [] if isinstance(ln, Mapping)]
    ids = [ln.get("id") for ln in src]
    if lines is not None:
        bad = [x for x in lines if x not in ids]
        if bad:
            import difflib
            raise TrimError(f"unknown line id {bad[0]!r}; the scene has {ids[:12]}{'...' if len(ids) > 12 else ''}",
                            "/lines", bad[0], difflib.get_close_matches(str(bad[0]), [str(i) for i in ids], n=3))
        keep = [i for i in ids if i in set(lines)]
    else:
        for name, v in (("from_line", first), ("to_line", last)):
            if v is not None and v not in ids:
                import difflib
                raise TrimError(f"{name} {v!r} is not a line id of this scene", f"/{name}", v,
                                difflib.get_close_matches(str(v), [str(i) for i in ids], n=3))
        a = ids.index(first) if first is not None else 0
        b = ids.index(last) if last is not None else len(ids) - 1
        if a > b:
            raise TrimError(f"from_line {first!r} comes after to_line {last!r}", "/from_line", first)
        keep = ids[a:b + 1]
    if not keep:
        raise TrimError("no lines would be left", "/lines")
    kept = set(keep)
    table = _tr.cue_table_from_lines(src)
    markers = doc.get("markers") if isinstance(doc.get("markers"), Mapping) else {}
    timed = all(i in table for i in keep)
    if timed:
        w0 = 0.0 if keep[0] == ids[0] else max(0.0, table[keep[0]]["start"] - LEAD_S)
        w1 = max(table[i]["end"] for i in keep) + float(tail)
    else:
        w0, w1 = 0.0, None

    def t_of(ref: Any) -> float | None:
        try:
            return _tr.resolve(ref, table, markers)
        except Exception:
            return None

    def keep_entry(entry: Mapping, keys: tuple) -> bool:
        refs = [entry.get(k) for k in keys if entry.get(k) is not None and not isinstance(entry.get(k), list)]
        for ref in refs:
            dep = _lines_of(ref, markers)
            if dep is None or not dep <= kept:
                return False
        start = next((entry.get(k) for k in ("at", "from") if entry.get(k) is not None), None)
        if start is None or not timed:
            return True
        t = t_of(start)
        return t is None or (w0 - 1e-6 <= t < w1)

    out = copy.deepcopy(dict(doc))
    dropped: dict = {}
    carried: list = []
    out["lines"] = [copy.deepcopy(ln) for ln in src if ln.get("id") in kept]
    if markers:
        newm = {}
        for mid, m in markers.items():
            if keep_entry(m if isinstance(m, Mapping) else {"at": m}, ("at",)):
                newm[mid] = copy.deepcopy(m)
            else:
                dropped["markers"] = dropped.get("markers", 0) + 1
        out["markers"] = newm
    tracks = out.get("tracks") if isinstance(out.get("tracks"), Mapping) else None
    if tracks is not None:
        for name, keys in _tr.TRACK_TIME_KEYS.items():
            items = tracks.get(name)
            if isinstance(items, list):
                new = [e for e in items if not isinstance(e, Mapping) or keep_entry(e, keys)]
                if len(new) != len(items):
                    dropped[f"tracks.{name}"] = len(items) - len(new)
                tracks[name] = new
        cam = tracks.get("camera")
        if isinstance(cam, Mapping) and isinstance(cam.get("locks"), list):
            locks = cam["locks"]
            new = [lk for lk in locks if not isinstance(lk, Mapping) or keep_entry(lk, ("at", "to"))]
            if timed and w0 > 0:
                # the shot already on screen when the window opens is carried in at the window start
                before = [(t_of(lk.get("at")), lk) for lk in locks if isinstance(lk, Mapping) and lk not in new]
                before = [(t, lk) for t, lk in before if t is not None and t < w0]
                if before and not any(isinstance(lk, Mapping) and (t_of(lk.get("at")) or 0) <= w0 + 1e-6
                                      for lk in new):
                    t, lk = max(before, key=lambda x: x[0])
                    c = {k: copy.deepcopy(v) for k, v in lk.items() if k not in ("to",)}
                    c["at"] = round(w0, 6)
                    new.insert(0, c)
                    carried.append({"from": t, "shot": c.get("shot") or c.get("camera")})
            if len(new) - len(carried) != len(locks):
                dropped["tracks.camera.locks"] = len(locks) - (len(new) - len(carried))
            cam["locks"] = new
    light = out.get("lighting") if isinstance(out.get("lighting"), Mapping) else None
    if light is not None and isinstance(light.get("moods"), list):
        moods = light["moods"]
        light["moods"] = [m for m in moods if not isinstance(m, Mapping) or keep_entry(m, ("at",))]
        if len(light["moods"]) != len(moods):
            dropped["lighting.moods"] = len(moods) - len(light["moods"])
    if timed:
        out["duration"] = round(w1, 6)
    else:
        out.pop("duration", None)
    out["rev"] = 0
    report = {"kept_lines": keep, "removed_lines": len(ids) - len(keep), "timed": timed,
              "window": [round(w0, 3), round(w1, 3)] if timed else None, "duration": out.get("duration"),
              "dropped": dropped, "carried_shot": carried or None}
    return out, report


__all__ = ["trim_lines", "TrimError", "TAIL_S"]
