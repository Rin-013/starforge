"""Import legacy documents into ``starforge.scene/1`` dicts (validate with ``spec.parse_scene``).

* :func:`from_v3_script`     build_v3 ``script_v3.json`` (schema_version 3; v1 scripts work too)
* :func:`from_v3_timeline`   build_v3 ``timeline.json`` (schema_version 3, resolved times)
* :func:`from_replay_program` a ``starforge.replay`` program.json, wrapped as a one-segment scene

Line-level legacy fields become track entries anchored *exactly* on the line
(``gesture``/``look_at``/``expression``/``camera``/``shot`` at ``<id>.start``, ``sfx_after``/
``event_after`` at ``<id>.end``, ``sfx_under`` from start to end), which is how
``compile.to_v3_script`` finds them again. Every key without a first-class home (and every
mapped key whose value is ``null``) is kept verbatim in an ``x_legacy`` bag, so
``to_v3_script(from_v3_script(x))`` equals ``x`` after canonical JSON with no keys dropped
(:data:`V3_SCRIPT_DROPPED_KEYS` is empty on purpose).

Renderer- or show-specific line fields can be promoted to tracks with data, never code:
``prop_fields`` names line keys that set a prop's state (``{"<key>": "<state>"}`` -> ``tracks.props``),
``flag_fields`` names boolean line keys that fire an event (``{"<key>": true}`` -> ``tracks.events``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .models import SCENE_SCHEMA
from .timeref import ID_RE as _ID

from starforge.project import ROOT

V3_SCRIPT_DROPPED_KEYS: tuple[str, ...] = ()     # nothing is dropped; leftovers ride in x_legacy
V3_TIMELINE_DROPPED_KEYS: tuple[str, ...] = ()
V3_LINE_FIELDS = ("id", "speaker", "text", "tts_text", "seg", "caption", "audio_gain", "pause_before", "overlap",
                  "gesture", "look_at", "expression", "camera", "shot", "sfx_after", "sfx_under", "event_after")
V3_VOICE_FIELDS = {"voice": "prompt", "tempo": "tempo", "licence": "licence", "provisional": "provisional",
                   "engine": "engine"}
_SCRIPT_TOP = ("episode_id", "title", "cast", "lines")
_TIMELINE_TOP = ("title", "mix", "duration", "cast", "lines", "events")
_TIMELINE_LINE = ("id", "speaker", "text", "gesture", "look_at", "expression", "caption", "start", "duration",
                  "audio_path", "seg")


def _read(src: str | Path | Mapping) -> tuple[dict, str | None]:
    if isinstance(src, Mapping):
        return dict(src), None
    p = Path(src)
    p = p if p.is_absolute() else ROOT / p
    return json.loads(p.read_text(encoding="utf-8")), _rel(p)


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return s or "scene"


def cast_from_v3(cast: Mapping[str, Any]) -> list[dict]:
    """v3 ``{speaker: {voice, tempo, licence, ...}}`` (or v1 ``{speaker: "voice"}``) -> scene cast[]."""
    out = []
    for cid, v in cast.items():
        member: dict = {"id": cid, "presenter": cid}
        if isinstance(v, str):
            member["voice"] = v
        elif isinstance(v, Mapping):
            voice: dict = {}
            tts: dict = {}
            for k, val in v.items():
                if k in V3_VOICE_FIELDS and val is not None:
                    voice[V3_VOICE_FIELDS[k]] = val
                else:
                    tts[k] = val
            if tts:
                voice["tts"] = tts
            member["voice"] = voice
        else:  # None, numbers, lists: kept verbatim (a null cast value round-trips as null)
            member["x_legacy"] = {"cast_value": v}
        out.append(member)
    return out


# v3 line key -> (scene field, accepted value check). A value that would not survive the scene model
# unchanged (a bool 'seg', a string 'audio_gain', an int where the model stores floats) stays in
# x_legacy or is marked in LEGACY_META so to_v3_script restores it exactly.
LEGACY_META = "__v3__"
_NUMBER = (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool))
_LINE_MAP = (("tts_text", "tts_text", lambda v: isinstance(v, str)),
             ("seg", "segment", lambda v: isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))),
             ("caption", "caption", lambda v: isinstance(v, str)),
             ("audio_gain", "gain", _NUMBER), ("pause_before", "pause_before", _NUMBER),
             ("overlap", "overlap_prev", _NUMBER))
_FLOAT_FIELDS = ("audio_gain", "pause_before", "overlap")


def _line_tracks(line: Mapping, tracks: dict, *, prop_fields: Iterable[str], flag_fields: Iterable[str],
                 with_camera: bool, with_sfx: bool) -> set[str]:
    """Append track entries for one legacy line; returns the keys consumed."""
    lid, spk = line["id"], line["speaker"]
    start, end = f"{lid}.start", f"{lid}.end"
    used = set()

    def has(k):
        return line.get(k) is not None

    if has("gesture"):
        tracks["gestures"].append({"actor": spk, "at": start, "gesture": line["gesture"]})
        used.add("gesture")
    if has("look_at"):
        tracks["gaze"].append({"actor": spk, "at": start, "target": line["look_at"]})
        used.add("look_at")
    if has("expression"):
        tracks["expressions"].append({"actor": spk, "from": start, "to": end, "expression": line["expression"]})
        used.add("expression")
    if with_camera and (has("camera") or has("shot")):
        lock = {"at": start}
        for k in ("camera", "shot"):
            if has(k):
                lock[k] = line[k]
                used.add(k)
        tracks["camera"]["locks"].append(lock)
    if with_sfx:
        if has("sfx_after"):
            tracks["sfx"].append({"at": end, "name": line["sfx_after"]})
            used.add("sfx_after")
        if has("sfx_under"):
            tracks["sfx"].append({"at": start, "to": end, "name": line["sfx_under"], "mode": "under"})
            used.add("sfx_under")
        if has("event_after"):
            tracks["events"].append({"at": end, "type": line["event_after"]})
            used.add("event_after")
    for k in prop_fields:
        v = line.get(k)
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and k not in V3_LINE_FIELDS:
            tracks["props"].append({"at": start, "prop": k, "state": v})
            used.add(k)
    for k in flag_fields:
        if line.get(k) is True and k not in V3_LINE_FIELDS:
            tracks["events"].append({"at": start, "type": k})
            used.add(k)
    return used


def _empty_tracks() -> dict:
    return {"gestures": [], "expressions": [], "gaze": [], "motion": [], "camera": {"locks": []}, "props": [],
            "sfx": [], "graphics": [], "replay": [], "broll": [], "events": []}


def _prune(tracks: dict) -> dict:
    out = {k: v for k, v in tracks.items() if v not in ([], {})}
    if out.get("camera") == {"locks": []}:
        out.pop("camera")
    return out


def _declare_props(scene: dict, tracks: dict) -> None:
    """Declare as scene props the gaze targets that are not cast ids or 'camera', plus prop-state props."""
    cast = {c["id"] for c in scene.get("cast", [])}
    names = [g["target"] for g in tracks["gaze"] if isinstance(g.get("target"), str)]
    names += [p["prop"] for p in tracks["props"]]
    props = [n for n in dict.fromkeys(names) if n not in cast and n != "camera" and _ID.match(n)]
    if props:
        scene["props"] = [{"id": n} for n in props]


def from_v3_script(src: str | Path | Mapping, *, scene_id: str | None = None, show: str | None = None,
                   prop_fields: Iterable[str] = (), flag_fields: Iterable[str] = ()) -> dict:
    """``script_v3.json`` -> scene dict. ``prop_fields``/``flag_fields``: see the module docstring."""
    doc, path = _read(src)
    prop_fields, flag_fields = tuple(prop_fields), tuple(flag_fields)
    tracks = _empty_tracks()
    lines = []
    for raw in doc.get("lines", []):
        line: dict = {"id": raw.get("id"), "speaker": raw.get("speaker"), "text": raw.get("text")}
        used = {"id", "speaker", "text"} | _line_tracks(raw, tracks, prop_fields=prop_fields,
                                                        flag_fields=flag_fields, with_camera=True, with_sfx=True)
        ints = []
        for src_key, dst, ok in _LINE_MAP:
            if raw.get(src_key) is not None and ok(raw[src_key]):
                line[dst] = raw[src_key]
                used.add(src_key)
                if src_key in _FLOAT_FIELDS and isinstance(raw[src_key], int):
                    ints.append(src_key)
        rest = {k: v for k, v in raw.items() if k not in used}
        if ints:
            rest[LEGACY_META] = {"int": ints}
        if rest:
            line["x_legacy"] = rest
        lines.append(line)
    legacy = {k: v for k, v in doc.items() if k not in _SCRIPT_TOP}
    meta = {"absent": [k for k in ("schema_version", "episode_id", "title", "cast") if k not in doc],
            "null": [k for k in ("episode_id", "title", "cast") if k in doc and doc[k] is None]}
    meta = {k: v for k, v in meta.items() if v}
    if meta:
        legacy[LEGACY_META] = meta
    scene: dict = {"schema": SCENE_SCHEMA,
                   "id": scene_id or str(doc.get("episode_id") or _slug(doc.get("title") or ""))}
    if doc.get("title") is not None:
        scene["title"] = doc["title"]
    if doc.get("episode_id") is not None:
        scene["episode"] = doc["episode_id"]
    if show:
        scene["show"] = show
    prov = {"source": f"script_v3:{path}" if path else "script_v3"}
    if isinstance(doc.get("provenance"), str):
        prov["notes"] = doc["provenance"]
    scene["provenance"] = prov
    scene["cast"] = cast_from_v3(doc.get("cast") or {})
    _declare_props(scene, tracks)
    scene["lines"] = lines
    scene["tracks"] = _prune(tracks)
    scene["x_legacy"] = {"v3_script": legacy}
    return scene


def from_v3_timeline(src: str | Path | Mapping, *, scene_id: str | None = None, show: str | None = None) -> dict:
    """build_v3 ``timeline.json`` -> scene dict with resolved ``lines[].timing`` and numeric-time tracks.

    Line gesture/look_at/expression are anchored on the line like the script importer. Timeline
    events map to ``tracks.camera.locks`` (``camera``), ``tracks.sfx`` (``sfx``) and generic
    ``tracks.events`` (any other type, parameters kept in ``params``). The derived per-line ``shot``
    and all other leftovers stay in ``x_legacy``.
    """
    doc, path = _read(src)
    tracks = _empty_tracks()
    lines = []
    for raw in doc.get("lines", []):
        line: dict = {"id": raw.get("id"), "speaker": raw.get("speaker"), "text": raw.get("text")}
        used = {"id", "speaker", "text"} | _line_tracks(raw, tracks, prop_fields=(), flag_fields=(),
                                                        with_camera=False, with_sfx=False)
        if raw.get("seg") is not None:
            line["segment"] = raw["seg"]
            used.add("seg")
        if raw.get("caption") is not None:
            line["caption"] = raw["caption"]
            used.add("caption")
        if raw.get("start") is not None and raw.get("duration") is not None:
            line["timing"] = {"start": raw["start"], "duration": raw["duration"]}
            used |= {"start", "duration"}
            if raw.get("audio_path") is not None:
                line["timing"]["audio"] = raw["audio_path"]
                used.add("audio_path")
        rest = {k: v for k, v in raw.items() if k not in used}
        if rest:
            line["x_legacy"] = rest
        lines.append(line)
    for ev in doc.get("events", []):
        ev = dict(ev)
        typ, t = ev.pop("type", None), ev.pop("time", None)
        if typ == "camera" and ev.get("shot") is not None:
            entry: dict = {"at": t, "shot": ev.pop("shot")}
            if ev:
                entry["x_legacy"] = ev
            tracks["camera"]["locks"].append(entry)
        elif typ == "sfx" and ev.get("name") is not None:
            entry = {"at": t, "name": ev.pop("name")}
            if ev:
                entry["x_legacy"] = ev
            tracks["sfx"].append(entry)
        else:
            entry = {"at": t, "type": typ}
            if ev:
                entry["params"] = ev
            tracks["events"].append(entry)
    legacy = {k: v for k, v in doc.items() if k not in _TIMELINE_TOP}
    scene: dict = {"schema": SCENE_SCHEMA, "id": scene_id or _slug(doc.get("title", "timeline"))}
    if doc.get("title") is not None:
        scene["title"] = doc["title"]
    if show:
        scene["show"] = show
    if doc.get("duration") is not None:
        scene["duration"] = doc["duration"]
    scene["provenance"] = {"source": f"timeline_v3:{path}" if path else "timeline_v3"}
    scene["cast"] = cast_from_v3(doc.get("cast") or {})
    if not scene["cast"]:
        scene["cast"] = [{"id": s, "presenter": s} for s in dict.fromkeys(ln["speaker"] for ln in lines)]
    _declare_props(scene, tracks)
    scene["lines"] = lines
    if tracks["camera"]["locks"]:
        tracks["camera"]["auto"] = "none"
    scene["tracks"] = _prune(tracks)
    if doc.get("mix") is not None:
        scene["audio"] = {"mix": doc["mix"]}
    scene["x_legacy"] = {"v3_timeline": legacy}
    return scene


def from_replay_program(src: str | Path | Mapping, *, scene_id: str | None = None, embed: bool = True,
                        layout: str = "fullscreen") -> dict:
    """Wrap a replay ``program.json`` as a one-segment scene (``tracks.replay[0]`` at t=0).

    ``embed=True`` stores the program object verbatim (lossless; see
    ``compile.to_replay_program``); ``embed=False`` stores its project-relative path (needs a path).
    Presenters the program references (gesture / lower_third events) become the cast.
    """
    doc, path = _read(src)
    if not embed and path is None:
        raise ValueError("embed=False needs a program path, not a dict")
    clip = doc.get("clip") or {}
    sid = scene_id or _slug(f"replay-{clip.get('id') or doc.get('title') or 'program'}")
    presenters = [e["presenter"] for e in doc.get("events", []) + doc.get("portrait_events", [])
                  if isinstance(e, Mapping) and isinstance(e.get("presenter"), str)]
    scene: dict = {"schema": SCENE_SCHEMA, "id": sid}
    if doc.get("title") is not None:
        scene["title"] = doc["title"]
    if doc.get("show") is not None:
        scene["show"] = doc["show"]
    if doc.get("duration") is not None:
        scene["duration"] = doc["duration"]
    scene["provenance"] = {"source": f"replay_program:{path}" if path else "replay_program"}
    scene["cast"] = [{"id": p, "presenter": p} for p in dict.fromkeys(presenters)]
    scene["tracks"] = {"replay": [{"at": 0, "program": doc if embed else path, "layout": layout}]}
    return scene
