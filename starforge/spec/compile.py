"""Compile a ``starforge.scene/1`` scene into the formats the existing stages read.

* :func:`to_v3_script`   build_v3 TTS-stage script (interface I7). Lossless inverse of
                          ``importers.from_v3_script``.
* :func:`to_render_doc`  ``starforge.render/1`` render doc (interface I2): a superset of build_v3
                          ``timeline.json`` v3, so existing v3 readers keep working.
* :func:`resolved_from_timeline` the ``resolved`` input of ``to_render_doc`` from a build_v3 timeline.
* :func:`to_replay_program` the embedded replay program of a wrapped replay scene.
* :func:`resolve_replay_program` a scene replay program with its event time refs resolved against the real
                          line timing / words, on the program's own clock (input of the replay exporter).
                          A replay cue's ``frames`` (the exported bundle) becomes a frame-feed
                          ``overlays.replay`` entry that the stage backend plays on a set screen.

Track entries reach a v3 line field only when anchored exactly on that line (``<id>.start`` for
gesture/look_at/expression/camera/shot/prop fields/flag events, ``<id>.end`` for sfx_after and
event_after). Everything v3 cannot express is reported (``W_V3_UNREPRESENTABLE`` /
``W_V3_LOSSY`` Issues appended to ``report``) instead of being silently dropped.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping

from . import timeref as _tr
from .importers import LEGACY_META as _LEGACY_META
from .models import Scene

from starforge.project import ROOT
RENDER_SCHEMA = "starforge.render/1"
RENDER_SCHEMA_VERSION = 4


def _scene(scene: Scene | Mapping) -> Scene:
    if isinstance(scene, Scene):
        return scene
    from . import parse_scene
    return parse_scene(scene)


def _plain(model) -> Any:
    return model.model_dump(mode="json", by_alias=True, exclude_none=True) if model is not None else None


def _warn(report, code: str, path: str, message: str, **extra) -> None:
    if report is not None:
        report.append({"code": code, "severity": "warning", "path": path, "message": message,
                       "auto_fixable": False, "source": "starforge.spec.compile", **extra})


def _anchor(ref: Any) -> tuple[str, str] | None:
    """(line_id, edge) when ``ref`` is exactly '<line>.start' or '<line>.end'."""
    if ref is None:
        return None
    try:
        r = _tr.parse(ref)
    except _tr.TimeRefError:
        return None
    if r.kind == "line" and r.word is None and r.word_index is None and r.offset == 0:
        return r.line, r.edge
    return None


class _Attach:
    """Index of track entries anchored on line edges; each entry is attached at most once."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.used: set[tuple[str, int]] = set()
        self.idx: dict[tuple, list[tuple[str, int, Any]]] = {}
        t = scene.tracks
        groups = {"gestures": (t.gestures, "at"), "gaze": (t.gaze, "at"), "expressions": (t.expressions, "from_"),
                  "locks": (t.camera.locks, "at"), "sfx": (t.sfx, "at"), "events": (t.events, "at"),
                  "props": (t.props, "at")}
        for name, (items, attr) in groups.items():
            for i, ent in enumerate(items):
                a = _anchor(getattr(ent, attr))
                if a:
                    self.idx.setdefault((name,) + a, []).append((name, i, ent))

    def take(self, name: str, line: str, edge: str, pred=lambda e: True):
        for key in self.idx.get((name, line, edge), []):
            if (key[0], key[1]) not in self.used and pred(key[2]):
                self.used.add((key[0], key[1]))
                return key[1], key[2]
        return None, None


_PATHS = {"gestures": "/tracks/gestures", "gaze": "/tracks/gaze", "expressions": "/tracks/expressions",
          "locks": "/tracks/camera/locks", "sfx": "/tracks/sfx", "events": "/tracks/events", "props": "/tracks/props"}


def _line_fields(scene: Scene, line, att: _Attach, report, *, camera: bool, sfx: bool) -> dict:
    """v3 line fields recovered from anchored track entries."""
    lid, spk = line.id, line.speaker
    out: dict = {}
    i, g = att.take("gestures", lid, "start", lambda e: e.actor == spk)
    if g is not None:
        out["gesture"] = g.gesture
        if g.target is not None or g.hold is not None or g.intensity is not None:
            _warn(report, "W_V3_LOSSY", f"/tracks/gestures/{i}", "v3 keeps only the gesture name")
    i, z = att.take("gaze", lid, "start", lambda e: e.actor == spk and isinstance(e.target, str))
    if z is not None:
        out["look_at"] = z.target
        if z.to is not None or z.hold is not None:
            _warn(report, "W_V3_LOSSY", f"/tracks/gaze/{i}", "v3 keeps only the gaze target")
    i, x = att.take("expressions", lid, "start", lambda e: e.actor == spk)
    if x is not None:
        out["expression"] = x.expression
        if x.weight is not None or _anchor(x.to) != (lid, "end"):
            _warn(report, "W_V3_LOSSY", f"/tracks/expressions/{i}", "v3 expressions span exactly one line at weight 1")
    if camera:
        i, lk = att.take("locks", lid, "start")
        if lk is not None:
            if lk.camera is not None:
                out["camera"] = lk.camera
            if lk.shot is not None:
                out["shot"] = lk.shot
            if lk.to is not None or lk.min_hold is not None:
                _warn(report, "W_V3_LOSSY", f"/tracks/camera/locks/{i}", "v3 keeps only camera/shot")
    for _ in range(len(scene.tracks.props) if camera else 0):
        i, p = att.take("props", lid, "start")
        if p is None:
            break
        out[p.prop] = p.state
    if sfx:
        _, s = att.take("sfx", lid, "end", lambda e: e.mode in (None, "hit"))
        if s is not None:
            out["sfx_after"] = s.name
        _, s = att.take("sfx", lid, "start", lambda e: e.mode == "under" and _anchor(e.to) == (lid, "end"))
        if s is not None:
            out["sfx_under"] = s.name
        _, ev = att.take("events", lid, "end", lambda e: not e.params)
        if ev is not None:
            out["event_after"] = ev.type
        while True:
            _, ev = att.take("events", lid, "start", lambda e: not e.params)
            if ev is None:
                break
            out[ev.type] = True
    return out


def _report_unused(att: _Attach, report) -> None:
    t = att.scene.tracks
    for name, items in (("gestures", t.gestures), ("gaze", t.gaze), ("expressions", t.expressions),
                        ("locks", t.camera.locks), ("sfx", t.sfx), ("events", t.events), ("props", t.props)):
        for i in range(len(items)):
            if (name, i) not in att.used:
                _warn(report, "W_V3_UNREPRESENTABLE", f"{_PATHS[name]}/{i}",
                      "not anchored exactly on a line edge (or a duplicate); the v3 script cannot carry it")
    for name in ("motion", "graphics", "replay", "broll"):
        for i in range(len(getattr(t, name))):
            _warn(report, "W_V3_UNREPRESENTABLE", f"/tracks/{name}/{i}", f"v3 scripts have no {name} track")


def cast_to_v3(scene: Scene) -> dict:
    out = {}
    for c in scene.cast:
        v = c.voice
        if c.x_legacy and "cast_value" in c.x_legacy:
            out[c.id] = c.x_legacy["cast_value"]
        elif v is None or isinstance(v, str):
            out[c.id] = v if v is not None else {}
        else:
            d: dict = {}
            for src, dst in (("prompt", "voice"), ("engine", "engine"), ("tempo", "tempo"), ("licence", "licence"),
                             ("provisional", "provisional")):
                if getattr(v, src) is not None:
                    d[dst] = getattr(v, src)
            d.update(v.tts or {})
            out[c.id] = d
    return out


def to_v3_script(scene: Scene | Mapping, *, report: list | None = None) -> dict:
    """Scene -> build_v3 ``script_v3.json`` dict. Pass ``report=[]`` to collect lossy-export warnings."""
    s = _scene(scene)
    legacy = dict((s.x_legacy or {}).get("v3_script") or {})
    meta = legacy.pop(_LEGACY_META, None) or {}
    absent, null = set(meta.get("absent") or ()), set(meta.get("null") or ())
    out: dict = {"schema_version": 3, **legacy}
    out["episode_id"] = s.episode or s.id
    if s.title is not None:
        out["title"] = s.title
    if "provenance" not in legacy and s.provenance is not None and s.provenance.notes is not None:
        out["provenance"] = s.provenance.notes
    out["cast"] = cast_to_v3(s)
    # keys the source left out or set to null come back exactly so, unless the scene now has a value
    if "schema_version" in absent and "schema_version" not in legacy:
        out.pop("schema_version", None)
    if s.episode is None and ("episode_id" in absent or "episode_id" in null):
        if "episode_id" in null:
            out["episode_id"] = None
        else:
            out.pop("episode_id", None)
    if s.title is None and "title" in null:
        out["title"] = None
    if not s.cast and ("cast" in absent or "cast" in null):
        if "cast" in null:
            out["cast"] = None
        else:
            out.pop("cast", None)
    att = _Attach(s)
    lines = []
    for ln in s.lines:
        d: dict = dict(ln.x_legacy or {})
        ints = set((d.pop(_LEGACY_META, None) or {}).get("int") or ())
        d.update({"id": ln.id, "speaker": ln.speaker, "text": ln.text})
        for attr, key in (("tts_text", "tts_text"), ("segment", "seg"), ("caption", "caption"), ("gain", "audio_gain"),
                          ("pause_before", "pause_before"), ("overlap_prev", "overlap")):
            if getattr(ln, attr) is not None:
                v = getattr(ln, attr)
                d[key] = int(v) if key in ints and isinstance(v, float) and v.is_integer() else v
        d.update(_line_fields(s, ln, att, report, camera=True, sfx=True))
        lines.append(d)
    out["lines"] = lines
    _report_unused(att, report)
    return out


# --------------------------------------------------------------------------------------------
# render doc (I2)
# --------------------------------------------------------------------------------------------
def resolved_from_timeline(src: str | Path | Mapping) -> dict:
    """``resolved`` for :func:`to_render_doc` from a build_v3 ``timeline.json`` (path or dict)."""
    if isinstance(src, Mapping):
        tl = dict(src)
    else:
        p = Path(src)
        tl = json.loads((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8"))
    lines = {ln["id"]: {"start": ln["start"], "duration": ln["duration"],
                        **({"audio_path": ln["audio_path"]} if ln.get("audio_path") else {})}
             for ln in tl.get("lines", [])}
    out = {"lines": lines}
    for k in ("mix", "duration", "credits_start"):
        if tl.get(k) is not None:
            out[k] = tl[k]
    return out


def _cue_table(s: Scene, resolved: Mapping) -> dict:
    table = _tr.cue_table_from_lines(s.lines)
    for lid, r in (resolved.get("lines") or {}).items():
        start = float(r["start"])
        end = start + float(r["duration"]) if "duration" in r else float(r["end"])
        script = (table.get(lid) or {}).get("script") or \
            _tr._script_of(next((ln for ln in s.lines if ln.id == lid), None) or {})
        table[lid] = {"start": start, "end": end, "words": list(r.get("words") or []), "script": script}
    return table


def _speaker_at(time: float, table: Mapping, speaker: Mapping) -> str | None:
    """The current speaker at ``time``: the line playing then (the latest-starting one when lines
    overlap), else the line that ended last before it (a cut on a punch line's end stays on its speaker)."""
    timed = [(lid, r) for lid, r in table.items() if lid in speaker]
    playing = [(r["start"], lid) for lid, r in timed if r["start"] <= time < r["end"]]
    if playing:
        return speaker[max(playing)[1]]
    ended = [(r["end"], lid) for lid, r in timed if r["end"] <= time]
    return speaker[max(ended)[1]] if ended else None


def to_render_doc(scene: Scene | Mapping, resolved: Mapping | None = None, *, width: int = 1920,
                  height: int = 1080, report: list | None = None, vocab: Mapping | str | Path | None = None,
                  backend: str | None = None) -> dict:
    """Scene + resolved audio timing -> ``starforge.render/1`` dict (superset of timeline v3).

    ``resolved`` = ``{"lines": {id: {start, duration, audio_path?, words?, visemes?}}, "mix"?,
    "duration"?, "credits_start"?}`` (see :func:`resolved_from_timeline`); lines may instead carry
    ``timing`` in the scene. Raises ``SpecError`` listing every time ref that cannot be resolved and
    every camera lock that cannot be mapped to a renderer camera.

    Camera locks become ``camera`` events ``{type, time, shot, camera?, subject?, until?, min_hold?}``.
    A generic shot type (``cu_single``, ``two_shot``, ``insert_prop`` ...) plus ``subject`` is resolved
    to the named camera through the renderer vocabulary's ``shot_type_map`` (``vocab``: a
    ``starforge.vocab/1`` dict or path; default env STARFORGE_STUDIO_VOCAB, else
    production/v3/studio_vocab.json; ``{}`` = none) and written as ``camera``, which the renderer
    reads first. See :func:`starforge.registry.cameras.resolve_lock` for the issue codes.

    ``backend`` (``legacy`` | ``stage``, :mod:`starforge.render.capabilities`) compiles for one render
    backend: doc fields, entry fields and event types that backend does not play are omitted and reported as
    ``W_BACKEND_UNSUPPORTED`` warnings (pointing into the scene) in ``report``, so its strict preflight is
    not handed tracks it simply does not implement. Gesture names and other event types are kept for the
    preflight to judge. Default: the backend whose renderer id matches the vocabulary's ``renderer``
    (``studio_blender`` = legacy); no vocabulary = a generic doc with every track.
    """
    from . import SpecError
    s = _scene(scene)
    resolved = resolved or {}
    table = _cue_table(s, resolved)
    markers = {k: v.at for k, v in s.markers.items()}
    errors: list[dict] = []

    def t(ref, path):
        notes: list = []
        try:
            v = _tr.resolve(ref, table, markers, notes=notes)
        except _tr.TimeRefError as e:
            errors.append(e.issue(path))
            return None
        for n in notes:
            _warn(report, "W_TIME_REF_WORD_ALIGNED", path,
                  f"{n['line']}.word:{n['phrase']} is not among the recognized words (heard {n['heard']!r}); "
                  f"placed at {n['time']:.3f} s by aligning the line's script to the heard words. A retake "
                  "(lines[].tts_seed) whose words are heard as written resolves it exactly", got=n["phrase"])
        return v

    legacy_tl = (s.x_legacy or {}).get("v3_timeline") or {}
    att = _Attach(s)
    lines = []
    for i, ln in enumerate(s.lines):
        if ln.id not in table:
            errors.append({"code": "E_TIME_REF_UNRESOLVED", "severity": "error", "path": f"/lines/{i}",
                           "message": f"line {ln.id!r} has no resolved timing (run the audio stage)",
                           "got": ln.id, "auto_fixable": False})
            continue
        r = (resolved.get("lines") or {}).get(ln.id, {})
        timing = ln.timing
        d: dict = dict(ln.x_legacy or {})
        d.update({"id": ln.id, "speaker": ln.speaker, "text": ln.text})
        d.update(_line_fields(s, ln, att, None, camera=False, sfx=False))
        if ln.caption is not None:
            d["caption"] = ln.caption
        d["start"] = round(table[ln.id]["start"], 6)
        d["duration"] = round(table[ln.id]["end"] - table[ln.id]["start"], 6)
        audio = r.get("audio_path") or (timing.audio if timing else None)
        if audio is not None:
            d["audio_path"] = audio
        d["seg"] = ln.segment
        if ln.gain is not None:
            d["gain"] = ln.gain
        for k in ("words", "visemes"):
            if r.get(k) is not None:
                d[k] = r[k]
        lines.append(d)

    events: list[dict] = []

    def ev(path, entry, base: dict, ref):
        tt = t(ref, path)
        if tt is not None:
            events.append({**(entry.x_legacy or {}), **base, "time": tt})

    tr = s.tracks
    from starforge.registry import cameras as _cams  # data only; never imports a renderer
    vdoc = vocab if isinstance(vocab, Mapping) else _cams.load_studio_vocab(vocab, report)
    if tr.camera.locks:
        tables = _cams.tables_from_vocab(vdoc)
        cast_ids, prop_ids = [c.id for c in s.cast], [p.id for p in s.props]
        speaker = {ln.id: ln.speaker for ln in s.lines}
    for i, lk in enumerate(tr.camera.locks):
        path = f"/tracks/camera/locks/{i}"
        at = t(lk.at, path + "/at")
        if at is None:
            continue
        fields, issues = _cams.resolve_lock({"camera": lk.camera, "shot": lk.shot, "subject": lk.subject}, tables,
                                            cast_ids, prop_ids, path=path,
                                            default_subject=_speaker_at(at, table, speaker))
        for iss in issues:
            if iss["severity"] == "error":
                errors.append(iss)
            elif report is not None:
                report.append(iss)
        base = {"type": "camera", "shot": lk.shot if lk.shot is not None else lk.camera}
        cam = lk.camera if lk.camera is not None else fields.get("camera")
        if cam is not None and cam != base["shot"]:
            base["camera"] = cam
        if fields.get("subject") is not None:
            base["subject"] = fields["subject"]
            if fields.get("subject_auto"):
                base["subject_auto"] = True
        if lk.to is not None:
            base["until"] = t(lk.to, path + "/to")
        if lk.min_hold is not None:
            base["min_hold"] = lk.min_hold
        events.append({**(lk.x_legacy or {}), **base, "time": at, _SRC: path})
    for i, sx in enumerate(tr.sfx):
        base = {"type": "sfx", "name": sx.name}
        if sx.mode == "under":
            base["mode"] = "under"
            if sx.to is not None:
                base["until"] = t(sx.to, f"/tracks/sfx/{i}/to")
        if sx.gain is not None:
            base["gain"] = sx.gain
        ev(f"/tracks/sfx/{i}/at", sx, {**base, _SRC: f"/tracks/sfx/{i}"}, sx.at)
    for i, p in enumerate(tr.props):
        base = {"type": "prop_state", "prop": p.prop, "state": p.state}
        if p.transition is not None:
            base["transition"] = p.transition
        ev(f"/tracks/props/{i}/at", p, {**base, _SRC: f"/tracks/props/{i}"}, p.at)
    for i, e in enumerate(tr.events):
        ev(f"/tracks/events/{i}/at", e, {**(e.params or {}), "type": e.type, _SRC: f"/tracks/events/{i}"}, e.at)
    order = {id(e): n for n, e in enumerate(events)}
    events.sort(key=lambda e: (e["time"], order[id(e)]))

    def timed(items, prefix, fields, skip=frozenset()):
        out = []
        for i, it in enumerate(items):
            if i in skip:
                continue
            d = {k: v for k, v in _plain(it).items() if k in fields}
            for key in ("at", "from", "to"):
                ref = getattr(it, "from_" if key == "from" else key, None)
                if ref is not None:
                    d["time" if key in ("at", "from") else "until"] = t(ref, f"{prefix}/{i}/{key}")
            out.append(d)
        return out

    doc: dict = {"schema": RENDER_SCHEMA, "schema_version": RENDER_SCHEMA_VERSION}
    doc.update({k: v for k, v in legacy_tl.items() if k != "schema_version"})
    if s.title is not None:
        doc["title"] = s.title
    mix = resolved.get("mix") or s.audio.mix
    if mix is not None:
        doc["mix"] = mix
    duration = resolved.get("duration", s.duration)
    if duration is None and lines:
        duration = round(max(ln["start"] + ln["duration"] for ln in lines), 6)
    doc["duration"] = duration
    if resolved.get("credits_start") is not None:
        doc["credits_start"] = resolved["credits_start"]
    doc.update({"fps": s.fps, "width": width, "height": height, "scene_id": s.id, "scene_rev": s.rev})
    doc["lines"] = lines
    doc["events"] = events
    doc["cast"] = cast_to_v3(s)
    doc["stage"] = {"set": s.stage.set if s.stage else None,
                    "cast": [{k: v for k, v in {"id": c.id, "presenter": c.presenter or c.id, "name": c.name,
                                                "avatar": c.avatar, "mark": c.mark}.items() if v is not None}
                             for c in s.cast],
                    "props": [_plain(p) for p in s.props]}
    # A gesture the line already carries exactly (anchored on '<line>.start', no target/hold/intensity) is
    # not repeated as a cue: studio_scene lets a cue override the line gesture for its 0.6 s default hold,
    # so the duplicate faded the arm out and snapped it back 0.6 s into every gestured line.
    on_line = frozenset(i for i, g in enumerate(tr.gestures) if ("gestures", i) in att.used
                        and g.target is None and g.hold is None and g.intensity is None)
    doc["performance"] = timed(tr.gestures, "/tracks/gestures", {"actor", "gesture", "target", "hold", "intensity"},
                               on_line)
    doc["expressions"] = timed(tr.expressions, "/tracks/expressions", {"actor", "expression", "weight"})
    doc["gaze"] = timed(tr.gaze, "/tracks/gaze", {"actor", "target", "rule", "hold"})
    doc["motion_cues"] = timed(tr.motion, "/tracks/motion", {"actor", "pose", "clip", "layer", "hold", "blend_in",
                                                     "blend_out", "mirror"})
    lighting = s.lighting
    doc["lighting"] = {"preset": lighting.preset if lighting else None, "rig": lighting.rig if lighting else None,
                       "moods": timed(lighting.moods if lighting else [], "/lighting/moods",
                                      {"preset", "transition", "intensity"})}
    doc["visemes"] = _plain(tr.visemes) or {}
    doc["overlays"] = {"captions": _plain(s.captions) or {},
                       "graphics": timed(tr.graphics, "/tracks/graphics", {"type", "duration", "presenter", "params"}),
                       "broll": timed(tr.broll, "/tracks/broll", {"path", "credit", "licence"}),
                       "replay": _replay_overlays(timed(tr.replay, "/tracks/replay", {"program", "layout"}),
                                                  tr.replay, errors)}
    doc["audio"] = {"target_lufs": s.audio.target_lufs, "true_peak_db": s.audio.true_peak_db,
                    "music": s.audio.music}
    if backend is None:
        from starforge.render import capabilities as _bc
        backend = _bc.backend_for_renderer((vdoc or {}).get("renderer"))
    if backend is not None:
        _for_backend(doc, s, att, backend, vdoc, [i for i in range(len(tr.gestures)) if i not in on_line], report)
    for e in doc["events"]:
        e.pop(_SRC, None)
    if errors:
        raise SpecError(errors, f"scene {s.id}")
    return doc


_SRC = "\x00src"   # private tag: the scene pointer an event came from (removed before the doc is returned)
REPLAY_FRAMES_SCHEMA = "starforge.replay_frames/1"


def _replay_overlays(entries: list[dict], cues, errors: list) -> list[dict]:
    """``overlays.replay`` entries; a cue with ``frames`` (an exported ``starforge.replay_frames/1`` bundle) also
    gets the frame-feed fields the stage backend plays (``start``/``end``/``fps``/``screen``/``frames_dir``/
    ``index``, see :mod:`starforge.stage.replay_feed`): from the cue's time for the bundle's duration. The
    bundle itself (frame count, hashes, screen name) is checked by the stage preflight."""
    out = []
    for i, (cue, e) in enumerate(zip(cues, entries)):   # timed() keeps one entry per cue, in order
        out.append(e)
        if cue.frames is None or e.get("time") is None:
            continue
        path = f"/tracks/replay/{i}/frames"
        p = Path(cue.frames)
        p = p if p.is_absolute() else ROOT / p
        try:
            idx = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append({"code": "E_REPLAY_INDEX", "severity": "error", "path": path, "message": "replay frames "
                           f"{cue.frames!r} is not a readable frame-bundle index.json ({exc.__class__.__name__}); "
                           "export it with starforge.replay.export.export_program_frames", "got": cue.frames,
                           "auto_fixable": False})
            continue
        dur, fps = idx.get("duration") if isinstance(idx, dict) else None, (idx or {}).get("fps")
        if (not isinstance(idx, dict) or idx.get("schema") != REPLAY_FRAMES_SCHEMA or idx.get("ok") is not True
                or not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur <= 0
                or type(fps) is not int):
            errors.append({"code": "E_REPLAY_SCHEMA", "severity": "error", "path": path, "message": "replay frames "
                           f"{cue.frames!r} is not a completed {REPLAY_FRAMES_SCHEMA} bundle index", "got": cue.frames,
                           "auto_fixable": False})
            continue
        rel = Path(cue.frames).as_posix()
        base = rel.rsplit("/", 1)[0] if "/" in rel else ""
        e.update({"start": e["time"], "end": round(e["time"] + float(dur), 6), "fps": fps,
                  "screen": cue.screen or idx.get("screen") or "replay",
                  "frames_dir": (base + "/" if base else "") + str(idx.get("frames_dir") or "frames"), "index": rel})
    return out


def _for_backend(doc: dict, s: Scene, att: _Attach, backend: str, vdoc: Mapping | None, perf_src: list[int],
                 report) -> None:
    """Omit what ``backend`` cannot play (see :mod:`starforge.render.capabilities`), warning for each."""
    from starforge.render import capabilities as _bc
    caps = _bc.backend_caps(backend)
    who = f"the {backend} render backend ({caps.get('renderer')})"
    code = "W_BACKEND_UNSUPPORTED"
    for field, info in (caps.get("omit_doc_fields") or {}).items():
        val = _bc.doc_field(doc, field)
        if not val:
            continue
        what = f"{len(val)} entr{'y' if len(val) == 1 else 'ies'}" if isinstance(val, list) else repr(val)
        _warn(report, code, info.get("scene") or "/" + field.replace(".", "/"),
              f"{who} does not play {field} ({what}): {info.get('why')}; omitted from the render doc "
              "(a backend that plays it, e.g. backend='stage', keeps it)",
              got=len(val) if isinstance(val, list) else val, backend=backend)
        _bc.drop_doc_field(doc, field)
    for field, info in (caps.get("warn_doc_fields") or {}).items():
        val = _bc.doc_field(doc, field)
        if val:
            what = f"{len(val)} entr{'y' if len(val) == 1 else 'ies'}" if isinstance(val, list) else repr(val)
            _warn(report, code, info.get("scene") or "/" + field.replace(".", "/"),
                  f"{who} does not show {field} ({what}): {info.get('why')}; kept in the render doc for a later "
                  "compositing stage, but absent from every render", got=len(val) if isinstance(val, list) else val,
                  backend=backend)
    fields = caps.get("omit_entry_fields") or {}
    for k, cue in enumerate(doc.get("performance") or []):
        for fld, scene_fld in (fields.get("performance") or {}).items():
            if cue.get(fld) is not None:
                src = perf_src[k] if k < len(perf_src) else None
                _warn(report, code, f"/tracks/gestures/{src}/{scene_fld}" if src is not None else f"/performance/{k}",
                      f"{who} ignores {scene_fld!r} on gesture {cue.get('gesture')!r}; omitted from the render doc",
                      got=cue[fld], backend=backend)
                del cue[fld]
    skip = caps.get("omit_events") or {}
    kept = []
    for e in doc.get("events") or []:
        src = e.get(_SRC)
        if e.get("type") in skip:
            _warn(report, code, src or "/events", f"{who}: {e['type']} {e.get('name', '')!r} - {skip[e['type']]}; "
                  "omitted from the render doc", got=e.get("name", e["type"]), backend=backend)
            continue
        if e.get("type") == "camera":
            for fld, scene_fld in (fields.get("camera") or {}).items():
                if e.get(fld) is not None:
                    _warn(report, code, f"{src}/{scene_fld}" if src else "/events",
                          f"{who} ignores camera {scene_fld!r}; omitted from the render doc", got=e[fld],
                          backend=backend)
                    del e[fld]
        kept.append(e)
    doc["events"] = kept
    rp = caps.get("replay_programs")
    if isinstance(rp, Mapping) and rp.get("plays") == "frames":
        for i, e in enumerate((doc.get("overlays") or {}).get("replay") or []):
            prog = e.get("program")
            image = prog if isinstance(prog, str) else (prog.get("image") or prog.get("still")
                                                        if isinstance(prog, Mapping) else None)
            if "index" in e or (isinstance(image, str) and image.lower().endswith((".png", ".jpg", ".jpeg"))):
                continue
            _warn(report, code, f"{rp.get('scene') or '/tracks/replay'}/{i}",
                  f"{who} does not play replay programs directly: {rp.get('why')}. This replay "
                  f"({e.get('layout') or 'no layout'}) will not appear on screen", got=e.get("layout"),
                  backend=backend)
    looks = caps.get("look_targets")
    emap = (vdoc or {}).get("expression_map") if caps.get("line_expressions") == "vocab.expression_map" else None
    cast = {c.id for c in s.cast}
    for li, ln in enumerate(doc.get("lines") or []):
        tgt = ln.get("look_at")
        if looks is not None and tgt is not None and not (tgt in looks or ("{actor}" in looks and tgt in cast)):
            hit = next((i for _, i, z in att.idx.get(("gaze", ln["id"], "start"), [])
                        if z.actor == ln.get("speaker") and z.target == tgt), None)
            _warn(report, code, f"/tracks/gaze/{hit}/target" if hit is not None else f"/lines/{li}",
                  f"{who} can only look at cast members or {sorted(t for t in looks if '{' not in t)}, not "
                  f"{tgt!r}; the line's look_at is omitted from the render doc", got=tgt, backend=backend)
            del ln["look_at"]
        mood = ln.get("expression")
        if isinstance(emap, Mapping) and mood is not None and emap.get(mood) is None:
            hit = next((i for _, i, x in att.idx.get(("expressions", ln["id"], "start"), [])
                        if x.actor == ln.get("speaker") and x.expression == mood), None)
            _warn(report, code, f"/tracks/expressions/{hit}/expression" if hit is not None else f"/lines/{li}",
                  f"{who} has no preset for expression {mood!r}; the line's expression is omitted from the render "
                  "doc", got=mood, backend=backend)
            del ln["expression"]


def write_render_doc(doc: Mapping, path: str | Path) -> Path:
    """Write a render doc as UTF-8 JSON (refuses to overwrite)."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"refusing to overwrite {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def to_replay_program(scene: Scene | Mapping, index: int = 0) -> dict:
    """The replay program of ``tracks.replay[index]`` (embedded object, or loaded from its path)."""
    s = _scene(scene)
    prog = s.tracks.replay[index].program
    if isinstance(prog, str):
        p = Path(prog)
        return json.loads((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8"))
    return prog


def _solve_sync(e: dict, t_event: float, secs, path: str, errors: list) -> None:
    """``replay`` event ``sync`` = ``{source_time, at}``: the replay's ``start`` is solved so that source moment
    lands exactly on the time ref ``at`` (scene seconds), at the replay's speed: ``start = source_time - speed *
    (at - event time)``. The authored ``start`` is the earliest allowed value (kept as ``start_requested``); the
    solved start and the scene time of the synced moment are recorded in ``sync``."""
    sy = e["sync"]
    try:
        src, speed = float(sy["source_time"]), float(e.get("speed", 1))
    except (KeyError, TypeError, ValueError):
        errors.append({"code": "E_REPLAY_EVENT", "severity": "error", "path": path, "message": "sync must be "
                       "{source_time: seconds in the clip, at: a time ref}", "got": sy, "auto_fixable": False})
        return
    ts = secs(sy.get("at"), path + "/at", edge_default=True)
    if ts is None:
        return
    if ts < t_event - 1e-6:
        errors.append({"code": "E_TIME_ORDER", "severity": "error", "path": path + "/at", "message": f"replay "
                       f"{e.get('id')!r}: sync.at resolves to {ts:.3f} s, before the replay starts at {t_event:.3f} s",
                       "got": sy.get("at"), "auto_fixable": False})
        return
    lo = float(e.get("start", 0.0) or 0.0)
    start = src - speed * (ts - t_event)
    end = float(e.get("end", src + 1.0))
    if start < max(0.0, lo) - 1e-6 or start >= end:
        errors.append({"code": "E_REPLAY_EVENT", "severity": "error", "path": path, "message": f"replay "
                       f"{e.get('id')!r}: landing source {src:.3f} s on {ts:.3f} s at {speed:g}x needs start "
                       f"{start:.3f} s, outside [{lo:.3f}, {end:.3f}); start the replay later or move sync.at",
                       "got": sy, "auto_fixable": False})
        return
    e["start_requested"] = e.get("start")
    e["start"] = round(start, 6)
    e["sync"] = {**sy, "scene_time": round(ts, 6), "solved_start": round(start, 6)}


def resolve_replay_program(scene: Scene | Mapping, resolved: Mapping | None = None, index: int = 0, *,
                           word_edge: str = "end", report: list | None = None) -> dict:
    """``tracks.replay[index]``'s program with every event ``at`` in seconds on the program's own clock, ready
    for :class:`starforge.replay.render.ProgramRenderer` / :func:`starforge.replay.export.export_program_frames`.

    Scene replay programs anchor their events with the scene's time refs (``'L16.word:ball'``, ``'L30.word:
    circle#2'``, ``'marker:quarter_speed_end+0.1'``, cue dicts ``{cue, phrase, edge}``), which the replay
    renderer cannot read. They are resolved here against the scene's real timing: the lines' ``timing`` (start,
    duration and recognized ``words``, as in a plan's ``scene.resolved.json``) or ``resolved`` (as for
    :func:`to_render_doc`), plus the scene markers. A misheard anchor word is placed by aligning the script
    (``W_TIME_REF_WORD_ALIGNED`` in ``report``). Word and phrase refs that do not name an edge land on the
    word's ``word_edge`` (default ``'end'``: the telestrator convention of
    :func:`starforge.telestrator.sync.compile_word_events`, so a drawing or a freeze never anticipates its
    word; ``'start'`` gives the scene grammar's default). Line edges, markers and numbers keep their own edge.

    The program clock starts at the cue's own ``at`` (scene time ``T``): each event gets ``at = scene time -
    T`` and keeps its original ref in ``scene_ref``; ``duration`` (when the program has none) runs to the next
    replay cue or the end of the scene. The result also carries ``scene_start`` (``T``). Raises ``SpecError``
    listing every ref that cannot be resolved or falls before ``T``.

    A ``replay`` event with ``sync: {source_time, at}`` gets its ``start`` solved so that source moment lands on
    the time ref ``at`` (:func:`_solve_sync`): the slow motion meets the commentary word on the real voice.
    """
    from . import SpecError
    if word_edge not in ("start", "end"):
        raise ValueError("word_edge must be 'start' or 'end'")
    s = _scene(scene)
    if not 0 <= index < len(s.tracks.replay):
        raise IndexError(f"scene has {len(s.tracks.replay)} replay cue(s); no tracks.replay[{index}]")
    table = _cue_table(s, resolved or {})
    markers = {k: v.at for k, v in s.markers.items()}
    errors: list[dict] = []

    def secs(ref, path, *, edge_default: bool):
        notes: list = []
        try:
            r = _tr.parse(ref)
            if edge_default and r.kind == "line" and (r.word is not None or r.word_index is not None) \
                    and not (isinstance(ref, Mapping) and "edge" in ref):
                r = dataclasses.replace(r, edge=word_edge)
            v = _tr.resolve(r, table, markers, notes=notes)
        except _tr.TimeRefError as e:
            errors.append(e.issue(path))
            return None
        for n in notes:
            _warn(report, "W_TIME_REF_WORD_ALIGNED", path,
                  f"{n['line']}.word:{n['phrase']} is not among the recognized words (heard {n['heard']!r}); "
                  f"placed at {n['time']:.3f} s by aligning the line's script to the heard words", got=n["phrase"])
        return v

    base = f"/tracks/replay/{index}"
    start = secs(s.tracks.replay[index].at, base + "/at", edge_default=False)
    prog = json.loads(json.dumps(to_replay_program(s, index)))
    if start is None:
        raise SpecError(errors, f"scene {s.id} replay {index}")
    for k, e in enumerate(prog.get("events") or []):
        if not isinstance(e, dict) or e.get("at") is None or isinstance(e.get("at"), bool):
            continue
        ref = e["at"]
        if isinstance(ref, (int, float)):
            continue        # already on the program clock
        path = f"{base}/program/events/{k}/at"
        v = secs(ref, path, edge_default=True)
        if v is None:
            continue
        if v < start - 1e-6:
            errors.append({"code": "E_TIME_ORDER", "severity": "error", "path": path, "message": f"replay event "
                           f"{e.get('id', k)!r} resolves to {v:.3f} s, before its replay starts at {start:.3f} s",
                           "got": ref, "auto_fixable": False})
            continue
        e["scene_ref"] = ref
        e["at"] = round(max(0.0, v - start), 6)
        if e.get("type") == "replay" and isinstance(e.get("sync"), Mapping):
            _solve_sync(e, v, secs, f"{base}/program/events/{k}/sync", errors)
    if errors:
        raise SpecError(errors, f"scene {s.id} replay {index}")
    if prog.get("duration") is None:
        later = [x for x in (secs(c.at, f"/tracks/replay/{j}/at", edge_default=False)
                             for j, c in enumerate(s.tracks.replay) if j != index) if x is not None and x > start]
        end = min(later) if later else (resolved or {}).get("duration", s.duration)
        if end is None and table:
            end = max(v["end"] for v in table.values())
        if isinstance(end, (int, float)) and end > start:
            prog["duration"] = round(float(end) - start, 6)
    prog["scene_start"] = start
    return prog
