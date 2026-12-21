"""Camera-lock resolution: generic shot type + subject -> a named renderer camera.

The cinematographer speaks generic shot types (``starforge/registry/vocab/cameras.json``:
``cu_single``, ``two_shot``, ``insert_prop`` ...). A renderer exposes named camera instances and a
``shot_type_map`` in its exported vocabulary (``starforge.vocab/1``, interface I3), for example
``cu_single -> cu_{actor}`` and ``insert_prop -> insert_{prop}``. This module fills the template
with the lock's subject(s) and checks the result against the renderer's cameras.

Inputs are plain data: either a renderer vocabulary (:func:`tables_from_vocab`) or a
``starforge.capabilities/1`` document (:func:`tables_from_caps`), so the compiler and the validator
resolve identically. Nothing here raises for bad data; problems come back as Issue dicts.
"""
from __future__ import annotations

import difflib
import itertools
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .vocab import STUDIO_VOCAB_REL, issue, load_data

from starforge.project import ROOT
ENV_STUDIO_VOCAB = "STARFORGE_STUDIO_VOCAB"   # same pin as capabilities.describe
SOURCE = "starforge.registry.cameras"
_PH = re.compile(r"\{(\w+)\}")


def generic_shot_types() -> dict[str, dict]:
    """The engine's generic shot types {id: {desc, subject}} (subject: None | actor | actor pair | prop)."""
    return dict(load_data("cameras")["shot_types"])


def studio_vocab_path(path: str | Path | None = None) -> Path | None:
    """The renderer vocabulary in effect: ``path``, else env STARFORGE_STUDIO_VOCAB (a path or
    ``none``), else ``production/v3/studio_vocab.json``. None = no renderer export."""
    if path:
        return Path(path)
    env = os.environ.get(ENV_STUDIO_VOCAB, "").strip()
    if env.lower() == "none":
        return None
    return Path(env) if env else ROOT / STUDIO_VOCAB_REL


def load_studio_vocab(path: str | Path | None = None, issues: list | None = None) -> dict | None:
    """Read the renderer vocabulary (see :func:`studio_vocab_path`); None when absent or unreadable."""
    p = studio_vocab_path(path)
    if p is None:
        return None
    p = p if p.is_absolute() else ROOT / p
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        if issues is not None:
            issues.append(issue("W_DATA_UNREADABLE", "", f"could not read renderer vocabulary {p}: {exc}",
                                got=str(p), source=SOURCE))
        return None
    return doc if isinstance(doc, dict) else None


class Tables:
    """What resolution needs: renderer camera ids (may be templates such as ``cu_{actor}``), the
    shot_type_map, the generic shot types, and the renderer name for messages."""

    def __init__(self, cameras: Iterable[str], shot_type_map: Mapping[str, str] | None,
                 shot_types: Mapping[str, Mapping] | None = None, renderer: str = "renderer"):
        self.cameras = sorted({c for c in cameras if isinstance(c, str)})
        self.shot_type_map = {k: v for k, v in (shot_type_map or {}).items() if isinstance(v, str)}
        self.shot_types = dict(shot_types if shot_types is not None else generic_shot_types())
        self.renderer = renderer

    @property
    def available(self) -> bool:
        """True when a renderer export is present (cameras or a shot_type_map)."""
        return bool(self.cameras or self.shot_type_map)


def tables_from_vocab(vocab: Mapping | None) -> Tables:
    vocab = vocab or {}
    cams = vocab.get("cameras") or {}
    ids = list(cams) if isinstance(cams, Mapping) else [c.get("id") for c in cams if isinstance(c, Mapping)]
    return Tables(ids, vocab.get("shot_type_map"), renderer=str(vocab.get("renderer") or "renderer"))


def tables_from_caps(caps: Mapping | None) -> Tables:
    """From a ``starforge.capabilities/1`` doc (``cameras[].id`` + ``camera_shot_types[].maps_to``)."""
    caps = caps or {}
    cams = [c.get("id") for c in caps.get("cameras") or [] if isinstance(c, Mapping)]
    types = {t["id"]: t for t in caps.get("camera_shot_types") or [] if isinstance(t, Mapping) and "id" in t}
    stm = {k: t.get("maps_to") for k, t in types.items() if t.get("maps_to")}
    return Tables(cams, stm, types or None)


def _pool(placeholder: str, cast_ids: list, prop_ids: list) -> list:
    return prop_ids if "prop" in placeholder.lower() else cast_ids


def camera_names(tables: Tables, cast_ids: Iterable[str], prop_ids: Iterable[str] = ()) -> list[str]:
    """Every concrete camera name: literal ids plus templates expanded over cast/prop ids (a
    two-placeholder actor template in both orders, as the renderer registers both)."""
    cast_ids = [c for c in cast_ids if isinstance(c, str)]
    prop_ids = [p for p in prop_ids if isinstance(p, str)]
    out: set[str] = set()
    for cam in tables.cameras:
        phs = _PH.findall(cam)
        if not phs:
            out.add(cam)
            continue
        pools = [_pool(ph, cast_ids, prop_ids) for ph in phs]
        for combo in itertools.product(*pools):
            if len(set(combo)) != len(combo):
                continue
            name = cam
            for ph, val in zip(phs, combo):
                name = name.replace("{" + ph + "}", val, 1)
            out.add(name)
    return sorted(out)


def _suggest(word: str, options: Iterable[str], n: int = 3, cutoff: float = 0.5) -> list[str]:
    return difflib.get_close_matches(str(word), sorted(set(options)), n=n, cutoff=cutoff)


def resolve_lock(lock: Mapping, tables: Tables, cast_ids: Iterable[str], prop_ids: Iterable[str] = (), *,
                 path: str = "", default_subject: str | None = None) -> tuple[dict, list[dict]]:
    """Resolve one camera lock (``{camera?, shot?, subject?}``) to renderer fields.

    Returns ``(fields, issues)``. ``fields`` holds ``camera`` (the named camera the renderer cuts to,
    when known), ``shot`` (the generic type or the name as written) and ``subject`` (as written, or
    defaulted). Rules:

    * ``camera`` given: it is used as is (a named camera); ``shot`` and ``subject`` are kept.
    * ``shot`` is a generic shot type: the renderer's ``shot_type_map`` template is filled with the
      subject(s). No renderer export -> ``W_UNVERIFIED_REF`` (kept generic for the renderer).
      No mapping, or the filled name is not a renderer camera -> ``E_UNKNOWN_CAMERA`` with
      ``did_you_mean``. Missing/wrong subject -> ``E_CAMERA_SUBJECT``; an 'actor' shot without a
      subject frames ``default_subject`` (the current speaker) and sets ``subject_auto: true``.
    * any other ``shot`` is a named camera, passed through; the renderer preflight
      (``validate_render_vocab``) checks it against its own camera list.
    """
    cast_ids = [c for c in cast_ids if isinstance(c, str)]
    prop_ids = [p for p in prop_ids if isinstance(p, str)]
    cam, shot, subject = lock.get("camera"), lock.get("shot"), lock.get("subject")
    fields: dict = {}
    issues: list[dict] = []

    def add(code, sub, msg, *, severity="error", **kw):
        issues.append(issue(code, path + sub, msg, severity=severity, source=SOURCE, **kw))

    if subject is not None:
        fields["subject"] = subject
    if shot is not None:
        fields["shot"] = shot
    if cam is not None:
        fields["camera"] = cam
        return fields, issues
    rec = tables.shot_types.get(shot) if isinstance(shot, str) else None
    if rec is None:  # a named camera written as 'shot': the renderer preflight checks it
        return fields, issues
    want = rec.get("subject")
    if want == "screen":
        # a set screen (stage sets only): insert_<screen>, framed by the stage renderer; the screen id is checked
        # against the scene's stage set by the validator and by the stage preflight
        if not isinstance(subject, str) or not subject:
            add("E_CAMERA_SUBJECT", "/subject", f"shot type {shot!r} needs one screen id of the stage set as "
                "'subject' (e.g. 'replay')", got=subject)
            return fields, issues
        fields["camera"] = f"insert_{subject}"
        return fields, issues
    if not tables.available:
        add("W_UNVERIFIED_REF", "/shot", f"shot type {shot!r} cannot be mapped to a named camera: no renderer "
            "vocabulary (studio_vocab.json) is available; the renderer must resolve it", severity="warning", got=shot)
        return fields, issues
    names = camera_names(tables, cast_ids, prop_ids)
    template = tables.shot_type_map.get(shot)
    if template is None:
        mapped = sorted(tables.shot_type_map)
        head = shot.split("_")[0] + "_"
        add("E_UNKNOWN_CAMERA", "/shot", f"the {tables.renderer} renderer maps no camera for shot type {shot!r} "
            f"(mapped types: {mapped}); use a mapped type or name a camera", got=shot,
            did_you_mean=_suggest(shot, mapped, cutoff=0.4) or [n for n in names if n.startswith(head)][:3] or None)
        return fields, issues
    phs = _PH.findall(template)
    subs: list = []
    if phs:
        if subject is None and want == "actor" and default_subject in cast_ids and len(phs) == 1:
            subject = default_subject
            fields["subject"] = subject
            fields["subject_auto"] = True
        subs = [subject] if isinstance(subject, str) else list(subject or [])
        pool = prop_ids if want == "prop" else cast_ids
        if len(subs) != len(phs) or (len(subs) > 1 and len(set(subs)) != len(subs)):
            kind = {"actor": "one cast id", "actor pair": "two different cast ids", "prop": "one prop id"}.get(
                want, f"{len(phs)} id(s)")
            add("E_CAMERA_SUBJECT", "/subject", f"shot type {shot!r} maps to {template!r} and needs {kind} as "
                f"'subject'", got=subject, did_you_mean=pool[:len(phs) + 1] or None)
            return fields, issues
        bad = [s for s in subs if not isinstance(s, str) or (pool and s not in pool and want != "prop")]
        if bad:
            add("E_CAMERA_SUBJECT", "/subject", f"subject {bad[0]!r} is not a cast id; known: {cast_ids}",
                got=bad[0], did_you_mean=_suggest(bad[0], cast_ids) or None)
            return fields, issues
    def fill(values):
        out = template
        for ph, val in zip(phs, values):
            out = out.replace("{" + ph + "}", val, 1)
        return out

    name = fill(subs)
    if name not in names and want == "actor pair" and len(subs) == 2 and fill(subs[::-1]) in names:
        name = fill(subs[::-1])   # a pair frames the same two people in either order
    if name not in names:
        prefix = _PH.split(template)[0]
        same = [n for n in names if prefix and n.startswith(prefix)]   # same framing, other subjects first
        near = _suggest(name, same, cutoff=0.0) or _suggest(name, names)
        add("E_UNKNOWN_CAMERA", "/shot", f"shot type {shot!r} with subject {subject!r} maps to {name!r}, which is "
            f"not a {tables.renderer} camera", got=name, did_you_mean=near or None)
        return fields, issues
    fields["camera"] = name
    return fields, issues


def _list(v) -> list:
    return v if isinstance(v, list) else []


def scene_lock_issues(doc: Mapping, caps: Mapping | None = None, *, tables: Tables | None = None) -> list[dict]:
    """Plan-level check of every ``tracks.camera.locks`` entry of a scene dict against the renderer
    mapping (from ``caps`` = a ``starforge.capabilities/1`` doc, or ``tables``). A generic shot type
    that cannot be mapped to a renderer camera (no ``shot_type_map`` entry, or the filled template
    names no camera) comes back as an ``E_UNKNOWN_CAMERA`` error with ``did_you_mean``. Subject shape
    and camera names are the validator's own checks, so they are not repeated here."""
    tables = tables or tables_from_caps(caps)
    if not tables.available or not isinstance(doc, Mapping):
        return []
    cast_ids = [c.get("id") for c in _list(doc.get("cast")) if isinstance(c, Mapping)]
    prop_ids = [p.get("id") for p in _list(doc.get("props")) if isinstance(p, Mapping)]
    tracks = doc.get("tracks")
    cam = tracks.get("camera") if isinstance(tracks, Mapping) else None
    locks = cam.get("locks") if isinstance(cam, Mapping) else None
    out: list[dict] = []
    for i, lk in enumerate(locks if isinstance(locks, list) else []):
        if not isinstance(lk, Mapping) or lk.get("camera") is not None:
            continue
        if not isinstance(lk.get("shot"), str) or lk["shot"] not in tables.shot_types:
            continue
        if (tables.shot_types.get(lk["shot"]) or {}).get("subject") == "screen":
            continue    # a stage-set screen insert: checked against the set by the validator, not a renderer map
        _, iss = resolve_lock(lk, tables, cast_ids, prop_ids, path=f"/tracks/camera/locks/{i}")
        out.extend(x for x in iss if x["code"] == "E_UNKNOWN_CAMERA")
    return out


__all__ = ["Tables", "tables_from_vocab", "tables_from_caps", "camera_names", "resolve_lock", "scene_lock_issues",
           "generic_shot_types", "load_studio_vocab", "studio_vocab_path"]
