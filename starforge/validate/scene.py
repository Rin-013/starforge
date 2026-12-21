"""``validate_scene``: every problem in a ``starforge.scene/1`` document, as Issues. Never raises.

Levels (each includes the ones before it):

* ``schema`` pydantic schema only (``starforge.spec.schema_issues``).
* ``refs``   + internal consistency (ids, speakers, actors, markers), registry references (show,
             presenter, avatar, voice, gesture, expression, lighting preset, pose, motion clip, set,
             mark, camera, sfx, graphic, replay layout), word time refs against the line text, files
             the scene points at, and embedded/linked replay programs (``replay.validate_events``).
* ``plan``   + timing sanity (span order, per-actor gesture overlap, events past the end, caption
             overlap), the licence gate (avatar approval and commercial flag, blocked components,
             media licences) and renderer support (``W_BACKEND_UNSUPPORTED``).
* ``preview`` same checks as ``plan``; the level render_preview uses.
* ``final``  + the publish gate render_final uses (the same rule as describe avatars[].publish_ok): an
             avatar whose presenter-profile variant is not ``approved`` (candidate / unverified /
             unregistered) is an error (``E_AVATAR_CANDIDATE_FINAL``) instead of a warning
             (``W_AVATAR_CANDIDATE``), and one whose conformance sidecar is not ``approved`` is an error
             (``E_AVATAR_UNAPPROVED_FINAL``) instead of ``W_AVATAR_UNAPPROVED``.

Registry data comes from :func:`starforge.registry.describe` (pass ``registry=`` to reuse one).
Without resolved audio, plan-level timing uses an estimate from the text and says so in the message.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from starforge import spec as _spec

from .issues import Issue, as_issues, dedupe, make
from .jsonpatch import PatchError, apply_op

from starforge.project import ROOT

from .scene_view import (  # noqa: F401
    _cue_table, _GROUPS, _items, _obj, _pose_names, _Reg, _registry, _resolve_all, _scene_renderer, _str,
    _studio_path, CAPS, DEFAULT_GESTURE_HOLD, PLAN_LEVELS, POSE_DATA, SOURCE)
from .refs import _apply_stage_set, _check_registry, _check_word_refs
from .replay_checks import _replay_program_issues

LEVELS = ("schema", "refs", "plan", "preview", "final")


# --------------------------------------------------------------------------------------- plan level
def _check_timing(doc: dict) -> list[Issue]:
    out: list[Issue] = []
    table, est, end = _cue_table(doc)
    times = _resolve_all(doc, table)
    sfx = " (times estimated from the text; re-validate after the audio stage for exact checks)" if est else ""
    sev_order = "warning" if est else "error"
    # spans: from/at must not come after to
    seen_spans = set()
    for path in sorted(times):
        if path.endswith("/to"):
            base = path[:-3]
            for k in ("/from", "/at"):
                if base + k in times and times[base + k] > times[path] + 1e-6 and base not in seen_spans:
                    seen_spans.add(base)
                    out.append(make("E_TIME_ORDER", path, f"span ends at {times[path]:.3f}s, before it starts at "
                                    f"{times[base + k]:.3f}s{sfx}", severity=sev_order, got=times[path]))
    # events past the end (only against a declared or derived scene duration)
    if end > 0 and isinstance(doc.get("duration"), (int, float)):
        for path, t in times.items():
            if t > end + 1e-3 and not path.startswith("/markers/"):
                out.append(make("W_EVENT_PAST_END", path, f"resolves to {t:.3f}s, after the scene ends at "
                                f"{end:.3f}s{sfx}", got=round(t, 3)))
    # gesture overlap per actor
    by_actor: dict[str, list] = {}
    for i, g in _items(_obj(doc, "tracks"), "gestures"):
        a, p = g.get("actor"), f"/tracks/gestures/{i}/at"
        if isinstance(a, str) and a not in _GROUPS and p in times:
            hold = g.get("hold") if isinstance(g.get("hold"), (int, float)) else DEFAULT_GESTURE_HOLD
            by_actor.setdefault(a, []).append((times[p], hold, i))
    for a, gs in by_actor.items():
        gs.sort()
        for (t0, h0, i0), (t1, _h1, i1) in zip(gs, gs[1:]):
            if t1 < t0 + h0 - 1e-6:
                out.append(make("W_GESTURE_OVERLAP", f"/tracks/gestures/{i1}/at", f"{a!r} starts a gesture at "
                                f"{t1:.3f}s while gesture /tracks/gestures/{i0} (at {t0:.3f}s, hold {h0:g}s) is still "
                                f"held; the later one cuts it short{sfx}", got=round(t1, 3)))
    # simultaneous captions
    if not est:
        cap = _obj(doc, "captions")
        limit = cap.get("max_simultaneous") if isinstance(cap.get("max_simultaneous"), int) else 3
        spans = sorted((v["start"], v["end"], k) for k, v in table.items())
        ids = [ln.get("id") for _, ln in _items(doc, "lines")]
        for s, _e, lid in spans:
            active = [k for (s2, e2, k) in spans if s2 <= s + 1e-6 and e2 > s + 1e-6]
            if len(active) > limit:
                idx = ids.index(lid) if lid in ids else 0
                out.append(make("E_OVERLAP_LIMIT", f"/lines/{idx}", f"{len(active)} lines overlap at {s:.3f}s "
                                f"({active}); captions show at most {limit} at once", got=len(active)))
                break
    return out


def _variant_of(ref: str, rec: Mapping | None, reg: _Reg) -> tuple[str | None, dict | None]:
    """(``<presenter>@<variant>``, describe -> presenters[].variants[v]) for an avatar reference."""
    for r in (ref, (rec or {}).get("id")):
        if isinstance(r, str) and "@" in r:
            pid, var = r.split("@", 1)
            spec = ((reg.presenters.get(pid) or {}).get("variants") or {}).get(var)
            if isinstance(spec, Mapping):
                return f"{pid}@{var}", dict(spec)
    return None, None


def _variant_gate(ref: str, rec: Mapping | None, reg: _Reg, p: str, pid: str | None, level: str) -> list[Issue]:
    """Profile-variant approval: candidate/unverified works in previews, blocks level 'final'."""
    vid, spec = _variant_of(ref, rec, reg)
    status = (spec or {}).get("status") or ("unverified" if spec else "unregistered")
    if status == "approved":
        return []
    if status == "rejected":
        return [make("E_AVATAR_REJECTED", p, f"avatar {vid!r} is marked 'rejected' in its presenter profile",
                     got=ref)]
    owner = vid.split("@", 1)[0] if vid else ((rec or {}).get("presenter") or pid)
    variants = (reg.presenters.get(owner) or {}).get("variants") or {}
    approved = sorted(((not s.get("default")), s["avatar"]) for s in variants.values()
                      if isinstance(s, Mapping) and s.get("status") == "approved" and s.get("avatar"))
    dym = [a for _d, a in approved] or None
    what = (f"avatar {vid!r} is a {status} variant" if vid else
            f"avatar {ref!r} is not a registered presenter variant")
    if level == "final":
        return [make("E_AVATAR_CANDIDATE_FINAL", p, f"{what}; render_final needs a variant whose presenter profile "
                     "status is 'approved' (a human approves it). Use an approved variant"
                     + (f" ({dym[0]!r})" if dym else "") + " or validate at level 'preview'", got=ref,
                     did_you_mean=dym, fix=[{"op": "add", "path": p, "value": dym[0]}] if dym else None,
                     auto_fixable=False, allowed_ref=CAPS + "presenters")]
    return [make("W_AVATAR_CANDIDATE", p, f"{what}; fine for previews, but validate level 'final' (render_final) "
                 "will refuse it until its presenter profile marks it 'approved'", got=ref, did_you_mean=dym,
                 replace_with_match=False, allowed_ref=CAPS + "presenters")]


def _check_licences(doc: dict, reg: _Reg, level: str = "plan") -> list[Issue]:
    out: list[Issue] = []
    for i, c in _items(doc, "cast"):
        pid = _str(c.get("presenter")) or _str(c.get("id"))
        ref = _str(c.get("avatar")) or (reg.presenters.get(pid) or {}).get("avatar")
        p = f"/cast/{i}/avatar"
        if ref is None:
            continue
        if ref.lower().endswith(".vrm"):
            sp = _studio_path(ref)
            known = next((a for a in reg.avatars.values() if sp and a.get("path") and
                          (ROOT / a["path"]).resolve() == sp), None)
            if known is None:
                out.append(make("W_AVATAR_UNREGISTERED", p, f"avatar file {ref!r} has no registry record; its licence "
                                "is unaudited and render_final will refuse it", got=ref))
                if level == "final":
                    out.extend(_variant_gate(ref, None, reg, p, pid, level))
                continue
            rec = known
        else:
            rec = reg.avatar(ref)
            if rec is None:
                continue
        out.extend(_variant_gate(ref, rec, reg, p, pid, level))
        lic = rec.get("licence") if isinstance(rec.get("licence"), Mapping) else {}
        if lic.get("commercial_ok") is False:
            out.append(make("E_AVATAR_NOT_COMMERCIAL", p, f"avatar {rec.get('id')!r}: VRM meta does not allow "
                            f"commercial use ({lic.get('commercial_usage')!r})", got=ref))
        status = rec.get("status")
        if status == "rejected":
            out.append(make("E_AVATAR_REJECTED", p, f"avatar {rec.get('id')!r} is rejected in its conformance "
                            "sidecar", got=ref))
        elif status != "approved" and level == "final":
            out.append(make("E_AVATAR_UNAPPROVED_FINAL", p, f"avatar {rec.get('id')!r}: conformance sidecar status is "
                            f"{status!r}; level 'final' (render_final) needs an approved conformance sidecar with an "
                            "audited licence, written by the avatar conformance toolchain. describe "
                            "avatars[].publish_blockers says the same; validate at level 'preview' for previews",
                            got=ref, allowed_ref=CAPS + "avatars"))
        elif status != "approved":
            out.append(make("W_AVATAR_UNAPPROVED", p, f"avatar {rec.get('id')!r}: conformance sidecar status is "
                            f"{status!r}; previews work, but level 'final' (render_final) refuses it until an approved "
                            "conformance sidecar (audited licence) exists (E_AVATAR_UNAPPROVED_FINAL)", got=ref))
        voice = c.get("voice")
        if voice == "profile" or voice is None:
            v = reg.voices.get(pid)
            if v and v.get("requires_fetch"):
                out.append(make("I_NETWORK_REQUIRED", f"/cast/{i}/voice", f"voice prompt {v.get('prompt')!r} is "
                                "fetched from the network once if it is not cached yet", severity="info",
                                got=v.get("prompt")))
    tracks = _obj(doc, "tracks")
    for i, m in _items(tracks, "motion"):
        clip = _str(m.get("clip"))
        if clip and clip.startswith("lib:") and clip[4:] in reg.motion_clips:
            rec = reg.motion_clips[clip[4:]]
            comp = rec.get("component") or rec.get("source")
            if rec.get("commercial_ok") is False or comp in reg.blocked:
                out.append(make("E_LICENCE_BLOCKED", f"/tracks/motion/{i}/clip", f"motion clip {clip!r} comes from "
                                f"{comp!r} (licence {rec.get('licence')!r}), which may not appear in published "
                                "episodes", got=clip))
    for i, pr in _items(doc, "props"):
        asset = _str(pr.get("asset"))
        rec = next((x for x in reg.caps.get("props") or [] if isinstance(x, Mapping) and x.get("id") == asset), None)
        if rec and (rec.get("commercial_ok") is False or (rec.get("component") or rec.get("source")) in reg.blocked):
            out.append(make("E_LICENCE_BLOCKED", f"/props/{i}/asset", f"prop asset {asset!r} is blocked from "
                            f"published episodes ({rec.get('licence')!r})", got=asset))
    for i, b in _items(tracks, "broll"):
        lic = str(b.get("licence") or "")
        if re.search(r"(?i)\bNC\b|non[- ]?commercial", lic):
            out.append(make("E_LICENCE_BLOCKED", f"/tracks/broll/{i}/licence", f"b-roll licence {lic!r} forbids "
                            "commercial use", got=lic))
        if re.search(r"(?i)CC[- ]?BY", lic) and not _str(b.get("credit")):
            out.append(make("W_CREDIT_MISSING", f"/tracks/broll/{i}/credit", f"{lic} media needs an attribution "
                            "line in 'credit'"))
        if not lic:
            out.append(make("W_LICENCE_UNKNOWN", f"/tracks/broll/{i}", "b-roll has no 'licence'; the licence.assets "
                            "QA gate will fail it"))
    return out


def _check_backend(doc: dict, reg: _Reg) -> list[Issue]:
    out: list[Issue] = []
    tracks = _obj(doc, "tracks")
    renderer, stage_gestures = _scene_renderer(doc)
    for i, g in _items(tracks, "gestures"):
        name = _str(g.get("gesture"))
        rec = reg.gestures.get(reg.gesture_alias.get(name, name) if name else "")
        if not rec:
            continue
        if stage_gestures is not None:   # a backend with its own gesture library (the stage renderer)
            names = {name, rec["id"], *(rec.get("aliases") or [])}
            support = "implemented" if names & stage_gestures else "unimplemented"
        else:
            support = (rec.get("backends") or {}).get(renderer)
        notes = str((rec.get("backend_notes") or {}).get(renderer) or "")
        if support in ("unimplemented", None):
            out.append(make("W_BACKEND_UNSUPPORTED", f"/tracks/gestures/{i}/gesture", f"gesture {name!r} is valid "
                            f"but the {renderer} renderer does not implement it yet; it will not be visible, and "
                            "plan_shots / render_preview in strict mode (the default) refuse it "
                            "(E_BACKEND_UNSUPPORTED)", got=name, allowed_ref=CAPS + "gestures"))
            continue
        if support == "partial":
            out.append(make("I_BACKEND_PARTIAL", f"/tracks/gestures/{i}", f"gesture {name!r}: the "
                            f"{renderer} renderer implements it only partly; plan_shots / render_preview in strict "
                            "mode (the default) refuse it (E_BACKEND_UNSUPPORTED) - pass strict=false, or use a fully "
                            "implemented gesture (describe section=gestures)", severity="info", got=name,
                            allowed_ref=CAPS + "gestures"))
            params = g.get("params") if isinstance(g.get("params"), Mapping) else {}
            for param in ("target", "intensity", "hold", "side", "count"):
                if param in g and g[param] is not None:
                    val, path = g[param], f"/tracks/gestures/{i}/{param}"
                elif params.get(param) is not None:
                    val, path = params[param], f"/tracks/gestures/{i}/params/{param}"
                else:
                    continue
                if f"'{param}'" in notes:
                    out.append(make("W_BACKEND_UNSUPPORTED", path, f"the {renderer} renderer ignores {param!r} on "
                                    f"gesture {name!r}: {notes}", got=val))
    # expressions the actor's avatar cannot show
    avatar_of = {}
    for _, c in _items(doc, "cast"):
        pid = _str(c.get("presenter")) or _str(c.get("id"))
        ref = _str(c.get("avatar")) or (reg.presenters.get(pid) or {}).get("avatar")
        rec = reg.avatar(ref) if ref and not ref.lower().endswith(".vrm") else None
        if rec and isinstance(rec.get("expressions"), list):
            avatar_of[c.get("id")] = rec
    first: dict[tuple, int] = {}
    uses: dict[tuple, int] = {}
    for i, e in _items(tracks, "expressions"):
        name, a = _str(e.get("expression")), e.get("actor")
        rec = avatar_of.get(a)
        if name and rec and name in reg.expressions and name not in rec["expressions"]:
            first.setdefault((a, name), i)
            uses[(a, name)] = uses.get((a, name), 0) + 1
    for (a, name), i in first.items():  # one warning per actor + expression, at its first use
        rec, n = avatar_of[a], uses[(a, name)]
        fb = (reg.expressions.get(name) or {}).get("fallback")
        out.append(make("W_EXPR_UNAVAILABLE", f"/tracks/expressions/{i}/expression", f"avatar {rec['id']!r} of "
                        f"{a!r} has no {name!r} expression (it has {rec['expressions']}); "
                        + (f"falls back to {fb!r}" if fb else "nothing will show")
                        + (f"; {n} uses in this scene, only the first is reported" if n > 1 else ""), got=name))
    return out


# ------------------------------------------------------------------------------------------ public
def validate_scene(doc: Any, *, level: str = "plan", registry: dict | None = None) -> list[Issue]:
    """Every issue in a scene dict, in check order. Never raises for bad input.

    ``level``: ``schema`` | ``refs`` | ``plan`` (default; the most thorough without audio) | ``preview``
    (same as plan) | ``final`` (plan + the publish gate: unapproved avatar variants are errors).
    ``registry``: a ``starforge.capabilities/1`` dict to check against (default: ``describe(show=...)``).
    """
    if level not in LEVELS:
        return [make("E_BAD_ARGUMENT", "/level", f"level must be one of {list(LEVELS)}", got=level,
                     candidates=LEVELS)]
    if not isinstance(doc, Mapping):
        return [make("E_SCHEMA_TYPE", "", f"a scene must be a JSON object, got {type(doc).__name__}")]
    doc = dict(doc)
    issues: list[Issue] = []

    def guarded(fn, *a):
        try:
            issues.extend(as_issues(fn(*a), source=SOURCE))
        except Exception as e:  # a malformed document must never crash the validator
            issues.append(make("I_CHECK_SKIPPED", "", f"{fn.__name__} skipped on a malformed document: "
                               f"{type(e).__name__}: {e}", severity="info"))

    guarded(lambda: as_issues(_spec.schema_issues(doc), source="starforge.spec"))
    if level == "schema":
        return dedupe(issues)
    guarded(lambda: as_issues(_spec.consistency_issues(doc), source="starforge.spec"))
    show = doc.get("show") if isinstance(doc.get("show"), str) else None
    reg, extra = _registry(registry, show)
    issues.extend(extra)
    if reg is not None:
        guarded(_apply_stage_set, doc, reg)
        guarded(_check_registry, doc, reg)
    guarded(_check_word_refs, doc)
    guarded(_replay_program_issues, doc, reg)
    if level in PLAN_LEVELS:
        guarded(_check_timing, doc)
        if reg is not None:
            guarded(_check_licences, doc, reg, level)
            guarded(_check_backend, doc, reg)
            # generic shot types (cu_single + subject) must map to a renderer camera
            from starforge.registry import cameras as _cams
            guarded(lambda: as_issues(_cams.scene_lock_issues(doc, reg.caps), source="starforge.registry.cameras"))
    # the registry-aware error supersedes the spec-level warning on the same target
    hard = {i.path for i in issues if i.code == "E_UNKNOWN_TARGET"}
    issues = [i for i in issues if not (i.code == "W_UNKNOWN_TARGET" and i.path in hard)]
    # ... and the spec-level warning ("it must be a named set target") is answered when the registry (or the
    # scene's stage set) confirms the target is one
    if reg is not None and reg.set_targets:
        issues = [i for i in issues if not (i.code == "W_UNKNOWN_TARGET" and i.source == "starforge.spec"
                                            and isinstance(i.got, str) and i.got in reg.set_targets)]
    return dedupe(issues)


def has_errors(issues: Iterable[Issue | dict]) -> bool:
    return any((i["severity"] if isinstance(i, dict) else i.severity) == "error" for i in issues)


def apply_fixes(doc: Any, issues: Iterable[Issue | dict], *, only_auto: bool = True) -> tuple[Any, list[dict], list[dict]]:
    """Apply the ``fix`` patches of (auto-fixable) issues to a copy of ``doc``.

    Returns ``(patched_doc, applied, skipped)``; ``applied``/``skipped`` are Issue dicts (skipped ones
    carry ``skip_reason``). Each issue's patch is all-or-nothing; later patches see earlier ones.
    """
    import copy
    out = copy.deepcopy(doc)
    applied, skipped = [], []
    for iss in as_issues(issues):
        if not iss.fix or (only_auto and not iss.auto_fixable):
            continue
        trial = copy.deepcopy(out)
        try:
            for k, op in enumerate(iss.fix):
                trial = apply_op(trial, dict(op), k)
        except PatchError as e:
            skipped.append({**iss.to_dict(), "skip_reason": e.issue["message"]})
            continue
        out = trial
        applied.append(iss.to_dict())
    return out, applied, skipped


__all__ = ["validate_scene", "apply_fixes", "has_errors", "LEVELS", "PLAN_LEVELS"]
