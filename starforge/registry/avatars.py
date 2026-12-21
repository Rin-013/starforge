"""Avatar capabilities read straight from VRM files (GLB JSON chunk), plus status sidecars.

Reads only the GLB header and JSON chunk for structure (bones, expressions, lookAt, spring
groups, meta) and hashes the whole file. Never imports Blender, warp or torch. Derived records
are cached under ``output/.starforge/avatars/`` only; nothing is ever written next to a VRM.

Status comes from a sidecar ``<stem>.capabilities.json`` beside the VRM (written by the avatar
conformance tooling) when present and matching the file hash; otherwise ``unverified``.

Presenter avatars are *variants* (``starforge/schemas/profile.schema.json``)::

    "avatar": {"vrm": "<default variant's vrm: mirror for old readers>", "licence": "...", "default": "v1",
               "variants": {"v1": {"vrm": "...", "licence": "...", "status": "approved"},
                            "v2": {"vrm": "...", "licence": "...", "status": "candidate"}}}

Scenes reference ``<presenter>@<variant>`` (or a bare ``<presenter>`` for the default variant).
:func:`profile_variants` normalises both the variants form and the legacy flat ``{vrm, licence}``
form; :func:`resolve_ref` resolves a reference against loaded profiles; :func:`profile_issues`
checks one profile's avatar block. A variant's ``status`` is the approval flag set in the profile
(``candidate`` until approved; missing = ``unverified``): only ``approved`` variants may be used for
a final render. It is separate from the conformance-sidecar status of the VRM file itself.
"""
from __future__ import annotations

import hashlib
import json
import difflib
import os
import re
import struct
from pathlib import Path
from typing import Mapping

from .vocab import issue, load_data

EXTRACTOR_VERSION = 1
STATUSES = ("unverified", "candidate", "approved", "rejected")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
SEGMENTS = ("Metacarpal", "Proximal", "Intermediate", "Distal")
GLB_JSON = 0x4E4F534A
VARIANT_STATUSES = ("candidate", "approved", "rejected")   # set in the profile; absent = "unverified"
VARIANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
REF_RE = re.compile(r"^(?P<presenter>[^@\s]+)@(?P<variant>[^@\s]+)$")


class AvatarReadError(ValueError):
    """A VRM could not be parsed; ``code`` is a stable issue code."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def read_glb_json(path: Path) -> tuple[dict, str, int]:
    """Return (glTF JSON, sha256 of the whole file, size). Reads the file once."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) < 20:
            raise AvatarReadError("E_AVATAR_INVALID", "truncated GLB header")
        magic, version, length = struct.unpack_from("<4sII", head)
        size, kind = struct.unpack_from("<II", head, 12)
        if magic != b"glTF" or version != 2:
            raise AvatarReadError("E_AVATAR_INVALID", "not a GLB version 2 file")
        if kind != GLB_JSON:
            raise AvatarReadError("E_AVATAR_INVALID", "first GLB chunk is not JSON")
        if 20 + size > length:
            raise AvatarReadError("E_AVATAR_INVALID", "JSON chunk runs past the GLB length")
        body = f.read(size)
        h.update(head)
        h.update(body)
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    try:
        doc = json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise AvatarReadError("E_AVATAR_INVALID", f"GLB JSON chunk is not valid JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise AvatarReadError("E_AVATAR_INVALID", "GLB JSON chunk is not an object")
    return doc, h.hexdigest(), path.stat().st_size


def _scalars(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool)) or v is None
            or (isinstance(v, list) and all(isinstance(x, str) for x in v))}


def finger_chains(bones: list[str]) -> dict[str, list[str]]:
    chains = {}
    bone_set = set(bones)
    for side in ("left", "right"):
        for finger in FINGERS:
            chain = [f"{side}{finger}{s}" for s in SEGMENTS if f"{side}{finger}{s}" in bone_set]
            if chain:
                chains[f"{side}{finger}"] = chain
    return chains


def _licence(meta: dict, v1: bool) -> dict:
    if v1:
        usage = meta.get("commercialUsage", "personalNonProfit")
        return {"name": meta.get("licenseUrl") or "unspecified", "url": meta.get("licenseUrl"),
                "commercial_ok": usage in ("personalProfit", "corporation"), "commercial_usage": usage,
                "credit": meta.get("creditNotation"), "redistribution": meta.get("allowRedistribution"),
                "modification": meta.get("modification"), "avatar_permission": meta.get("avatarPermission"),
                "source": "vrm-meta"}
    name = meta.get("licenseName") or "unspecified"
    return {"name": name, "url": meta.get("licenseUrl") or meta.get("otherLicenseUrl") or None,
            "commercial_ok": meta.get("commercialUssageName") == "Allow",
            "commercial_usage": meta.get("commercialUssageName"),
            "credit": meta.get("creditNotation"), "redistribution": meta.get("allowRedistribution"),
            "modification": meta.get("modification"), "avatar_permission": meta.get("allowedUserName"),
            "source": "vrm-meta"}


def _look_at(vrm: dict, v1: bool) -> dict:
    if v1:
        la = vrm.get("lookAt") or {}
        typ = la.get("type", "bone")
        ranges = {k: _scalars(v) for k, v in la.items() if k.startswith("rangeMap") and isinstance(v, dict)}
        return {"type": "expression" if typ == "expression" else "bone", "ranges": ranges,
                "offset_from_head": la.get("offsetFromHeadBone")}
    fp = vrm.get("firstPerson") or {}
    typ = str(fp.get("lookAtTypeName", "Bone")).lower()
    ranges = {k: _scalars(v) for k, v in fp.items() if k.startswith("lookAt") and isinstance(v, dict)}
    return {"type": "expression" if typ == "blendshape" else "bone", "ranges": ranges,
            "offset_from_head": (fp.get("firstPersonBoneOffset") or None)}


def _springs(doc: dict, vrm: dict, v1: bool) -> tuple[list[dict], int]:
    nodes = doc.get("nodes") or []

    def node_name(i):
        return nodes[i].get("name") if isinstance(i, int) and 0 <= i < len(nodes) else None

    groups = []
    if v1:
        sb = (doc.get("extensions") or {}).get("VRMC_springBone") or {}
        for i, s in enumerate(sb.get("springs") or []):
            joints = [j.get("node") for j in s.get("joints") or [] if isinstance(j, dict)]
            groups.append({"name": s.get("name") or f"spring_{i}", "roots": [node_name(joints[0])] if joints else [],
                           "joints": len(joints), "collider_groups": len(s.get("colliderGroups") or [])})
        return groups, len(sb.get("colliderGroups") or [])
    sa = vrm.get("secondaryAnimation") or {}
    for i, g in enumerate(sa.get("boneGroups") or []):
        roots = g.get("bones") or []
        groups.append({"name": g.get("comment") or f"group_{i}", "roots": [node_name(r) for r in roots],
                       "joints": len(roots), "collider_groups": len(g.get("colliderGroups") or []),
                       "stiffness": g.get("stiffiness"), "gravity": g.get("gravityPower"), "drag": g.get("dragForce")})
    return groups, len(sa.get("colliderGroups") or [])


def _expressions(doc: dict, vrm: dict, v1: bool, table: dict) -> list[dict]:
    out = []
    if v1:
        ex = vrm.get("expressions") or {}
        for ns in ("preset", "custom"):
            for name, e in (ex.get(ns) or {}).items():
                e = e if isinstance(e, dict) else {}
                binds = len(e.get("morphTargetBinds") or []) + len(e.get("materialColorBinds") or [])
                out.append({"name": name if ns == "preset" else f"custom:{name}",
                            "preset": name if ns == "preset" else None,
                            "canonical": name if ns == "preset" and name in table["canonical"] else None,
                            "binds": binds, "is_binary": bool(e.get("isBinary", False))})
        return out
    for g in (vrm.get("blendShapeMaster") or {}).get("blendShapeGroups") or []:
        if not isinstance(g, dict):
            continue
        preset = str(g.get("presetName") or "unknown").lower()
        name = preset if preset != "unknown" else f"custom:{g.get('name', '')}"
        binds = len(g.get("binds") or []) + len(g.get("materialValues") or [])
        out.append({"name": name, "preset": None if preset == "unknown" else preset,
                    "canonical": table["vrm0_to_canonical"].get(preset), "binds": binds,
                    "is_binary": bool(g.get("isBinary", False)), "display_name": g.get("name")})
    return out


def extract(doc: dict) -> dict:
    """Structural capabilities from a glTF JSON document with a VRM 0.x or 1.0 extension."""
    ext = doc.get("extensions") or {}
    if ("VRM" in ext) == ("VRMC_vrm" in ext):
        raise AvatarReadError("E_AVATAR_INVALID", "expected exactly one of the VRM / VRMC_vrm extensions")
    v1 = "VRMC_vrm" in ext
    vrm = ext["VRMC_vrm" if v1 else "VRM"]
    table = load_data("expressions")
    hb = (vrm.get("humanoid") or {}).get("humanBones")
    if v1:
        bones = list((hb or {}).keys())
    else:
        bones = [b.get("bone") for b in hb or [] if isinstance(b, dict) and b.get("bone")]
    meta = vrm.get("meta") or {}
    native = _expressions(doc, vrm, v1, table)
    canonical_map = {e["name"]: e["canonical"] for e in native if e["canonical"]}
    with_binds = sorted({e["canonical"] for e in native if e["canonical"] and e["binds"] > 0})
    declared = {e["canonical"] for e in native if e["canonical"]}
    springs, colliders = _springs(doc, vrm, v1)
    chains = finger_chains(bones)
    return {
        "vrm_version": "1.0" if v1 else "0.x",
        "spec_version": vrm.get("specVersion"),
        "generator": (doc.get("asset") or {}).get("generator"),
        "bones": bones,
        "fingers": bool(chains),
        "finger_chains": chains,
        "has": {"upperChest": "upperChest" in bones, "jaw": "jaw" in bones,
                "eyes": "leftEye" in bones and "rightEye" in bones,
                "toes": "leftToes" in bones and "rightToes" in bones, "shoulders": "leftShoulder" in bones},
        "native_expressions": native,
        "canonical_map": canonical_map,
        "expressions": with_binds,
        "empty_expressions": sorted(declared - set(with_binds)),
        "missing_expressions": sorted(set(table["canonical"]) - declared),
        "custom_expressions": sorted(e["name"] for e in native if not e["canonical"]),
        "look_at": _look_at(vrm, v1),
        "spring_groups": springs,
        "spring_group_count": len(springs),
        "collider_groups": colliders,
        "meta": _scalars(meta),
        "licence": _licence(meta, v1),
    }


def _validate(raw_path: Path) -> dict:
    """Cross-check with the vrm_validation component (pure data, imports nothing heavy)."""
    try:
        import starforge
        mod = starforge.component("vrm_validation")
    except Exception as exc:  # component missing or broken: report, don't fail describe
        return {"ok": None, "tool": "vrm_validation", "error": f"unavailable: {exc}"}
    try:
        res = mod.parse_vrm_metadata(raw_path.read_bytes(), require_commercial=False)
    except Exception as exc:
        return {"ok": False, "tool": "vrm_validation", "error": str(exc)}
    return {"ok": True, "tool": "vrm_validation", "warnings": list(res.get("warnings", [])),
            "expression_keys": sorted(res.get("groups", {}))}


def _cache_file(cache_dir: Path, rel: str) -> Path:
    tag = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
    return cache_dir / f"{Path(rel).stem}-{tag}.capabilities.json"


def inspect(path: Path, *, root: Path, cache_dir: Path | None = None, validate: bool = True) -> dict:
    """Capabilities of one VRM, using the cache under ``cache_dir`` when the file is unchanged."""
    path = Path(path)
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    st = path.stat()
    key = {"path": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "extractor": EXTRACTOR_VERSION,
           "validated": bool(validate)}
    cf = _cache_file(cache_dir, rel) if cache_dir else None
    if cf and cf.is_file():
        try:
            cached = json.loads(cf.read_text(encoding="utf-8"))
            if cached.get("cache_key") == key:
                rec = cached["record"]
                rec["cache"] = "hit"
                return rec
        except (OSError, ValueError, KeyError):
            pass
    doc, sha, size = read_glb_json(path)
    rec = extract(doc)
    rec.update({"path": rel, "sha256": sha, "bytes": size})
    if validate:
        rec["validation"] = _validate(path)
    if cf:
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_name(cf.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"schema": "starforge.avatar_cache/1", "cache_key": key, "record": rec},
                                      indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, cf)
        except OSError:
            pass  # cache is best effort
    rec = dict(rec)
    rec["cache"] = "miss" if cf else "off"
    return rec


def status_from_sidecar(sidecar: dict | None, sha256: str, *, pointer: str = "") -> tuple[str, list[dict]]:
    """Avatar status from a ``<stem>.capabilities.json`` sidecar (None when absent)."""
    if sidecar is None:
        return "unverified", []
    issues = []
    status = sidecar.get("status")
    if status not in STATUSES:
        issues.append(issue("W_SIDECAR_INVALID", pointer + "/status",
                            f"sidecar status {status!r} is not one of {list(STATUSES)}; treated as unverified",
                            got=status))
        return "unverified", issues
    want = sidecar.get("vrm_sha256")
    if want and want != sha256:
        issues.append(issue("W_SIDECAR_STALE", pointer + "/sha256",
                            "sidecar was written for a different VRM file (sha256 mismatch); treated as unverified",
                            got=want))
        return "unverified", issues
    return status, issues


def sidecar_path(vrm: Path) -> Path:
    return vrm.with_name(vrm.stem + ".capabilities.json")


# ---------------------------------------------------------------------------------- profile variants
def profile_variants(avatar) -> tuple[str | None, dict[str, dict]]:
    """``(default_variant, {variant: {vrm, licence, status}})`` from a profile's ``avatar`` block.

    Accepts the variants form and the legacy flat ``{vrm, licence}`` form (read as variant ``v1``
    with no status, i.e. unverified). Entries that are not objects with a ``vrm`` are dropped
    (:func:`profile_issues` reports them)."""
    if not isinstance(avatar, Mapping):
        return None, {}
    if isinstance(avatar.get("variants"), Mapping):
        variants = {str(k): {"vrm": v.get("vrm"), "licence": v.get("licence"), "status": v.get("status")}
                    for k, v in avatar["variants"].items() if isinstance(v, Mapping) and v.get("vrm")}
        default = avatar.get("default")
        if default not in variants:
            default = next(iter(variants), None)
        return default, variants
    if avatar.get("vrm"):
        return "v1", {"v1": {"vrm": avatar["vrm"], "licence": avatar.get("licence"), "status": avatar.get("status")}}
    return None, {}


def variant_status(spec: Mapping | None) -> str:
    """A variant's profile status: candidate | approved | rejected, or ``unverified`` when unset/invalid."""
    st = (spec or {}).get("status")
    return st if st in VARIANT_STATUSES else "unverified"


def parse_ref(ref) -> tuple[str, str | None] | None:
    """``"p@v"`` -> ("p", "v"); ``"p"`` -> ("p", None); a .vrm path or a non-string -> None."""
    if not isinstance(ref, str) or not ref or ref.lower().endswith(".vrm"):
        return None
    m = REF_RE.match(ref)
    if m:
        return m["presenter"], m["variant"]
    return (ref, None) if "@" not in ref else None


def resolve_ref(ref, profiles: Mapping[str, Mapping | None], *, pointer: str = "") -> tuple[dict | None, list[dict]]:
    """Resolve ``<presenter>@<variant>`` (or bare ``<presenter>`` = its default variant).

    ``profiles`` maps presenter id -> profile dict. Returns ``(record, issues)``; ``record`` is
    ``{id, presenter, variant, default, vrm, licence, status}``, or None plus an ``E_UNKNOWN_AVATAR``
    issue carrying did_you_mean and a JSON Patch fix against ``pointer``."""
    parsed = parse_ref(ref)
    known = []
    for pid, prof in profiles.items():
        _d, vs = profile_variants((prof or {}).get("avatar"))
        known += [f"{pid}@{v}" for v in vs]
    if parsed is None:
        return None, [issue("E_UNKNOWN_AVATAR", pointer, f"avatar reference {ref!r} is not '<presenter>@<variant>'; "
                            f"known: {sorted(known)}", severity="error", got=ref)]
    pid, var = parsed
    prof = profiles.get(pid)
    default, variants = profile_variants((prof or {}).get("avatar"))
    if var is None:
        var = default
    if prof is None or var not in variants:
        dym = difflib.get_close_matches(str(ref), known, n=3, cutoff=0.5)
        if not dym and prof is not None and default:
            dym = [f"{pid}@{default}"]
        what = (f"presenter {pid!r} has no avatar variant {var!r} (has {sorted(variants)})" if prof is not None
                else f"no presenter {pid!r}")
        return None, [issue("E_UNKNOWN_AVATAR", pointer, f"avatar {ref!r}: {what}; known: {sorted(known)}",
                            severity="error", got=ref, did_you_mean=dym or None,
                            fix=[{"op": "replace", "path": pointer, "value": dym[0]}] if dym else None,
                            auto_fixable=len(dym) == 1)]
    spec = variants[var]
    return {"id": f"{pid}@{var}", "presenter": pid, "variant": var, "default": var == default, "vrm": spec["vrm"],
            "licence": spec.get("licence"), "status": variant_status(spec)}, []


def profile_issues(avatar, *, pointer: str = "/avatar") -> list[dict]:
    """Problems in one profile's ``avatar`` block (see ``profile.schema.json``). Never raises."""
    out: list[dict] = []
    if avatar is None:
        return out
    if not isinstance(avatar, Mapping):
        return [issue("E_PROFILE_AVATAR", pointer, "avatar must be an object", severity="error",
                      got=type(avatar).__name__)]
    variants = avatar.get("variants")
    if variants is None:
        if not avatar.get("vrm"):
            out.append(issue("E_PROFILE_AVATAR", pointer + "/vrm", "legacy avatar block needs a 'vrm' path",
                             severity="error"))
        return out
    if not isinstance(variants, Mapping) or not variants:
        return [issue("E_PROFILE_AVATAR", pointer + "/variants", "variants must be a non-empty object "
                      "{variant: {vrm, licence, status}}", severity="error")]
    for name, spec in variants.items():
        vp = f"{pointer}/variants/{name}"
        if not VARIANT_RE.match(str(name)):
            out.append(issue("E_PROFILE_AVATAR", vp, f"variant id {name!r} must be 1-32 letters, digits, '.', '_' "
                             "or '-' (no '@')", severity="error", got=name))
        if not isinstance(spec, Mapping):
            out.append(issue("E_PROFILE_AVATAR", vp, "a variant must be an object {vrm, licence, status}",
                             severity="error"))
            continue
        if not isinstance(spec.get("vrm"), str) or not spec.get("vrm"):
            out.append(issue("E_PROFILE_AVATAR", vp + "/vrm", "variant needs a project-relative 'vrm' path",
                             severity="error"))
        st = spec.get("status")
        if st is not None and st not in VARIANT_STATUSES:
            dym = difflib.get_close_matches(str(st), VARIANT_STATUSES, n=1, cutoff=0.5)
            out.append(issue("E_PROFILE_AVATAR", vp + "/status", f"status {st!r} must be one of "
                             f"{list(VARIANT_STATUSES)}", severity="error", got=st, did_you_mean=dym or None,
                             fix=[{"op": "replace", "path": vp + "/status", "value": dym[0]}] if dym else None,
                             auto_fixable=False))
    default = avatar.get("default")
    if default not in variants:
        first = next(iter(variants))
        out.append(issue("E_PROFILE_AVATAR", pointer + "/default", f"default {default!r} is not one of the variants "
                         f"{list(variants)}", severity="error", got=default, did_you_mean=[first],
                         fix=[{"op": "replace", "path": pointer + "/default", "value": first}], auto_fixable=False))
        return out
    dspec = variants[default] if isinstance(variants[default], Mapping) else {}
    for key in ("vrm", "licence"):
        if key in avatar and avatar[key] != dspec.get(key):
            out.append(issue("W_AVATAR_MIRROR_STALE", f"{pointer}/{key}", f"top-level avatar.{key} (kept for old "
                             f"readers) differs from the default variant {default!r}; it must mirror it",
                             got=avatar[key], fix=[{"op": "replace", "path": f"{pointer}/{key}",
                                                    "value": dspec.get(key)}], auto_fixable=True))
    if "vrm" not in avatar:
        out.append(issue("W_AVATAR_MIRROR_STALE", pointer + "/vrm", "top-level avatar.vrm mirror of the default "
                         "variant is missing; old readers need it",
                         fix=[{"op": "add", "path": pointer + "/vrm", "value": dspec.get("vrm")}], auto_fixable=True))
    return out
