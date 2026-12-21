"""``describe()`` -> ``starforge.capabilities/1``: everything an agent may use, as data.

Sources (all read at call time, nothing hard-coded about any show or presenter):
    shows/registry.json (+ each show's config)      shows, layouts, show vocab layers
    presenters/<id>/profile.json                    presenters, voices, avatar references (env
                                                    STARFORGE_PRESENTERS_DIR pins another <dir>/<id>/profile.json)
    *.vrm under shared_assets/avatars/              avatars (structure parsed from the GLB JSON chunk; env
                                                    STARFORGE_AVATAR_SCAN pins which dir is scanned for loose,
                                                    unregistered VRMs, or "none")
    starforge/registry/vocab/*.json                 generic gestures, expressions, shot types
    starforge/qa/gates.json                         QA gate catalogue (run_qa)
    production/v3/studio_vocab.json (optional)      renderer truth: gesture support, sets, marks, cameras
    starforge.component('studio_lighting')          lighting presets (numpy only)
    starforge.replay.timeline                       replay event types and speeds
    starforge/registry/components.json + COMPONENTS component metadata (static, never imported)

Errors an agent can cause (unknown show, unknown asset kind) raise :class:`RegistryError`, whose
``issues`` carry a JSON Pointer ``path``, a stable ``code``, ``did_you_mean`` and a JSON-Patch ``fix``.
Problems in the studio's own data never raise; they are reported in the document's ``issues``.
"""
from __future__ import annotations

import ast
import difflib
import importlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import starforge

from . import avatars as _avatars
from .vocab import (STUDIO_VOCAB_REL, apply_renderer_gestures, generic_gestures, gesture_list, issue,
                    load_data, merge_gestures, named, read_json, show_vocab_path)

SCHEMA = "starforge.capabilities/1"
ENGINE_VERSION = "0.3.0"
from starforge.project import ENGINE, ROOT
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "capabilities.schema.json"
DEFAULT_CACHE = ROOT / "output" / ".starforge" / "avatars"
AVATAR_DIR_REL = "shared_assets/avatars"
MOTION_INDEX_REL = "shared_assets/motion/library/index.json"
ASSEMBLE_REL = "starforge/edit/assemble.py"

SECTIONS = ("shows", "presenters", "avatars", "voices", "gestures", "expressions", "lighting_presets",
            "replay", "graphics", "transitions", "sets", "marks", "cameras", "camera_shot_types",
            "props", "sfx", "poses", "motion_clips", "layouts", "qa_gates", "components", "tools")

# list_assets kind -> describe section
ASSET_KINDS = {
    "show": "shows", "presenter": "presenters", "avatar": "avatars", "voice": "voices",
    "gesture": "gestures", "expression": "expressions", "lighting": "lighting_presets",
    "lighting_preset": "lighting_presets", "replay_event": "replay", "graphic": "graphics",
    "transition": "transitions", "set": "sets", "mark": "marks", "camera": "cameras",
    "shot_type": "camera_shot_types", "prop": "props", "sfx": "sfx", "pose": "poses", "motion_clip": "motion_clips",
    "layout": "layouts", "qa_gate": "qa_gates", "component": "components", "tool": "tools",
}

_DEFAULT = object()


class RegistryError(ValueError):
    """Bad arguments from the caller. ``issues`` is a list of Issue dicts (code, path, message, fix...)."""

    def __init__(self, issues: list[dict]):
        self.issues = issues
        super().__init__("; ".join(f"{i['code']} at {i['path']}: {i['message']}" for i in issues))


def _unknown(code: str, pointer: str, what: str, got, allowed) -> RegistryError:
    allowed = sorted(allowed)
    dym = difflib.get_close_matches(str(got), allowed, n=3, cutoff=0.5)
    fix = [{"op": "replace", "path": pointer, "value": dym[0]}] if dym else None
    return RegistryError([issue(code, pointer, f"unknown {what} {got!r}; known: {allowed}", severity="error",
                                got=got, allowed=allowed, did_you_mean=dym or None, fix=fix,
                                auto_fixable=bool(dym and len(dym) == 1))])


def _shows_registry():
    from . import shows
    return shows


def _read_profile(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return doc


def _literal_assign(path: Path, name: str):
    """Value of a top-level ``NAME = <literal>`` in a source file, without importing it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


def _module_names(module: str) -> set[str] | None:
    """Top-level names a module defines or imports, by parsing its source (None if it doesn't exist)."""
    base = ENGINE.parent / Path(*module.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                return set()
            names = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.update((a.asname or a.name).split(".")[0] for a in node.names)
                elif isinstance(node, ast.Assign):
                    names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            return names
    return None


def _aspect(w: int, h: int) -> str:
    g = math.gcd(int(w), int(h)) or 1
    return f"{int(w) // g}:{int(h) // g}"


class _Ctx:
    """Per-call state: loaded inputs (each read once) and the issues/notes collected on the way."""

    def __init__(self, show, studio_vocab, show_vocab, cache_dir, validate_avatars):
        self.issues: list[dict] = []
        self.notes: list[str] = []
        self.sr = _shows_registry()
        self.reg = self.sr.registry()
        self.show_ids = list(self.reg.get("shows", {}))
        if show is not None and show not in self.show_ids:
            raise _unknown("E_UNKNOWN_SHOW", "/show", "show", show, self.show_ids)
        self.show = show
        self.shows_in_scope = [show] if show else self.show_ids
        self.cache_dir = cache_dir
        self.validate_avatars = validate_avatars
        self._configs: dict[str, dict | None] = {}
        self._profiles: dict[str, dict | None] = {}
        self._show_vocab_override = dict(show_vocab or {})
        self._show_vocabs: dict[str, dict | None] = {}
        self._show_vocab_off = os.environ.get(ENV_SHOW_VOCAB, "").strip().lower() == "none"
        env = os.environ.get(ENV_PRESENTERS, "").strip()   # hermetic tests: a fixture presenters dir
        self._presenters_dir: Path | None = (Path(env) if Path(env).is_absolute() else ROOT / env) if env else None
        # Loose (unregistered) VRMs are listed from a scan of shared_assets/avatars/; hermetic tests pin another
        # studio dir, or "none" (profile-registered VRMs only), so avatars the team is still building never shift them.
        env = os.environ.get(ENV_AVATAR_SCAN, "").strip()
        if env.lower() == "none":
            self._avatar_scan_dir: Path | None = None
        else:
            self._avatar_scan_dir = (Path(env) if Path(env).is_absolute() else ROOT / env) if env else ROOT / AVATAR_DIR_REL
        if studio_vocab:
            self._studio_path: Path | None = Path(studio_vocab)
        else:  # env pin (hermetic tests, alternate renderers): a path, or "none" = no renderer export
            env = os.environ.get(ENV_STUDIO_VOCAB, "").strip()
            self._studio_path = None if env.lower() == "none" else (Path(env) if env else ROOT / STUDIO_VOCAB_REL)
        self._studio = _DEFAULT
        self._avatars = None
        self._refs: list[dict] | None = None

    # ---- inputs -------------------------------------------------------------------------------
    def config(self, sid: str) -> dict | None:
        if sid not in self._configs:
            try:
                self._configs[sid] = self.sr.show(sid)
            except Exception as exc:  # broken studio data is reported, not raised
                self.issues.append(issue("E_SHOW_CONFIG", f"/shows/{sid}", f"show config failed to load: {exc}",
                                         severity="error", got=sid))
                self._configs[sid] = None
        return self._configs[sid]

    def presenter_ids(self) -> list[str]:
        if self.show:
            cfg = self.config(self.show) or {}
            return [p["id"] for p in cfg.get("presenters", []) if isinstance(p, dict) and "id" in p]
        return list(self.reg.get("presenters", []))

    def profile(self, pid: str) -> dict | None:
        if pid not in self._profiles:
            try:
                if self._presenters_dir is not None:
                    self._profiles[pid] = _read_profile(self._presenters_dir / pid / "profile.json")
                else:
                    self._profiles[pid] = self.sr.presenter(pid)
            except Exception as exc:
                self.issues.append(issue("E_PRESENTER_PROFILE", f"/presenters/{pid}",
                                         f"{self._profile_rel(pid)} failed to load: {exc}",
                                         severity="error", got=pid))
                self._profiles[pid] = None
        return self._profiles[pid]

    def _profile_rel(self, pid: str) -> str:
        if self._presenters_dir is None:
            return f"presenters/{pid}/profile.json"
        p = self._presenters_dir / pid / "profile.json"
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()

    def show_vocab(self, sid: str) -> dict | None:
        if sid not in self._show_vocabs:
            if sid in self._show_vocab_override:
                p = Path(self._show_vocab_override[sid])
            elif self._show_vocab_off:
                self._show_vocabs[sid] = None
                return None
            else:
                p = show_vocab_path(ROOT, sid, self.reg["shows"].get(sid))
            self._show_vocabs[sid] = read_json(p, self.issues, f"/shows/{sid}/vocab")
        return self._show_vocabs[sid]

    def studio(self) -> dict | None:
        if self._studio is _DEFAULT:
            doc = read_json(self._studio_path, self.issues, "/renderer_vocab") if self._studio_path else None
            if doc is None:
                self.notes.append(f"Renderer vocabulary not exported yet ({STUDIO_VOCAB_REL}); sets, marks and "
                                  "cameras are empty and gesture support is the engine's static snapshot.")
            elif doc.get("schema") != "starforge.vocab/1":
                self.issues.append(issue("W_SCHEMA_MISMATCH", "/renderer_vocab/schema",
                                         f"expected starforge.vocab/1, got {doc.get('schema')!r}",
                                         got=doc.get("schema")))
            self._studio = doc
        return self._studio

    def avatar_refs(self) -> list[dict]:
        """Every (presenter, variant) -> VRM reference in presenter profiles, in presenter order."""
        if self._refs is not None:
            return self._refs
        refs = []
        for pid in self.presenter_ids():
            prof = self.profile(pid) or {}
            for iss in _avatars.profile_issues(prof.get("avatar")):  # pointers/fixes are profile-relative
                rel = self._profile_rel(pid)
                self.issues.append({**{k: v for k, v in iss.items() if k not in ("fix", "auto_fixable")},
                                    "message": f"{rel} {iss['path']}: {iss['message']}",
                                    "path": f"/presenters/{pid}{iss['path']}", "auto_fixable": False})
            default, variants = _avatars.profile_variants(prof.get("avatar"))
            for var, spec in variants.items():
                refs.append({"presenter": pid, "variant": var, "vrm": spec["vrm"], "default": var == default,
                             "licence": spec.get("licence"), "status": _avatars.variant_status(spec)})
        self._refs = refs
        return refs


# ---- section builders ---------------------------------------------------------------------------
def _shows(ctx: _Ctx) -> list[dict]:
    out = []
    for sid in ctx.shows_in_scope:
        entry = ctx.reg["shows"].get(sid, {})
        cfg = ctx.config(sid) or {}
        layouts = []
        for oid, o in (cfg.get("outputs") or {}).items():
            if isinstance(o, dict) and o.get("width") and o.get("height"):
                layouts.append({"id": oid, "show": sid, "width": o["width"], "height": o["height"],
                                "fps": o.get("fps"), "aspect": _aspect(o["width"], o["height"]),
                                "orientation": "portrait" if o["height"] > o["width"] else "landscape"})
        vpath = show_vocab_path(ROOT, sid, entry)
        rec = {
            "id": sid, "name": cfg.get("name", sid), "short_name": cfg.get("short_name"),
            "motto": cfg.get("motto"), "status": entry.get("status", "unknown"), "beat": entry.get("beat"),
            "config": entry.get("config"),
            "presenters": [{"id": p.get("id"), "role": p.get("role")} for p in cfg.get("presenters", [])
                           if isinstance(p, dict)],
            "outputs": cfg.get("outputs", {}), "layouts": layouts,
            "publication": cfg.get("publication", {}),
            "lighting_preset": ((cfg.get("theme") or {}).get("lighting") or {}).get("preset"),
            "replay_speeds": (cfg.get("replay") or {}).get("speeds"),
            "segments": cfg.get("segments"),
            "vocab": vpath.relative_to(ROOT).as_posix() if (sid in ctx._show_vocab_override or vpath.is_file()) else None,
            "stage": entry.get("stage"),
        }
        out.append({k: v for k, v in rec.items() if v is not None})
    return out


def _presenters(ctx: _Ctx) -> list[dict]:
    roles = {}
    if ctx.show:
        roles = {p["id"]: p.get("role") for p in (ctx.config(ctx.show) or {}).get("presenters", [])}
    refs = ctx.avatar_refs()
    out = []
    for pid in ctx.presenter_ids():
        prof = ctx.profile(pid)
        if prof is None:
            continue
        mine = [r for r in refs if r["presenter"] == pid]
        default = next((r for r in mine if r["default"]), mine[0] if mine else None)
        rec = {"id": pid, "name": prof.get("name", pid), "played_by": prof.get("played_by"),
               "personality": prof.get("personality"),
               "avatar": f"{pid}@{default['variant']}" if default else None,
               "avatar_variants": {r["variant"]: f"{pid}@{r['variant']}" for r in mine},
               "variants": {r["variant"]: {"avatar": f"{pid}@{r['variant']}", "vrm": r["vrm"],
                                           "licence": r["licence"], "status": r["status"], "default": r["default"],
                                           **_publish_of(ctx, f"{pid}@{r['variant']}")}
                            for r in mine},
               "voice": pid if prof.get("voice") else None,
               "show_roles": prof.get("show_roles", {}), "canon": prof.get("canon", [])}
        if ctx.show:
            rec["role"] = roles.get(pid)
        out.append({k: v for k, v in rec.items() if v is not None})
    return out


def _publish_of(ctx: _Ctx, avatar_id: str) -> dict:
    """publish_ok / publish_blockers / publish_warnings of one avatar id (same rule as validate level 'final')."""
    rec = next((a for a in _avatars_section(ctx) if a.get("id") == avatar_id), None)
    if rec is None:
        return {"publish_ok": False, "publish_blockers": ["no avatar record (VRM missing or unreadable)"]}
    return {k: rec[k] for k in ("publish_ok", "publish_blockers", "publish_warnings") if k in rec}


def _avatars_section(ctx: _Ctx) -> list[dict]:
    if ctx._avatars is not None:
        return ctx._avatars
    refs = ctx.avatar_refs()
    by_path: dict[str, list[dict]] = {}
    for r in refs:
        by_path.setdefault(Path(r["vrm"]).as_posix(), []).append(r)
    scan = ctx._avatar_scan_dir
    files = sorted(scan.rglob("*.vrm")) if scan is not None and scan.is_dir() else []
    order = list(by_path)
    for f in files:
        try:   # an env scan dir outside the studio lists nothing (avatar paths are studio-relative)
            rel = f.relative_to(ROOT).as_posix()
        except ValueError:
            continue
        if rel not in by_path:
            order.append(rel)
    out = []
    for rel in order:
        mine = by_path.get(rel, [])
        path = ROOT / rel
        i = len(out)
        if mine:
            first = mine[0]
            aid = f"{first['presenter']}@{first['variant']}"
            aliases = [Path(rel).stem] + [f"{r['presenter']}@{r['variant']}" for r in mine[1:]]
        else:
            first, aid, aliases = None, Path(rel).stem, []
        base = {"id": aid, "file_id": Path(rel).stem, "path": rel, "aliases": aliases,
                "presenter": first["presenter"] if first else None,
                "variant": first["variant"] if first else None,
                "is_default": bool(first and first["default"]), "registered": bool(mine),
                "profile_licence": first["licence"] if first else None,
                "profile_status": first["status"] if first else None}
        if not path.is_file():
            ctx.issues.append(issue("E_AVATAR_FILE_MISSING", f"/avatars/{i}/path",
                                    f"profile references {rel}, which does not exist", severity="error", got=rel))
            out.append({**base, "exists": False, "status": "missing", "publish_ok": False,
                        "publish_blockers": ["VRM file missing"]})
            continue
        try:
            rec = _avatars.inspect(path, root=ROOT, cache_dir=ctx.cache_dir, validate=ctx.validate_avatars)
        except (OSError, _avatars.AvatarReadError) as exc:
            code = getattr(exc, "code", "E_AVATAR_INVALID")
            ctx.issues.append(issue(code, f"/avatars/{i}", f"{rel}: {exc}", severity="error", got=rel))
            out.append({**base, "exists": True, "status": "invalid", "publish_ok": False,
                        "publish_blockers": [str(exc)]})
            continue
        sc_path = _avatars.sidecar_path(path)
        sidecar = read_json(sc_path, ctx.issues, f"/avatars/{i}/sidecar")
        status, sc_issues = _avatars.status_from_sidecar(sidecar, rec["sha256"], pointer=f"/avatars/{i}")
        ctx.issues.extend(sc_issues)
        # One rule, shared with validate_scene(level='final'): publishing needs the VRM
        # commercial flag AND an approved conformance sidecar (audited licence, E_AVATAR_UNAPPROVED_FINAL)
        # AND a presenter-profile variant a human marked 'approved' (E_AVATAR_CANDIDATE_FINAL).
        blockers, warnings = [], []
        if not rec["licence"]["commercial_ok"]:
            blockers.append("VRM meta does not declare commercial use (E_AVATAR_NOT_COMMERCIAL)")
        if status != "approved":
            blockers.append(f"conformance sidecar status is {status}; validate level 'final' (render_final) needs an "
                            "approved conformance sidecar with an audited licence (E_AVATAR_UNAPPROVED_FINAL)")
        if first and first["status"] != "approved":
            blockers.append(f"profile variant status is {first['status']}; validate level 'final' needs a variant a "
                            "human marked 'approved' in the presenter profile (E_AVATAR_CANDIDATE_FINAL)")
        elif not first:
            blockers.append("not a registered presenter variant; validate level 'final' needs an approved variant "
                            "(E_AVATAR_CANDIDATE_FINAL)")
        out.append({**base, **rec, "id": aid, "path": rel, "exists": True, "status": status,
                    "status_source": sc_path.relative_to(ROOT).as_posix() if sidecar is not None else "default",
                    "publish_ok": not blockers, "publish_blockers": blockers, "publish_warnings": warnings})
    if ctx.show:
        keep = set(ctx.presenter_ids())
        out = [a for a in out if a["presenter"] is None or a["presenter"] in keep]
    ctx._avatars = out
    return out


def _voices(ctx: _Ctx) -> list[dict]:
    out = []
    for pid in ctx.presenter_ids():
        prof = ctx.profile(pid) or {}
        v = prof.get("voice")
        if not isinstance(v, dict):
            continue
        prompt = v.get("prompt")
        out.append({"id": pid, "presenter": pid, "ref": "profile", "engine": v.get("engine"), "prompt": prompt,
                    "tempo": v.get("tempo", 1.0), "licence": v.get("licence"),
                    "requires_fetch": isinstance(prompt, str) and "://" in prompt,
                    "params": {k: x for k, x in v.items() if k not in ("engine", "prompt", "tempo", "licence")}})
    return out


def _gesture_table(ctx: _Ctx) -> dict[str, dict]:
    g = generic_gestures()
    for sid in ctx.shows_in_scope:
        sv = ctx.show_vocab(sid)
        if sv:
            g = merge_gestures(g, sv.get("gestures"), f"show:{sid}", show_id=sid, issues=ctx.issues)
    return apply_renderer_gestures(g, ctx.studio())


def _gestures(ctx: _Ctx) -> list[dict]:
    return gesture_list(_gesture_table(ctx), show_id=ctx.show)


def _expressions(ctx: _Ctx) -> list[dict]:
    doc = load_data("expressions")
    inverse: dict[str, list[str]] = {}
    for v0, c in doc["vrm0_to_canonical"].items():
        inverse.setdefault(c, []).append(v0)
    rmap = (ctx.studio() or {}).get("expression_map") or {}
    out = []
    for eid, e in doc["canonical"].items():
        rec = {"id": eid, "group": e["group"], "desc": e["desc"], "vrm0": inverse.get(eid, []),
               "fallback": doc.get("fallbacks", {}).get(eid)}
        if eid in rmap:
            rec["renderer_map"] = rmap[eid]
        out.append(rec)
    return out


def _lighting(ctx: _Ctx) -> list[dict]:
    doc = load_data("lighting")
    descs = doc.get("presets", {})
    try:
        L = starforge.component("studio_lighting")
        names = list(L.STUDIO_LIGHTING_PRESETS)
    except Exception as exc:
        ctx.issues.append(issue("W_COMPONENT_UNAVAILABLE", "/lighting_presets",
                                f"studio_lighting component failed to load ({exc}); listing static preset ids only"))
        return [{"id": k, "desc": v.get("desc", ""), "mood": v.get("mood"), "source": "static"} for k, v in descs.items()]
    out = []
    for name in names:
        try:
            rig = L.build_studio_preset(name)
        except Exception as exc:
            ctx.issues.append(issue("W_COMPONENT_UNAVAILABLE", f"/lighting_presets/{name}", str(exc), got=name))
            continue
        lights = [{"name": li.name, "kind": li.kind, "kelvin": li.kelvin, "power_watts": li.power_watts}
                  for li in rig.lights]
        key = next((li.power_watts for li in rig.lights if li.name.startswith("key")), None)
        fill = next((li.power_watts for li in rig.lights if li.name.startswith("fill")), None)
        ratio = round(key / fill, 2) if key and fill else None
        haze = rig.volumetrics.density if rig.volumetrics.enabled else 0.0
        summary = (f"{len(lights)} lights; " + ", ".join(f"{li['name']} {li['power_watts']:.0f} W @ {li['kelvin']:.0f} K"
                                                         for li in lights)
                   + (f"; key:fill {ratio}:1" if ratio else "") + f"; haze {haze:g}")
        meta = descs.get(name, {})
        out.append({"id": name, "desc": meta.get("desc") or summary, "mood": meta.get("mood"), "summary": summary,
                    "lights": lights, "key_fill_ratio": ratio, "hdri_strength": rig.hdri_strength,
                    "haze_density": haze, "source": "component:studio_lighting"})
    return out


def _replay(ctx: _Ctx) -> dict:
    from starforge.replay import timeline as T  # stdlib-only module
    docs = load_data("replay_events")
    groups = {"playback": T.PLAYBACK, "drawing": T.DRAWING, "control": T.CONTROL, "graphic": T.GRAPHIC,
              "studio": T.STUDIO}
    types = {}
    for t in sorted(T.ALL_TYPES):
        group = next(g for g, s in groups.items() if t in s)
        d = docs["types"].get(t)
        if d is None:
            ctx.issues.append(issue("W_VOCAB_UNDOCUMENTED", f"/replay/event_types/{t}",
                                    f"replay event type {t!r} has no field documentation", got=t))
            d = {"desc": "", "fields": {}}
        types[t] = {"group": group, "desc": d.get("desc", ""), "fields": d.get("fields", {})}
    show_speeds = {}
    for sid in ctx.shows_in_scope:
        sp = ((ctx.config(sid) or {}).get("replay") or {}).get("speeds")
        if sp:
            show_speeds[sid] = sp
    return {"schema_version": T.SCHEMA_VERSION, "event_types": types,
            "speeds": [float(s) for s in T.DEFAULT_SPEEDS], "show_speeds": show_speeds,
            "end_states": sorted(T.END_STATES),
            "layouts": [{"id": k, "desc": v} for k, v in docs.get("layouts", {}).items()],
            "common_fields": docs.get("common", {}), "drawing_fields": docs.get("drawing_common", {}),
            "limits": {"max_events": T.MAX_EVENTS, "max_points": T.MAX_POINTS, "max_total_points": T.MAX_TOTAL_POINTS}}


def _graphics(ctx: _Ctx) -> list[dict]:
    from starforge.replay import timeline as T
    docs = load_data("replay_events")["types"]
    return [{"id": g, "desc": docs.get(g, {}).get("desc", ""), "fields": docs.get(g, {}).get("fields", {}),
             "event_type": g} for g in sorted(T.GRAPHIC)]


def _transitions(ctx: _Ctx) -> list[dict]:
    doc = load_data("transitions")["transitions"]
    live = _literal_assign(ENGINE.parent / ASSEMBLE_REL, "TRANSITION_TYPES")
    if live is not None and set(live) != set(doc):
        ctx.issues.append(issue("W_VOCAB_DRIFT", "/transitions",
                                f"assembler transition types {sorted(live)} differ from the registry {sorted(doc)}",
                                got=sorted(live)))
    return [{"id": k, "desc": v["desc"], "fields": v.get("fields", {})} for k, v in doc.items()]


def _layer_items(ctx: _Ctx, key: str) -> list[dict]:
    """Items of one table from the renderer vocab plus each in-scope show vocab (tagged by source)."""
    out = []
    studio = ctx.studio()
    if studio:
        for rec in named(studio.get(key)):
            rec.setdefault("source", f"renderer:{studio.get('renderer', 'renderer')}")
            if ctx.show and rec.get("show") not in (None, ctx.show):
                continue
            out.append(rec)
    for sid in ctx.shows_in_scope:
        for rec in named((ctx.show_vocab(sid) or {}).get(key)):
            rec.setdefault("source", f"show:{sid}")
            rec.setdefault("show", sid)
            out.append(rec)
    return out


def _sets(ctx: _Ctx) -> list[dict]:
    out = []
    for s in _layer_items(ctx, "sets"):
        marks = s.get("marks")
        if isinstance(marks, dict):
            s["marks"] = sorted(marks)
        cams = s.get("cameras")
        if isinstance(cams, dict):
            s["cameras"] = sorted(cams)
        s.setdefault("marks", [])
        s.setdefault("cameras", [])
        out.append(s)
    return out


def _marks(ctx: _Ctx) -> list[dict]:
    out = _layer_items(ctx, "marks")
    seen = {m["id"] for m in out}
    for src in [ctx.studio()] + [ctx.show_vocab(sid) for sid in ctx.shows_in_scope]:
        for sid_, s in ((src or {}).get("sets") or {}).items():
            marks = (s or {}).get("marks") if isinstance(s, dict) else None
            for mid, m in (marks.items() if isinstance(marks, dict) else ((x, {}) for x in marks or [])):
                if mid not in seen:
                    out.append({"id": mid, "set": sid_, **(m if isinstance(m, dict) else {})})
                    seen.add(mid)
    return out


def _cameras(ctx: _Ctx) -> list[dict]:
    out = _layer_items(ctx, "cameras")
    stm = (ctx.studio() or {}).get("shot_type_map")
    if stm:
        for c in out:
            c.setdefault("shot_types", [t for t, pat in stm.items() if pat == c["id"]])
    return out


def _shot_types(ctx: _Ctx) -> list[dict]:
    stm = (ctx.studio() or {}).get("shot_type_map") or {}
    return [{"id": k, **v, "maps_to": stm.get(k)} for k, v in load_data("cameras")["shot_types"].items()]


def _poses(ctx: _Ctx) -> list[dict]:
    poses = json.loads((ENGINE / "core" / "poses.json").read_text(encoding="utf-8"))["poses"]
    return [{"id": k, "layer": p.get("layer", "upper_body"),
             "desc": p.get("description") or f"{p['mirror_of']}, mirrored"} for k, p in poses.items()]


def _motion_clips(ctx: _Ctx) -> list[dict]:
    doc = read_json(ROOT / MOTION_INDEX_REL, ctx.issues, "/motion_clips")
    if doc is None:
        ctx.notes.append(f"No motion clip library yet ({MOTION_INDEX_REL}).")
        return []
    return named(doc.get("clips"))


def _layouts(ctx: _Ctx) -> list[dict]:
    return [lay for s in _shows(ctx) for lay in s.get("layouts", [])]


def _qa_gates(ctx: _Ctx) -> list[dict]:
    from starforge.qa import catalogue as _qa_catalogue  # starforge/qa/gates.json; light (no numpy)
    audio = _literal_assign(ENGINE.parent / ASSEMBLE_REL, "AUDIO_DEFAULTS") or {}
    out = []
    for g in _qa_catalogue():
        th = {}
        for k, v in g.get("threshold", {}).items():
            if isinstance(v, str) and v.startswith("$assembler."):
                src = v.split(".", 1)[1]
                if src not in audio:
                    ctx.issues.append(issue("W_VOCAB_DRIFT", f"/qa_gates/{g['id']}/threshold/{k}",
                                            f"assembler AUDIO_DEFAULTS has no {src!r}", got=v))
                v = audio.get(src)
            elif isinstance(v, str) and v.startswith("$plan."):
                from starforge.qa import threshold_value  # performance_rules.json, read as data
                ref, v = v, threshold_value(v)
                if v is None:
                    ctx.issues.append(issue("W_VOCAB_DRIFT", f"/qa_gates/{g['id']}/threshold/{k}",
                                            f"performance_rules.json has no {ref[6:]!r}", got=ref))
            th[k] = v
        out.append({**g, "threshold": th, "status": g.get("status", "planned")})
    return out


def _components(ctx: _Ctx) -> list[dict]:
    static = load_data("components")["components"]
    out = []
    for name, (kind, target) in starforge.COMPONENTS.items():
        meta = static.get(name)
        if meta is None:
            ctx.issues.append(issue("W_COMPONENT_UNDOCUMENTED", f"/components/{name}",
                                    f"component {name!r} has no entry in starforge/registry/components.json", got=name))
            meta = {"description": "", "runtime": "unknown", "network": {"required": False, "what": None},
                    "writes": [], "gpu": False, "licence": "unknown", "commercial_ok": False,
                    "status": "unknown", "reason": "no static metadata"}
        elif meta.get("kind") not in (None, kind):
            ctx.issues.append(issue("W_VOCAB_DRIFT", f"/components/{name}/kind",
                                    f"components.json says kind {meta.get('kind')!r}, COMPONENTS says {kind!r}",
                                    got=meta.get("kind")))
        out.append(_component_record(name, kind, target, True, meta))
    for name, meta in static.items():
        if name not in starforge.COMPONENTS:
            out.append(_component_record(name, meta.get("kind", "pkg"), meta.get("target"), bool(meta.get("registered")),
                                         meta))
    return out


def _component_record(name, kind, target, registered, meta) -> dict:
    rec = {k: v for k, v in meta.items() if k not in ("kind", "target", "registered")}
    rec.update({"id": name, "name": name, "kind": kind, "target": target, "registered": registered})
    if kind in ("file", "script") and target:
        rec["available"] = (ROOT / target).is_file()
    elif kind == "pkg" and target and target.startswith("starforge."):
        p = ENGINE.parent / Path(*target.split("."))
        rec["available"] = p.is_dir() or p.with_suffix(".py").is_file()
    else:
        rec["available"] = None
    rec.setdefault("reason", None)
    return rec


def _tools(ctx: _Ctx) -> list[dict]:
    out = []
    cache: dict[str, set | None] = {}
    for t in load_data("tools")["tools"]:
        module, func = t["entry"].split(":")
        if module not in cache:
            cache[module] = _module_names(module)
        names = cache[module]
        out.append({"id": t["name"], **t, "status": "implemented" if names and func in names else "planned"})
    return out


def _props(ctx: _Ctx) -> list[dict]:
    return _layer_items(ctx, "props")


def _sfx(ctx: _Ctx) -> list[dict]:
    return _layer_items(ctx, "sfx")


_BUILDERS = {
    "shows": _shows, "presenters": _presenters, "avatars": _avatars_section, "voices": _voices,
    "gestures": _gestures, "expressions": _expressions, "lighting_presets": _lighting, "replay": _replay,
    "graphics": _graphics, "transitions": _transitions, "sets": _sets, "marks": _marks, "cameras": _cameras,
    "camera_shot_types": _shot_types, "props": _props, "sfx": _sfx, "poses": _poses, "motion_clips": _motion_clips,
    "layouts": _layouts, "qa_gates": _qa_gates, "components": _components, "tools": _tools,
}
assert set(_BUILDERS) == set(SECTIONS)


def engine_version() -> str:
    return getattr(starforge, "__version__", None) or ENGINE_VERSION


ENV_STUDIO_VOCAB = "STARFORGE_STUDIO_VOCAB"   # path to a starforge.vocab/1 file, or "none" (no renderer export)
ENV_SHOW_VOCAB = "STARFORGE_SHOW_VOCAB"       # "none": ignore shows/<id>/vocab.json layers (explicit show_vocab= still wins)
ENV_PRESENTERS = "STARFORGE_PRESENTERS_DIR"   # a dir of <id>/profile.json read instead of presenters/ (absolute or
                                              # studio-relative; hermetic tests pin fixture profiles with it)
ENV_AVATAR_SCAN = "STARFORGE_AVATAR_SCAN"     # the studio dir scanned for loose (unregistered) *.vrm instead of
                                              # shared_assets/avatars/ (absolute or studio-relative), or "none"


def describe(*, show: str | None = None, section: str | None = None, studio_vocab: str | Path | None = None,
             show_vocab: dict | None = None, cache_dir=_DEFAULT, validate_avatars: bool = True) -> dict:
    """Return the ``starforge.capabilities/1`` document.

    show          restrict shows, presenters, voices, avatars, layouts and show vocab to one show id
    section       return only one section (plus schema/engine_version/issues/notes)
    studio_vocab  path to a ``starforge.vocab/1`` renderer vocabulary (default: env STARFORGE_STUDIO_VOCAB
                  - a path or "none" -, else production/v3/studio_vocab.json)
    show_vocab    {show_id: path} overrides for show vocab layers (default shows/<id>/vocab.json)
    cache_dir     avatar cache directory (default output/.starforge/avatars; None disables caching)

    Raises RegistryError (E_UNKNOWN_SHOW / E_UNKNOWN_SECTION) for bad arguments.
    """
    if section is not None and section not in _BUILDERS:
        raise _unknown("E_UNKNOWN_SECTION", "/section", "section", section, SECTIONS)
    cache = DEFAULT_CACHE if cache_dir is _DEFAULT else (Path(cache_dir) if cache_dir else None)
    ctx = _Ctx(show, studio_vocab, show_vocab, cache, validate_avatars)
    doc = {"schema": SCHEMA, "engine_version": engine_version(), "show": show}
    if section:
        doc["section"] = section
    for name in ([section] if section else SECTIONS):
        doc[name] = _BUILDERS[name](ctx)
    doc["issues"] = ctx.issues
    doc["notes"] = list(dict.fromkeys(ctx.notes))
    return doc


def list_assets(kind: str, *, show: str | None = None, query: str | None = None, **describe_kw) -> list[dict]:
    """List one kind of asset (see ASSET_KINDS), optionally for one show and filtered by a text query.

    The query matches case-insensitively against id, name, description, aliases, tags, group and layer;
    every whitespace-separated term must match."""
    k = kind
    if isinstance(k, str) and k not in ASSET_KINDS:
        k = {v: kk for kk, v in ASSET_KINDS.items()}.get(k, k.rstrip("s") if k.endswith("s") else k)
    if k not in ASSET_KINDS:
        raise _unknown("E_UNKNOWN_KIND", "/kind", "asset kind", kind, ASSET_KINDS)
    sec = ASSET_KINDS[k]
    doc = describe(show=show, section=sec, **describe_kw)
    items = doc[sec]
    if sec == "replay":
        items = [{"id": t, **v} for t, v in items["event_types"].items()]
    if query:
        terms = query.lower().split()
        keys = ("id", "name", "desc", "description", "aliases", "tags", "group", "layer", "presenter", "mood", "kind")

        def hay(rec):
            return " ".join(str(rec.get(x, "")) for x in keys).lower()

        items = [r for r in items if all(t in hay(r) for t in terms)]
    return items
