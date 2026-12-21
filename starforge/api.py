"""The single Starforge tool surface for AI agents. The CLI and the MCP server wrap it.

Every tool returns a JSON-serialisable dict and never raises for caller mistakes:

    {"ok": true,  ...tool fields...}
    {"ok": false, "code": "E_...", "error_kind": "invalid|runtime|not_implemented|conflict|exists",
     "message": "...", "issues": [Issue, ...]}

Issues follow ``starforge.issue/1``: code, severity, JSON Pointer path, message, got, did_you_mean,
RFC 6902 fix, auto_fixable. ``TOOLS`` holds each tool's JSON Schema and AI-facing description;
``call_tool(name, arguments)`` is the checked dispatcher the MCP server uses.

Scene -> media: ``plan_shots`` (cached stages -> render doc, a ``plan`` job), ``render_preview`` /
``render_final`` (Blender under the GPU lock, ``render_*`` jobs), ``inspect_render`` (labelled contact
sheet), ``job_status`` / ``list_jobs`` / ``cancel_job``. Jobs live in ``output/.starforge/jobs/<id>/``.

Tools on the roadmap but not built yet (register_asset, synthesize_lines) resolve through the module
``__getattr__`` and return ``E_NOT_IMPLEMENTED`` with ``status: "planned"``.

File arguments are project-relative (resolved against the studio root, never the caller's cwd) and
must stay inside the studio folder. Importing this module imports no renderer, warp, torch, bpy or
newton; numpy-heavy components load only inside the tool that needs them.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from starforge.corridorkey import key_footage  # noqa: F401
from starforge.motionbricks import make_walk  # noqa: F401
from starforge.motion_tools import check_motion, make_motion  # noqa: F401
from starforge.project import ENGINE, ROOT

from starforge.api_results import (  # noqa: F401
    _errors_first, _fail, _issue, _json_schema_head, _maybe_json, _ok, _read_json, _rel, _studio_file, _write_guard,
    exit_code, writable_dirs)
from starforge.api_scenes import (  # noqa: F401
    _is_scene, _load_scene_arg, get_scene, import_scene, list_scenes, patch_scene, scaffold_scene, trim_scene,
    validate_scene)
from starforge.api_jobs import (  # noqa: F401
    _render_summary, _show_render_root, cancel_job, inspect_render, job_status, JOB_TOOLS, list_jobs, plan_shots,
    render_final, render_preview)
from starforge.api_storyboard import storyboard  # noqa: F401
from starforge.api_tools import TOOLS

SCHEMA_DIR = ENGINE / "schemas"
PLANNED = {
    "register_asset": "Register a prop, sfx, b-roll or music asset with licence and provenance.",
    "synthesize_lines": "Audio-only plan stage: TTS for changed lines (today: plan_shots runs it as its tts stage).",
}
PLANNED_SCHEMAS = ("render_doc", "episode", "stage", "render_result")


# ------------------------------------------------------------------------------------- discovery
_HEAVY_AVATAR_KEYS = ("bones", "finger_chains", "native_expressions", "canonical_map", "look_at", "validation",
                      "meta", "spring_groups", "custom_expressions", "empty_expressions", "has", "collider_groups",
                      "generator", "bytes", "sha256", "cache", "status_source", "spec_version")


def _summarise(doc: dict) -> dict:
    out = dict(doc)
    if isinstance(out.get("avatars"), list):
        out["avatars"] = [{k: v for k, v in a.items() if k not in _HEAVY_AVATAR_KEYS} | (
            {"licence": {k: a["licence"].get(k) for k in ("name", "commercial_ok")}} if isinstance(a.get("licence"), dict)
            else {}) for a in out["avatars"]]
    if isinstance(out.get("components"), list):
        keep = ("id", "kind", "runtime", "status", "licence", "commercial_ok", "gpu", "description", "reason")
        out["components"] = [{k: c.get(k) for k in keep if c.get(k) is not None} | (
            {"network_required": (c.get("network") or {}).get("required")} if isinstance(c.get("network"), dict)
            else {}) for c in out["components"]]
    if isinstance(out.get("lighting_presets"), list):
        out["lighting_presets"] = [{k: v for k, v in p.items() if k != "lights"} for p in out["lighting_presets"]]
    if isinstance(out.get("presenters"), list):
        out["presenters"] = [{k: v for k, v in p.items() if k not in ("canon",)} for p in out["presenters"]]
    return out


def describe(show: str | None = None, section: str | None = None, detail: str = "summary") -> dict:
    """Capability document (starforge.capabilities/1): what exists and may be used."""
    from starforge.registry import RegistryError
    from starforge.registry import describe as _describe
    if detail not in ("summary", "full"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'summary' or 'full'", path="/detail", got=detail,
                     did_you_mean=["summary"], fix=[{"op": "replace", "path": "/detail", "value": "summary"}],
                     auto_fixable=True)
    try:
        doc = _describe(show=show, section=section)
    except RegistryError as e:
        return _fail(e.issues[0]["code"], e.issues[0]["message"], issues=e.issues)
    return _ok(detail=detail, capabilities=doc if detail == "full" else _summarise(doc))


def list_assets(kind: str, show: str | None = None, query: str | None = None) -> dict:
    """One asset kind (gesture, avatar, lighting_preset, ...), optionally filtered."""
    from starforge.registry import RegistryError
    from starforge.registry import list_assets as _list
    if kind in ("scene", "scenes"):
        items = list_scenes(query)
        if show:
            items = [s for s in items if s.get("show") == show]
        return _ok(kind="scene", count=len(items), items=items, searched=[d + "/" for d in writable_dirs()])
    try:
        items = _list(kind, show=show, query=query)
    except RegistryError as e:
        return _fail(e.issues[0]["code"], e.issues[0]["message"], issues=e.issues)
    return _ok(kind=kind, count=len(items), items=items)


def schema_names() -> list[str]:
    names = sorted(p.name[:-len(".schema.json")] for p in SCHEMA_DIR.glob("*.schema.json"))
    return names + ["issue_codes"]


def get_schema(name: str) -> dict:
    """A published JSON Schema (or the issue-code catalogue) by name."""
    from starforge.validate.issues import suggest
    names = schema_names()
    if name in PLANNED_SCHEMAS:
        return _fail("E_NOT_IMPLEMENTED", f"schema {name!r} is planned but not published yet; available: {names}",
                     kind="not_implemented", path="/name", got=name, status="planned")
    if name not in names:
        dym = suggest(str(name), names, cutoff=0.5)
        return _fail("E_UNKNOWN_SCHEMA", f"unknown schema {name!r}; available: {names}", path="/name", got=name,
                     did_you_mean=dym or None, fix=[{"op": "replace", "path": "/name", "value": dym[0]}] if dym else None,
                     auto_fixable=len(dym) == 1)
    p = SCHEMA_DIR / ("issue_codes.json" if name == "issue_codes" else f"{name}.schema.json")
    doc, err = _read_json(p, "name")
    if err:
        return err
    return _ok(name=name, id=doc.get("$id", f"starforge://schema/{name}"), path=_rel(p), schema=doc)


# ------------------------------------------------------------------------------- production tools
def lipsync(wav: str, text: str | None = None, *, fps: int = 24, line_id: str | None = None,
            refresh: bool = False) -> dict:
    """Per-line visemes (starforge.visemes/1) from a WAV and its transcript; cached by content hash."""
    p, err = _studio_file(wav, "wav", pattern="*.wav")
    if err:
        return err
    from starforge.lipsync import LipsyncError, run_detailed
    try:
        res = run_detailed(p, text, fps=fps, line_id=line_id, refresh=refresh)
    except LipsyncError as e:
        kind = "runtime" if e.exit_code in (1, 4) else "invalid"
        return _fail(e.code, e.message, kind=kind, issues=e.issues)
    res = dict(res)
    res.pop("ok", None)
    res["path"] = _rel(Path(res["path"]))
    return _ok(**res)


def plan_performance(scene: Any = None, *, path: str | None = None, apply: bool = False, seed: int = 0,
                     density: Any = 1.0, include: list[str] | None = None, words: Any = None,
                     visemes: Any = None, rules: dict | None = None, replace_auto: bool = True,
                     detail: str = "full", backend: str | None = None) -> dict:
    """Auto-performance planner (starforge.plan.performance): proposed ``"auto": true`` track entries.

    Returns ``{ok, proposed, patch, stats, issues, counts}``; ``apply=True`` adds the patched scene
    (in memory only - save it with ``patch_scene(path, patch, if_rev=rev)``). ``detail="summary"``
    leaves out ``proposed``/``patch``/``scene`` (stats and issues only).
    """
    from starforge.plan import PlanError
    from starforge.plan import plan_performance as _plan
    from starforge.validate import counts, to_dicts
    from starforge.validate import validate_scene as _validate
    if detail not in ("full", "summary"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'full' or 'summary'", path="/detail", got=detail,
                     fix=[{"op": "replace", "path": "/detail", "value": "full"}])
    doc, src, err = _load_scene_arg(scene, path)
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", "plan_performance needs a starforge.scene/1 document (top-level \"schema\": "
                     "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                     got=doc.get("schema") if isinstance(doc, dict) else type(doc).__name__)
    schema_errors = [i for i in to_dicts(_validate(doc, level="schema")) if i["severity"] == "error"]
    if schema_errors:
        return _fail("E_SCENE_INVALID", f"the scene has {len(schema_errors)} schema error(s); fix them first "
                     f"(validate_scene shows each with a fix). First: {schema_errors[0]['path'] or '/'}: "
                     f"{schema_errors[0]['message']}", issues=schema_errors)
    if isinstance(seed, str) and seed.strip().lstrip("-").isdigit():
        seed = int(seed)
    words, visemes, rules = _maybe_json(words), _maybe_json(visemes), _maybe_json(rules)
    for name, arg in (("words", words), ("visemes", visemes)):
        if isinstance(arg, str):
            _p, err = _studio_file(arg, name, pattern="*.json")
            if err:
                return err
    try:
        res = _plan(doc, words=words, visemes=visemes, seed=seed, density=density, include=include, rules=rules,
                    replace_auto=replace_auto, apply=apply, backend=backend)
    except PlanError as e:
        return _fail(e.code, str(e), issues=[e.issue])
    issues = _errors_first(res["issues"])
    out: dict = {}
    if src:
        out["path"] = src
        out["rev"] = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
    out.update(stats=res["stats"], counts=counts(issues), issues=issues)
    if detail == "full":
        out.update(proposed=res["proposed"], patch=res["patch"])
        if apply:
            out["scene"] = res["scene"]
    if src and res["patch"]:
        out["next_step"] = (f"nothing was written; to save the plan call patch_scene(path={src!r}, patch=<patch>, "
                            f"if_rev={out['rev']}). Re-planning later replaces only auto entries.")
    elif res["patch"]:
        out["next_step"] = ("nothing was written; apply 'patch' to the scene (patch_scene for a scene file) or use "
                            "apply=true to get the patched scene")
    return _ok(**out)


_RUNDOWN_KEYS =("schema_version", "width", "height", "fps", "background", "audio", "items", "transitions")
_RUNDOWN_AUDIO_KEYS = ("rate", "target_lufs", "true_peak_db", "fade_ms")
_RUNDOWN_ITEM_KEYS = ("id", "type", "path", "chapter", "gain_db", "in", "out", "duration", "audio")
_RUNDOWN_TRANSITION_KEYS = ("between", "type", "frames", "color", "video", "audio", "cut_frame", "gain_db")
_RUNDOWN_MEDIA = {"items": ("path", "audio"), "transitions": ("video", "audio")}


def _rundown_preflight(doc: Any, base: Path) -> list[dict]:
    """What starforge.edit does not report: unknown keys (did_you_mean + safe rename) and media paths
    that leave the studio folder (absolute elsewhere, UNC, or '..'). Pointers are into the rundown."""
    from starforge.spec.check import unknown_key_fix
    from starforge.validate.issues import suggest
    from starforge.validate.paths import lexical
    out: list[dict] = []
    if not isinstance(doc, dict):
        return out

    def unknown(container: dict, allowed: tuple, base_ptr: str):
        for k in container:
            if k in allowed:
                continue
            p = f"{base_ptr}/{k}"
            dym = suggest(str(k), allowed, cutoff=0.75)
            fix, auto, note = (unknown_key_fix(container, str(k), p, dym[0], f"{base_ptr}/{dym[0]}") if dym else
                               ([{"op": "remove", "path": p}], False, ""))
            out.append(_issue("E_RUNDOWN_UNKNOWN_FIELD", f"unknown rundown field {k!r}; allowed: {list(allowed)}"
                              + note, p, got=k, did_you_mean=dym or None, fix=fix, auto_fixable=auto and len(dym) == 1))

    unknown(doc, _RUNDOWN_KEYS, "")
    if isinstance(doc.get("audio"), dict):
        unknown(doc["audio"], _RUNDOWN_AUDIO_KEYS, "/audio")
    for key, allowed in (("items", _RUNDOWN_ITEM_KEYS), ("transitions", _RUNDOWN_TRANSITION_KEYS)):
        seq = doc.get(key)
        if not isinstance(seq, list):
            continue
        for i, it in enumerate(seq):
            if not isinstance(it, dict):
                continue
            unknown(it, allowed, f"/{key}/{i}")
            for f in _RUNDOWN_MEDIA[key]:
                v = it.get(f)
                if not isinstance(v, str) or not v:
                    continue
                # starforge.edit resolves relative paths against the rundown folder, then the studio root
                from_base = v if os.path.isabs(v) or v.replace("/", "\\").startswith("\\\\") else os.path.join(str(base), v)
                if lexical(from_base, ROOT) is None or lexical(v, ROOT) is None:
                    out.append(_issue("E_PATH_OUTSIDE_STUDIO", f"{key}[{i}].{f} {v!r} is outside the studio folder; "
                                      "media must be project-relative and stay inside it", f"/{key}/{i}/{f}", got=v))
    return out


def assemble_episode(rundown: Any, out: str | None = None, *, validate_only: bool = False,
                     workers: int | None = None) -> dict:
    """Assemble a starforge.edit rundown into an mp4 (wraps starforge.edit.assemble; never overwrites)."""
    from starforge.validate import problems_to_issues, to_dicts
    from starforge.validate.paths import inside
    rundown = _maybe_json(rundown)
    base_dir = None
    if isinstance(rundown, str):
        p, err = _studio_file(rundown, "rundown", pattern="*.json")
        if err:
            return err
        rundown_arg: Any = p
        doc, err = _read_json(p, "rundown")
        if err:
            return err
        base = p.parent
    elif isinstance(rundown, dict):
        rundown_arg, base_dir, doc, base = rundown, ROOT, rundown, ROOT
    else:
        return _fail("E_BAD_ARGUMENT", "rundown must be a project-relative path or a rundown object", path="/rundown")
    if not validate_only and out is None:
        return _fail("E_BAD_ARGUMENT", "'out' (project-relative .mp4 path) is required unless validate_only=true",
                     path="/out")
    pre = _rundown_preflight(doc, base)
    outside = [i for i in pre if i["code"] == "E_PATH_OUTSIDE_STUDIO"]
    if outside:  # refuse before starforge.edit touches any of it
        return _fail("E_PATH_OUTSIDE_STUDIO", f"rundown media outside the studio ({len(outside)}): "
                     f"{outside[0]['message']}", issues=pre)
    if inside(base, ROOT) is None:
        return _fail("E_PATH_OUTSIDE_STUDIO", "the rundown folder is outside the studio", path="/rundown")
    out_p = None
    if out is not None:
        out_p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(out_p, "out", out)
        if err:
            return err
    try:
        from starforge.edit.assemble import ValidationError, assemble, check_rundown  # heavy: av, cv2, numpy
    except ImportError as e:
        return _fail("E_RUNTIME_MISSING", f"starforge.edit cannot be imported in this interpreter: {e}",
                     kind="runtime")

    def invalid(e=None) -> dict:
        iss = pre + (to_dicts(problems_to_issues(e.problems, code="E_RUNDOWN_INVALID", source="starforge.edit",
                                                 known_keys=_RUNDOWN_KEYS)) if e is not None else [])
        return _fail("E_RUNDOWN_INVALID", f"rundown is invalid ({len(iss)} problem(s)): {iss[0]['message']}",
                     issues=iss)
    if pre:  # unknown keys: report them together with everything starforge.edit finds, never assemble
        from starforge.edit.assemble import validate_rundown
        try:
            validate_rundown(doc, base_dir=base)
        except ValidationError as e:
            return invalid(e)
        return invalid()
    try:
        if validate_only:
            rep = check_rundown(rundown_arg, base_dir=base_dir)
            return _ok(validated=True, frames=rep["frames"], duration=rep["duration"],
                       clipped_sting_frames=rep["clipped_sting_frames"])
        rep = assemble(rundown_arg, out_p, workers=workers, base_dir=base_dir)
    except ValidationError as e:
        return invalid(e)
    except FileExistsError as e:
        return _fail("E_EXISTS", str(e), kind="exists", path="/out")
    except (OSError, RuntimeError, ValueError) as e:
        return _fail("E_RUNTIME", f"{type(e).__name__}: {e}", kind="runtime")
    lo = rep.get("audio", {}).get("loudness", {})
    return _ok(output=_rel(Path(rep["output"])), report=_rel(out_p.with_suffix(".report.json")),
               frames=rep.get("frames"), duration=rep.get("duration"), chapters=rep.get("chapters"),
               loudness_before=lo.get("before"), loudness_after=lo.get("after_output"),
               warnings=rep.get("loudness_warnings", []))


def run_qa(scene: Any = None, *, path: str | None = None, assembled: str | None = None, mix: str | None = None,
           gates: Any = None, visemes: Any = None, thresholds: Any = None) -> dict:
    """Data-level quality gates (starforge.qa): audio, lip sync, timing, pacing, performance, refs.

    Returns the ``starforge.qa/1`` document. A failed gate gives ``ok: false`` with code
    ``E_QA_FAILED`` (exit 2) plus the full document; warnings keep ``ok: true``. ``scene``/``path``
    may be omitted when only ``assembled``/``mix`` audio is checked.
    """
    from starforge.qa.gates import QAError
    from starforge.qa.gates import run as _run
    scene_doc, src = None, None
    if scene is not None or path is not None:
        scene_doc, src, err = _load_scene_arg(scene, path)
        if err:
            return err
        if not _is_scene(scene_doc):
            return _fail("E_NOT_A_SCENE", "run_qa needs a starforge.scene/1 document (top-level \"schema\": "
                         "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                         got=scene_doc.get("schema") if isinstance(scene_doc, dict) else type(scene_doc).__name__)
    elif assembled is None and mix is None:
        return _fail("E_BAD_ARGUMENT", "pass 'scene' (object) or 'path' (scene file), and/or 'assembled' / 'mix' "
                     "audio to check", path="/scene")
    files: dict = {}
    for name, arg, pat in (("assembled", assembled, "*.mp4|*.mov|*.mkv|*.m4v|*.wav"),
                           ("mix", mix, "*.wav|*.flac|*.mp4|*.m4a")):
        if arg is not None:
            files[name], err = _studio_file(arg, name, pattern=pat)
            if err:
                return err
    visemes = _maybe_json(visemes)
    vis: dict = {}
    if visemes is not None:
        if not isinstance(visemes, dict):
            return _fail("E_BAD_ARGUMENT", "visemes must be an object {line_id: project-relative visemes .json}",
                         path="/visemes", got=visemes if not isinstance(visemes, list) else None)
        for lid, v in visemes.items():
            esc = str(lid).replace("~", "~0").replace("/", "~1")
            vis[lid], err = _studio_file(v, f"visemes/{esc}", pattern="*.json",
                                         accept=_json_schema_head("starforge.visemes/1"))
            if err:
                return err
    try:
        doc = _run(scene_doc, scene_path=src, assembled=files.get("assembled"), mix=files.get("mix"),
                   gates=_maybe_json(gates), visemes=vis, thresholds=_maybe_json(thresholds), root=ROOT)
    except QAError as e:
        return _fail(e.code, e.issues[0]["message"], issues=e.issues)
    ok = doc.pop("ok")
    if ok:
        return _ok(**doc)
    failed = [g for g in doc["gates"] if g["status"] == "fail"]
    return {"ok": False, "code": "E_QA_FAILED", "error_kind": "invalid",
            "message": f"{len(failed)} QA gate(s) failed ({', '.join(g['id'] for g in failed)}); first: "
                       f"{failed[0]['id']}: {failed[0]['message']}", **doc}


# ----------------------------------------------------------------------------------------- doctor
_DEPS = {"pydantic": "scene/issue models", "jsonschema": "schema checks", "av": "PyAV video I/O (edit, replay)",
         "soundfile": "audio I/O (lipsync, edit)", "numpy": "numerics", "cv2": "OpenCV (edit, replay)",
         "PIL": "Pillow (graphics)", "faster_whisper": "word timings (optional)",
         "mcp": "official MCP SDK (optional; starforge.mcp_server needs no SDK)"}
_REQUIRED_DEPS = ("pydantic", "jsonschema")


def doctor() -> dict:
    """What this machine can run: interpreter, packages, binaries, runtimes and network needs."""
    deps = {}
    for mod, why in _DEPS.items():
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        deps[mod] = {"present": spec is not None, "for": why}
    missing = [m for m in _REQUIRED_DEPS if not deps[m]["present"]]
    try:
        from starforge.lipsync import doctor as _lip_doctor
        rhubarb = _lip_doctor()
    except Exception as e:  # pragma: no cover
        rhubarb = {"available": False, "issues": [_issue("E_LIPSYNC_BACKEND_MISSING", str(e))]}
    if not rhubarb.get("available"):
        missing.append("rhubarb")

    def which(name: str) -> str | None:
        return shutil.which(name) or shutil.which(name + ".exe")

    blender = which("blender")
    binaries = {"blender": {"path": blender, "found_via": "PATH" if blender else None,
                            "note": None if blender else "not on PATH (renders need it)"},
                "ffmpeg": {"path": which("ffmpeg")}, "ffprobe": {"path": which("ffprobe")}}
    for b in ("blender", "ffmpeg"):
        if not binaries[b]["path"]:
            missing.append(b)
    addon_dir = ROOT / "tools" / "blender_addons"
    vrm_addon = sorted(p.name for p in addon_dir.iterdir() if "vrm" in p.name.lower()) if addon_dir.is_dir() else []
    llama = ROOT / "local-llm" / "bin" / "llama-server.exe"
    vlm_models = sorted(p.name for p in (ROOT / "local-llm" / "models").iterdir()) \
        if (ROOT / "local-llm" / "models").is_dir() else []
    embedded = ROOT / "tools" / "starforge-python" / "python.exe"
    whisper_cache = ROOT / "output" / ".starforge" / "models" / "faster-whisper"
    network = []
    try:
        from starforge.registry import describe as _describe
        caps = _describe(section="components")
        for c in caps.get("components", []):
            net = c.get("network") or {}
            if net.get("required"):
                network.append({"component": c.get("id"), "what": net.get("what")})
        for v in _describe(section="voices").get("voices", []):
            if v.get("requires_fetch"):
                network.append({"voice": v.get("id"), "what": f"voice prompt {v.get('prompt')} (fetched once)"})
    except Exception as e:  # pragma: no cover
        network.append({"error": f"registry unavailable: {e}"})
    if not whisper_cache.is_dir():
        network.append({"component": "replay.cues.word_timings", "what": "faster-whisper model not under "
                        f"{_rel(whisper_cache)}; one-time download (or a cached Hugging Face copy) needed"})
    return _ok(
        interpreter={"executable": sys.executable, "version": platform.python_version(),
                     "implementation": platform.python_implementation(), "platform": platform.platform()},
        studio_root=str(ROOT), dependencies=deps, missing=missing,
        runtimes={"rhubarb": rhubarb, "blender": binaries["blender"], "ffmpeg": binaries["ffmpeg"],
                  "ffprobe": binaries["ffprobe"],
                  "vrm_addon": {"dir": _rel(addon_dir), "present": bool(vrm_addon), "entries": vrm_addon},
                  "local_vlm": {"llama_server": _rel(llama), "present": llama.is_file(), "models": vlm_models},
                  "embedded_python": {"path": _rel(embedded), "present": embedded.is_file(),
                                      "note": "Python 3.13 with Pillow only; run starforge tools with the base "
                                              "interpreter"},
                  "whisper_models": {"dir": _rel(whisper_cache), "present": whisper_cache.is_dir()}},
        network_needed=network,
        fetch_manifest=_check_fetch_manifest())


_FETCH_MANIFESTS = (ROOT / "config" / "starforge.fetch_manifest.json", ENGINE / "registry" / "fetch_manifest.json")
_SHA_CACHE: dict = {}


def _sha256_file(p: Path) -> str:
    import hashlib
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def _check_fetch_manifest() -> dict:
    """The one-time download manifest: every entry pinned, present and hash-checked."""
    from starforge.validate.paths import inside
    found = next((m for m in _FETCH_MANIFESTS if m.is_file()), None)
    if found is None:
        searched = [_rel(m) for m in _FETCH_MANIFESTS]
        return {"path": None, "present": False, "searched": searched, "entries": [],
                "issues": [_issue("W_FETCH_MANIFEST_MISSING", f"no fetch manifest at {searched}")]}
    path = _rel(found)
    doc, err = _read_json(found, "fetch_manifest")
    if err:
        return {"path": path, "present": True, "entries": [], "issues": err["issues"]}
    entries, issues = [], []
    for i, e in enumerate(doc.get("entries") or []):
        if not isinstance(e, dict):
            continue
        rec = {k: e.get(k) for k in ("id", "component", "url", "sha256", "size", "licence", "local", "required")}
        rec["pinned"] = bool(e.get("sha256"))
        local = inside(e["local"], ROOT) if isinstance(e.get("local"), str) else None
        rec["local_present"] = bool(local and local.exists())
        if not rec["pinned"]:
            issues.append(_issue("W_FETCH_UNPINNED", f"{e.get('id')!r} has no sha256 pin; record the hash of the "
                                 "fetched copy", f"/entries/{i}/sha256"))
        if rec["pinned"] and local is not None and local.is_file():
            got = _sha256_file(local)
            rec["sha256_ok"] = got == e["sha256"]
            if not rec["sha256_ok"]:
                issues.append(_issue("E_FETCH_SHA_MISMATCH", f"{rec['local']} sha256 {got} does not match the pinned "
                                     f"{e['sha256']}", f"/entries/{i}/sha256", got=got))
        entries.append(rec)
    return {"path": path, "present": True, "entries": entries, "issues": issues}


# ------------------------------------------------------------------------------------- planned tools
def _planned(name: str):
    def tool(*_args, **_kwargs) -> dict:
        return _fail("E_NOT_IMPLEMENTED", f"{name} is on the roadmap but not implemented yet: {PLANNED[name]}",
                     kind="not_implemented", status="planned", tool=name)
    tool.__name__ = name
    tool.__doc__ = f"[planned] {PLANNED[name]} Returns E_NOT_IMPLEMENTED."
    return tool


def __getattr__(name: str):  # PEP 562: planned tools exist but are not 'implemented' to the registry
    if name in PLANNED:
        return _planned(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _type_ok(v: Any, spec: dict) -> bool:
    types = spec.get("type")
    if types is None:
        return True
    types = types if isinstance(types, list) else [types]
    check = {"string": lambda x: isinstance(x, str), "object": lambda x: isinstance(x, dict),
             "array": lambda x: isinstance(x, list), "boolean": lambda x: isinstance(x, bool),
             "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
             "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
             "null": lambda x: x is None}
    return any(check[t](v) for t in types if t in check)


def check_arguments(name: str, arguments: Any) -> list[dict]:
    """Issues for tool arguments against the tool's input schema (unknown/missing keys, types, enums)."""
    from starforge.validate.issues import suggest
    schema = TOOLS[name]["input_schema"]
    props = schema.get("properties", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return [_issue("E_BAD_ARGUMENT", "arguments must be an object", "")]
    out = []
    for k in arguments:
        if k not in props:
            dym = suggest(k, props, cutoff=0.5)
            note = ""
            if dym and dym[0] in arguments:  # a 'move' would overwrite the argument that is already there
                fix, auto = [{"op": "remove", "path": f"/{k}"}], False
                note = f"; {dym[0]!r} is already given, so the fix drops {k!r}"
            elif dym:
                fix, auto = [{"op": "move", "from": f"/{k}", "path": f"/{dym[0]}"}], len(dym) == 1
            else:
                fix, auto = [{"op": "remove", "path": f"/{k}"}], False
            out.append(_issue("E_BAD_ARGUMENT", f"unknown argument {k!r} for {name}; allowed: {sorted(props)}" + note,
                              f"/{k}", got=k, did_you_mean=dym or None, fix=fix, auto_fixable=auto))
    for k in schema.get("required", []):
        if k not in arguments:
            out.append(_issue("E_BAD_ARGUMENT", f"missing required argument {k!r}: {props[k].get('description', '')}",
                              f"/{k}"))
    for k, v in arguments.items():
        spec = props.get(k)
        if spec is None:
            continue
        val = _maybe_json(v) if spec.get("type") in ("object", "array") else v
        if spec.get("type") == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            continue
        if not _type_ok(val, spec):
            out.append(_issue("E_BAD_ARGUMENT", f"argument {k!r} must be of type {spec.get('type')}, got "
                              f"{type(v).__name__}", f"/{k}", got=v if not isinstance(v, (dict, list)) else None))
        elif "enum" in spec and val not in spec["enum"]:
            dym = suggest(str(val), spec["enum"], cutoff=0.4)
            out.append(_issue("E_BAD_ARGUMENT", f"argument {k!r} must be one of {spec['enum']}", f"/{k}", got=val,
                              did_you_mean=dym or None,
                              fix=[{"op": "replace", "path": f"/{k}", "value": dym[0]}] if dym else None,
                              auto_fixable=len(dym) == 1))
    return out


def call_tool(name: str, arguments: Any = None) -> dict:
    """Checked dispatch used by the MCP server: argument errors and crashes come back as results."""
    from starforge.validate.issues import suggest
    if name in PLANNED:
        return _planned(name)()
    if name not in TOOLS:
        names = sorted(TOOLS) + sorted(PLANNED)
        dym = suggest(str(name), names, cutoff=0.5)
        return _fail("E_UNKNOWN_TOOL", f"unknown tool {name!r}; available: {sorted(TOOLS)}", path="/name", got=name,
                     did_you_mean=dym or None)
    problems = check_arguments(name, arguments)
    if problems:
        return _fail("E_BAD_ARGUMENT", problems[0]["message"], issues=problems)
    args = dict(arguments or {})
    if name == "patch_scene" and isinstance(args.get("if_rev"), str):
        args["if_rev"] = int(args["if_rev"])
    fn = globals()[name]
    try:
        return fn(**args)
    except Exception as e:  # never let a crash reach the agent as a protocol error
        tb = traceback.extract_tb(e.__traceback__)[-1]
        return _fail("E_INTERNAL", f"{name} crashed: {type(e).__name__}: {e} ({Path(tb.filename).name}:{tb.lineno})",
                     kind="runtime")


__all__ = ["describe", "list_assets", "get_schema", "get_scene", "list_scenes", "writable_dirs", "validate_scene",
           "patch_scene", "scaffold_scene", "import_scene", "trim_scene", "lipsync", "plan_performance", "run_qa",
           "assemble_episode", "doctor", "plan_shots", "render_preview", "render_final", "inspect_render",
           "job_status", "list_jobs", "cancel_job", "storyboard", "make_motion", "check_motion", "key_footage", "call_tool", "check_arguments", "exit_code", "TOOLS", "PLANNED",
           "schema_names"]
