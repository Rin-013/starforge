"""Plan and render tools and the jobs they run as: plan_shots, render_preview / render_final, inspect_render, job_status,
list_jobs, cancel_job."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from starforge.api_results import (
    _errors_first, _fail, _issue, _maybe_json, _ok, _read_json, _rel, _studio_file, writable_dirs)
from starforge.api_scenes import _is_scene, _load_scene_arg


# --------------------------------------------------------------------------- plan, render, jobs
JOB_TOOLS = ("plan_shots", "render_preview", "render_final", "inspect_render", "job_status", "list_jobs",
             "cancel_job")
_RUNTIME_CODES = ("E_TTS_FAILED", "E_RENDER_FAILED", "E_GPU_BUSY", "E_JOB_TIMEOUT", "E_JOB_ABANDONED",
                  "E_RUNTIME_MISSING", "E_INTERNAL", "E_LIPSYNC_BACKEND_MISSING")


def _job_kind(code: str) -> str:
    return "runtime" if code in _RUNTIME_CODES else "invalid"


def _names_arg(v: Any, name: str, allowed: tuple, *, extra=lambda s: False) -> tuple[list | None, dict | None]:
    """A list of names (or a comma-separated string) checked against ``allowed``."""
    from starforge.validate.issues import suggest
    v = _maybe_json(v)
    if v is None:
        return None, None
    if isinstance(v, str):
        v = [x.strip() for x in v.split(",") if x.strip()]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        return None, _fail("E_BAD_ARGUMENT", f"{name} must be a list of names from {list(allowed)}", path=f"/{name}",
                           got=v if not isinstance(v, (dict, list)) else None)
    for i, x in enumerate(v):
        if x not in allowed and not extra(x):
            dym = suggest(x, allowed, cutoff=0.5)
            return None, _fail("E_BAD_ARGUMENT", f"{name}[{i}] {x!r} is not one of {list(allowed)}",
                               path=f"/{name}/{i}", got=x, did_you_mean=dym or None,
                               fix=[{"op": "replace", "path": f"/{name}/{i}", "value": dym[0]}] if dym else None,
                               auto_fixable=len(dym) == 1)
    return v, None


def _job_or_fail(job_id: Any, name: str = "job_id", kinds: tuple | None = None) -> tuple[dict | None, dict | None]:
    from starforge import jobs
    from starforge.validate.issues import suggest
    if not jobs.valid_id(job_id):
        recent = [j["id"] for j in jobs.list_jobs(limit=50) if kinds is None or j["kind"] in kinds]
        dym = suggest(str(job_id), recent, cutoff=0.5) if isinstance(job_id, str) else []
        return None, _fail("E_JOB_NOT_FOUND", f"{name} {job_id!r} is not a job id (list_jobs lists them, e.g. "
                           f"{recent[:3]})", path=f"/{name}", got=job_id if not isinstance(job_id, (dict, list))
                           else None, did_you_mean=dym or None)
    job = jobs.status(job_id)
    if job is None:
        return None, _fail("E_JOB_NOT_FOUND", f"no job {job_id!r} under {jobs.rel(jobs.jobs_dir())}", path=f"/{name}",
                           got=job_id)
    if kinds and job["kind"] not in kinds:
        return None, _fail("E_BAD_ARGUMENT", f"{name} {job_id!r} is a {job['kind']} job; this needs one of {list(kinds)}",
                           path=f"/{name}", got=job_id)
    return job, None


def _counts(issues: list[dict]) -> dict:
    out = {"error": 0, "warning": 0, "info": 0}
    for i in issues:
        out[i.get("severity", "error")] = out.get(i.get("severity", "error"), 0) + 1
    return out


def _plan_payload(job: dict, detail: str = "summary") -> dict:
    """The plan_shots result for a (finished or running) plan job."""
    from starforge import api
    res = job.get("result") or {}
    issues = _errors_first(job.get("issues") or [])
    out = {"job_id": job["id"], "status": job["status"], "scene_id": job.get("scene_id"),
           "scene_rev": job.get("scene_rev"), "profile": res.get("profile") or (job.get("params") or {}).get("profile"),
           "backend": res.get("backend") or (job.get("params") or {}).get("backend"),
           "render_doc": res.get("render_doc"), "resolved_scene": res.get("resolved_scene"),
           "render_ready": bool(res.get("render_ready")), "stages": job.get("stages") or res.get("stages") or [],
           "estimate": res.get("estimate"), "shot_count": res.get("shot_count"), "issues": issues,
           "counts": _counts(issues)}
    if "render_ready_nonstrict" in res:
        out["render_ready_nonstrict"] = res["render_ready_nonstrict"]
    if res.get("fix_patch"):
        out["fix_patch"] = res["fix_patch"]
    shots = res.get("shots") or []
    out["shots"] = shots if detail == "full" else shots[:40]
    if detail != "full" and len(shots) > 40:
        out["shots_truncated"] = len(shots)
    if detail == "full":
        for k in ("render_doc", "resolved_scene"):
            if res.get(k):
                doc, err = _read_json(api.ROOT / res[k], k)
                if not err:
                    out.setdefault("documents", {})[k] = doc
    if job["status"] in ("queued", "running"):
        return _ok(**out, next_step=f"poll job_status(job_id={job['id']!r}) until status is done")
    if job["status"] == "done" and out["render_ready"]:
        return _ok(**out, next_step=f"render_preview(job_id={job['id']!r}, stills=[...]) and inspect_render for a "
                                    f"look; run_qa(path={out['resolved_scene']!r}) checks timing/lip sync on the "
                                    "resolved scene; then render_final(job_id=...)")
    errs = [i for i in issues if i.get("severity") == "error"]
    code = errs[0]["code"] if errs else ("E_JOB_CANCELLED" if job["status"] == "cancelled" else "E_PLAN_FAILED")
    if job["status"] == "done":
        msg = (f"plan finished (render doc {out['render_doc']}) but {len(errs)} error(s) block a "
               f"{'strict ' if res.get('strict') else ''}render; first: {errs[0]['path'] or '/'}: {errs[0]['message']}"
               if errs else "plan finished but is not render-ready")
        if res.get("render_ready_nonstrict"):
            msg += " (render_preview with strict=false would accept it)"
        nxt = ("apply fix_patch in ONE patch_scene call (ordered and test-guarded; separate index-based fixes "
               "shift each other), then plan_shots again" if out.get("fix_patch") else
               "fix the issues (patch_scene), then plan_shots again")
        # a finished plan with findings is not a tool failure: 'blocked' (MCP isError stays false)
        return {"ok": False, "blocked": True, "code": code, "error_kind": _job_kind(code), "message": msg,
                "next_step": nxt, **out}
    msg = f"plan {job['status']}" + (f": {errs[0]['message']}" if errs else "")
    return {"ok": False, "code": code, "error_kind": _job_kind(code), "message": msg, **out}


def plan_shots(scene: Any = None, *, path: str | None = None, profile: str = "preview", stages: Any = None,
               force: Any = None, tts: str | None = None, strict: bool = True, seed: int | None = None,
               wait: bool = True, detail: str = "summary", agent_id: str | None = None,
               backend: str | None = None) -> dict:
    """Scene -> render doc through cached stages (starforge.plan.pipeline); runs as a ``plan`` job.
    ``backend`` (``legacy`` | ``stage``; default env STARFORGE_RENDERER, else the show config's
    ``stage.renderer``, else legacy) is the render backend the doc is compiled for: tracks it cannot play are
    omitted with W_BACKEND_UNSUPPORTED warnings, and its own preflight decides render_ready."""
    from starforge import jobs
    from starforge.plan import pipeline
    profiles = pipeline.load_profiles()
    if profile not in profiles:
        return _fail("E_BAD_ARGUMENT", f"profile must be one of {sorted(profiles)}", path="/profile", got=profile,
                     fix=[{"op": "replace", "path": "/profile", "value": "preview"}])
    if detail not in ("summary", "full"):
        return _fail("E_BAD_ARGUMENT", "detail must be 'summary' or 'full'", path="/detail", got=detail,
                     fix=[{"op": "replace", "path": "/detail", "value": "summary"}])
    if tts is not None and tts not in pipeline.TTS_MODES:
        from starforge.validate.issues import suggest
        dym = suggest(str(tts), pipeline.TTS_MODES, cutoff=0.5)
        return _fail("E_BAD_ARGUMENT", f"tts must be one of {list(pipeline.TTS_MODES)}", path="/tts", got=tts,
                     did_you_mean=dym or None, fix=[{"op": "replace", "path": "/tts", "value": dym[0] if dym else
                                                     "auto"}], auto_fixable=len(dym) == 1)
    if isinstance(seed, str) and seed.strip().isdigit():
        seed = int(seed)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        return _fail("E_BAD_ARGUMENT", "seed must be a non-negative integer", path="/seed", got=seed)
    stages, err = _names_arg(stages, "stages", pipeline.STAGES)
    if err:
        return err
    force, err = _names_arg(force, "force", pipeline.CACHED + ("all",),
                            extra=lambda x: ":" in x and x.split(":", 1)[0] in ("tts", "words", "visemes"))
    if err:
        return err
    doc, src, err = _load_scene_arg(scene, path)
    if err:
        return err
    if not _is_scene(doc):
        return _fail("E_NOT_A_SCENE", "plan_shots needs a starforge.scene/1 document (top-level \"schema\": "
                     "\"starforge.scene/1\")", path="/scene" if src is None else "/path",
                     got=doc.get("schema") if isinstance(doc, dict) else type(doc).__name__)
    kind, err = _backend_or_fail(doc, backend)
    if err:
        return err
    params = {"path": src, "profile": profile, "stages": stages, "force": force, "tts": tts, "strict": bool(strict),
              "seed": seed, "agent_id": agent_id, "backend": kind}
    job = jobs.create("plan", scene_id=doc.get("id"), scene_rev=doc.get("rev", 0), params=params)
    rec = jobs.run(job, lambda ctx: pipeline.plan(ctx, doc, profile=profile, stages=stages, force=force, tts=tts,
                                                  strict=bool(strict), seed=seed, backend=kind), background=not wait)
    out = _plan_payload(rec, detail)
    if src:
        out["path"] = src
    return out


def _plan_for_render(scene: Any, path: Any, job_id: Any, *, profile: str, strict: bool,
                     agent_id: str | None, backend: str | None = None) -> tuple[dict | None, dict | None, dict | None]:
    """(plan job, render doc, failure): an existing plan job by id, or a fresh (cached) plan."""
    from starforge import api
    from starforge import jobs
    if job_id is not None:
        if scene is not None or path is not None:
            return None, None, _fail("E_BAD_ARGUMENT", "pass job_id (a plan job) OR scene/path, not both",
                                     path="/job_id")
        job, err = _job_or_fail(job_id, kinds=("plan",))
        if err:
            return None, None, err
        if job["status"] != "done" or not (job.get("result") or {}).get("render_doc"):
            return None, None, _fail("E_PLAN_NOT_READY", f"plan job {job_id} is {job['status']} and has no render doc; "
                                     "wait for it (job_status) or run plan_shots again", path="/job_id", got=job_id,
                                     job=_plan_payload(job))
        err = _stale_plan(job)
        if err:
            return None, None, err
    else:
        r = plan_shots(scene, path=path, profile=profile, strict=strict, agent_id=agent_id, backend=backend)
        if not r.get("job_id"):
            return None, None, r
        job = jobs.load(r["job_id"])
        if not r.get("render_doc"):
            return None, None, r
    doc, err = _read_json(api.ROOT / job["result"]["render_doc"], "job_id")
    if err:
        return None, None, err
    return job, doc, None


def _stale_plan(job: dict) -> dict | None:
    """E_PLAN_STALE when the plan job came from a scene file that has been patched since."""
    params = job.get("params") or {}
    src = params.get("path")
    if not src:
        return None
    p = _inside_root(src)
    doc, err = _read_json(p, "path") if p is not None and p.is_file() else (None, True)
    if err or not isinstance(doc, dict):
        return None       # the file is gone or unreadable: the job's own snapshot is all there is
    rev = doc.get("rev", 0) if isinstance(doc.get("rev", 0), int) else 0
    if rev == job.get("scene_rev"):
        return None
    return _fail("E_PLAN_STALE", f"plan job {job['id']} was made from {src} at rev {job.get('scene_rev')}, but the file "
                 f"is now at rev {rev}; rendering it would show the old revision. Run plan_shots(path={src!r}) and "
                 "render that job (or pass path= instead of job_id)", path="/job_id", got=job["id"],
                 current_rev=rev, plan_rev=job.get("scene_rev"),
                 fix=[{"op": "remove", "path": "/job_id"}, {"op": "add", "path": "/path", "value": src}])


def _render_summary(job: dict) -> dict:
    res = job.get("result") or {}
    issues = _errors_first(job.get("issues") or [])
    out = {"job_id": job["id"], "status": job["status"], "kind": job["kind"], "plan_job": job.get("parent"),
           **res, "issues": issues, "counts": _counts(issues)}
    if job["status"] in ("queued", "running"):
        return _ok(**out, next_step=f"poll job_status(job_id={job['id']!r})")
    if job["status"] == "done":
        return _ok(**out)
    errs = [i for i in issues if i.get("severity") == "error"]
    code = errs[0]["code"] if errs else ("E_JOB_CANCELLED" if job["status"] == "cancelled" else "E_RENDER_FAILED")
    return {"ok": False, "code": code, "error_kind": _job_kind(code),
            "message": f"{job['kind']} {job['status']}" + (f": {errs[0]['message']}" if errs else ""), **out}


def _check_times(doc: dict, stills: Any, frames: Any, prof: dict) -> tuple[list | None, list | None, dict | None]:
    stills, frames = _maybe_json(stills), _maybe_json(frames)
    if isinstance(stills, (int, float)) and not isinstance(stills, bool):
        stills = [stills]
    if isinstance(stills, str):
        try:
            stills = [float(x) for x in stills.split(",") if x.strip()]
        except ValueError:
            return None, None, _fail("E_BAD_ARGUMENT", "stills must be a list of seconds", path="/stills", got=stills)
    if isinstance(frames, str) and re.fullmatch(r"\s*\d+\s*-\s*\d+\s*", frames):
        frames = [int(x) for x in frames.split("-")]
    fps = int(doc.get("fps") or 24)
    dur = float(doc.get("duration") or 0)
    last = max(0, int(round(dur * fps)) - 1)
    if (stills is None) == (frames is None):
        return None, None, _fail("E_BAD_ARGUMENT", f"pass exactly one of stills=[seconds, ...] or frames=[first, last] "
                                 f"(scene is {dur:.2f} s = frames 0-{last})", path="/stills")
    if stills is not None:
        if not isinstance(stills, list) or not stills or not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                                                                 for t in stills):
            return None, None, _fail("E_BAD_ARGUMENT", "stills must be a non-empty list of seconds", path="/stills",
                                     got=stills if not isinstance(stills, (dict, list)) else None)
        cap = int(prof.get("max_stills") or 1000)
        if len(stills) > cap:
            return None, None, _fail("E_BAD_ARGUMENT", f"at most {cap} stills per preview", path="/stills",
                                     got=len(stills))
        for i, t in enumerate(stills):
            if not (0 <= float(t) <= dur):
                return None, None, _fail("E_BAD_ARGUMENT", f"stills[{i}] = {t} is outside the scene (0-{dur:.3f} s)",
                                         path=f"/stills/{i}", got=t,
                                         fix=[{"op": "replace", "path": f"/stills/{i}",
                                               "value": round(min(max(float(t), 0.0), dur), 3)}])
        return [float(t) for t in stills], None, None
    if not (isinstance(frames, list) and len(frames) == 2 and all(isinstance(f, int) and not isinstance(f, bool)
                                                                  for f in frames)):
        return None, None, _fail("E_BAD_ARGUMENT", "frames must be [first, last] (inclusive global frame indices)",
                                 path="/frames", got=frames if not isinstance(frames, (dict, list)) else None)
    a, b = frames
    if not (0 <= a <= b <= last):
        return None, None, _fail("E_BAD_ARGUMENT", f"frames {a}-{b} must satisfy 0 <= first <= last <= {last}",
                                 path="/frames", got=frames, fix=[{"op": "replace", "path": "/frames",
                                                                   "value": [min(max(a, 0), last), min(max(b, 0), last)]}])
    cap = prof.get("max_frames")
    if cap and b - a + 1 > cap:
        return None, None, _fail("E_BAD_ARGUMENT", f"a {prof.get('renderer_profile')} render is limited to {cap} frames "
                                 f"(asked {b - a + 1}); use stills, a shorter range, or render_final", path="/frames",
                                 got=frames, fix=[{"op": "replace", "path": "/frames", "value": [a, a + cap - 1]}])
    return None, [a, b], None


def _blender_or_fail() -> tuple[Path | None, dict | None]:
    from starforge import render as _render
    b = _render.find_blender()
    if b is None:
        return None, _fail("E_RUNTIME_MISSING", "Blender was not found (env STARFORGE_BLENDER, tools/starforge-blender/"
                           "**/blender.exe, or PATH); see doctor", kind="runtime")
    return b, None


def _composite_outcome(gres: dict | None, err: BaseException | None) -> tuple[dict | None, list]:
    """``(summary["graphics"] or None, issues)`` of one ``composite_dir`` call (its result, or what it raised)."""
    if err is not None or gres is None:   # the clean render stands; say why there are no graphics on it
        return None, [{"code": "W_GRAPHICS_COMPOSITE", "severity": "warning", "path": "/overlays/graphics",
                       "message": f"broadcast graphics were not composited onto the frames: "
                                  f"{type(err).__name__}: {err}", "auto_fixable": False}]
    # face-safe placement QA (W_GRAPHIC_OVER_FACE): a graphic no allowed anchor keeps off a face
    issues = [{**i, "source": "starforge.broadcast.composite"} for i in gres.pop("issues", None) or []]
    return {k: v for k, v in gres.items() if k not in ("frames", "layout")}, issues


def _issue_defaults(issues: list) -> list:
    for i in issues:
        i.setdefault("severity", "warning" if str(i.get("code", "")).startswith("W_") else "error")
        i.setdefault("path", "")
        i.setdefault("auto_fixable", False)
    return issues


def _render_once(ctx, lock_wait: float, cmd: list, out_dir: Path, timeout: float,
                 source: str = "production.v3.studio_scene", composite: dict | None = None,
                 composite_async: bool = False) -> tuple[dict, list]:
    """Run one Blender render under the GPU lock -> (manifest summary, issues). ``composite`` =
    ``{doc, show}``: the render doc's broadcast graphics are then drawn over the frames
    (``starforge.broadcast.composite``; clean plates kept in ``clean_frames/``). ``composite_async``: do not
    composite here; the summary then carries ``graphics_pending: True`` when the frames need it (the caller
    composites them, see ``render_final(background_composite=True)``)."""
    from starforge import render as _render
    from starforge.jobs import GpuLock
    with GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=lock_wait, cancel=ctx.check_cancel) as lock:
        run = ctx.run(cmd, log=f"blender-{out_dir.name}", timeout=timeout, gpu=lock)
    m = _render.read_manifest(out_dir)
    summ = _render.manifest_summary(m, out_dir)
    summ.update(out_dir=_rel(out_dir), returncode=run["returncode"], logs={"stdout": run["stdout"],
                                                                          "stderr": run["stderr"]})
    issues = []
    for i in (m or {}).get("errors") or []:
        if isinstance(i, dict):
            issues.append({k: i[k] for k in ("code", "severity", "path", "message", "got", "did_you_mean", "fix",
                                             "auto_fixable") if k in i} | {"source": source})
    for i in (m or {}).get("warnings") or []:
        if isinstance(i, dict):
            issues.append({k: i[k] for k in ("code", "severity", "path", "message", "got", "auto_fixable") if k in i}
                          | {"source": source})
    if composite and m is not None and m.get("ok") and summ.get("pngs"):
        if composite_async:
            summ["graphics_pending"] = True
        else:
            gres, err = None, None
            try:
                from starforge.broadcast.composite import composite_dir
                gres = composite_dir(out_dir, composite["doc"], show=composite.get("show"))
            except Exception as e:
                err = e
            graphics, giss = _composite_outcome(gres, err)
            issues += giss
            if graphics is not None:
                summ["graphics"] = graphics
    if m is None or run["returncode"] != 0 or not m.get("ok"):
        issues.insert(0, _issue("E_RENDER_FAILED", f"Blender exited {run['returncode']}"
                                + ("" if m else " without render_manifest.json") + f"; logs: {run['stderr']}",
                                ""))
    return summ, _issue_defaults(issues)


def _backend_or_fail(show_doc: Any, backend: Any) -> tuple[str | None, dict | None]:
    """``legacy`` | ``stage`` for a render: the ``backend`` argument, else env STARFORGE_RENDERER, else the
    show config's ``stage.renderer``, else ``legacy``."""
    from starforge import render as _render
    if backend is not None and not isinstance(backend, str):
        return None, _fail("E_BAD_ARGUMENT", "backend must be 'legacy' or 'stage'", path="/backend",
                           got=backend if not isinstance(backend, (dict, list)) else None)
    try:
        return _render.resolve_backend(show_doc, backend), None
    except ValueError as e:
        from starforge.validate.issues import suggest
        dym = suggest(str(backend), list(_render.BACKENDS), cutoff=0.4) if backend is not None else []
        extra = {"did_you_mean": dym, "fix": [{"op": "replace", "path": "/backend", "value": dym[0]}]} if dym else {}
        return None, _fail("E_BAD_ARGUMENT", str(e), path="/backend", got=backend, **extra)


def _stage_preflight(doc: dict, *, strict: bool, show: str | None) -> list[dict]:
    """The stage backend's own pure preflight (starforge/render/stage_blender.py), Issue-shaped."""
    from starforge.render import stage_blender
    out = []
    for raw in stage_blender.preflight_doc(doc, strict=bool(strict), show=show):
        i = {k: raw[k] for k in ("code", "severity", "path", "message", "got", "auto_fixable") if k in raw}
        i.setdefault("auto_fixable", False)
        i["source"] = "starforge.render.stage_blender"
        mode = "strict" if strict else "non-strict"
        i["message"] = f"stage renderer preflight ({mode}), render doc {i.get('path') or '/'}: {i.get('message', '')}"
        out.append(i)
    return out


def render_preview(scene: Any = None, *, path: str | None = None, job_id: str | None = None, stills: Any = None,
                   frames: Any = None, profile: str = "preview", strict: bool = True, wait: bool = True,
                   gpu_wait: float = 600.0, agent_id: str | None = None, backend: str | None = None) -> dict:
    """Preview stills or a short frame range through the studio renderer, as a ``render_preview`` job.
    ``backend``: ``legacy`` (production/v3/studio_scene.py) or ``stage`` (starforge/render/stage_blender.py);
    default from the show config's ``stage.renderer`` (else legacy)."""
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    from starforge.plan import pipeline
    profiles = pipeline.load_profiles()
    if profile != "preview":
        # render_final is the only full-quality route: it applies the level='final' gate (approved avatars)
        return _fail("E_BAD_ARGUMENT", "render_preview renders the 'preview' profile only (640x360, <= 12 stills / "
                     "<= 240 frames); full quality goes through render_final, which applies the publication gate",
                     path="/profile", got=profile, fix=[{"op": "replace", "path": "/profile", "value": "preview"}],
                     auto_fixable=True)
    prof = profiles[profile]
    if backend is not None:   # a bad name fails before any planning
        _k, err = _backend_or_fail(None, backend)
        if err:
            return err
    plan_job, doc, err = _plan_for_render(scene, path, job_id, profile=profile, strict=strict, agent_id=agent_id,
                                          backend=backend)
    if err:
        return err
    st, fr, err = _check_times(doc, stills, frames, prof)
    if err:
        return err
    snap = _job_json(plan_job, "scene_snapshot")
    show = (snap or {}).get("show") if isinstance((snap or {}).get("show"), str) else doc.get("show")
    kind, err = _backend_or_fail(show, backend)
    if err:
        return err
    if kind == "stage":
        pre = _stage_preflight(doc, strict=bool(strict), show=show)
    else:
        pre = pipeline.preflight(doc, strict=bool(strict), scene=_job_json(plan_job, "resolved_scene"),
                                 original=snap)
    mismatch = _plan_backend_mismatch(plan_job, kind)
    bad = [i for i in pre if i["severity"] == "error"]
    if bad:
        return _fail(bad[0]["code"], f"the renderer preflight refuses this render doc ({len(bad)} error(s)); nothing "
                     f"was launched. First: {bad[0]['message']}", issues=_errors_first(pre + mismatch),
                     plan_job=plan_job["id"])
    blender, err = _blender_or_fail()
    if err:
        return err
    rjob = jobs.create("render_preview", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"stills": st, "frames": fr, "profile": profile,
                                                      "strict": bool(strict), "agent_id": agent_id,
                                                      "render_doc": plan_job["result"]["render_doc"],
                                                      "backend": kind})
    out_dir = state_dir() / "renders" / rjob["id"]
    cmd = _render.blender_command(blender, render_doc=plan_job["result"]["render_doc"], out=_rel(out_dir),
                                  profile=prof.get("renderer_profile", profile), stills=st, frames=fr, strict=strict,
                                  renderer=_render.RENDERERS[kind])

    def body(ctx) -> dict:
        summ, issues = _render_once(ctx, gpu_wait, cmd, out_dir, float(prof.get("timeout_s", 1800)),
                                    source=_render.RENDERER_SOURCES[kind], composite={"doc": doc, "show": show})
        result = {"render": summ, "output_dir": _rel(out_dir), "pngs": summ.get("pngs", []),
                  "render_doc": plan_job["result"]["render_doc"], "backend": kind}
        if summ.get("pngs"):
            cs = _render.contact_sheet(out_dir, doc, _render.new_path(ctx.dir / "contact_sheet.png"))
            result["contact_sheet"] = cs["path"]
            result["frames"] = cs["frames"]
        issues = mismatch + issues
        return {"ok": not any(i["severity"] == "error" for i in issues), "result": result, "issues": issues}
    rec = jobs.run(rjob, body, background=not wait)
    return _render_summary(rec)


def _plan_backend_mismatch(plan_job: dict, kind: str) -> list[dict]:
    """A warning when a plan job compiled for one backend is rendered with another: the doc lacks what the
    planned backend cannot play (e.g. a legacy plan has no expression/gaze/lighting tracks for the stage)."""
    planned = ((plan_job or {}).get("result") or {}).get("backend") or ((plan_job or {}).get("params") or {}).get(
        "backend") or "legacy"
    if planned == kind:
        return []
    return [{"code": "W_PLAN_BACKEND_MISMATCH", "severity": "warning", "path": "/backend",
             "message": f"plan job {plan_job.get('id')} compiled its render doc for the {planned!r} backend, which "
                        f"omits what {planned!r} cannot play; rendering it with {kind!r} shows only what that doc "
                        f"kept. Run plan_shots(backend={kind!r}) (or render_preview with path/scene and "
                        f"backend={kind!r}) for a doc compiled for {kind!r}.",
             "got": kind, "auto_fixable": False, "source": "starforge.api"}]


def _job_json(plan_job: dict | None, key: str) -> dict | None:
    """A JSON file a plan job recorded in its result (resolved_scene, scene_snapshot, render_doc)."""
    from starforge import api
    p = ((plan_job or {}).get("result") or {}).get(key)
    if not p:
        return None
    doc, err = _read_json(api.ROOT / p, key)
    return None if err else doc


def _show_render_root(doc: dict) -> Path | None:
    """<show paths.output_root>/renders from the show registry (only when it stays under output/)."""
    from starforge import api
    show = doc.get("show")
    if not isinstance(show, str):
        return None
    try:
        from starforge.registry import shows as _shows
        cfg = _shows.show(show)
    except Exception:
        return None
    root = (cfg.get("paths") or {}).get("output_root")
    p = _inside_root(root) if isinstance(root, str) else None
    if p is None:
        return None
    from starforge.validate.paths import write_problem
    return p / "renders" if write_problem(p / "renders", api.ROOT, writable_dirs()) is None else None


def _inside_root(arg: Any) -> Path | None:
    from starforge import api
    from starforge.validate.paths import inside as _inside
    return _inside(arg, api.ROOT)


def render_final(scene: Any = None, *, path: str | None = None, job_id: str | None = None, frames: Any = None,
                 chunk_frames: int | None = None, strict: bool = True, wait: bool = True, gpu_wait: float = 1800.0,
                 agent_id: str | None = None, backend: str | None = None, background_composite: bool = False) -> dict:
    """Final-quality render in frame chunks (one Blender at a time). Refuses scenes that fail validation at
    level 'final' (unapproved/candidate avatars, licence blocks). Never publishes and never records approval.
    ``backend``: ``legacy`` | ``stage`` (default from the show config's ``stage.renderer``, else legacy).
    ``background_composite``: composite each chunk's graphics on one ordered background worker
    (``composite.CompositeWorker``) while the next chunk renders, instead of between chunks (same pixels and
    layouts: chunks are composited one at a time, in order). The job record then lists a chunk only once its
    graphics are on it, so a resume after a crash re-renders a chunk whose compositing had not finished."""
    from starforge import api
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    from starforge.plan import pipeline
    from starforge.validate import to_dicts
    from starforge.validate import validate_scene as _validate
    prof = pipeline.load_profiles()["final"]
    if job_id is not None:
        if scene is not None or path is not None:
            return _fail("E_BAD_ARGUMENT", "pass job_id (a plan job) OR scene/path, not both", path="/job_id")
        pj, err = _job_or_fail(job_id, kinds=("plan",))
        if err:
            return err
        err = _stale_plan(pj)
        if err:
            return err
        snap = (pj.get("result") or {}).get("scene_snapshot")
        sdoc, err = _read_json(api.ROOT / snap, "job_id") if snap else (None, _fail(
            "E_PLAN_NOT_READY", f"plan job {job_id} has no scene snapshot", path="/job_id"))
        if err:
            return err
    else:
        sdoc, _src, err = _load_scene_arg(scene, path)
        if err:
            return err
        if not _is_scene(sdoc):
            return _fail("E_NOT_A_SCENE", "render_final needs a starforge.scene/1 document", path="/scene")
    kind, err = _backend_or_fail(sdoc.get("show") if isinstance(sdoc, dict) else None, backend)
    if err:
        return err
    final_issues = _errors_first(to_dicts(_validate(sdoc, level="final")))
    blocking = [i for i in final_issues if i["severity"] == "error"]
    if blocking:
        return _fail("E_RENDER_FINAL_BLOCKED", f"render_final refuses this scene: {len(blocking)} final-level error(s) "
                     f"(e.g. avatars not approved for publication). First: {blocking[0]['path'] or '/'}: "
                     f"{blocking[0]['message']}. A human approves avatars and episodes; no tool can.",
                     issues=blocking)
    if chunk_frames is not None and (isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int)
                                     or chunk_frames < 1):
        return _fail("E_BAD_ARGUMENT", "chunk_frames must be a positive integer", path="/chunk_frames",
                     got=chunk_frames)
    if not isinstance(background_composite, bool):
        return _fail("E_BAD_ARGUMENT", "background_composite must be true or false", path="/background_composite",
                     got=background_composite if not isinstance(background_composite, (dict, list)) else None)
    # the plan is compiled for the render backend and judged by that backend's own preflight
    plan = plan_shots(sdoc, profile="final", strict=strict, agent_id=agent_id, backend=kind)
    if not plan.get("render_doc") or not plan.get("render_ready"):
        return plan if not plan.get("ok") else _fail("E_PLAN_NOT_READY", "the final plan is not render-ready",
                                                     issues=plan.get("issues"))
    plan_job = jobs.load(plan["job_id"])
    doc, err = _read_json(api.ROOT / plan["render_doc"], "render_doc")
    if err:
        return err
    if kind == "stage":
        pre = _stage_preflight(doc, strict=bool(strict), show=sdoc.get("show") if isinstance(sdoc, dict) else None)
        bad = [i for i in pre if i["severity"] == "error"]
        if bad:
            return _fail(bad[0]["code"], f"the stage renderer preflight refuses this render doc ({len(bad)} "
                         f"error(s)); nothing was launched. First: {bad[0]['message']}", issues=_errors_first(pre),
                         plan_job=plan_job["id"])
    fps = int(doc.get("fps") or 24)
    last = max(0, int(round(float(doc.get("duration") or 0) * fps)) - 1)
    if frames is None:
        frames = [0, last]
    _st, fr, err = _check_times(doc, None, frames, {**prof, "max_frames": None})
    if err:
        return err
    blender, err = _blender_or_fail()
    if err:
        return err
    size = int(chunk_frames or prof.get("chunk_frames") or 480)
    chunks = [[a, min(a + size - 1, fr[1])] for a in range(fr[0], fr[1] + 1, size)]
    rjob = jobs.create("render_final", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"frames": fr, "chunks": chunks, "strict": bool(strict),
                                                      "agent_id": agent_id, "render_doc": plan["render_doc"],
                                                      "backend": kind})
    base = (api._show_render_root(sdoc) or state_dir() / "renders") / str(sdoc.get("id")) / rjob["id"]

    def body(ctx) -> dict:
        done, per_chunk = [], []
        comp = {"doc": doc, "show": sdoc.get("show") if isinstance(sdoc, dict) else None}
        worker, pending = None, set()
        if background_composite:
            from starforge.broadcast.composite import CompositeWorker
            worker = CompositeWorker()

        failed = []                        # chunks whose background composite raised (first one stops the job)

        def absorb(finished) -> None:      # background composites, in chunk order
            for k, gres, err in finished:
                graphics, giss = _composite_outcome(gres, err)
                pending.discard(k)
                if graphics is not None:
                    done[k]["graphics"] = graphics
                    per_chunk[k] += _issue_defaults(giss)
                    continue
                # Background mode fails loudly: a chunk without its graphics is not finished. It and every later
                # chunk (whose face-safe anchors continue it via prior_layouts) are marked not ok, so the job
                # fails and a resume (final_run._complete_to / frame_map skip not-ok chunks) re-renders them.
                failed.append(k)
                per_chunk[k] += _issue_defaults([{
                    "code": "E_GRAPHICS_COMPOSITE", "severity": "error", "path": "/overlays/graphics",
                    "message": f"chunk {k}: {giss[0]['message'] if giss else 'no composite result'}; the chunk "
                               f"and the chunks after it are marked not ok (re-render them)",
                    "auto_fixable": False}])
            if failed:
                for c in done:
                    if c["chunk"] >= min(failed) and c.get("ok") is not False:
                        c["ok"] = False
                        c["graphics_error"] = (f"background compositing failed on chunk {min(failed)}"
                                               if c["chunk"] != min(failed) else giss_msg(min(failed)))

        def giss_msg(k: int) -> str:
            return next((i["message"] for i in per_chunk[k] if i.get("code") == "E_GRAPHICS_COMPOSITE"), "")

        def publish(n: int) -> None:       # the job record lists only chunks whose graphics are on them
            shown = []
            for c in done:
                if c["chunk"] in pending:
                    break
                shown.append(c)
            res = {"output_dir": _rel(base), "chunks": shown, "progress": f"{n + 1}/{len(chunks)} chunks"}
            if worker is not None:
                res["composite_pending"] = sorted(pending)
            ctx.set(result=res)

        try:
            for n, (a, b) in enumerate(chunks):
                ctx.check_cancel()
                out_dir = base / f"chunk-{n:03d}-{a:05d}-{b:05d}"
                cmd = _render.blender_command(blender, render_doc=plan["render_doc"], out=_rel(out_dir),
                                              profile=prof.get("renderer_profile", "final"), frames=[a, b],
                                              strict=strict, renderer=_render.RENDERERS[kind])
                summ, iss = _render_once(ctx, gpu_wait, cmd, out_dir, float(prof.get("timeout_s", 21600)),
                                         source=_render.RENDERER_SOURCES[kind], composite=comp,
                                         composite_async=worker is not None)
                pngs = summ.pop("pngs", [])
                later = summ.pop("graphics_pending", False)
                summ["png_count"] = len(pngs)
                done.append({"chunk": n, **summ, "frame_count": summ.get("frames"), "frames": [a, b]})
                per_chunk.append(iss)
                if later:
                    pending.add(n)
                    worker.submit(n, out_dir, comp["doc"], show=comp["show"])
                if worker is not None:
                    absorb(worker.collect())
                publish(n)
                if failed or any(i["severity"] == "error" for i in iss):
                    break
        finally:
            if worker is not None:
                absorb(worker.drain())
                if done:
                    try:
                        publish(len(done) - 1)
                    except Exception:
                        pass
        issues = [i for iss in per_chunk for i in iss]
        result = {"output_dir": _rel(base), "chunks": done, "frames": fr, "chunk_count": len(chunks),
                  "rendered_frames": sum(c.get("png_count", 0) for c in done), "render_doc": plan["render_doc"],
                  "backend": kind,
                  "publication": "not published: publication needs a human approval record that no tool writes"}
        if any(c.get("png_count") for c in done):
            cs = _render.contact_sheet(base, doc, _render.new_path(ctx.dir / "contact_sheet.png"), max_frames=24)
            result["contact_sheet"] = cs["path"]
        return {"ok": not any(i["severity"] == "error" for i in issues), "result": result, "issues": issues}
    rec = jobs.run(rjob, body, background=not wait)
    return _render_summary(rec)


def inspect_render(job_id: str | None = None, *, render_dir: str | None = None, mode: str = "contact_sheet",
                   at: float | None = None, max_frames: int = 48, columns: int = 4) -> dict:
    """Contact sheet (labelled PNG grid) or one frame's metadata for a render job or render folder."""
    from starforge import api
    from starforge import jobs
    from starforge import render as _render
    if mode == "vlm":
        return _fail("E_NOT_IMPLEMENTED", "inspect_render mode 'vlm' (advisory local VLM) is planned; use "
                     "mode='contact_sheet' and look at the PNG", kind="not_implemented", path="/mode",
                     status="planned")
    if mode not in ("contact_sheet", "frame"):
        return _fail("E_BAD_ARGUMENT", "mode must be 'contact_sheet' or 'frame' ('vlm' is planned)", path="/mode",
                     got=mode, fix=[{"op": "replace", "path": "/mode", "value": "contact_sheet"}])
    if (job_id is None) == (render_dir is None):
        return _fail("E_BAD_ARGUMENT", "pass exactly one of job_id (a render job) or render_dir", path="/job_id")
    doc = None
    if job_id is not None:
        job, err = _job_or_fail(job_id, kinds=("render_preview", "render_final"))
        if err:
            return err
        out = (job.get("result") or {}).get("output_dir")
        if not out:
            return _fail("E_JOB_NOT_READY", f"render job {job_id} is {job['status']} and has no output yet",
                         path="/job_id", got=job_id)
        d = api.ROOT / out
        rd = (job.get("params") or {}).get("render_doc")
        if rd:
            doc, _ = _read_json(api.ROOT / rd, "render_doc")
    else:
        d, err = _studio_file(render_dir, "render_dir")
        if err:
            return err
        if not d.is_dir():
            return _fail("E_BAD_ARGUMENT", f"render_dir {render_dir!r} is not a folder", path="/render_dir")
        m = _render.read_manifest(d) or next((_render.read_manifest(c) for c in sorted(d.iterdir()) if c.is_dir()
                                              and _render.read_manifest(c)), None)
        if m and m.get("timeline"):
            p = _inside_root(m["timeline"])
            if p is not None and p.is_file():
                doc, _ = _read_json(p, "render_doc")
    if mode == "frame":
        if not isinstance(at, (int, float)) or isinstance(at, bool):
            return _fail("E_BAD_ARGUMENT", "mode='frame' needs at=<seconds>", path="/at", got=at)
        meta = _render.frame_metadata(d, doc)
        if not meta:
            return _fail("E_RENDER_NO_FRAMES", f"no rendered frames under {_rel(d)}", path="/job_id")
        best = min(meta, key=lambda m: abs(m["time"] - float(at)))
        return _ok(mode="frame", render_dir=_rel(d), frame=best, delta_s=round(best["time"] - float(at), 4))
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= 400:
        return _fail("E_BAD_ARGUMENT", "max_frames must be an integer 1-400", path="/max_frames", got=max_frames)
    target = _render.new_path(d / "inspect" / "contact_sheet.png")
    from starforge.validate.paths import write_problem
    if write_problem(target, api.ROOT, writable_dirs()) is not None:
        return _fail("E_PATH_PROTECTED", f"{_rel(d)} is not under a writable folder", path="/render_dir")
    cs = _render.contact_sheet(d, doc, target, max_frames=max_frames, columns=max(1, int(columns)))
    if not cs["path"]:
        return _fail("E_RENDER_NO_FRAMES", f"no rendered frames under {_rel(d)}", path="/job_id")
    return _ok(mode="contact_sheet", render_dir=_rel(d), contact_sheet=cs["path"], shown=cs["shown"],
               total=cs["total"], frames=cs["frames"])


def job_status(job_id: str) -> dict:
    """The job record (status, stages, result, issues); abandoned running jobs are reported failed."""
    job, err = _job_or_fail(job_id)
    if err:
        return err
    if job["kind"] == "plan":
        payload = _plan_payload(job)
        payload["job"] = job
        return payload
    out = _render_summary(job)
    out["job"] = job
    return out


def list_jobs(kind: str | None = None, status: str | None = None, scene_id: str | None = None,
              limit: int = 20) -> dict:
    """Recent jobs, newest first."""
    from starforge import jobs
    if kind is not None and kind not in jobs.KINDS:
        return _fail("E_BAD_ARGUMENT", f"kind must be one of {list(jobs.KINDS)}", path="/kind", got=kind)
    if status is not None and status not in jobs.STATUSES:
        return _fail("E_BAD_ARGUMENT", f"status must be one of {list(jobs.STATUSES)}", path="/status", got=status)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        return _fail("E_BAD_ARGUMENT", "limit must be an integer 1-500", path="/limit", got=limit)
    items = jobs.list_jobs(kind=kind, status_=status, scene_id=scene_id, limit=limit)
    from starforge.jobs import gpu
    return _ok(count=len(items), jobs=items, gpu=gpu.status())


def cancel_job(job_id: str) -> dict:
    """Cancel a queued or running job: its subprocess tree is terminated and the job marked cancelled."""
    from starforge import jobs
    job, err = _job_or_fail(job_id)
    if err:
        return err
    if job["status"] in jobs.TERMINAL:
        orphans = jobs.live_children(job)
        if not orphans:
            return _ok(job_id=job_id, status=job["status"], cancelled=False,
                       message=f"job already {job['status']}; nothing to cancel")
        rec = jobs.cancel(job_id)      # an abandoned job's still-running children (identity-checked)
        return _ok(job_id=job_id, status=rec["status"], cancelled=False, orphans_killed=rec.get("orphans_killed", []),
                   message=f"job already {job['status']}; terminated its orphaned child process(es)")
    rec = jobs.cancel(job_id)
    return _ok(job_id=job_id, status=rec["status"], cancelled=rec["status"] == "cancelled")
