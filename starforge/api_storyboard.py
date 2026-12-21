"""The storyboard tool: a shot table and panels of a scene before its final render."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from starforge.api_results import _fail, _maybe_json, _read_json, _rel, _studio_file, _write_guard
from starforge.api_scenes import patch_scene
from starforge.api_jobs import _inside_root, _job_json, _plan_backend_mismatch, _plan_for_render, _render_summary


# ------------------------------------------------------------------------------------------ storyboard
STORYBOARD_PANELS = ("render", "schematic")
STORYBOARD_LOOKS = ("clay", "texture")


def _storyboard_shots(table: dict) -> list[dict]:
    """The shot table, trimmed for a tool result (storyboard.json has everything)."""
    out = []
    for s in table.get("shots") or []:
        out.append({"n": s["n"], "id": s["id"], "tc_in": s.get("tc_in"), "start": s["start"], "end": s["end"],
                    "duration": s["duration"], "shot_type": s["shot_type"], "subjects": s["subjects"],
                    "move": s["move"].get("kind"), "move_label": s["move"].get("label"),
                    "planned_move": s["move"].get("planned"), "speakers": s.get("speakers"),
                    "lines": [{"speaker": x["speaker"], "excerpt": x["excerpt"]} for x in s.get("lines") or []],
                    "gestures": [f"{g['gesture']} ({g['actor']})" for g in s.get("gestures") or []],
                    "graphics": [{"type": g["type"], "rect": g["rect"], "index": g.get("index")}
                                 for g in s.get("graphics") or []],
                    "replay": [r["kind"] for r in s.get("replay") or []], "scene_lock": s.get("scene_lock"),
                    "panels": [{"id": p["id"], "role": p["role"], "time": p["time"], "image": p.get("image"),
                                "overlay": p.get("overlay"), "cached": p.get("cached")} for p in s["panels"]]})
    return out


def storyboard(scene: Any = None, *, path: str | None = None, job_id: str | None = None, out: str | None = None,
               pages: bool = True, animatic: bool = True, panels: str = "render", look: str = "clay",
               notes: Any = None, wait: bool = True, gpu_wait: float = 600.0, agent_id: str | None = None,
               detail: str = "summary") -> dict:
    """Storyboard a scene (``starforge.storyboard``): shot table, Blender clay panels (cached by content hash),
    pages + PDF and an animatic, as a ``storyboard`` job. ``scene`` may be a scene path (positional) or the
    document. ``notes`` (storyboard_notes/1: file, JSON or object) are applied first: their patches go to
    ``patch_scene`` in ONE call with ``if_rev``, then the scene is re-planned and only changed panels render."""
    from starforge import api
    from starforge import jobs
    from starforge import render as _render
    from starforge.cache import state_dir
    if isinstance(scene, str) and path is None and not scene.lstrip().startswith("{"):
        scene, path = None, scene
    for name, val, allowed in (("panels", panels, STORYBOARD_PANELS), ("look", look, STORYBOARD_LOOKS),
                               ("detail", detail, ("summary", "full"))):
        if val not in allowed:
            from starforge.validate.issues import suggest
            dym = suggest(str(val), allowed, cutoff=0.4)
            return _fail("E_BAD_ARGUMENT", f"{name} must be one of {list(allowed)}", path=f"/{name}", got=val,
                         did_you_mean=dym or None, fix=[{"op": "replace", "path": f"/{name}",
                                                         "value": dym[0] if dym else allowed[0]}])
    for name, val in (("pages", pages), ("animatic", animatic), ("wait", wait)):
        if not isinstance(val, bool):
            return _fail("E_BAD_ARGUMENT", f"{name} must be true or false", path=f"/{name}", got=val)
    # -- output folder: new, under a writable folder
    if out is not None:
        p, err = _studio_file(out, "out", must_exist=False)
        if err:
            return err
        err = _write_guard(p, "out", out)
        if err:
            return err
        if p.exists():
            return _fail("E_OUTPUT_EXISTS", f"out {out!r} already exists; storyboards never overwrite (pick a new "
                         "folder or omit out)", kind="exists", path="/out", got=out)
        out_dir = p
    else:
        out_dir = None
    # -- review notes: validate, bind to shots, apply the patches through patch_scene (if_rev)
    notes_doc, bound, applied, previous = None, [], None, None
    if notes is not None:
        from starforge.storyboard import notes as _notes
        notes_doc, problems = _notes.load_notes(_maybe_json(notes), root=api.ROOT)
        if problems:
            return _fail(problems[0]["code"], f"storyboard notes: {problems[0]['message']}", issues=problems)
        prev_path = notes_doc.get("storyboard")
        if prev_path:
            pp, err = _studio_file(prev_path, "notes/storyboard", pattern="storyboard.json")
            if err:
                return err
            previous, err = _read_json(pp, "notes/storyboard")
            if err:
                return err
        target = notes_doc.get("scene") or path or (previous or {}).get("scene_path")
        if any(n.get("patch") for n in notes_doc["notes"]):
            if job_id is not None or scene is not None or not target:
                return _fail("E_BAD_ARGUMENT", "notes with a patch edit a scene FILE: pass path= (or notes.scene) "
                             "instead of job_id / an inline scene", path="/notes/scene")
            if path is not None and notes_doc.get("scene") and _inside_root(path) != _inside_root(notes_doc["scene"]):
                return _fail("E_BAD_ARGUMENT", f"notes.scene {notes_doc['scene']!r} is not the scene being "
                             f"storyboarded ({path!r})", path="/notes/scene", got=notes_doc["scene"])
        if previous is not None:
            table = previous
        else:
            # bind shot numbers to the storyboard of the scene as it is now (before the patch)
            pj, pdoc, err = _plan_for_render(scene, None if (scene is not None or job_id is not None) else
                                             (path or target), job_id, profile="preview", strict=False,
                                             agent_id=agent_id, backend="stage")
            if err:
                return err
            from starforge.storyboard.table import build_table
            table = build_table(pdoc, graphics=[])
        bound, problems = _notes.resolve(notes_doc, table)
        if problems:
            return _fail(problems[0]["code"], problems[0]["message"], issues=problems)
        ops = _notes.combined_patch(bound)
        if ops:
            applied = patch_scene(target, ops, if_rev=notes_doc.get("if_rev"),
                                  agent_id=notes_doc.get("agent_id") or agent_id)
            if not applied.get("ok"):
                applied.setdefault("message", "storyboard notes patch was refused")
                applied["notes"] = [{"shot": n["shot_id"], "note": n["note"]} for n in bound]
                return applied
            path = target          # re-plan the patched file (inline scene / job_id were refused above)
    # -- plan (stage backend: the storyboard renderer is the stage backend's own scene assembly)
    plan_job, doc, err = _plan_for_render(scene, path, job_id, profile="preview", strict=False, agent_id=agent_id,
                                          backend="stage")
    if err:
        return err
    mismatch = _plan_backend_mismatch(plan_job, "stage")
    snap = _job_json(plan_job, "scene_snapshot")
    show = (snap or {}).get("show") if isinstance((snap or {}).get("show"), str) else doc.get("show")
    if show and not doc.get("show"):
        doc = {**doc, "show": show}
    sid = str(plan_job.get("scene_id") or "scene")
    sjob = jobs.create("storyboard", scene_id=plan_job.get("scene_id"), scene_rev=plan_job.get("scene_rev"),
                       parent=plan_job["id"], params={"panels": panels, "look": look, "pages": pages,
                                                      "animatic": animatic, "agent_id": agent_id,
                                                      "render_doc": plan_job["result"]["render_doc"],
                                                      "notes": bool(notes_doc), "path": path})
    if out_dir is None:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sid)[:60]
        out_dir = state_dir() / "storyboards" / f"{safe}-{sjob['id'].split('-', 1)[1]}"
    blender = _render.find_blender() if panels == "render" else None
    render_doc = plan_job["result"]["render_doc"]
    set_rel = None

    def body(ctx) -> dict:
        from starforge.jobs import GpuLock
        from starforge.render import stage_storyboard as _sbr
        from starforge.storyboard.notes import review_log
        from starforge.storyboard.run import make_storyboard
        issues = list(mismatch)

        def render_fn(req: Path, rdir: Path):
            cmd = _sbr.command(blender, render_doc=render_doc, panels=_rel(req), out=_rel(rdir), look=look,
                               set_path=set_rel)
            with GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=gpu_wait, cancel=ctx.check_cancel) as lock:
                run = ctx.run(cmd, log="blender-storyboard", timeout=1800, gpu=lock)
            try:
                man = json.loads((rdir / "storyboard_render.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                man = {"ok": False, "errors": [{"code": "E_RENDER_FAILED", "message": f"Blender exited "
                                                f"{run['returncode']} without storyboard_render.json; logs: "
                                                f"{run['stderr']}"}]}
            return man
        if panels == "render" and blender is None:
            issues.append({"code": "W_STORYBOARD_NO_RENDER", "severity": "warning", "path": "/panels",
                           "message": "Blender was not found (doctor); panels are drawn schematically",
                           "auto_fixable": False})
        # scene_lock indexes the scene FILE's locks (the snapshot), not the resolved scene's (it also holds the
        # shot policy's cuts)
        res = make_storyboard(doc, out_dir, render_doc=render_doc, plan_job=plan_job["id"], scene=snap,
                              scene_path=path, render_fn=render_fn if blender is not None else None, panels=panels,
                              pages=pages, animatic=animatic, look=look, show=show, previous=previous,
                              progress=lambda rep: ctx.progress(rep))
        issues += res["issues"]
        result = {"storyboard": res["outputs"]["table"], "output_dir": res["outputs"]["dir"], **res["outputs"],
                  "shot_counts": res["table"]["counts"], "camera_source": res["table"]["camera_source"],
                  "panel_source": res["table"].get("panel_source"), "render_doc": render_doc,
                  "scene_rev": res["table"].get("scene_rev"), "stats": res["stats"]}
        if res["table"].get("changed_panels") is not None:
            result["changed_panels"] = res["table"]["changed_panels"]
        if notes_doc is not None:
            log = review_log(notes_doc, bound, applied=applied, previous=previous, current=res["table"])
            rp = out_dir / "review.json"
            rp.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
            result["review"] = _rel(rp)
            result["applied_patch"] = log["patch"]
        return {"ok": True, "result": result, "issues": issues}

    rec = jobs.run(sjob, body, background=not wait)
    summ = _render_summary(rec)
    if rec.get("status") == "done":
        tpath = (rec.get("result") or {}).get("storyboard")
        table, err = _read_json(api.ROOT / tpath, "storyboard") if tpath else (None, None)
        if table:
            summ["shots"] = table if detail == "full" else _storyboard_shots(table)
            summ["scene_id"], summ["scene_rev"] = table.get("scene_id"), table.get("scene_rev")
        summ["plan_job"] = plan_job["id"]
        summ["next_step"] = ("review the pages/PDF/animatic; request changes per shot with a storyboard_notes/1 "
                             f"document (if_rev={summ.get('scene_rev')}, shots by number, RFC 6902 patches against "
                             "the scene) passed as storyboard(path=..., notes=...): only changed panels re-render; "
                             "when every shot is approved, render_final")
    return summ
