"""Job runner: a resumable JSON ledger for plan and render work.

A job is ``<state>/jobs/<id>/job.json`` (``output/.starforge/jobs/<id>/``)::

    {schema: "starforge.job/1", id, kind: plan|render_preview|render_final|assemble|storyboard, scene_id, scene_rev,
     status: queued|running|done|failed|cancelled, stages: [...], created, updated, started?, finished?,
     params, parent?, runner_pid?, children: [{pid, cmd, log}], result, issues: [Issue]}

The job folder also holds the job's own files (render doc, resolved scene, subprocess logs). Planning
runs in-process; Blender and TTS run as subprocesses whose stdout/stderr go to ``<name>.stdout.log`` /
``<name>.stderr.log`` in the job folder. ``cancel(id)`` writes ``cancel.request`` and terminates the
job's running subprocess tree; the runner notices within half a second and marks the job
``cancelled``. A ``running`` job whose runner process has died is reported ``failed``
(``E_JOB_ABANDONED``) by :func:`status`.

Process identity: the runner and every child are recorded with their OS creation time
(``runner_start``, ``children[].start``), and nothing is ever killed unless the PID still belongs to that
same process (PIDs are reused). Read-only calls (:func:`status`, :func:`list_jobs`) never kill anything;
an abandoned job's still-running children are *reported* and only :func:`cancel` terminates them.
Children are also put in a kill-on-close Job Object (Windows), so they die with their runner.
:func:`shutdown` cancels every job this process is running (the MCP server calls it when its client
goes away).

``run(job, fn, background=True)`` runs ``fn(ctx)`` on a thread (useful inside the long-lived MCP
server; a CLI process waits). ``fn`` returns ``{ok, result, issues}``; ``ok`` false marks the job failed.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .gpu import GpuBusy, GpuLock
from .procs import KillOnClose, identity, kill_tree, pid_alive, process_start_time, same_process

SCHEMA = "starforge.job/1"
KINDS = ("plan", "render_preview", "render_final", "assemble", "storyboard")
STATUSES = ("queued", "running", "done", "failed", "cancelled")
TERMINAL = ("done", "failed", "cancelled")
_ID_RE = re.compile(r"^(plan|render_preview|render_final|assemble|storyboard)-\d{8}-\d{6}-[0-9a-f]{6}$")
_LOCK = threading.RLock()
_THREADS: dict[str, threading.Thread] = {}
_ACTIVE: set[str] = set()          # jobs whose body runs in this process right now (foreground or thread)
_OWNER: dict[str, int] = {}        # job id -> ident of the thread that started it (MCP request mapping)


class Cancelled(Exception):
    """Raised inside a job body when cancellation was requested."""


class JobTimeout(RuntimeError):
    """A subprocess exceeded its time limit (it was terminated)."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jobs_dir() -> Path:
    from starforge.cache import state_dir
    return state_dir() / "jobs"


def valid_id(job_id: Any) -> bool:
    return isinstance(job_id, str) and bool(_ID_RE.match(job_id))


def job_dir(job_id: str) -> Path:
    if not valid_id(job_id):
        raise ValueError(f"not a job id: {job_id!r}")
    return jobs_dir() / job_id


def rel(p: Path | str) -> str:
    from starforge.cache import ROOT
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _write(job: dict) -> None:
    d = job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".job.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(job, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for attempt in range(20):  # Windows: a concurrent reader may hold the file for a moment
        try:
            os.replace(tmp, d / "job.json")
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    os.replace(tmp, d / "job.json")


def create(kind: str, *, scene_id: str | None = None, scene_rev: int | None = None, params: dict | None = None,
           parent: str | None = None) -> dict:
    """A new ``queued`` job with a fresh id and folder (never reuses one)."""
    if kind not in KINDS:
        raise ValueError(f"job kind must be one of {KINDS}")
    with _LOCK:
        while True:
            jid = f"{kind}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"
            d = jobs_dir() / jid
            if not d.exists():
                break
        d.mkdir(parents=True)
        now = _now()
        job = {"schema": SCHEMA, "id": jid, "kind": kind, "scene_id": scene_id, "scene_rev": scene_rev,
               "status": "queued", "stages": [], "created": now, "updated": now, "params": params or {},
               "parent": parent, "dir": rel(d), "children": [], "result": None, "issues": []}
        _write(job)
    return job


def load(job_id: str) -> dict | None:
    if not valid_id(job_id):
        return None
    p = job_dir(job_id) / "job.json"
    for attempt in range(10):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (PermissionError, ValueError):
            time.sleep(0.05 * (attempt + 1))
    return None


def update(job_id: str, **fields) -> dict:
    """Merge ``fields`` into the job record (``updated`` is set) and return it."""
    with _LOCK:
        job = load(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.get("status") == "cancelled" and fields.get("status") not in (None, "cancelled"):
            fields.pop("status")  # cancelled is final
        job.update(fields)
        job["updated"] = _now()
        _write(job)
        return job


def cancel_requested(job_id: str) -> bool:
    return (job_dir(job_id) / "cancel.request").exists()


def status(job_id: str) -> dict | None:
    """The job record; a ``running``/``queued`` job whose runner died is marked failed (E_JOB_ABANDONED)."""
    job = load(job_id)
    if job is None or job.get("status") not in ("running", "queued"):
        return job
    runner = job.get("runner_pid")
    if job["status"] == "queued" and runner is None:
        age = time.time() - (job_dir(job_id) / "job.json").stat().st_mtime
        if age < 60 or job_id in _THREADS or job_id in _ACTIVE:
            return job
    elif _runner_alive(job):
        return job
    live = live_children(job)
    msg = (f"the process running this job (pid {runner}) is gone; the job did not finish. Start it again "
           "(cached stages are reused).")
    if live:
        msg += (f" Its child process(es) {[c['pid'] for c in live]} still run; cancel_job({job_id!r}) terminates "
                "them (nothing is killed by a status read).")
    issue = {"code": "E_JOB_ABANDONED", "severity": "error", "path": "", "auto_fixable": False, "message": msg}
    if live:
        issue["got"] = [{"pid": c["pid"], "image": c.get("image"), "log": c.get("log")} for c in live]
    return update(job_id, status="failed", finished=_now(), issues=(job.get("issues") or []) + [issue])


def _runner_alive(job: dict) -> bool:
    runner = job.get("runner_pid")
    if runner == os.getpid():
        return True
    start = job.get("runner_start")
    if start is None:                         # recorded by an older engine: liveness only
        return pid_alive(runner)
    return same_process(runner, start)


def live_children(job: dict) -> list[dict]:
    """Children recorded as running that are verifiably still the processes the job launched."""
    return [c for c in job.get("children") or [] if c.get("running") and same_process(c.get("pid"), c.get("start"))]


def list_jobs(*, kind: str | None = None, status_: str | None = None, scene_id: str | None = None,
              limit: int = 20) -> list[dict]:
    """Newest first: ``[{id, kind, status, scene_id, scene_rev, created, updated, parent}]``."""
    d = jobs_dir()
    if not d.is_dir():
        return []
    out = []
    for p in sorted((x for x in d.iterdir() if valid_id(x.name)), key=lambda x: x.name.split("-", 1)[1][:15] + x.name,
                    reverse=True):
        if kind and not p.name.startswith(kind + "-"):
            continue
        job = status(p.name)
        if job is None:
            continue
        if status_ and job.get("status") != status_:
            continue
        if scene_id and job.get("scene_id") != scene_id:
            continue
        out.append({k: job.get(k) for k in ("id", "kind", "status", "scene_id", "scene_rev", "created", "updated",
                                            "parent", "dir")})
        if len(out) >= limit:
            break
    out.sort(key=lambda j: (j.get("created") or "", j["id"]), reverse=True)
    return out


def cancel(job_id: str) -> dict:
    """Request cancellation: kills the job's running subprocesses; a job not yet finished becomes
    ``cancelled``. Returns the job record (unchanged when it had already finished)."""
    job = status(job_id)
    if job is None:
        raise KeyError(job_id)
    if job["status"] in TERMINAL:
        killed = _kill_children(job)       # an abandoned job's orphaned children (identity-checked)
        if killed:
            job = update(job_id, orphans_killed=killed)
        return job
    (job_dir(job_id) / "cancel.request").write_text(_now(), encoding="utf-8")
    _kill_children(job)
    if not _runner_alive(job) or (job.get("runner_pid") == os.getpid() and job_id not in _THREADS
                                  and job_id not in _ACTIVE):
        return update(job_id, status="cancelled", finished=_now())
    # the runner is alive: it notices the request and finishes the record; wait briefly for it
    for _ in range(40):
        j = load(job_id)
        if j and j["status"] in TERMINAL:
            return j
        time.sleep(0.25)
    return update(job_id, status="cancelled", finished=_now())


def _kill_children(job: dict) -> list[int]:
    """Terminate the job's recorded running children - only those still verifiably the same process."""
    killed = []
    for c in live_children(job):
        if kill_tree(c["pid"], c.get("start")):
            killed.append(c["pid"])
    return killed


def active() -> list[str]:
    """Jobs whose body is running in this process."""
    return sorted(_ACTIVE)


def active_for_thread(ident: int) -> list[str]:
    """Running jobs started by the thread ``ident`` (foreground jobs, and background ones it launched)."""
    return sorted(j for j in _ACTIVE if _OWNER.get(j) == ident)


def shutdown(timeout: float = 15.0) -> list[str]:
    """Cancel every job this process is running (cancel.request + kill its children), then wait up to
    ``timeout`` seconds for them to finish. Returns the job ids that were cancelled."""
    ids = active()
    for jid in ids:
        try:
            (job_dir(jid) / "cancel.request").write_text(_now(), encoding="utf-8")
            j = load(jid)
            if j:
                _kill_children(j)
        except (OSError, ValueError):
            pass
    t0 = time.monotonic()
    while _ACTIVE and time.monotonic() - t0 < timeout:
        time.sleep(0.1)
    for jid in ids:
        j = load(jid)
        if j and j.get("status") not in TERMINAL:
            try:
                update(jid, status="cancelled", finished=_now(),
                       issues=(j.get("issues") or []) + [{"code": "I_JOB_CANCELLED", "severity": "info", "path": "",
                                                          "auto_fixable": False, "message": "cancelled because the "
                                                          "engine process shut down (MCP client disconnected)"}])
            except (OSError, KeyError):
                pass
    return ids


# ------------------------------------------------------------------------------------- running
class JobContext:
    """Handed to a job body: cancellation checks, stage progress and subprocess execution."""

    def __init__(self, job: dict):
        self.id = job["id"]
        self.kind = job["kind"]
        self.dir = job_dir(self.id)
        self.stages: list[dict] = []

    def check_cancel(self) -> None:
        if cancel_requested(self.id):
            raise Cancelled(self.id)

    def set(self, **fields) -> dict:
        return update(self.id, **fields)

    def progress(self, stage: dict) -> None:
        """Record (or replace by name) one stage report and persist it."""
        self.stages = [s for s in self.stages if s.get("name") != stage.get("name")] + [stage]
        self.set(stages=self.stages)

    def log_path(self, name: str, stream: str) -> Path:
        p = self.dir / f"{name}.{stream}.log"
        n = 1
        while p.exists():
            p = self.dir / f"{name}.{n}.{stream}.log"
            n += 1
        return p

    def run(self, cmd: list[str], *, log: str, cwd: Path | None = None, timeout: float | None = None,
            gpu: GpuLock | None = None, env: dict | None = None) -> dict:
        """Run a subprocess with logs in the job folder; cancellable and time-limited.
        Returns ``{returncode, stdout, stderr, seconds}`` (log paths project-relative)."""
        from starforge.cache import ROOT
        self.check_cancel()
        out_p, err_p = self.log_path(log, "stdout"), self.log_path(log, "stderr")
        t0 = time.monotonic()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        with open(out_p, "wb") as fo, open(err_p, "wb") as fe:
            proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd or ROOT), stdout=fo, stderr=fe,
                                    stdin=subprocess.DEVNULL, env=env, creationflags=flags)
            reason = None
            try:
                contained = KillOnClose.adopt(proc)
                ident = identity(proc.pid)
                child = {"pid": proc.pid, "start": ident["start"], "image": ident["image"],
                         "cmd": [str(c) for c in cmd], "log": log, "running": True, "contained": contained,
                         "stdout": rel(out_p), "stderr": rel(err_p), "started": _now()}
                with _LOCK:
                    job = load(self.id) or {}
                    self.set(children=(job.get("children") or []) + [child])
                if gpu is not None:
                    gpu.set_child(proc.pid, ident["start"])
                while True:
                    try:
                        proc.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if cancel_requested(self.id):
                        reason = "cancelled"
                    elif timeout is not None and time.monotonic() - t0 > timeout:
                        reason = "timeout"
                    if reason:
                        kill_tree(proc.pid, verify=False)   # our own Popen: identity is certain
                        try:
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=30)
                        break
                if reason is None and cancel_requested(self.id):
                    reason = "cancelled"  # killed by cancel() between two polls
            except BaseException:
                if proc.poll() is None:   # never leave a child running without its watcher
                    kill_tree(proc.pid, verify=False)
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                raise
            finally:
                with _LOCK:
                    job = load(self.id) or {}
                    kids = job.get("children") or []
                    for c in kids:
                        if c.get("pid") == proc.pid and c.get("log") == log:
                            c.update(running=False, returncode=proc.returncode, finished=_now())
                    self.set(children=kids)
                if gpu is not None:
                    gpu.set_child(None)
        res = {"returncode": proc.returncode, "stdout": rel(out_p), "stderr": rel(err_p),
               "seconds": round(time.monotonic() - t0, 3)}
        if reason == "cancelled":
            raise Cancelled(self.id)
        if reason == "timeout":
            raise JobTimeout(f"{log} exceeded {timeout:.0f} s and was terminated (logs: {res['stdout']})")
        return res


def run(job: dict, fn: Callable[[JobContext], dict], *, background: bool = False) -> dict:
    """Run ``fn(ctx)`` for ``job``. Foreground returns the finished job record; background returns
    the record right after the thread starts (status ``running``)."""
    jid = job["id"]
    _OWNER[jid] = threading.get_ident()

    def body() -> None:
        ctx = JobContext(job)
        _ACTIVE.add(jid)
        update(jid, status="running", started=_now(), runner_pid=os.getpid(),
               runner_start=process_start_time(os.getpid()))
        try:
            ctx.check_cancel()
            out = fn(ctx) or {}
            ctx.check_cancel()
            ok = bool(out.get("ok", True))
            update(jid, status="done" if ok else "failed", finished=_now(), result=out.get("result"),
                   issues=out.get("issues") or [], stages=ctx.stages or (load(jid) or {}).get("stages", []))
        except Cancelled:
            update(jid, status="cancelled", finished=_now(), stages=ctx.stages,
                   issues=[{"code": "I_JOB_CANCELLED", "severity": "info", "path": "", "auto_fixable": False,
                            "message": "cancelled on request (cancel_job); partial outputs are kept"}])
        except GpuBusy as e:
            update(jid, status="failed", finished=_now(), stages=ctx.stages,
                   issues=[{"code": "E_GPU_BUSY", "severity": "error", "path": "", "auto_fixable": False,
                            "message": str(e), "got": e.holder}])
        except JobTimeout as e:
            update(jid, status="failed", finished=_now(), stages=ctx.stages,
                   issues=[{"code": "E_JOB_TIMEOUT", "severity": "error", "path": "", "auto_fixable": False,
                            "message": str(e)}])
        except Exception as e:  # a crash becomes a failed job, never a lost one
            tb = traceback.extract_tb(e.__traceback__)[-1]
            update(jid, status="failed", finished=_now(), stages=ctx.stages,
                   issues=[{"code": "E_INTERNAL", "severity": "error", "path": "", "auto_fixable": False,
                            "message": f"{type(e).__name__}: {e} ({Path(tb.filename).name}:{tb.lineno})"}])
        finally:
            _THREADS.pop(jid, None)
            _ACTIVE.discard(jid)
            _OWNER.pop(jid, None)

    if background:
        t = threading.Thread(target=body, name=f"starforge-job-{jid}", daemon=True)
        _THREADS[jid] = t
        update(jid, runner_pid=os.getpid(), runner_start=process_start_time(os.getpid()))
        t.start()
        return load(jid) or job
    body()
    return load(jid) or job


def wait(job_id: str, timeout: float | None = None, poll: float = 0.25) -> dict | None:
    """Block until the job is finished (or ``timeout``); returns the record."""
    t0 = time.monotonic()
    while True:
        j = status(job_id)
        if j is None or j["status"] in TERMINAL:
            return j
        if timeout is not None and time.monotonic() - t0 > timeout:
            return j
        time.sleep(poll)


__all__ = ["create", "load", "update", "status", "list_jobs", "cancel", "run", "wait", "JobContext", "Cancelled",
           "JobTimeout", "GpuLock", "GpuBusy", "jobs_dir", "job_dir", "valid_id", "KINDS", "STATUSES", "TERMINAL",
           "cancel_requested", "rel", "shutdown", "active", "active_for_thread",
           "live_children"]
