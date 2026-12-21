"""One worker per physical GPU lane; unspecified work excludes all lanes.

Every Blender render and TTS run (and, later, the local VLM server) runs while holding
this lock.

Exclusivity comes from an **OS file lock** (``msvcrt.locking`` / ``LockFileEx`` on Windows,
``flock`` elsewhere) on ``<state>/gpu.mutex``, held on a handle that stays open for as long as the lock
is held. The OS frees it when the holder closes it *or dies*, so a crashed holder can never leave the
GPU locked and two recoverers can never both win (no stale-file race).

``gpu.lock`` (or ``gpu<n>.lock``) is the human/agent-readable **record**: ``{pid, pid_start, job_id, purpose,
token, created, mutex: true, child_pid, child_start}``. Release marks the record ``released`` and
preserves it. Writes retry when a Windows reader briefly blocks a rename. The mutex decides ownership.

Stale-PID recovery: when the mutex is free but a record is still there, its holder is gone; the new
holder notes it in ``recovered`` and overwrites it - unless that record names a GPU child
(``child_pid`` with a verified ``child_start``) that is still running (an orphaned Blender/TTS whose
runner died), in which case the GPU is still busy. A record without ``mutex`` (written by an older
engine) whose pid is alive is also honoured.

Blender started outside the engine does not take this lock, so by default the holder also waits until
no foreign process with this lane's Blender image is running before launch. ``cancel`` (a callable that
raises, e.g. ``JobContext.check_cancel``) is polled in every wait, so a cancelled job stops waiting.
"""
from __future__ import annotations

import json
import os
import socket
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Callable

from .procs import pid_alive, process_start_time, running_images, same_process

LOCK_NAME = "gpu.lock"
MUTEX_NAME = "gpu.mutex"
DEVICE_ENV = "STARFORGE_GPU_DEVICE"   # e.g. "0" / "1": one lock per physical GPU lane (unset = the single legacy lock)


def _device(value: str | int | None = None) -> str:
    d = str(os.environ.get(DEVICE_ENV, "") if value is None else value).strip()
    if d and not re.fullmatch(r"[A-Za-z0-9]{1,64}", d):
        raise ValueError("GPU device must be an ASCII lane identifier (letters or digits)")
    return d


def _lock_name(base: str, device: str | int | None = None) -> str:
    d = _device(device)
    if not d:
        return base
    stem, dot, ext = base.partition(".")
    return f"{stem}{d}.{ext}"


def blender_image() -> str:
    """Process image name of the Blender this lane drives (STARFORGE_BLENDER may point at a renamed copy that
    is pinned to another GPU), so a lane only waits for its own external Blender processes."""
    exe = os.environ.get("STARFORGE_BLENDER", "").strip()
    return Path(exe).name if exe else "blender.exe"


class GpuBusy(RuntimeError):
    """The GPU stayed busy for the whole wait. ``holder`` describes who has it."""

    def __init__(self, message: str, holder: dict | None):
        super().__init__(message)
        self.holder = holder or {}


def lock_path(device: str | int | None = None) -> Path:
    from starforge.cache import state_dir
    return state_dir() / _lock_name(LOCK_NAME, device)


def mutex_path(device: str | int | None = None) -> Path:
    from starforge.cache import state_dir
    return state_dir() / _lock_name(MUTEX_NAME, device)


def read_holder(path: Path | None = None) -> dict | None:
    p = path or lock_path()
    for attempt in range(5):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else {"unreadable": True}
        except FileNotFoundError:
            return None
        except PermissionError:      # Windows: the holder is replacing the file this instant
            time.sleep(0.02 * (attempt + 1))
        except (OSError, ValueError):
            return {"unreadable": True}
    return {"unreadable": True}


# ----------------------------------------------------------------------------------- OS file lock
class _OsLock:
    """A non-blocking exclusive lock on one byte of ``path`` held through an open descriptor."""

    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def try_acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT | getattr(os, "O_NOINHERIT", 0), 0o644)
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        return True

    def release(self) -> None:
        fd, self.fd = self.fd, None
        if fd is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)   # closing alone releases the lock too


def mutex_held(device: str | int | None = None) -> bool:
    """True when some handle (any process, including this one) holds the GPU mutex. A brief probe."""
    probe = _OsLock(mutex_path(device))
    try:
        if probe.try_acquire():
            probe.release()
            return False
    except OSError:
        return False
    return True


def _legacy_live(h: dict | None) -> bool:
    """A record from an older engine (no mutex) whose holder is still running."""
    return bool(h) and not h.get("unreadable") and not h.get("released") and not h.get("mutex") \
        and pid_alive(h.get("pid"))


def _child_live(h: dict | None) -> bool:
    """The record names a GPU child (Blender/TTS) that is verifiably still running."""
    return bool(h) and bool(h.get("child_pid")) and same_process(h.get("child_pid"), h.get("child_start"))


def status() -> dict:
    """``{locked, holder, stale, orphan_child, external_blender}`` without changing anything."""
    h = read_holder()
    held = mutex_held()
    orphan = bool(h) and not held and _child_live(h)
    locked = held or _legacy_live(h) or orphan
    out = {"path": _rel(lock_path()), "locked": locked, "holder": h, "stale": bool(h) and not locked,
           "external_blender": running_images(blender_image()), "device": _device() or None}
    if orphan:
        out["orphan_child"] = {"pid": h.get("child_pid"), "job_id": h.get("job_id"),
                               "message": "the lock holder is gone but its GPU process still runs; "
                                          f"cancel_job({h.get('job_id')!r}) terminates it"}
    lanes = []
    for path in sorted(lock_path().parent.glob("gpu*.mutex")):
        match = re.fullmatch(r"gpu([A-Za-z0-9]+)\.mutex", path.name)
        if not match:
            continue
        lane = match.group(1)
        rec = read_holder(path.with_suffix(".lock"))
        busy = mutex_held(lane) or _legacy_live(rec) or _child_live(rec)
        lanes.append({"device": lane, "locked": bool(busy), "holder": rec})
    out["devices"] = lanes
    if not _device() and any(x["locked"] for x in lanes):
        out["locked"] = True
        out["stale"] = False
    return out


def _rel(p: Path) -> str:
    from starforge.cache import ROOT
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _replace_with_retry(tmp: Path, dst: Path, tries: int = 20) -> bool:
    for attempt in range(tries):
        try:
            os.replace(tmp, dst)
            return True
        except PermissionError:     # Windows: a reader has dst open without FILE_SHARE_DELETE
            time.sleep(0.02 * (attempt + 1))
        except OSError:
            break
    # Retain failed record writes for inspection; never delete recovery evidence.
    return False


class GpuLock:
    """Context manager: ``with GpuLock(job_id="...", purpose="render_preview", timeout=600): ...``"""

    def __init__(self, *, job_id: str | None = None, purpose: str = "render", timeout: float = 600.0,
                 poll: float = 1.0, wait_external: bool = True, ignore_pids: tuple = (),
                 cancel: Callable[[], None] | None = None, device: str | int | None = None,
                 image: str | None = None):
        self.job_id, self.purpose, self.timeout, self.poll = job_id, purpose, float(timeout), float(poll)
        self.wait_external = wait_external
        self.ignore_pids = set(ignore_pids)
        self.cancel = cancel
        self.device = _device(device)
        self.image = image or blender_image()
        self.path = lock_path(self.device)
        self.token = uuid.uuid4().hex
        self.held = False
        self.recovered: list[dict] = []
        self.waited = 0.0
        self.record_errors = 0
        self._os = _OsLock(mutex_path(self.device))
        self._admission = _OsLock(self.path.parent / "gpu-admission.mutex")
        self._record: dict = {}

    # -- internals ------------------------------------------------------------------------------
    def _new_record(self) -> dict:
        return {"pid": os.getpid(), "pid_start": process_start_time(os.getpid()), "job_id": self.job_id,
                "purpose": self.purpose, "token": self.token, "host": socket.gethostname(), "mutex": True,
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": self.device or None, "image": self.image}

    def _write_record(self, doc: dict) -> bool:
        """Best effort (the mutex, not this file, is the lock): never raises."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{LOCK_NAME}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(json.dumps(doc), encoding="utf-8")
            ok = _replace_with_retry(tmp, self.path)
        except OSError:
            ok = False
        if not ok:
            self.record_errors += 1
        return ok

    def _check_cancel(self) -> None:
        if self.cancel is not None:
            self.cancel()

    def _busy(self, t0: float, h: dict | None, why: str = "") -> GpuBusy:
        self.waited = time.monotonic() - t0
        h = h or {}
        return GpuBusy(f"the GPU lock {_rel(self.path)} is held by pid {h.get('pid')} (job {h.get('job_id')}, "
                       f"{h.get('purpose')}) since {h.get('created')}{why}; list_jobs shows the holder", h)

    def _other_busy(self) -> dict | None:
        """Called under admission: legacy work excludes every lane; lanes exclude legacy work.

        The admission mutex closes the check/acquire race in both directions. All old callers
        still use gpu.mutex; they remain compatible with a lane's legacy probe.
        """
        if self.device:
            paths = [self.path.parent / MUTEX_NAME]
        else:
            paths = [p for p in self.path.parent.glob("gpu*.mutex")
                     if re.fullmatch(r"gpu[A-Za-z0-9]+\.mutex", p.name)]
        for path in paths:
            record = read_holder(path.with_suffix(".lock"))
            probe = _OsLock(path)
            try:
                if not probe.try_acquire():
                    return record or {"purpose": "another GPU lane is active", "mutex": str(path)}
                if _legacy_live(record) or _child_live(record):
                    return record
            finally:
                probe.release()
        return None

    def acquire(self) -> "GpuLock":
        t0 = time.monotonic()
        deadline = t0 + self.timeout
        while True:
            self._check_cancel()
            busy = None
            acquired = False
            if self._admission.try_acquire():
                try:
                    busy = self._other_busy()
                    if busy is None:
                        acquired = self._os.try_acquire()
                finally:
                    self._admission.release()
            if acquired:
                prev = read_holder(self.path)
                if prev and prev.get("token") != self.token and (_legacy_live(prev) or _child_live(prev)):
                    self._os.release()          # an older engine's live lock, or an orphaned GPU child
                    if time.monotonic() >= deadline:
                        why = (f"; its GPU process pid {prev.get('child_pid')} is still running without its runner "
                               f"- cancel_job({prev.get('job_id')!r}) terminates it") if _child_live(prev) else ""
                        raise self._busy(t0, prev, why)
                    time.sleep(self.poll)
                    continue
                if prev and not prev.get("released") and prev.get("token") != self.token:
                    self.recovered.append(prev)
                self._record = self._new_record()
                self._write_record(self._record)
                self.held = True
                break
            if time.monotonic() >= deadline:
                raise self._busy(t0, busy or read_holder(self.path))
            time.sleep(self.poll)
        if self.wait_external:
            try:
                while True:
                    foreign = [p for p in running_images(self.image) if p not in self.ignore_pids]
                    if not foreign:
                        break
                    if time.monotonic() >= deadline:
                        self.waited = time.monotonic() - t0
                        raise GpuBusy(f"Blender is already running outside this GPU lane (pid {foreign}); only one "
                                      "Blender may use a device at a time", {"external_blender": foreign})
                    self._check_cancel()
                    time.sleep(self.poll)
            except BaseException:
                self.release()
                raise
        self.waited = time.monotonic() - t0
        return self

    def set_child(self, pid: int | None, start: int | None = None) -> None:
        """Record the GPU process (e.g. Blender) in the lock record. Diagnostic and best effort: a failed
        write is counted in ``record_errors`` and never interrupts a running render."""
        if not self.held:
            return
        try:
            self._record = {**self._record, "child_pid": pid,
                            "child_start": start if pid else None}
            self._write_record(self._record)
        except Exception:
            self.record_errors += 1

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        try:
            cur = read_holder(self.path)
            if cur is not None and cur.get("token") == self.token:
                # Keep diagnostic records, and keep an orphan child visible if it still runs.
                self._write_record({**self._record, "released": True,
                                    "released_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        except Exception:
            pass
        finally:
            self._os.release()

    def __enter__(self) -> "GpuLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


__all__ = ["GpuLock", "GpuBusy", "lock_path", "mutex_path", "mutex_held", "read_holder", "status"]
