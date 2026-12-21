"""Process helpers that are safe on Windows (no ``os.kill(pid, 0)``: on Windows that terminates the
process instead of probing it).

PIDs are reused by the OS, so anything that may *kill* a recorded process checks its identity first:
:func:`process_start_time` (creation time, Windows FILETIME ticks or Linux clock ticks since boot) is
recorded when a process is launched, and :func:`same_process` / :func:`kill_tree` with ``start=``
refuse to touch a process whose creation time no longer matches (the PID now belongs to someone else).

:class:`KillOnClose` (Windows) puts launched children into a Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``: when the runner process dies for any reason (crash, closed
terminal, MCP client gone), the OS terminates its Blender / TTS children with it, so no GPU process is
left running without an owner.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading


def _k32():
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                               ctypes.POINTER(wintypes.DWORD))
    return k32


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def pid_alive(pid) -> bool:
    """True when a process with this id is running (PID reuse is not detected; see same_process)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        STILL_ACTIVE, ERROR_ACCESS_DENIED = 259, 5
        h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED  # exists, owned by someone else
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def process_start_time(pid) -> int | None:
    """The process creation time as an opaque integer (None when it cannot be read)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return None
        try:
            c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
            if not k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
                return None
            return (c.dwHighDateTime << 32) | c.dwLowDateTime
        finally:
            k32.CloseHandle(h)
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            raw = f.read().decode("ascii", "replace")
        return int(raw.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def process_image(pid) -> str | None:
    """Executable file name (e.g. 'blender.exe') of a running process, or None."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return None
        try:
            buf = ctypes.create_unicode_buffer(32768)
            n = wintypes.DWORD(len(buf))
            if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                return None
            return os.path.basename(buf.value)
        finally:
            k32.CloseHandle(h)
    try:
        return os.path.basename(os.readlink(f"/proc/{pid}/exe"))
    except OSError:
        return None


def identity(pid) -> dict:
    """``{pid, start, image}`` recorded at launch, so later kills can verify the PID was not reused."""
    return {"pid": pid, "start": process_start_time(pid), "image": process_image(pid)}


def same_process(pid, start) -> bool:
    """True only when ``pid`` is alive AND still the process that had creation time ``start``.
    An unknown ``start`` (None) never verifies: a process we cannot identify is not ours to touch."""
    if start is None or not pid_alive(pid):
        return False
    return process_start_time(pid) == start


def kill_tree(pid: int, start: int | None = None, *, verify: bool = True) -> bool:
    """Terminate a process and its children. Returns True when a kill was issued.

    With ``verify`` (default) the process must still be the one recorded at launch (``start`` from
    :func:`process_start_time`); otherwise nothing is killed - a reused PID belongs to someone else."""
    if not pid_alive(pid) or pid == os.getpid():
        return False
    if verify and not same_process(pid, start):
        return False
    if sys.platform == "win32":
        r = subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    import signal
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (OSError, AttributeError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return False
    return True


class KillOnClose:
    """One Windows Job Object per runner process; children assigned to it die when this process dies.
    A no-op elsewhere or when the OS refuses (``adopt`` then returns False)."""

    _lock = threading.Lock()
    _handle = None
    _failed = False

    @classmethod
    def _job(cls):
        if sys.platform != "win32" or cls._failed:
            return None
        with cls._lock:
            if cls._handle is not None:
                return cls._handle
            try:
                import ctypes
                from ctypes import wintypes

                class IO_COUNTERS(ctypes.Structure):
                    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                                  "OtherOperationCount", "ReadTransferCount",
                                                                  "WriteTransferCount", "OtherTransferCount")]

                class BASIC(ctypes.Structure):
                    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                                ("SchedulingClass", wintypes.DWORD)]

                class EXTENDED(ctypes.Structure):
                    _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CreateJobObjectW.restype = wintypes.HANDLE
                k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
                k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
                h = k32.CreateJobObjectW(None, None)
                if not h:
                    raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
                info = EXTENDED()
                info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                if not k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
                    raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
                cls._handle = h          # deliberately never closed: closing it is what kills the children
                return h
            except Exception:
                cls._failed = True
                return None

    @classmethod
    def adopt(cls, proc: subprocess.Popen) -> bool:
        h = cls._job()
        if h is None:
            return False
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
            return bool(k32.AssignProcessToJobObject(h, int(proc._handle)))  # type: ignore[attr-defined]
        except Exception:
            return False


def running_images(name: str) -> list[int]:
    """PIDs of running processes whose image name is ``name`` (Windows ``tasklist``; [] elsewhere or on
    failure). Used to notice Blender instances started outside the engine's GPU lock."""
    if sys.platform != "win32":
        return []
    try:
        r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"], capture_output=True,
                           text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for row in r.stdout.splitlines():
        parts = [p.strip('"') for p in row.split('","')]
        if len(parts) >= 2 and parts[0].strip('"').lower() == name.lower():
            try:
                pids.append(int(parts[1]))
            except ValueError:
                pass
    return pids


__all__ = ["pid_alive", "kill_tree", "running_images", "process_start_time", "process_image", "identity",
           "same_process", "KillOnClose"]
