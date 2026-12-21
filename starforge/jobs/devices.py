"""Immutable Blender launch environments for independently locked physical GPU lanes.

Device selection is an executable/NVIDIA application-profile contract, not CUDA_VISIBLE_DEVICES
(which does not select an EEVEE OpenGL device). No driver settings are changed here. Deployments
can map lanes with STARFORGE_BLENDER_GPU<n>; this workstation has portable and portable-gpu0.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping, Sequence

from starforge.project import ROOT
DEVICE_ENV = "STARFORGE_GPU_DEVICE"


@dataclass(frozen=True)
class DeviceLaunch:
    command: list[str]
    env: dict[str, str]
    device: str | None
    evidence: dict


def device_id(device: str | int | None, env: Mapping[str, str]) -> str | None:
    """None/unset retains legacy global locking; numeric lanes fail closed on bad input."""
    value = env.get(DEVICE_ENV, "") if device is None else device
    if isinstance(value, bool):
        raise ValueError("gpu_device must be a nonnegative integer or its decimal string")
    value = str(value).strip()
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or len(value) > 4:
        raise ValueError("gpu_device must be a nonnegative integer or its decimal string")
    return str(int(value))


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("GPU launch paths must stay inside the project")
    return path


def _executable(lane: str, env: Mapping[str, str]) -> Path:
    explicit = env.get(f"STARFORGE_BLENDER_GPU{lane}", "").strip()
    # Existing per-process callers already specify the executable paired with their lane.
    if not explicit and device_id(None, env) == lane:
        explicit = env.get("STARFORGE_BLENDER", "").strip()
    if explicit:
        path = _project_path(explicit)
    else:
        base = ROOT / "tools/starforge-blender"
        folder = base / ("portable" if lane == "1" else f"portable-gpu{lane}")
        name = "blender.exe" if lane == "1" else f"blender_gpu{lane}.exe"
        found = sorted(folder.glob(f"*/{name}"))
        if not found:
            raise ValueError(f"GPU lane {lane} has no configured project Blender; set STARFORGE_BLENDER_GPU{lane}")
        path = found[0].resolve()
    if not path.is_file():
        raise ValueError(f"GPU lane {lane} Blender does not exist: {path}")
    return path


def prepare_launch(command: Sequence[str], work_dir: str | Path, *, device: str | int | None = None,
                   environ: Mapping[str, str] | None = None) -> DeviceLaunch:
    """Prepare one worker without mutating process-wide os.environ (safe across job threads).

    A lane is a reservation of ONE physical card. Its configured executable must already be pinned
    and verified by the operator; the lock alone cannot select a GPU. Default launches preserve the
    existing command and legacy locking. Explicit lanes retain the production backend flags.
    """
    if not command:
        raise ValueError("a Blender command is required")
    env = dict(os.environ if environ is None else environ)
    lane = device_id(device, env)
    cmd = [str(x) for x in command]
    work = _project_path(work_dir)
    # Renderers require --out not to exist. Runtime files live in a sibling directory.
    runtime = work.parent / (work.name + "-worker-runtime")
    exe = _project_path(cmd[0]) if lane is None else _executable(lane, env)
    if not exe.is_file():
        raise ValueError(f"Blender does not exist: {exe}")
    if lane is not None:
        cmd[0] = str(exe)
        env[DEVICE_ENV] = lane
        env["STARFORGE_BLENDER"] = str(exe)
    else:
        env.pop(DEVICE_ENV, None)
    for key, folder in {"BLENDER_USER_CONFIG": "config", "BLENDER_USER_SCRIPTS": "scripts",
                        "BLENDER_USER_DATAFILES": "datafiles", "TEMP": "temp", "TMP": "temp"}.items():
        path = runtime / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    evidence = {"device": lane, "executable": exe.relative_to(ROOT).as_posix(),
                "selection": "nvidia_application_profile" if lane is not None else "existing_default",
                "physical_device_verified": False,
                "note": "Executable/profile mapping needs device telemetry; lane names are reservations, not proof."}
    return DeviceLaunch(cmd, env, lane, evidence)
