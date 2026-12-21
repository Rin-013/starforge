"""Run CorridorKey 2.0 in its own CUDA environment, separate from Starforge."""
import os
from pathlib import Path
import subprocess
import sys


from starforge import project

ROOT = project.ROOT / "external" / "CorridorKey2.0"


def key(source, out, *, output_format="video", low_vram=False, dry_run=False,
        hint_first_frame=None, hint_video=None):
    """Produce separate alpha and foreground passes in a fresh job directory."""
    src, dest = Path(source).resolve(), Path(out).resolve()
    python = ROOT / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    command = [str(python), "infer.py", "--input", str(src), "--output_dir", str(dest),
               "--temp_dir", str(dest / "_scratch"), "--output_format", output_format,
               "--outputs", "alpha", "fg"]
    if low_vram:
        command.append("--low_vram")
    for flag, hint in (("--hint_first_frame", hint_first_frame), ("--hint_video", hint_video)):
        if hint:
            command.extend([flag, str(Path(hint).resolve())])
    required = [python, ROOT / "infer.py", ROOT / "weights/corridorkey_v2.safetensors",
                ROOT / "weights/foundation_stats.safetensors", ROOT / "vfms/moge/model.pt",
                ROOT / "vfms/cradio/C-RADIOv4-SO400M/model.safetensors",
                ROOT / "vfms/rvm/pretrain_rvm_small16_256_204031069.npz"]
    missing = [str(p) for p in required if not p.is_file()]
    if dry_run:
        return dict(ok=True, command=command, cwd=str(ROOT), missing=missing)
    try:
        for path in (src, hint_first_frame, hint_video):
            if path and not Path(path).exists():
                raise FileNotFoundError(str(path))
        if dest.exists() or src in dest.parents:
            raise ValueError("Choose a new output directory outside the input sequence.")
        if missing:
            raise FileNotFoundError("Missing CorridorKey components: " + ", ".join(missing))
        dest.mkdir(parents=True, exist_ok=False)
        subprocess.run(command, cwd=ROOT, stdout=sys.stderr, check=True)
        files = sorted(str(p) for p in dest.rglob("*") if p.is_file()
                       and dest / "_scratch" not in p.parents)
        if not files:
            raise ValueError("CorridorKey returned no output files.")
        return dict(ok=True, output=str(dest), files=files)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        return dict(ok=False, code="corridorkey_failed", message=str(exc))
