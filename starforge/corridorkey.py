"""Green/blue-screen keying: the ``key_footage`` tool. CorridorKey 2.0 runs in its own environment under
``external/CorridorKey2.0``, as a job of the engine that holds the graphics card while it works."""
from __future__ import annotations

import os
from pathlib import Path

from starforge import project

ROOT = project.ROOT / "external" / "CorridorKey2.0"
PYTHON = ROOT / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
NEEDS = (PYTHON, ROOT / "infer.py", ROOT / "weights/corridorkey_v2.safetensors",
         ROOT / "weights/foundation_stats.safetensors", ROOT / "vfms/moge/model.pt",
         ROOT / "vfms/cradio/C-RADIOv4-SO400M/model.safetensors",
         ROOT / "vfms/rvm/pretrain_rvm_small16_256_204031069.npz")


def command(src: Path, dest: Path, *, output_format: str = "video", low_vram: bool = False,
            hint_first_frame: Path | None = None, hint_video: Path | None = None, ffmpeg: str = "ffmpeg") -> list[str]:
    cmd = [str(PYTHON), "infer.py", "--input", str(src), "--output_dir", str(dest), "--temp_dir",
           str(dest / "_scratch"), "--output_format", output_format, "--ffmpeg_bin", ffmpeg,
           "--outputs", "alpha", "fg", "checker"]
    if low_vram:
        cmd.append("--low_vram")
    for flag, hint in (("--hint_first_frame", hint_first_frame), ("--hint_video", hint_video)):
        if hint:
            cmd += [flag, str(hint)]
    return cmd


def sheet(videos: list[Path], out: Path, columns: int = 6) -> None:
    """The same moments of each video, one row per video."""
    import cv2
    import numpy as np
    rows = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        frames = []
        for f in np.linspace(0, max(cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1, 0), columns).round():
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                frames.append(cv2.resize(img, (320, round(320 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA))
        cap.release()
        if len(frames) == columns:
            rows.append(np.hstack(frames))
    if rows:
        out.write_bytes(cv2.imencode(".png", np.vstack(rows))[1].tobytes())


def key_footage(source: str, out: str, format: str = "video", low_vram: bool = False,
                hint_first_frame: str | None = None, hint_video: str | None = None, wait: bool = True) -> dict:
    """Key a clip or a folder of frames into a new folder: alpha, clean foreground, and a preview over a checkerboard."""
    from starforge import api, jobs
    from starforge.storyboard.animatic import find_ffmpeg
    paths = {}
    for name, arg in (("source", source), ("hint_first_frame", hint_first_frame), ("hint_video", hint_video)):
        if arg is not None:
            paths[name], err = api._studio_file(arg, name)
            if err:
                return err
    dest, err = api._studio_file(out, "out", must_exist=False)
    err = err or api._write_guard(dest, "out", out)
    if err:
        return err
    if dest.exists() or paths["source"] in dest.parents:
        return api._fail("E_OUTPUT_EXISTS", "out must be a new folder outside the source", path="/out", got=out)
    ffmpeg, missing = find_ffmpeg(), [api._rel(p) for p in NEEDS if not p.is_file()]
    if ffmpeg is None:
        missing.append("ffmpeg")
    if missing:
        return api._fail("E_RUNTIME_MISSING", f"CorridorKey 2.0 is not complete here, missing: {missing}", kind="runtime")
    cmd = command(paths["source"], dest, output_format=format, low_vram=low_vram, ffmpeg=ffmpeg,
                  hint_first_frame=paths.get("hint_first_frame"), hint_video=paths.get("hint_video"))

    def body(ctx) -> dict:
        with jobs.GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=1800.0, cancel=ctx.check_cancel) as lock:
            dest.mkdir(parents=True)
            run = ctx.run(cmd, log="corridorkey", cwd=ROOT, gpu=lock)
        files = sorted(p for p in dest.rglob("*") if p.is_file() and dest / "_scratch" not in p.parents)
        result = {"output_dir": api._rel(dest), "seconds": run["seconds"],
                  "files": [api._rel(p) for p in files[:50]], "file_count": len(files)}
        if run["returncode"] or not files:
            return {"ok": False, "result": result, "issues": [api._issue(
                "E_KEY_FAILED", f"CorridorKey exited {run['returncode']} with {len(files)} files; log: {run['stderr']}")]}
        views = [p for part in ("checker", "alpha") for p in files if part in p.stem and p.suffix == ".mp4"]
        if views:
            sheet(views, dest / "sheet.png")
            result["sheet"] = api._rel(dest / "sheet.png")
        return {"ok": True, "result": result}
    job = jobs.create("key", params={"source": source, "out": out, "format": format})
    return api._render_summary(jobs.run(job, body, background=not wait))


TOOLS = {"key_footage": {
    "description": (
        "Key green- or blue-screen footage (CorridorKey 2.0): source = a clip or a folder of frames, out = a new folder "
        "under output/. Writes the alpha, the foreground with the screen's spill removed, a preview over a checkerboard, "
        "and sheet.png (preview above, alpha below, six moments): LOOK at it for holes, ragged hair and leftover green. "
        "If something is missed, pass a hand-made matte of the first frame as hint_first_frame. format='exr' keeps the "
        "full range for compositing. A job on the graphics card; for a long clip pass wait=false and poll job_status."),
    "input_schema": {"type": "object", "additionalProperties": False, "required": ["source", "out"], "properties": {
        "source": {"type": "string", "description": "Project path of the clip, or of a folder of frames."},
        "out": {"type": "string", "description": "New project folder under a writable folder."},
        "format": {"type": "string", "enum": ["video", "exr"], "default": "video", "description": "What to write."},
        "low_vram": {"type": "boolean", "default": False, "description": "Slower, for cards the clip does not fit on."},
        "hint_first_frame": {"type": "string", "description": "A matte image of the first frame."},
        "hint_video": {"type": "string", "description": "A rough matte for the whole clip."},
        "wait": {"type": "boolean", "default": True, "description": "false: return the job at once."}}},
    "annotations": {"title": "Key green-screen footage", "readOnlyHint": False, "destructiveHint": False,
                    "idempotentHint": False, "openWorldHint": False}}}
