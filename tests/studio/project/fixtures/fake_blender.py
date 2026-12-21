"""Test double for ``blender ... --python production/v3/studio_scene.py -- <args>``.

Accepts the renderer's documented arguments after ``--`` (--render-doc, --profile, --stills | --frames,
--strict, --out), refuses an existing --out like the real renderer, and writes small PNG frames named by
global frame index, cameras.json, expression_trace.json and render_manifest.json
(starforge.render_result/1). It records who held the GPU lock while it ran (``gpu_lock_holder``).
Env FAKE_BLENDER_SLEEP=<s> makes it hang (cancel tests); FAKE_BLENDER_FAIL=1 makes it fail.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from starforge.project import ENGINE, ROOT


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-doc", required=True)
    ap.add_argument("--profile", choices=["preview", "final"], default="preview")
    ap.add_argument("--stills")
    ap.add_argument("--frames")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.out
    if out.exists():
        print("Output already exists; choose a new directory", file=sys.stderr)
        return 2
    (out / "frames").mkdir(parents=True)
    doc = json.loads((ROOT / a.render_doc).read_text(encoding="utf-8"))
    fps = doc["fps"]
    if a.stills:
        frames = sorted({round(float(t) * fps) for t in a.stills.split(",")})
    else:
        lo, hi = map(int, a.frames.split("-"))
        frames = list(range(lo, hi + 1))
    state = ROOT / os.environ.get("STARFORGE_STATE_DIR", "output/.starforge")
    try:
        holder = json.loads((state / "gpu.lock").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        holder = None
    if os.environ.get("FAKE_BLENDER_SLEEP"):
        time.sleep(float(os.environ["FAKE_BLENDER_SLEEP"]))
    if os.environ.get("FAKE_BLENDER_FAIL") == "1":
        m = {"schema": "starforge.render_result/1", "ok": False, "frames_dir": str(out / "frames"), "frame_range": [],
             "errors": [{"code": "E_RENDER_FAILED", "severity": "error", "path": "", "message": "fake failure",
                         "auto_fixable": False}], "warnings": []}
        (out / "render_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        return 2
    from PIL import Image
    cams, trace = [], []
    events = sorted((e for e in doc.get("events", []) if e.get("type") == "camera"), key=lambda e: e["time"])
    for f in frames:
        t = f / fps
        Image.new("RGB", (doc["width"] // 4, doc["height"] // 4), (40 + f % 200, 80, 120)).save(
            out / "frames" / f"{f:05}.png")
        ev = [e for e in events if e["time"] <= t]
        cams.append({"frame": f, "time": t, "camera_id": (ev[-1].get("camera") or ev[-1].get("shot")) if ev else "wide",
                     "matrix_world": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], "lens_mm": 50.0,
                     "sensor_mm": 36.0, "resolution": [doc["width"], doc["height"]]})
        for c in doc.get("stage", {}).get("cast", []):
            trace.append({"time": t, "actor": c["id"], "line": None, "source": "idle", "weights": {"aa": 0.2}})
    (out / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    (out / "expression_trace.json").write_text(json.dumps(trace), encoding="utf-8")
    m = {"schema": "starforge.render_result/1", "ok": True, "frames": len(frames), "frames_dir": str(out / "frames"),
         "frame_range": [min(frames), max(frames)], "fps": fps, "width": doc["width"], "height": doc["height"],
         "blend": None, "cameras": str(out / "cameras.json"), "expression_trace": str(out / "expression_trace.json"),
         "render_seconds": 0.01, "timeline": a.render_doc, "strict": a.strict, "profile": a.profile,
         "gpu_lock_holder": holder, "warnings": [], "errors": []}
    (out / "render_manifest.json").write_text(json.dumps(m), encoding="utf-8")
    print("SF_STUDIO_OUTPUT " + str(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
