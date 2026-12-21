"""Test double for ``blender ... --python starforge/render/stage_storyboard.py -- <args>``.

Takes the storyboard renderer's real arguments after ``--`` (parsed by the script's own pure parser), refuses
an existing --out like the real script, and writes ``panels/<id>.png`` (flat grey with the frame number encoded
in the red channel), ``panels.json`` and ``storyboard_render.json`` (``starforge.storyboard_render/1``) with a
CamSpec per panel. Env FAKE_BLENDER_FAIL=1 writes a failure manifest; every run appends its panel ids to
``<out>/../fake_calls.jsonl`` so tests can count re-renders.
"""
import json
import os
import sys
from pathlib import Path

from starforge.project import ENGINE, ROOT
sys.path.insert(0, str(ROOT))


def main() -> int:
    from starforge.render import stage_storyboard as SS
    args = SS.parse_args(sys.argv)
    out = SS.resolve_out(args.out)
    (out / "panels").mkdir(parents=True)
    panels = SS.load_panels(args.panels)
    w, h = SS.parse_size(args.size)
    with open(out.parent / "fake_calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"out": str(out), "panels": [p["id"] for p in panels], "look": args.look}) + "\n")
    if os.environ.get("FAKE_BLENDER_FAIL") == "1":
        SS.write_manifest(out, SS.failure_manifest([{"code": "E_RENDER_FAILED", "severity": "error", "path": "",
                                                     "message": "fake failure", "auto_fixable": False}], []))
        return 2
    from PIL import Image
    doc = json.loads((ROOT / args.render_doc).read_text(encoding="utf-8"))
    fps = doc.get("fps", 24)
    done = []
    for p in panels:
        Image.new("RGB", (w, h), (p["frame"] % 256, 120, 120)).save(out / "panels" / f"{p['id']}.png")
        # a camera that trucks right 2 cm per frame, aimed 3 m ahead
        x = 0.02 * p["frame"]
        done.append({"id": p["id"], "frame": p["frame"], "time": p["frame"] / fps, "image": f"panels/{p['id']}.png",
                     "camera_id": "fake", "shot": None, "subjects": [],
                     "camera": {"position": [x, 6.0, 1.6], "target": [x, 3.0, 1.6], "lens_mm": 35.0,
                                "sensor_height_mm": 24.0}, "seconds": 0.01})
    (out / "panels.json").write_text(json.dumps(done), encoding="utf-8")
    SS.write_manifest(out, {"schema": SS.MANIFEST_SCHEMA, "ok": True, "status": "done", "panels": done,
                            "measure": {}, "passes": {}, "seconds": 0.1, "seconds_per_panel": 0.01,
                            "warnings": [], "errors": [], "look": args.look, "size": [w, h]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
