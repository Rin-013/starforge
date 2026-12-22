# SPDX-License-Identifier: Apache-2.0
"""Walks from goals: the ``make_walk`` tool. NVIDIA's MotionBricks runs in its own environment under
``external/MotionBricks``, as a job of the engine that holds the graphics card while it works; the engine's part of the
work, choosing the way and the steps, is ``starforge/live/walker.py``."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from starforge import project

ROOT = project.ROOT / "external" / "MotionBricks"
PYTHON = ROOT / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
_NET = "checkpoints/MotionBricks/soma/soma-v6-nova-4n8g-ea43dd8-fp32-v1"
_PART = "nova-4n8g-ea43dd8-fp32-v1/version_0"
NEEDS = (PYTHON, ROOT / "tools/onnx/models/soma/model.py", ROOT / "tools/onnx/assets/soma_model_rig.npz",
         *(ROOT / _NET / f"{n}-{_PART}" / f for n in ("mmm-v6-soma-pose", "mmm-v6-soma-root", "vqvae-v6-soma")
           for f in ("checkpoints/model-step=1500000.safetensors", "stats/motion/mean.npy", "stats/motion/std.npy",
                     "skeleton/joints.npy")))
_POINTER = b"version https://git-lfs"  # what a checkout holds in place of a big file that was not fetched
# the engine comes last on the path, so that Python keeps its own numpy and torch
RUN = "import sys; sys.path.append(sys.argv[1]); from starforge.live.walker import main; main(*sys.argv[2:])"
FARTHEST = 50.0  # m between two goals
LONGEST = 60.0  # s of standing at the end


def _there(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return f.read(len(_POINTER)) != _POINTER


def command(request: Path, out: Path) -> list[str]:
    return [str(PYTHON), "-c", RUN, str(project.ENGINE.parent), str(ROOT), str(request), str(out)]


def fitted(walk: Any, rig: Any):
    """The walker's answer as a clip of an avatar."""
    import numpy as np

    from starforge.live import bvh
    from starforge.live.retarget import retarget
    from starforge.live.walker import BALL, FPS, NAMES, PARENTS, local
    rot, offsets = walk["rot"].astype(float), walk["offsets"]
    at = np.tile(offsets, (len(rot), 1, 1))
    at[:, 0] = walk["root"]
    # measured from the model's own T, not from bvh.SOMA's squared one: her head would be tipped up by 6.7 degrees
    built = bvh.Profile(bvh.SOMA.joints, dict(zip(NAMES, walk["axes"])), unit=1.0, ball_height=BALL)
    motion = bvh.Motion(NAMES, np.array(PARENTS), offsets, FPS, local(rot), at)
    return retarget(*bvh.source(motion, built), rig, FPS)


def _place(given: Any, path: str) -> tuple[dict | None, dict | None]:
    """A start or a goal with everything filled in: (it, failure)."""
    from starforge import api
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    at = given.get("at") if isinstance(given, dict) else None
    if not (isinstance(at, (list, tuple)) and len(at) == 2 and all(map(number, at))):
        return None, api._fail("E_BAD_ARGUMENT", "at must be [metres right, metres forward]", path=f"{path}/at", got=at)
    out = {"at": [float(v) for v in at], "facing_deg": given.get("facing_deg"), "stop": given.get("stop"), "stand": given.get("stand")}
    for name, fits, what in (("facing_deg", number, "a number of degrees"), ("stop", lambda v: isinstance(v, bool), "true or false"),
                             ("stand", lambda v: v in ("left", "right"), "'left' or 'right'")):
        if out[name] is not None and not fits(out[name]):
            return None, api._fail("E_BAD_ARGUMENT", f"{name} must be {what}", path=f"{path}/{name}", got=out[name])
    return out, None


def make_walk(goals: Any, avatar: str, out: str, start: Any = None, hold: float = 0.0, wait: bool = True) -> dict:
    """Write the clip of an avatar walking through goals, with the report of check_motion and a sheet beside it."""
    import numpy as np

    from starforge import api, jobs, motion_tools
    from starforge.live.rig import load_rig
    goals, start = api._maybe_json(goals), api._maybe_json(start)
    target, err = api._studio_file(out, "out", must_exist=False)
    err = err or api._write_guard(target, "out", out)
    if err:
        return err
    if target.suffix != ".npz":
        return api._fail("E_BAD_ARGUMENT", "out must be a new .npz", path="/out", got=out)
    picture = target.with_suffix(".png")
    if target.exists() or picture.exists():
        return api._fail("E_OUTPUT_EXISTS", f"{out!r} or its .png already exists; choose a new name", path="/out", got=out)
    if not isinstance(goals, list) or not goals:
        return api._fail("E_BAD_ARGUMENT", "goals must list at least one place to go to", path="/goals", got=goals)
    begin, err = _place({"at": [0.0, 0.0], **start} if isinstance(start, dict) else start or {"at": [0.0, 0.0]}, "/start")
    if err:
        return err
    begin = {"at": begin["at"], "facing_deg": begin["facing_deg"] or 0.0, "stand": begin["stand"] or "left"}
    way, was = [], begin["at"]
    for i, given in enumerate(goals):
        goal, err = _place(given, f"/goals/{i}")
        if err:
            return err
        if math.dist(goal["at"], was) > FARTHEST:
            return api._fail("E_BAD_ARGUMENT", f"goal {i} is more than {FARTHEST:.0f} m from the one before", path=f"/goals/{i}/at",
                             got=goal["at"])
        goal["stop"] = i == len(goals) - 1 if goal["stop"] is None else goal["stop"]
        way.append(goal)
        was = goal["at"]
    if isinstance(hold, bool) or not isinstance(hold, (int, float)) or not 0.0 <= hold <= (LONGEST if way[-1]["stop"] else 0.0):
        return api._fail("E_BAD_ARGUMENT", f"hold must be 0 to {LONGEST:.0f} seconds, and 0 where the last goal is not a stop",
                         path="/hold", got=hold)
    vrm, err = motion_tools._vrm(avatar)
    if err:
        return err
    missing = [api._rel(p) for p in NEEDS if not _there(p)]
    if missing:
        return api._fail("E_RUNTIME_MISSING", f"MotionBricks is not complete here, missing: {missing}", kind="runtime")

    def body(ctx) -> dict:
        from starforge.live.playback import finished
        from starforge.live.retarget import joint_positions
        from starforge.stage.motion import load_clip
        rig = load_rig(vrm)
        leg = [rig.rest_world[rig.index(f"left{b}")] for b in ("UpperLeg", "LowerLeg", "Foot")]
        request, answer = ctx.dir / "walk.json", ctx.dir / "walk.npz"
        request.write_text(json.dumps({"start": begin, "goals": way, "leg": math.dist(leg[0], leg[1]) + math.dist(leg[1], leg[2])}),
                           encoding="utf-8")
        with jobs.GpuLock(job_id=ctx.id, purpose=ctx.kind, timeout=1800.0, cancel=ctx.check_cancel) as lock:
            run = ctx.run(command(request, answer), log="motionbricks", cwd=ROOT, gpu=lock)
        if run["returncode"] or not answer.is_file():
            return {"ok": False, "issues": [api._issue(
                "E_WALK_FAILED", f"MotionBricks exited {run['returncode']} without a walk; log: {run['stderr']}")]}
        with np.load(answer) as walk:
            clip, reached = finished(fitted(walk, rig), rig, hold), walk["reached"]
        target.parent.mkdir(parents=True, exist_ok=True)
        clip.save(target)
        motion = load_clip(target)
        joints, turned = motion_tools.play(motion, rig)
        report, issues = motion_tools.measure(motion, rig, joints, turned)
        motion_tools.sheet(motion, rig, joints, 16).save(picture)
        hips = joint_positions(clip, rig)[:, clip.bones.index("hips"), :2]
        there = [{"time": round(int(t) / clip.fps, 3), "off_by_m": round(math.dist(hips[t], goal["at"]), 3)}
                 for t, goal in zip(reached, way)]
        return {"ok": True, "issues": issues, "result": {"clip": api._rel(target), "sheet": api._rel(picture), "goals": there,
                                                         "model_seconds": run["seconds"], **report}}
    job = jobs.create("walk", params={"goals": way, "start": begin, "hold": hold, "avatar": avatar, "out": out})
    return api._render_summary(jobs.run(job, body, background=not wait))


_STAND = {"type": "string", "enum": ["left", "right"], "description": "The leg that carries the weight in the stand."}
_FACING = "Degrees to their left, 0 = forward."
TOOLS = {"make_walk": {
    "description": (
        "Walk an avatar through places: goals=[{'at': [right, forward]}, ...] in metres, in the order they are reached. "
        "The last goal is a stop unless stop=false, the others are walked through unless stop=true. Any distance and any "
        "turn: the engine lays the steps. Writes a clip with loose arms and a living stand to out (a new .npz), a sheet of the figure beside "
        "it (.png), and returns what check_motion would, with the time each goal is reached: LOOK at the sheet. Play the "
        "clip with a /tracks/motion cue, layer 'full'; it starts where the actor stands. The motion is made by NVIDIA's "
        "MotionBricks (external/MotionBricks). A job on the graphics card, some seconds to a minute."),
    "input_schema": {"type": "object", "additionalProperties": False, "required": ["goals", "avatar", "out"], "properties": {
        "goals": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False, "required": ["at"], "properties": {
                "at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                       "description": "[metres right, metres forward]."},
                "facing_deg": {"type": "number", "description": _FACING + " Left out: the way they are walking."},
                "stop": {"type": "boolean", "description": "Come to a stand there, or walk through."},
                "stand": {**_STAND, "description": _STAND["description"] + " Left out: whichever comes easier."}}}},
        "avatar": {"type": "string", "description": "Avatar reference (presenter or presenter@variant), or a .vrm project path."},
        "out": {"type": "string", "description": "New .npz under a writable folder."},
        "start": {"type": "object", "additionalProperties": False, "description": "Left out: at [0, 0], facing 0, on the left leg.",
                  "properties": {"at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                 "facing_deg": {"type": "number", "description": _FACING}, "stand": _STAND}},
        "hold": {"type": "number", "default": 0, "minimum": 0, "maximum": LONGEST,
                 "description": "Seconds she stands on at the last goal, breathing and shifting her weight."},
        "wait": {"type": "boolean", "default": True, "description": "false: return the job at once."}}},
    "annotations": {"title": "Make a walk", "readOnlyHint": False, "destructiveHint": False,
                    "idempotentHint": False, "openWorldHint": False}}}
