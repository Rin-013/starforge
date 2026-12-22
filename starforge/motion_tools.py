# SPDX-License-Identifier: Apache-2.0
"""The agent's motion tools: ``make_motion`` writes a clip, ``check_motion`` plays one on an avatar and says what it
looks like without rendering it: numbers, warnings with their times, and a sheet of the figure from the front, from
the side and from above. The figure is posed by the stage's own controller, so what is measured is what renders."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from starforge.project import ROOT

SKELETONS = {"accad": "ACCAD", "bandai_namco": "BANDAI_NAMCO", "interact": "INTERACT", "style100": "STYLE100",
             "lafan1": "LAFAN1", "soma": "SOMA"}
SLIDE, FLOAT = 0.03, 0.04  # metres: what a planted foot may move in one step, and stand off the floor
BOTH, WALKS = 0.12, 2.0  # seconds both feet may be under way at once in a walk; m/s: no one walks faster
SPIN = 250.0  # degrees a second: who turns about in steps stays under it
FEET = ("left", "right")


def _vrm(avatar: Any) -> tuple[Path | None, dict | None]:
    """The model file of an avatar reference (``presenter`` or ``presenter@variant``) or of a .vrm path."""
    from starforge import api
    if isinstance(avatar, str) and avatar.lower().endswith(".vrm"):
        return api._studio_file(avatar, "avatar", pattern="*.vrm")
    from starforge.registry.avatars import resolve_ref
    profiles = {p.parent.name: api._read_json(p, "avatar")[0] for p in (ROOT / "presenters").glob("*/profile.json")}
    ref, issues = resolve_ref(avatar, profiles, pointer="/avatar")
    if ref is None:
        return None, api._fail(issues[0]["code"], issues[0]["message"], issues=issues)
    return ROOT / ref["vrm"], None


def make_motion(out: str, spec: Any = None, source: str | None = None, skeleton: str | None = None,
                avatar: str | None = None) -> dict:
    """Write a motion clip: from key poses (``spec``), or from a recorded .bvh fitted to an avatar."""
    from starforge import api
    if (spec is None) == (source is None):
        return api._fail("E_BAD_ARGUMENT", "pass exactly one of spec (key poses) or source (a .bvh file)", path="/spec")
    target, err = api._studio_file(out, "out", must_exist=False)
    err = err or api._write_guard(target, "out", out)
    if err:
        return err
    if target.exists():
        return api._fail("E_OUTPUT_EXISTS", f"{out!r} already exists; choose a new name", path="/out", got=out)
    if spec is not None:
        from starforge.core.authoring import StarforgeSpecError, author_from_spec
        from starforge.core.schema import save_motion_cache
        try:
            clip = author_from_spec(api._maybe_json(spec), fps=30.0)
        except StarforgeSpecError as e:
            return api._fail(e.code, e.message, path="/spec" + e.path, got=e.got, did_you_mean=e.did_you_mean or None)
        save_motion_cache(clip, target)
        return api._ok(clip=api._rel(target), seconds=round(float(clip.times[-1]), 3), fps=clip.fps)
    if skeleton not in SKELETONS:
        return api._fail("E_BAD_ARGUMENT", f"skeleton must name how the .bvh is built: {sorted(SKELETONS)}",
                         path="/skeleton", got=skeleton)
    if target.suffix != ".npz":
        return api._fail("E_BAD_ARGUMENT", "a clip from a .bvh is one .npz file", path="/out", got=out,
                         fix=[{"op": "replace", "path": "/out", "value": out + ".npz"}])
    path, err = api._studio_file(source, "source", pattern="*.bvh")
    vrm, bad = _vrm(avatar)
    if err or bad:
        return err or bad
    from starforge.live import bvh
    from starforge.live.retarget import retarget
    from starforge.live.rig import load_rig
    motion = bvh.read(path)
    clip = retarget(*bvh.source(motion, getattr(bvh, SKELETONS[skeleton])), load_rig(vrm), motion.fps)
    target.parent.mkdir(parents=True, exist_ok=True)
    clip.save(target)
    return api._ok(clip=api._rel(target), seconds=round((len(clip.root) - 1) / clip.fps, 3), fps=clip.fps)


def play(motion, rig):
    """Every frame of a clip on a rig, as the stage plays it: ({bone: (T, 3)} joints, degrees turned (T,))."""
    import numpy as np

    from starforge.stage.controller import PerformanceController
    from starforge.stage.motion import MotionLayer
    ctl = PerformanceController([{"id": "a", "mark": {"position": [0, 0, 0], "facing_deg": 0.0, "seat": "stand"},
                                  "skeleton": {n: {"head": p} for n, p in zip(rig.names, rig.rest_world)}}],
                                {"duration": motion.length + 1.0}, targets={})
    ctl.motion = MotionLayer([{"actor": "a", "time": 0.0, "clip": "it", "layer": "full", "blend_in": 0.0,
                               "blend_out": 0.0}], ctl.by_id, loaded={"it": motion})
    r, joints, turned = ctl.rigs[0], [], []
    for f in range(len(motion.quats)):
        p = ctl.evaluate(f / motion.fps)["a"]
        joints.append(r.fk({b: np.array(q) for b, q in p["bones"].items()}, p["root"]["offset"], p["root"]["yaw_deg"])[1])
        turned.append(p["root"]["yaw_deg"])
    return {b: np.array([j[b] for j in joints]) for b in joints[0]}, np.array(turned)


def measure(motion, rig, joints, turned) -> tuple[dict, list[dict]]:
    """What the clip does and what is wrong with it."""
    import numpy as np

    from starforge.api import _issue
    from starforge.live.retarget import Clip, despiked, runs
    fps, at = motion.fps, lambda f: round(f / motion.fps, 3)
    hips = joints["hips"]
    speed = np.linalg.norm(np.diff(hips[:, :2], axis=0), axis=1) * fps if len(hips) > 1 else np.zeros(1)
    feet, issues = {}, []
    for s, side in enumerate(FEET):
        bone = next(b for b in (f"{side}Toes", f"{side}Foot") if b in joints)
        ball, floor = joints[bone], float(rig.rest_world[rig.index(bone)][2])
        steps = [(a, b + 1) for a, b in runs(motion.planted[:, s])]
        slid = [(float(np.linalg.norm(ball[a:b, :2] - ball[a, :2], axis=1).max()), a) for a, b in steps]
        off = [(float(np.abs(ball[a:b, 2] - floor).max()), a) for a, b in steps]
        feet[side] = {"steps": len(steps), "planted_share": round(float(motion.planted[:, s].mean()), 3),
                      "worst_slide_m": round(max(slid, default=(0.0, 0))[0], 4),
                      "worst_off_floor_m": round(max(off, default=(0.0, 0))[0], 4)}
        for code, found, limit, what in (("W_MOTION_FOOT_SLIDE", slid, SLIDE, "slides {:.1f} cm while it is planted"),
                                         ("W_MOTION_FOOT_FLOAT", off, FLOAT, "is {:.1f} cm off the floor while planted")):
            bad = [(v, a) for v, a in found if v > limit]
            if bad:
                v, a = max(bad)
                issues.append(_issue(code, f"the {side} foot {what.format(100 * v)}, worst in the step from "
                                     f"{at(a)} s ({len(bad)} of {len(steps)} steps)", "/clip", got=at(a)))
    # walking, one foot stands while the other moves: a body whose feet both move, near the floor, shuffles or slides
    toes = np.stack([joints[next(b for b in (f"{s}Toes", f"{s}Foot") if b in joints)][:, 2] for s in FEET], 1)
    low = (toes - toes.min(0)).min(1) < FLOAT
    both = [(a, b + 1) for a, b in runs(~motion.planted.any(1)) if (b + 1 - a) / fps > BOTH
            and speed[a:b + 1].mean() < WALKS and low[a:b + 1].all()]
    if both:
        a, b = max(both, key=lambda r: r[1] - r[0])
        issues.append(_issue("W_MOTION_BOTH_FEET", f"both feet move at once for {(b - a) / fps:.2f} s from {at(a)} s, with no foot "
                             f"to stand on ({len(both)} times in all)", "/clip", got=at(a)))
    spin = np.abs(np.diff(np.unwrap(np.radians(turned)))) * fps if len(turned) > 1 else np.zeros(1)
    spin, f = float(np.degrees(spin.max())), int(spin.argmax())
    if spin > SPIN:
        issues.append(_issue("W_MOTION_SPIN", f"the hips whirl round at {spin:.0f} degrees a second at {at(f)} s", "/clip", got=at(f)))
    raw = Clip(motion.bones, fps, np.zeros((len(hips), 3)), motion.quats[..., [1, 2, 3, 0]], motion.planted)
    jump = np.abs(despiked(raw).quats - raw.quats).max(-1) > 1e-6 if len(hips) > 2 else np.zeros((1, 1), bool)
    where = [{"time": at(f), "bones": [motion.bones[b] for b in np.flatnonzero(jump[f])]} for f in np.flatnonzero(jump.any(1))]
    if where:
        issues.append(_issue("W_MOTION_GLITCH", f"{len(where)} frames in which a joint jumps and jumps back, the first at "
                             f"{where[0]['time']} s ({', '.join(where[0]['bones'][:3])})", "/clip", got=where[0]["time"]))
    body = [k for k, b in enumerate(motion.bones) if b != "hips"]  # which way they face is in turned_left_deg
    ends = np.abs(np.sum(motion.quats[0, body] * motion.quats[-1, body], axis=-1)).clip(0, 1)
    return {"seconds": round(motion.length, 3), "fps": fps, "frames": len(hips),
            "ends_at_m": {"right": round(float(hips[-1, 0] - hips[0, 0]), 3), "forward": round(float(hips[-1, 1] - hips[0, 1]), 3)},
            "path_length_m": round(float(speed.sum() / fps), 3), "turned_left_deg": round(float(turned[-1] - turned[0]), 1),
            "fastest_turn_deg_s": round(spin, 1),
            "speed_m_s": {"start": round(float(speed[0]), 3), "top": round(float(speed.max()), 3), "end": round(float(speed[-1]), 3)},
            "hips_height_m": [round(float(hips[:, 2].min()), 3), round(float(hips[:, 2].max()), 3)],
            "first_to_last_pose_deg": round(math.degrees(2 * math.acos(float(ends.min()))), 1),
            "feet": feet, "glitches": where[:20]}, issues


def sheet(motion, rig, joints, columns: int):
    """``columns`` moments from the front (top row) and from the actor's right (second), and the path from above."""
    import numpy as np
    from PIL import Image, ImageDraw

    n, tall = len(joints["hips"]), max(float(joints["head"][:, 2].max()), 0.5) * 1.18
    cell, plan = (180, 260), 360
    px = cell[1] * 0.9 / tall
    img = Image.new("RGB", (cell[0] * columns, cell[1] * 2 + plan), (30, 32, 36))
    d = ImageDraw.Draw(img)
    ink = {"left": (92, 170, 255), "right": (255, 160, 80), "": (205, 208, 214)}
    side_of = lambda b: next((s for s in FEET if b.startswith(s)), "")  # noqa: E731
    bones = [(b, rig.names[p]) for b, p in zip(rig.names, rig.parents) if p >= 0]
    for c, f in enumerate(np.linspace(0, n - 1, columns).round().astype(int)):
        mid = joints["hips"][f]
        for row, (axis, sign, depth) in enumerate(((0, -1.0, 1), (1, 1.0, 0))):  # facing us; then facing right, seen from their right
            ox, floor = cell[0] * (c + 0.5), cell[1] * (row + 0.95)
            at = lambda p: (ox + sign * (p[axis] - mid[axis]) * px, floor - p[2] * px)  # noqa: E731, B023
            d.line([(cell[0] * c, floor), (cell[0] * (c + 1), floor)], fill=(80, 84, 92))
            for b, p in sorted(bones, key=lambda bp: joints[bp[0]][f][depth]):
                d.line([at(joints[p][f]), at(joints[b][f])], fill=ink[side_of(b)], width=2 if "Eye" in b or any(
                    k in b for k in ("Thumb", "Index", "Middle", "Ring", "Little")) else 7)
            hx, hy = at(joints["head"][f])
            d.ellipse([hx - 11, hy - 24, hx + 11, hy], fill=ink[""])
            for s, side in enumerate(FEET):
                if motion.planted[f, s]:
                    x, y = at(joints[next(b for b in (f"{side}Toes", f"{side}Foot") if b in joints)][f])
                    d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(90, 220, 120))
        d.text((cell[0] * c + 6, 4), f"{f / motion.fps:.2f} s", fill=(235, 235, 235))
    feet = [joints[next(b for b in (f"{s}Toes", f"{s}Foot") if b in joints)][:, :2] for s in FEET]
    every = np.concatenate([joints["hips"][:, :2], *feet])
    lo, span = every.min(0) - 0.2, float(np.ptp(every, axis=0).max()) + 0.4
    top, scale = cell[1] * 2, (plan - 30) / span
    above = lambda p: (20 + (p[0] - lo[0]) * scale, top + plan - 10 - (p[1] - lo[1]) * scale)  # noqa: E731
    d.text((6, top + 4), f"from above, starting at the white dot facing up; {span:.1f} m across; dots = planted feet",
           fill=(235, 235, 235))
    if n > 1:
        d.line([above(p) for p in joints["hips"][:, :2]], fill=ink[""], width=2)
    for s, side in enumerate(FEET):
        for f in np.flatnonzero(motion.planted[:, s]):
            x, y = above(feet[s][f])
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=ink[side])
    x, y = above(joints["hips"][0])
    d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255))
    return img


def check_motion(clip: str, avatar: str, out: str | None = None, columns: int = 10) -> dict:
    """Play a clip on an avatar and report on it, with a sheet of the figure."""
    from starforge import api
    from starforge.live.rig import load_rig
    from starforge.stage import motion as stage_motion
    vrm, err = _vrm(avatar)
    if err:
        return err
    try:
        path = stage_motion.clip_path(clip)
        if not clip.startswith("lib:"):
            path, err = api._studio_file(clip, "clip", pattern="*.npz")
            if err:
                return err
        motion = stage_motion.load_clip(path)
    except (OSError, KeyError, ValueError, StopIteration) as e:
        return api._fail("E_MOTION_UNREADABLE", f"{clip!r} does not load: {type(e).__name__}: {e}", path="/clip", got=clip)
    target = None
    if out is not None:
        target, err = api._studio_file(out, "out", must_exist=False)
        err = err or api._write_guard(target, "out", out)
        if err:
            return err
        if target.exists() or target.suffix.lower() != ".png":
            return api._fail("E_BAD_ARGUMENT", "out must be a new .png", path="/out", got=out)
    rig = load_rig(vrm)
    joints, turned = play(motion, rig)
    report, issues = measure(motion, rig, joints, turned)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        sheet(motion, rig, joints, max(2, min(int(columns), 20))).save(target)
        report["sheet"] = api._rel(target)
    return api._ok(clip=clip, avatar=avatar, **report, issues=issues)


_CLIP = {"type": "string", "description": "Project path of a clip (.npz or a motion cache folder), or lib:<id>."}
_AVATAR = {"type": "string", "description": "Avatar reference (presenter or presenter@variant), or a .vrm project path."}
TOOLS = {
    "make_motion": {
        "description": (
            "Write a motion clip to a new path under output/. From key poses: spec={'duration': 4, 'cues': [{'time': 0.5, "
            "'pose': 'arms_up', 'hold_sec': 1}]} with poses from list_assets kind='pose' (out = a new folder). From a "
            "recorded take: source=<file.bvh>, skeleton=<how it is built>, avatar=<whom to fit it to> (out = a new .npz). "
            "Then check_motion it, and play it with a /tracks/motion cue {'actor', 'at', 'clip': <path>, 'layer': "
            "'full'|'upper_body'|'head'} through patch_scene. A full clip starts where the actor stands and leaves them "
            "where it ends."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["out"], "properties": {
            "out": {"type": "string", "description": "New project path under a writable folder."},
            "spec": {"type": "object", "description": "Key poses: duration (s), cues[] of {time, pose, hold_sec?, "
                     "anticipation_sec?, settle_sec?, gaze_yaw?, gaze_pitch?}, idle?."},
            "source": {"type": "string", "description": "A .bvh file in the project."},
            "skeleton": {"type": "string", "enum": sorted(SKELETONS), "description": "The family of capture skeleton."},
            "avatar": _AVATAR}},
        "annotations": {"title": "Make a motion clip", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "check_motion": {
        "description": (
            "Play a clip on an avatar without rendering and report: where it goes, turns and how fast, steps, foot slide, "
            "feet off the floor, both feet moving at once, hips that whirl round, glitch frames, how far the last pose is from the first. "
            "Warnings carry the time to look at. With out=<new .png> it also draws the figure at evenly spaced moments from the front and from its right side "
            "(blue = left limbs, orange = right, green = planted foot) and its path from above: LOOK at that sheet, the "
            "numbers do not say whether it looks natural. A few seconds."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["clip", "avatar"], "properties": {
            "clip": _CLIP, "avatar": _AVATAR,
            "out": {"type": "string", "description": "New .png under a writable folder."},
            "columns": {"type": "integer", "minimum": 2, "maximum": 20, "default": 10, "description": "Moments drawn."}}},
        "annotations": {"title": "Check a motion clip", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False}},
}
