"""Lighting pass of a stage render: one planned rig, timed moods, and the light and pictures of the screens."""
from __future__ import annotations

import json
from pathlib import Path
from starforge.project import ROOT  # noqa: E402

from .render_job import _warn, Stage
from .keyframes import _constant_keys


def pass_lighting(st: Stage) -> None:
    """6. LIGHTING LAST: one rig for characters and set, planned from the animated heads (mean/extent over
    the program), the set (backdrop, screens, practicals) and the camera track; moods keyed per frame."""
    from starforge.stage import bpy_lighting, light_rig
    subjects = []
    for a in st.actors:
        rest = st.rest_joint[a.id]
        eye = st.measure[a.id]["eye"]
        track = [[eye[i] + s[a.id]["head"][i] - rest["head"][i] for i in range(3)] for s in st.samples]
        mark = st.anchors["marks"][st.mark_of[a.id]]
        subjects.append({"id": a.id, "head_track": track, "facing_deg": float(mark.get("facing_deg", 0.0))})
        alb = (getattr(st, "face_albedo", {}) or {}).get(a.id)
        if alb:
            subjects[-1]["face_albedo"] = alb
        alb_hi = (getattr(st, "face_albedo_hi", {}) or {}).get(a.id)
        if alb_hi:
            subjects[-1]["face_albedo_hi"] = alb_hi
    cam_main = st.anchors.get("look_targets", {}).get("camera_main") or [0.0, 7.0, 1.7]
    step = max(1, st.fps // 4)
    cam_track = [{"position": [round(v, 4) for v in e["spec"]["position"]], "subjects": list(e["subjects"])}
                 for e in st.track[::step]]
    set_lights = light_rig.set_lights_for(st.set_spec)
    props = [{"id": pid, "center": p["center"], "size": p.get("size")} for pid, p in (st.props or {}).items()
             if isinstance(p, dict) and "center" in p and pid != "dial"]
    st.light_plan = light_rig.plan_lights(st.preset, subjects=subjects, camera=cam_main, set_lights=set_lights,
                                          camera_track=cam_track, props=props)
    st.light_plan["render"]["light_linking"] = []          # one rig lights characters and set
    st.mood_qa = []
    if st.moods:
        base_levels = st.light_plan.get("set_levels") or {}
        for f in st.frames:
            plan = light_rig.mood_at(st.light_plan, st.moods, f / st.fps)
            plan["render"]["light_linking"] = []
            bpy_lighting.apply_lights(st.scene, plan, root=ROOT, frame=f)
            _key_set_emission(st, plan.get("set_levels") or {}, base_levels, f)
        # QA: every cue must move the set/background by a visible amount (a cue that only recolours the key
        # does not read on a close-up whose background is an emissive LED wall)
        for cue in st.moods:
            t_full = float(cue["time"]) + float(cue.get("blend_s", 0.35)) + 1e-3
            before = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] < cue["time"]],
                                       max(0.0, float(cue["time"]) - 1e-3))
            after = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] <= cue["time"]], t_full)
            mc = light_rig.mood_contrast(before, after)
            ok = abs(mc["set_stops"]) >= 1.0 or abs(mc["fill_vs_key_stops"] or 0.0) >= 0.75
            st.mood_qa.append({"time": cue["time"], "preset": cue["preset"], **mc, "pass": ok})
            if not ok:
                _warn(st, "W_STAGE_LIGHT_QA", "/lighting/moods", f"Mood cue {cue['preset']!r} at {cue['time']}s barely "
                      "changes the set or the face contrast; it will not read on screen.", got=mc)
    else:
        bpy_lighting.apply_lights(st.scene, st.light_plan, root=ROOT)
    _key_screen_feeds(st)
    st.render_settings = bpy_lighting.apply_render_settings(st.scene, st.light_plan["render"], st.quality)
    _key_camera_shading(st)
    (st.out / "light_plan.json").write_text(json.dumps({k: v for k, v in st.light_plan.items()
                                                         if k != "preset_params"}, indent=1), encoding="utf-8")


def _key_camera_shading(st: Stage) -> None:
    """Camera shading: a shot type's ``exposure_stops`` (shot grammar; e.g. the establishing wide, mostly
    dark set and floor with small faces, is opened up like a vision engineer opens that camera's iris) on
    top of the plan's (or mood's) exposure, keyed per baked frame with constant interpolation. Light-QA
    frames that are not program frames keep the plan exposure (the QA has its own cameras)."""
    from starforge.stage import framing, light_rig
    shots = framing.load_grammar().get("shots") or {}
    qa = set((getattr(st, "qa_frames", None) or {}).values()) - set(st.frames)
    offs = {}
    for f in st.baked:
        e = st.track[min(f, len(st.track) - 1)]
        offs[f] = 0.0 if f in qa else float((shots.get(e["shot"]) or {}).get("exposure_stops", 0.0) or 0.0)
    st.camera_shading = {f: o for f, o in offs.items() if o and f in st.frames}
    if not any(offs.values()):
        return
    vs = st.scene.view_settings
    base0 = float(st.light_plan["render"].get("exposure", vs.exposure))
    for f in st.baked:
        base = base0
        if st.moods:
            base = float(light_rig.mood_at(st.light_plan, st.moods, f / st.fps)["render"].get("exposure", base0))
        vs.exposure = base + offs[f]
        vs.keyframe_insert("exposure", frame=f)
    _constant_keys(st.scene, lambda dp: dp.endswith("view_settings.exposure"))
    vs.exposure = base0


def _key_set_emission(st: Stage, levels: dict, base: dict, frame: int) -> None:
    """Moods dim (or lift) the set's own emitters with the rig: screens/LED walls by the preset's
    ``screens`` level, every other emissive fixture by its ``practical`` level (relative to the base)."""
    for e in getattr(st, "set_emission", []):
        k = e["kind"]
        ratio = float(levels.get(k, 1.0)) / max(float(base.get(k, 1.0)), 1e-6)
        sock = e["mat"].node_tree.nodes[e["node"]].inputs["Emission Strength"]
        sock.default_value = e["base"] * ratio
        sock.keyframe_insert("default_value", frame=frame)


def _feed_image(st: Stage, path: Path):
    """A replay frame as a bpy image (cached; the cache keeps the last few frames only)."""
    import bpy
    cache = st.__dict__.setdefault("feed_images", {})
    key = str(path)
    if key not in cache:
        while len(cache) >= 8:
            img = cache.pop(next(iter(cache)))
            if img.users == 0:
                bpy.data.images.remove(img)
        cache[key] = bpy.data.images.load(key, check_existing=True)
    return cache[key]


def _feed_mean(st: Stage, feed: dict, k: int) -> list:
    """Mean linear RGB of replay frame ``k`` (an sRGB PNG: Blender's byte pixels are display values)."""
    import numpy as np
    from starforge.stage import replay_feed
    means = st.__dict__.setdefault("feed_means", {})
    key = (feed["entry"], k)
    if key not in means:
        img = _feed_image(st, replay_feed.frame_path(feed, k))
        w, h = img.size
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        means[key] = replay_feed.mean_linear_rgb(px.reshape(h, w, img.channels))
    return means[key]


def _key_screen_feeds(st: Stage) -> None:
    """Replay frame feeds (``overlays.replay`` bundles) light the stage. Per baked frame: the screen's emission
    strength (footage needs more than the set's dark brand loop to read on camera) and the rig's bounce light
    for that screen (colour and energy from the frame's mean colour, smoothed over neighbouring frames), keyed
    with constant interpolation; outside a replay window both return to the plan. Moods scale both like the
    rest of the set (the preset's screens level)."""
    from starforge.stage import light_rig, replay_feed
    st.feed_trace = {}
    feeds = getattr(st, "feeds", None) or []
    if not feeds:
        return
    coll = st.scene.collection.children.get("Stage lights")
    lights = {o.get("sf_light"): o for o in (coll.objects if coll else []) if o.type == "LIGHT"}
    base_levels = st.light_plan.get("set_levels") or {}
    radius = int(replay_feed.REPLAY_LOOK["smooth_frames"])
    for screen in sorted({f["screen"] for f in feeds}):
        mat = st.screen_materials.get(screen)
        em = next((e for e in getattr(st, "set_emission", []) if mat is not None and e["mat"] == mat), None)
        light = lights.get(f"bounce.{screen}")
        if em is None:
            _warn(st, "W_BACKEND_UNSUPPORTED", "/overlays/replay", f"Screen {screen!r} has no emissive screen "
                  "material; the replay cannot play on it.", got=screen)
            continue
        if light is None:
            _warn(st, "W_STAGE_LIGHT_QA", "/overlays/replay", f"The light plan has no bounce light for screen "
                  f"{screen!r} (preset bounce level 0); the replay does not light the presenters.", got=screen)
        sock = em["mat"].node_tree.nodes[em["node"]].inputs["Emission Strength"]
        for f in st.baked:
            t = f / st.fps
            plan = light_rig.mood_at(st.light_plan, st.moods, t) if st.moods else st.light_plan
            levels = plan.get("set_levels") or {}
            ratio = float(levels.get("screens", 1.0)) / max(float(base_levels.get("screens", 1.0)), 1e-6)
            hit = replay_feed.active_frame(feeds, screen, t)
            strength = replay_feed.screen_emission(hit[0], em["base"]) if hit else em["base"]
            sock.default_value = strength * ratio
            sock.keyframe_insert("default_value", frame=f)
            rec = {"screen": screen, "emission": round(strength * ratio, 4)}
            if hit:
                feed, k = hit
                means = {j: _feed_mean(st, feed, j) for j in range(max(0, k - radius),
                                                                   min(feed["frame_count"], k + radius + 1))}
                fl = replay_feed.feed_light(replay_feed.smooth_means(means, k, radius), feed)
                rec.update(entry=feed["entry"], bundle_frame=k, file=replay_feed.frame_path(feed, k).name,
                           bounce_gain=fl["gain"], bounce_color=fl["color"], luma=fl["luma"])
            spec = next((L for L in plan["lights"] if L["name"] == f"bounce.{screen}"), None)
            if light is not None and spec is not None:
                light.data.energy = float(spec["energy_w"]) * (rec["bounce_gain"] if hit else 1.0)
                light.data.color = rec["bounce_color"] if hit else list(spec["color"])
                light.data.keyframe_insert("energy", frame=f)
                light.data.keyframe_insert("color", frame=f)
                rec["bounce_w"] = round(float(light.data.energy), 3)
            st.feed_trace.setdefault(f, []).append(rec)
        _constant_keys(em["mat"].node_tree, lambda dp, n=em["node"]: n in dp and dp.endswith("default_value"))
        if light is not None:
            _constant_keys(light.data, lambda dp: dp in ("energy", "color"))


def _apply_screens(st: Stage, t: float) -> None:
    import bpy
    from starforge.stage import replay_feed
    from starforge.stage.bpy_materials import set_screen_image
    names = {f["screen"] for f in getattr(st, "feeds", None) or []}
    if st.primary_screen:
        names.add(st.primary_screen)
    for name in sorted(names):
        if name in st.screen_materials:
            _apply_screen(st, name, t, bpy, replay_feed, set_screen_image)


def _apply_screen(st: Stage, name: str, t: float, bpy, replay_feed, set_screen_image) -> None:
    """One screen at time ``t``: a replay frame feed, else (primary screen) an image cutaway, else the set
    default."""
    mat = st.screen_materials[name]
    hit = replay_feed.active_frame(getattr(st, "feeds", None) or [], name, t)
    if hit is not None:
        set_screen_image(mat, _feed_image(st, replay_feed.frame_path(*hit)), fit="cover")
        return
    media = next((m for m in st.media if m["time"] <= t < m["until"]), None) if name == st.primary_screen else None
    if media is not None:
        img = bpy.data.images.load(str(ROOT / media["path"]), check_existing=True)
        set_screen_image(mat, img, fit="cover")
        return
    img, mix, scale, loc = st.screen_default[name]
    nodes = mat.node_tree.nodes
    if nodes.get("ScreenImage") is not None:
        nodes["ScreenImage"].image = img
        nodes["ScreenImageMix"].outputs[0].default_value = mix
        if scale is not None:
            nodes["ScreenMapping"].inputs["Scale"].default_value = scale
            nodes["ScreenMapping"].inputs["Location"].default_value = loc
