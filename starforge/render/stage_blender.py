"""Starforge Stage v2 Blender backend (``starforge/stage/CONTRACT.md``).

Run like the legacy studio renderer, with the same CLI and output contract::

    blender --factory-startup --background --disable-autoexec --python starforge/render/stage_blender.py --
            --render-doc <doc> --profile preview|final (--stills t1,t2 | --frames A-B) [--strict] --out <new dir>
            [--set <project-relative set json>] [--light-qa] [--seed N]

Outputs in ``--out`` (a new project-relative directory under ``output/``): ``frames/<global frame>.png``,
``report.json`` and ``render_manifest.json`` (``starforge.render_result/1``), ``cameras.json``,
``expression_trace.json`` and ``performance_trace.json`` (plus ``qa/`` with ``--light-qa``, and
``face_probe.json``: camera and head boxes of the unrendered frames of a lower third / title card that is on
screen in a rendered frame, so face-safe placement sees its whole time on screen). On failure both
manifests carry ``ok: false`` and Issue-shaped ``errors``, exactly like the legacy renderer.

The scene is assembled in production pass order (CONTRACT.md "Pass order"), each a named function whose
wall time lands in ``report.json`` ``passes``:

1. :func:`pass_environment`   set geometry, materials, emissive practicals, props (no light objects)
2. :func:`pass_layout`        actors on their marks, height-normalized, measured; look targets
3. :func:`pass_actor_lookdev` unlit/emission VRM materials -> lit shading; actors cast/receive shadows
4. :func:`pass_animation`     controller + visemes per frame, baked to keys; animated landmarks sampled
5. :func:`pass_camera`        camera track framed on the *animated* landmarks, baked to keys
6. :func:`pass_lighting`      one rig (no light linking) planned from the animated heads, the set and the
                              camera track; timed moods keyed per frame
7. :func:`pass_render`        render settings, colour management, compositor glare, frames + traces

Everything above ``main()`` is pure (stdlib) so argument parsing and set/show resolution are testable
without Blender; ``bpy`` is imported only inside the passes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Blender runs this file by path
from starforge.project import ROOT  # noqa: E402

from starforge.stage.render_job import (  # noqa: E402, F401
    _spec_with_props, _timed, _warn, assign_marks, DEFAULT_OUT_ROOT, failure_manifest, frame_list, mood_cues,
    preflight, preflight_doc, prop_position, read_wav, replay_feeds, resolve_out, resolve_set, RESULT_SCHEMA,
    screen_media, show_config, show_of, SOURCE, Stage, StageInputError)
from starforge.stage.keyframes import _add_keys, _key_channels  # noqa: E402
from starforge.stage.pass_layout import (  # noqa: E402, F401
    _collar_clearance, cast_landmarks, face_albedo, level_lifts, pass_layout, set_top, wide_overrides)
from starforge.stage.pass_camera import (  # noqa: E402, F401
    _actor_mark, _hand_point, glance_hints, occluder_box, pass_camera, union_box)
from starforge.stage.pass_props import _animate_props, _hand_props  # noqa: E402
from starforge.stage.pass_lighting import _apply_screens, pass_lighting  # noqa: E402, F401
from starforge.stage.light_qa import (  # noqa: E402, F401
    _silhouette_key_fill, LIGHT_QA_THRESHOLDS, light_response_qa, mood_render_qa)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stage_blender", description=__doc__.split("\n\n")[0])
    ap.add_argument("--render-doc", required=True, help="Project-relative starforge.render/1 document")
    ap.add_argument("--profile", choices=["preview", "final"], default="preview")
    ap.add_argument("--stills", help="Comma-separated program timestamps in seconds")
    ap.add_argument("--frames", help="Inclusive global frame range A-B")
    ap.add_argument("--strict", action="store_true", help="Refuse unimplemented gestures/shots/events")
    ap.add_argument("--out", help="New project-relative output directory under output/")
    ap.add_argument("--fps", type=int, default=24, help="Fallback only: the render doc's fps wins")
    ap.add_argument("--set", dest="set_path", help="Project-relative stage set JSON (overrides the doc/show)")
    ap.add_argument("--light-qa", action="store_true",
                    help="With --profile preview: render one actor with stage lights on/off (report qa.light_response)")
    ap.add_argument("--seed", type=int, default=None, help="Performance seed (default: doc seed or 0)")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the arguments after ``--`` (Blender passes its own before it)."""
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    elif argv and argv[0].endswith(".py"):
        argv = argv[1:]
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.stills and args.frames:
        ap.error("Use --frames or --stills, not both")
    if args.fps not in (24, 30):
        ap.error("Use 24 or 30 fps")
    return args


# ============================================================================================ Blender passes
def load_inputs(st: Stage) -> None:
    """Read the doc, resolve cast, set and frames; run the stage preflight (no bpy objects yet)."""
    from starforge.stage.inputs import StudioInputError, load_cast, project_path
    from starforge.lipsync.playback import load_visemes
    from starforge.stage import light_rig, set_spec
    args = st.args
    doc_path = project_path(ROOT, args.render_doc, "/render_doc")
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    if doc.get("schema") != "starforge.render/1":
        raise StudioInputError("E_UNKNOWN_SCHEMA", "/schema", "Expected starforge.render/1")
    st.doc, st.doc_path = doc, doc_path
    st.fps = int(doc.get("fps", args.fps))
    st.resolution = (int(doc.get("width", 640)), int(doc.get("height", 360)))
    st.duration = float(doc.get("duration") or 0)
    if st.fps not in (24, 30) or any(v <= 0 for v in st.resolution):
        raise StudioInputError("E_BAD_ARGUMENT", "/fps", "Invalid frame rate or dimensions")
    if not math.isfinite(st.duration) or st.duration <= 0:
        raise StudioInputError("E_BAD_ARGUMENT", "/duration", "Duration must be finite and positive")
    st.nframes = max(1, int(round(st.duration * st.fps)))
    st.frames = frame_list(args, st.fps, st.nframes)
    st.quality = args.profile
    st.show = show_of(doc, doc_path)
    set_path, st.set_source = resolve_set(args.set_path, doc, st.show, warnings=st.warnings)
    st.set_spec, st.props = _spec_with_props(set_path, doc)
    st.set_path = set_path
    st.anchors = set_spec.set_anchors(st.set_spec)
    cast_entries = (doc.get("stage") or {}).get("cast")
    if not cast_entries:
        raise StudioInputError("E_BAD_ARGUMENT", "/stage/cast", "The render doc has no stage.cast.")
    st.cast = load_cast(ROOT, cast_entries, {m: list(v["position"]) for m, v in (st.anchors.get("marks") or {}).items()})
    for ci, spec in enumerate(st.cast):
        for message in spec["metadata"]["warnings"]:
            _warn(st, "W_VRM_VALIDATION", f"/stage/cast/{ci}/vrm", message)
    st.actor_ids = [c["id"].lower() for c in st.cast]
    lighting = doc.get("lighting") or {}
    st.preset = lighting.get("preset") or st.set_spec.get("lighting_preset") or "broadcast_neutral"
    st.moods = mood_cues(lighting)
    issues = preflight(doc, set(st.actor_ids), strict=args.strict, props=set(st.props),
                       screens=set(st.anchors.get("screens") or {}) | ({"photo"} if st.anchors.get("screens") else set()),
                       preset_names=set(light_rig.list_presets()))
    st.warnings.extend(i for i in issues if i["severity"] != "error")
    errors = [i for i in issues if i["severity"] == "error"]
    if errors:
        raise StageInputError("E_BAD_ARGUMENT", "", "Renderer preflight failed", issues=errors)
    # dialogue audio (RMS fallback) and visemes, like the legacy renderer
    st.lines = []
    for i, line in enumerate(doc.get("lines") or []):
        if not math.isfinite(line["start"]) or line["start"] < 0 or not 0 < line["duration"] <= 600:
            raise StudioInputError("E_BAD_ARGUMENT", f"/lines/{i}", "Invalid line timing")
        ln = dict(line)
        ap = line.get("audio", line.get("audio_path"))
        if ap:
            path = project_path(ROOT, ap, f"/lines/{i}/audio_path")
            ln["_audio"], ln["_sr"] = read_wav(path)
            if line.get("visemes"):
                ln["_visemes"] = load_visemes(ROOT, line["visemes"], audio_path=path, text=line.get("text", ""),
                                              line_id=line.get("id"), pointer=f"/lines/{i}/visemes",
                                              warnings=st.warnings)
        st.lines.append(ln)
    st.media = screen_media(doc)
    st.feeds, feed_issues = replay_feeds(doc, set(st.anchors.get("screens") or {}))
    st.warnings.extend(i for i in feed_issues if i["severity"] != "error")
    feed_errors = [i for i in feed_issues if i["severity"] == "error"]
    if feed_errors:
        raise StageInputError(feed_errors[0]["code"], feed_errors[0]["path"], "Replay overlay preflight failed",
                              issues=feed_errors)
    if st.feeds:
        from starforge.stage import replay_feed
        shown = replay_feed.shown_frames(st.feeds, [(f["screen"], fr / st.fps) for fr in st.frames
                                                    for f in st.feeds])
        for f in st.feeds:
            for w in replay_feed.verify_frames(f, shown.get(f["entry"], ())):
                _warn(st, w["code"], w["path"], w["message"], got=w.get("got"))


def expression_fallback(weights: dict, groups, rules: dict) -> dict:
    """Map controller expressions onto what an avatar actually has: the expression itself, else its
    ``fallbacks`` (e.g. joy -> fun -> happy), else - for a positive mood - a light smile-shaped viseme
    (``smile_fallback``, which speech visemes override)."""
    have = {str(g).lower(): g for g in groups or ()}
    ex = rules.get("expressions") or {}
    fb = ex.get("fallbacks") or {}
    smile = ex.get("smile_fallback") or {}
    out: dict = {}
    for k, v in (weights or {}).items():
        if str(k).lower() in have:
            name = have[str(k).lower()]
            out[name] = max(out.get(name, 0.0), float(v))
            continue
        alt = next((have[a.lower()] for a in fb.get(k, []) if a.lower() in have), None)
        if alt is not None:
            out[alt] = max(out.get(alt, 0.0), float(v))
        elif k in (smile.get("moods") or []) and str(smile.get("viseme", "")).lower() in have:
            vis = have[str(smile["viseme"]).lower()]
            out[vis] = max(out.get(vis, 0.0), float(v) * float(smile.get("weight", 0.3)) / max(
                float(ex.get("weight", 0.55)), 1e-6))
    return out


def pass_environment(st: Stage) -> None:
    """1. Set geometry, procedural materials, emissive practicals and props. No light objects."""
    import bpy
    from starforge.stage import bpy_set
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Starforge stage"
    st.scene = scene
    built = bpy_set.build_set(scene, st.set_spec, ROOT, quality=st.quality)
    st.built = built
    for w in built.get("warnings") or []:
        _warn(st, "W_STAGE_SET_BUILD", "/stage/set", str(w))
    st.screen_materials = built.get("screen_materials") or {}
    st.primary_screen = next((n for n, s in st.anchors["screens"].items() if s.get("primary")),
                             next(iter(st.anchors["screens"]), None))
    # animatable desk props (fan rotor, dial pointer) and the set's emissive materials (dimmed by moods)
    objs = list((built.get("collection").all_objects if built.get("collection") is not None else []))
    st.rotor = next((o for o in objs if o.get("stage_rotor") and o.name.startswith("prop_fan.")), None)
    st.dial_pointer = next((o for o in objs if o.get("stage_dial_angles") and o.name.startswith("prop_fan_dial.")),
                           None)
    screen_mats = set(st.screen_materials.values())
    st.set_emission = []
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if mat is None or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            for n in mat.node_tree.nodes:
                if n.bl_idname == "ShaderNodeBsdfPrincipled" and n.inputs["Emission Strength"].default_value > 0:
                    st.set_emission.append({"mat": mat, "node": n.name,
                                            "kind": "screens" if mat in screen_mats else "practicals",
                                            "base": float(n.inputs["Emission Strength"].default_value)})
    st.screen_default = {}
    for name, mat in st.screen_materials.items():
        nodes = mat.node_tree.nodes
        tex, use = nodes.get("ScreenImage"), nodes.get("ScreenImageMix")
        mapping = nodes.get("ScreenMapping")
        st.screen_default[name] = (tex.image if tex else None, use.outputs[0].default_value if use else 0.0,
                                   tuple(mapping.inputs["Scale"].default_value) if mapping else None,
                                   tuple(mapping.inputs["Location"].default_value) if mapping else None)


def _posed_landmarks(st: Stage, a) -> dict:
    """World eye/head_top/chin of the posed head (rest landmarks carried by the head bone's posed delta,
    so a turned or tilted head moves its face points, not only its joint)."""
    pb = a.rig.pose.bones[a.bones["head"]]
    delta = (a.rig.matrix_world @ pb.matrix) @ st.head_rest[a.id].inverted()
    m = st.measure[a.id]
    from mathutils import Vector
    return {k: list(delta @ Vector(m[k])) for k in ("eye", "head_top", "chin")}


def pass_actor_lookdev(st: Stage) -> None:
    """3. Lit actor shading (unlit/emission VRM materials -> toon/Principled), shadows on."""
    from starforge.stage import bpy_lighting, light_rig
    shading = light_rig.get_preset(st.preset)["render"].get("avatar_shading") or {}
    st.lookdev = {"mode": shading.get("mode", "soft_toon"), "materials": 0}
    for a in st.actors:
        changed = bpy_lighting.prepare_avatar_materials(a.meshes, shading)
        st.lookdev["materials"] += len(changed)
        for m in a.meshes:
            if hasattr(m, "visible_shadow"):
                m.visible_shadow = True          # actors cast shadows onto desk/floor/set
            for slot in m.material_slots:
                mat = slot.material
                if mat is not None and hasattr(mat, "use_transparent_shadow"):
                    mat.use_transparent_shadow = True


def _viseme_weights(st: Stage, actor_id: str, t: float):
    import numpy as np
    from starforge.lipsync.playback import sample_visemes
    own = next((ln for ln in st.lines if str(ln["speaker"]).lower() == actor_id
                and ln["start"] <= t < ln["start"] + ln["duration"]), None)
    if own is None:
        return {}, "idle", None
    if "_visemes" in own:
        return sample_visemes(own["_visemes"], t, own["start"]), "visemes", own
    if "_audio" in own:
        sr = own["_sr"]
        pos = int((t - own["start"]) * sr)
        samples = own["_audio"][pos:pos + int(.04 * sr)]
        mouth = min(.9, float(np.sqrt(np.mean(samples ** 2))) * 8) if len(samples) else 0.0
        return {"a": mouth * .4, "o": mouth * .6}, "rms", own
    return {}, "idle", own


def pass_animation(st: Stage) -> None:
    """4. Controller + visemes per frame, baked into keys; animated head/hip landmarks sampled over the
    whole program (deterministic for any frame chunk)."""
    import bpy
    from starforge.stage.controller import PerformanceController
    scene = st.scene
    actors = []
    for a in st.actors:
        mark = _actor_mark(st, a.id)
        ent = {"id": a.id, "mark": mark, "skeleton": st.skeleton[a.id],
               "measure": {k: v for k, v in st.measure[a.id].items() if isinstance(v, list)}}
        if a.id in st.desk_of:              # the desk this presenter stands at, measured along their facing
            ent["desk"] = {"top_z": st.desk_of[a.id]["top_z"], "near_dist": st.desk_of[a.id]["near_dist"]}
        elif st.desk:
            ent["desk"] = st.desk
        actors.append(ent)
    seed = st.args.seed if st.args.seed is not None else int(st.doc.get("seed", 0) or 0)
    st.glance_hints = glance_hints(st)
    ctrl = PerformanceController(actors, st.doc, targets=st.targets, seed=seed, glance_hints=st.glance_hints)
    st.ctrl = ctrl
    for w in ctrl.warnings:
        if w not in st.warnings:
            st.warnings.append({**w, "auto_fixable": False})
    # expression support (legacy warning shape): an avatar without the mapped expression uses its fallbacks
    # (e.g. joy -> fun) or a smile-shaped viseme; only when nothing fits is it unsupported
    st.expression_fallbacks = {}
    for i, ln in enumerate(st.lines):
        mood = str(ln.get("expression") or "neutral").lower()
        mapped = ctrl.rules["expressions"]["map"].get(mood, mood)
        actor = next((a for a in st.actors if a.id == str(ln["speaker"]).lower()), None)
        if mapped and actor is not None and mapped not in actor.groups:
            got = expression_fallback({mapped: 1.0}, actor.groups, ctrl.rules)
            if got:
                st.expression_fallbacks.setdefault(actor.id, {})[mapped] = sorted(got)
            else:
                _warn(st, "W_BACKEND_UNSUPPORTED", f"/lines/{i}/expression", "Avatar does not implement requested "
                      "expression.", got={"actor": actor.id, "expression": mood})

    def posed(pose):
        """Controller pose with expressions mapped onto what each avatar has."""
        for a in st.actors:
            p = pose[a.id]
            if p.get("expressions"):
                p["expressions"] = expression_fallback(p["expressions"], a.groups, ctrl.rules)
        return pose

    # -- animated landmarks: sample the performance on a fixed program grid
    step = max(0.5, st.duration / 240.0)
    n = int(math.floor(st.duration / step)) + 1
    st.samples = []
    for k in range(n):
        t = min(st.duration, k * step)
        pose = ctrl.evaluate(t)
        for a in st.actors:
            a.apply(pose[a.id])
        bpy.context.view_layer.update()
        rec = {"t": t}
        for a in st.actors:
            rec[a.id] = {h: list(a.world_bone_head(h)) for h in ("head", "hips") if h in a.bones}
            rec[a.id]["yaw_deg"] = float((pose[a.id].get("root") or {}).get("yaw_deg", 0.0))
            rec[a.id]["head_dir"] = [float(v) for v in ctrl.head_direction(a.id, pose[a.id])]
            rec[a.id]["posed"] = _posed_landmarks(st, a)
            rec[a.id]["arms"] = [list(a.world_bone_head(b)) for b in ("leftLowerArm", "rightLowerArm", "leftHand",
                                                                      "rightHand") if b in a.bones]
            rec[a.id]["hands"] = _hand_point(a)
        st.samples.append(rec)

    # -- light-response QA frames: per actor, the sampled moment the face points most toward the lens
    st.qa_frames = {}
    if getattr(st.args, "light_qa", False) and st.quality == "preview":
        cam = st.targets.get("camera") or [0.0, 7.0, 1.7]
        for a in st.actors:
            def facing_score(rec, aid=a.id):
                e = [st.measure[aid]["eye"][i] + rec[aid]["head"][i] - st.rest_joint[aid]["head"][i] for i in range(3)]
                d = [cam[0] - e[0], cam[1] - e[1]]
                n = math.hypot(*d) or 1.0
                hd = rec[aid]["head_dir"]
                hn = math.hypot(hd[0], hd[1]) or 1.0
                return (hd[0] * d[0] + hd[1] * d[1]) / (n * hn)
            best = max(st.samples, key=facing_score)
            f = int(round(best["t"] * st.fps))
            if ctrl.blink_weight(a.id, f / st.fps) > 0.05:      # eyes open for the measurement
                f = next((g for g in (f + 3, f - 3, f + 6, f - 6) if 0 <= g < st.nframes
                          and ctrl.blink_weight(a.id, g / st.fps) <= 0.05), f)
            st.qa_frames[a.id] = f

    # -- bake the frames we render (plus neighbours for motion blur in final)
    mb = st.quality == "final"
    need = set(st.frames) | set(st.qa_frames.values())
    if mb:
        need |= {f + d for f in st.frames for d in (-1, 1) if f + d >= 0}
    st.baked = sorted(need)
    st.expr_by_frame, st.perf_by_frame, st.pose_by_frame = {}, {}, {}
    st.head_pitch, st.head_roll, st.collar_clear = {}, {}, {}
    channels = {a.id: _key_channels(a) for a in st.actors}
    keyed = {a.id: [] for a in st.actors}
    for f in st.baked:
        t = f / st.fps
        pose = posed(ctrl.evaluate(t))
        if f in st.frames:
            st.head_pitch[f] = {a.id: round(ctrl.head_pitch_deg(a.id, pose[a.id]), 2) for a in st.actors}
            st.head_roll[f] = {a.id: round(ctrl.head_roll_deg(a.id, pose[a.id]), 2) for a in st.actors}
        for a in st.actors:
            p = pose[a.id]
            a.apply(p)
            vis, source, own = _viseme_weights(st, a.id, t)
            eff = a.set_expressions(vis)
            keyed[a.id].append([tuple(v) if hasattr(v, "__len__") else (v,)
                                for v in (getattr(o, path) for o, path in channels[a.id])])
            if f == st.baked[0]:
                for o, path in channels[a.id]:
                    o.keyframe_insert(path, frame=f)
            if f in st.frames:   # one trace entry per actor per frame, like the legacy renderer
                st.expr_by_frame.setdefault(f, []).append(
                    dict(frame=f, time=t, actor=a.id, line=own.get("id") if own else None, source=source,
                         weights={k: round(float(v), 5) for k, v in eff.items()}))
        if f in st.frames:
            # chin-to-collar clearance on the posed, deformed meshes (QA)
            bpy.context.view_layer.update()
            st.collar_clear[f] = {}
            for a in st.actors:
                c = _collar_clearance(st, a, _posed_landmarks(st, a)["chin"])
                if c is not None:
                    st.collar_clear[f][a.id] = round(c, 4)
        if f in st.frames:
            desc = ctrl.describe(t)
            for a in st.actors:
                p = pose[a.id]
                desc[a.id].update(root=p.get("root"), eyes=p.get("eyes"), blink=round(float(p.get("blink", 0.0)), 4),
                                  mark=st.mark_of.get(a.id))
            st.perf_by_frame[f] = {"frame": f, "time": t, "actors": desc}
    for a in st.actors:
        _add_keys(channels[a.id], st.baked, keyed[a.id])
    _animate_props(st)
    _hand_props(st)
    scene.frame_start = min(st.baked)
    scene.frame_end = max(st.baked)


def pass_render(st: Stage) -> None:
    """7. Render frames (settings, colour management and compositor glare were applied with the plan)."""
    import bpy
    scene = st.scene
    scene.render.resolution_x, scene.render.resolution_y = st.resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = st.fps
    scene.render.image_settings.file_format = "PNG"
    # an opaque film's alpha is 255 everywhere: writing it only costs time and disk
    scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
    scene.camera = st.camera
    st.camera_trace, st.expression_trace, st.perf_trace = [], [], []
    for f in st.frames:
        scene.frame_set(f)
        _apply_screens(st, f / st.fps)
        entry = st.track[min(f, len(st.track) - 1)]
        scene.render.filepath = str(st.out / "frames" / f"{f:05}.png")
        bpy.ops.render.render(write_still=True)
        st.camera_trace.append(_camera_record(st, f, entry))
        st.camera_trace[-1]["subjects_2d"] = _frame_subjects_2d(st, st.camera_trace[-1])
        st.expression_trace.extend(st.expr_by_frame.get(f, []))
        st.perf_trace.append(st.perf_by_frame.get(f, {"frame": f, "time": f / st.fps}))
        print(f"SF_STAGE_FRAME {f}", flush=True)
    st.face_probe = face_probe(st)


def _camera_record(st: Stage, f: int, entry: dict) -> dict:
    """One ``cameras.json`` entry: the scene camera as it stands now, for frame ``f`` (track ``entry``)."""
    import bpy
    scene = st.scene
    cam = scene.camera
    return dict(
        frame=f, time=f / st.fps, camera_id=entry["camera_id"], shot=entry["shot"], subjects=entry["subjects"],
        cut=bool(entry["cut"]), matrix_world=[float(v) for row in cam.matrix_world for v in row],
        lens_mm=cam.data.lens, sensor_mm=cam.data.sensor_height if cam.data.sensor_fit == "VERTICAL"
        else cam.data.sensor_width, sensor_fit=cam.data.sensor_fit, sensor_width=cam.data.sensor_width,
        sensor_height=cam.data.sensor_height,
        projection_matrix=[float(v) for row in cam.calc_matrix_camera(
            bpy.context.evaluated_depsgraph_get(), x=st.resolution[0], y=st.resolution[1],
            scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y) for v in row],
        resolution=list(st.resolution), focus_distance=cam.data.dof.focus_distance,
        fstop=cam.data.dof.aperture_fstop if cam.data.dof.use_dof else None)


def face_probe_frames(doc: dict, fps: float, rendered, nframes: int) -> list[int]:
    """Frames to trace (not render) for face-safe graphics: every frame a lower third / title card is on
    screen, for each such graphic that is on screen in at least one rendered frame, minus the rendered ones.
    A still or a chunk then places the graphic from its whole time on screen, as a full render does
    (``starforge.broadcast.composite.Compositor`` reads these frames from ``face_probe.json``)."""
    from starforge.broadcast.composite import SAFE_ANCHORS, graphic_events
    done = set(int(f) for f in rendered)
    out: set = set()
    for ev in graphic_events(doc):
        if ev["type"] not in SAFE_ANCHORS:
            continue
        a, b = ev["at"], ev["at"] + ev["duration"]
        win = [f for f in range(int(round(a * fps)), int(round(b * fps)) + 1)
               if a <= f / fps < b and 0 <= f < nframes]
        if done.intersection(win):
            out.update(f for f in win if f not in done)
    return sorted(out)


def face_probe(st: Stage) -> list:
    """``face_probe.json`` entries (``cameras.json`` shape plus ``probe: true``, no frame rendered): the camera
    and posed head boxes of :func:`face_probe_frames`. The pose is the controller's at that time, the camera
    the planned track's; nothing is keyed, and the scene is put back on its last rendered frame."""
    import bpy
    from starforge.stage import bpy_camera
    frames = face_probe_frames(st.doc, st.fps, st.frames, st.nframes)
    if not frames or getattr(st, "ctrl", None) is None:
        return []
    out = []
    try:
        for f in frames:
            st.scene.frame_set(f)
            pose = st.ctrl.evaluate(f / st.fps)
            for a in st.actors:
                a.apply(pose[a.id])
            entry = st.track[min(f, len(st.track) - 1)]
            bpy_camera.apply_camera(st.scene.camera, entry["spec"])
            bpy.context.view_layer.update()
            rec = _camera_record(st, f, entry)
            rec["subjects_2d"] = _frame_subjects_2d(st, rec)
            rec["probe"] = True
            out.append(rec)
    except Exception as exc:     # QA data: never fail a render over it
        _warn(st, "W_STAGE_SUBJECTS_2D", "/overlays/graphics", f"Head boxes for the graphics' unrendered frames "
              f"were not traced ({type(exc).__name__}: {exc}); graphics are placed from the rendered frames only.")
        out = []
    finally:
        if st.frames:
            st.scene.frame_set(st.frames[-1])
    return out


def _frame_subjects_2d(st: Stage, cam_entry: dict) -> list:
    """Every presenter's head box in this frame (``cameras.json`` ``subjects_2d``): the posed eye / head top /
    chin projected through the frame's camera (``starforge.broadcast.face_safe``), for face-safe graphics."""
    from starforge.broadcast import face_safe
    try:
        import bpy
        bpy.context.view_layer.update()
        heads = {a.id: _posed_landmarks(st, a) for a in st.actors}
        return face_safe.subjects_2d(cam_entry, heads)
    except Exception as exc:   # the trace is QA data: never fail a render over it
        if not any(w.get("code") == "W_STAGE_SUBJECTS_2D" for w in st.warnings):
            _warn(st, "W_STAGE_SUBJECTS_2D", "/cameras", f"Per-frame head boxes were not traced "
                  f"({type(exc).__name__}: {exc}); graphics fall back to the rest landmarks.")
        return []


# ============================================================================================ entry
def _broll_manifest(show: str | None) -> str | None:
    p = ROOT / "shows" / str(show) / "assets" / "broll" / "manifest.json"
    return p.relative_to(ROOT).as_posix() if show and p.is_file() else None


def write_outputs(st: Stage, render_seconds: float, qa: dict | None) -> dict:
    out = st.out
    (out / "cameras.json").write_text(json.dumps(st.camera_trace, indent=2), encoding="utf-8")
    if getattr(st, "face_probe", None):
        from starforge.broadcast.face_safe import PROBE_FILE
        (out / PROBE_FILE).write_text(json.dumps(st.face_probe, indent=1), encoding="utf-8")
    (out / "expression_trace.json").write_text(json.dumps(st.expression_trace, indent=2), encoding="utf-8")
    (out / "performance_trace.json").write_text(json.dumps(st.perf_trace, indent=1), encoding="utf-8")
    frames = st.frames
    report = {"frames": len(frames), "seconds": st.duration, "fps": st.fps, "resolution": list(st.resolution),
              "portrait": st.resolution[1] > st.resolution[0], "render_seconds": render_seconds,
              "timeline": st.args.render_doc, "start": 0, "status": "audio-driven staging" if st.lines else
              "silent staging", "source_manifest": _broll_manifest(st.show)}
    report.update(schema=RESULT_SCHEMA, ok=True, frames_dir="frames",
                  frame_range=[min(frames), max(frames)] if frames else [], width=st.resolution[0],
                  height=st.resolution[1], blend=None, cameras="cameras.json",
                  expression_trace="expression_trace.json", performance_trace="performance_trace.json",
                  warnings=st.warnings, errors=[])
    report.update(renderer="stage", profile=st.args.profile, strict=bool(st.args.strict), show=st.show,
                  set={"id": st.set_spec["id"], "path": Path(st.set_path).resolve().relative_to(ROOT).as_posix(),
                       "source": st.set_source},
                  marks=st.mark_of, lighting={"preset": st.preset, "moods": st.moods, "plan": "light_plan.json",
                                              "light_linking": [], "lights": len(st.light_plan["lights"])},
                  lookdev=st.lookdev, passes={k: st.timings[k] for k in st.timings},
                  pass_order=list(PASS_ORDER), measure=st.measure,
                  shots=[{"frame": e["frame"], "camera_id": e["camera_id"], "shot": e["shot"],
                          "subjects": e["subjects"], "resolved": e["resolved"]} for e in st.track if e["cut"]])
    report["qa"] = {"head_pitch": getattr(st, "perf_qa", None), "moods": getattr(st, "mood_qa", []),
                    "mood_render": getattr(st, "mood_render", [])}
    if qa is not None:
        report["qa"]["light_response"] = qa
    report["layout"] = {"desk": getattr(st, "desk_of", {}), "shift_m": getattr(st, "layout_shift", {})}
    report["expression_fallbacks"] = getattr(st, "expression_fallbacks", {})
    report["props"] = {"fan_schedule": getattr(st, "fan_schedule", None),
                       "frames": {str(k): v for k, v in getattr(st, "prop_trace", {}).items()}}
    report["head_pitch_deg"] = {str(k): v for k, v in getattr(st, "head_pitch", {}).items()}
    report["head_roll_deg"] = {str(k): v for k, v in getattr(st, "head_roll", {}).items()}
    report["chin_clearance_m"] = {str(k): v for k, v in getattr(st, "collar_clear", {}).items()}
    report["glance_hints"] = getattr(st, "glance_hints", {})
    report["landmark_overrides"] = getattr(st, "landmark_overrides", {})
    report["face_albedo"] = getattr(st, "face_albedo", {})
    report["face_albedo_hi"] = getattr(st, "face_albedo_hi", {})
    report["lighting"]["camera_shading_stops"] = {str(f): o for f, o in sorted(getattr(st, "camera_shading", {}).items())}
    report["props"]["hand"] = getattr(st, "hand_props", [])
    feeds = getattr(st, "feeds", None) or []
    if feeds:
        report["replay"] = {
            "feeds": [{"entry": f["entry"], "screen": f["screen"], "start": f["start"], "end": f["end"],
                       "fps": f["fps"], "frame_count": f["frame_count"],
                       "index": f["index_path"].relative_to(ROOT).as_posix()} for f in feeds],
            "frames": {str(k): v for k, v in sorted((getattr(st, "feed_trace", {}) or {}).items())
                       if k in set(st.frames)}}
    report["lighting"]["albedo_gain"] = (getattr(st, "light_plan", None) or {}).get("albedo_gain")
    report["framing"] = {str(e["frame"]): e["spec"].get("framing") for e in st.track if e["cut"]}
    for name in ("report.json", "render_manifest.json"):
        (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


PASS_ORDER = ("pass_environment", "pass_layout", "pass_actor_lookdev", "pass_animation", "pass_camera",
              "pass_lighting", "pass_render")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        out = resolve_out(args.out)
    except StageInputError as exc:
        build_parser().error(str(exc))
    (out / "frames").mkdir(parents=True)
    st = Stage(args, out)
    try:
        t_start = time.monotonic()
        load_inputs(st)
        if st.media and not st.anchors.get("screens"):
            _warn(st, "W_BACKEND_UNSUPPORTED", "/overlays", "The set has no screen to show the cutaway image.")
        for name in PASS_ORDER:
            _timed(st, name, globals()[name])
        render_seconds = time.monotonic() - t_start
        qa = None
        if args.light_qa:
            if args.profile != "preview":
                _warn(st, "W_STAGE_LIGHT_QA", "/qa", "--light-qa runs with --profile preview only; skipped.")
            else:
                t0 = time.monotonic()
                qa = light_response_qa(st)
                st.timings["qa_light_response"] = round(time.monotonic() - t0, 3)
        if st.moods and args.profile == "preview":
            t0 = time.monotonic()
            st.mood_render = mood_render_qa(st)
            st.timings["qa_mood_render"] = round(time.monotonic() - t0, 3)
        report = write_outputs(st, render_seconds, qa)
        if qa is not None and not qa["pass"]:
            # the light-response QA is a gate: a rig that does not model every presenter fails the run
            err = {"code": "E_STAGE_LIGHT_QA", "severity": "error", "path": "/qa/light_response",
                   "message": "Light-response QA failed for " + ", ".join(qa["failed"]) + " (see qa.light_response).",
                   "auto_fixable": False, "got": {k: {m: qa["actors"][k][m] for m in ("face", "body", "key_fill_ratio")}
                                                  for k in qa["failed"]}}
            report.update(ok=False, status="failed", errors=[err])
            for name in ("report.json", "render_manifest.json"):
                (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("SF_RENDER_ERROR " + json.dumps(err), flush=True)
            return 2
        print("SF_STUDIO_OUTPUT " + str(out), flush=True)
        return 0
    except Exception as exc:  # the legacy failure manifest shape
        import traceback
        traceback.print_exc()
        errors = getattr(exc, "issues", None) or [getattr(exc, "issue", dict(
            code="E_RENDER_FAILED", severity="error", path="", message=f"{type(exc).__name__}: {exc}",
            auto_fixable=False))]
        failure = failure_manifest(st.fps, st.resolution, st.warnings, errors)
        failure["passes"] = st.timings
        for name in ("report.json", "render_manifest.json"):
            (out / name).write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print("SF_RENDER_ERROR " + json.dumps(failure), flush=True)
        return 2


if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)
