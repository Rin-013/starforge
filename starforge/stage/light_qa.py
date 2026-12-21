"""Light checks of a stage render: does the rig model every presenter, and does a mood cue change the picture."""
from __future__ import annotations

import math
from pathlib import Path
from starforge.project import ROOT  # noqa: E402

from .render_job import _warn, Stage
from .pass_layout import _srgb_to_linear
from .pass_camera import _animated_subjects
from .pass_lighting import _apply_screens, _key_set_emission


# ---------------------------------------------------------------------------------------- light-response QA
def _luma(px):
    return 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]


def _read_png(path: Path):
    import bpy
    import numpy as np
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]   # top row first
    bpy.data.images.remove(img)
    return px


# key_fill_ratio is measured on the CLAY pass (display-referred, AgX) inside the head silhouette in a 3/4
# view: the lit short side vs the broad side. The flat, high-key newsroom rig this replaced measured
# 1.08-1.11 there; a rig with visible cheek/jaw modelling measures about 1.25 and up. The same silhouette
# spans are measured on the shipped colour (beauty) frame too: a white-painted face can model in clay and
# still read flat in colour, so the beauty pass has its own key/fill floor, and its lit-side face exposure
# (mean / p95, 0..255) is reported against the broadcast range. The desk check renders the desk top in front
# of each presenter with their downlight on and off: the presenter's shadow pool must be the main thing on
# the desk there (the downlight changes it by at least desk_shadow_min).
LIGHT_QA_THRESHOLDS = {"on_off_ratio_min": 1.5, "key_fill_ratio_min": 1.2, "beauty_key_fill_ratio_min": 1.4,
                       "face_lit_mean_range": [140.0, 185.0], "face_lit_p95_max": 228.0, "desk_shadow_min": 0.15,
                       "mood_face_stops_min": 0.5}
QA_VIEW_DEG = 30.0          # light-response QA camera: 3/4 view from the fill side
QA_FACE_HALF_W = 0.055      # metres either side of the eye point (stays on the face in a 3/4 view)
QA_HEAD_SEARCH_M = 0.2      # silhouette search window either side of the eye point
QA_SIDE_FRAC = 0.4          # key/fill regions: this fraction of the head width on each side
QA_DESK_PATCH = (0.62, 0.42)   # desk patch in front of a presenter (width, depth in m) for the shadow check


def _silhouette_spans(alpha, y0: int, y1: int, x0: int, x1: int, x_eye: float, key_right: bool) -> dict:
    """Per pixel row of ``y0..y1``: the key-side and fill-side ``QA_SIDE_FRAC`` spans ``(y, a, b)`` of the
    silhouette run (``alpha > 0.5``) containing (or nearest) ``x_eye``."""
    import numpy as np
    H, W = alpha.shape[:2]
    y0, y1 = max(0, y0), min(H, max(y1, y0 + 1))
    x0, x1 = max(0, x0), min(W, max(x1, x0 + 1))
    ks, fs = [], []
    for y in range(y0, y1):
        row = alpha[y, x0:x1] > 0.5
        if not row.any():
            continue
        idx = np.flatnonzero(row)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        xe = x_eye - x0
        run = min(runs, key=lambda r: 0 if r[0] <= xe <= r[-1] else min(abs(r[0] - xe), abs(r[-1] - xe)))
        a, b = int(run[0]) + x0, int(run[-1]) + x0 + 1
        n = max(1, int(round((b - a) * QA_SIDE_FRAC)))
        left, right_ = (y, a, a + n), (y, b - n, b)
        (ks if not key_right else fs).append(left)
        (fs if not key_right else ks).append(right_)
    return {"key": ks, "fill": fs}


def _span_values(lum, spans) -> "np.ndarray":
    import numpy as np
    return np.concatenate([lum[y, a:b] for y, a, b in spans]) if spans else np.zeros(0)


def _silhouette_key_fill(px_rgba, y0: int, y1: int, x0: int, x1: int, x_eye: float, key_right: bool,
                         beauty=None) -> dict:
    """Mean luminance of the key-side and fill-side ``QA_SIDE_FRAC`` of the head silhouette (alpha of
    ``px_rgba``) over rows ``y0..y1``; for each row the silhouette run containing (or nearest) ``x_eye`` is
    used. ``beauty`` (optional, same size): measure that image inside the same silhouette spans instead."""
    sp = _silhouette_spans(px_rgba[..., 3], y0, y1, x0, x1, x_eye, key_right)
    if not sp["key"]:
        return {"key": 0.0, "fill": 0.0, "key_x": (max(0, x0), max(0, x0)), "fill_x": (x1, x1)}
    lum = _luma(px_rgba if beauty is None else beauty)
    span = lambda L: (min(p[1] for p in L), max(p[2] for p in L))  # noqa: E731
    return {"key": float(_span_values(lum, sp["key"]).mean()), "fill": float(_span_values(lum, sp["fill"]).mean()),
            "key_x": span(sp["key"]), "fill_x": span(sp["fill"]), "spans": sp}


def _qa_clay_material():
    import bpy
    mat = bpy.data.materials.get("SF QA clay")
    if mat is None:
        mat = bpy.data.materials.new("SF QA clay")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.42, 0.42, 0.42, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.7
        mat.use_backface_culling = True
    return mat


RENDERABLE = ("MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL")


def _holdout_all_but(scene, keep_names: set) -> list:
    """Hold out every renderable object that is not one of ``keep_names`` (set, props, LED strips, text,
    curves, collection instancers) so only the kept objects reach the alpha/clay measurement. Returns the
    previous states to restore."""
    held = []
    for o in scene.objects:
        if o.name in keep_names:
            continue
        if o.type in RENDERABLE or (o.type == "EMPTY" and getattr(o, "instance_collection", None) is not None):
            held.append((o, o.is_holdout))
            o.is_holdout = True
    return held


def light_response_qa(st: Stage) -> dict:
    """Render a medium single of EVERY actor with the stage lights on and off (same exposure), and a clay
    pass; measure face/body luminance and key-side vs fill-side face luminance on the clay AND the beauty
    pass, the lit-side face exposure, and the desk shadow pool (downlight on/off). The run fails (``main``)
    when any actor misses a threshold."""
    import bpy
    import numpy as np
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from starforge.stage import bpy_camera, framing
    scene = st.scene
    qa_dir = st.out / "qa"
    qa_dir.mkdir(exist_ok=True)
    # each actor is measured at the moment its face points most toward the lens (a profile or a turned
    # head would measure hair, not the key/fill modelling of the face), with the camera on its face side
    qa_frame = {a.id: (getattr(st, "qa_frames", {}) or {}).get(a.id, st.frames[0]) for a in st.actors}
    cams, specs, desk_cams, desk_patch = {}, {}, {}, {}
    aspect = st.resolution[0] / st.resolution[1]
    for a in st.actors:
        f = qa_frame[a.id]
        rows = [s for s in st.samples if abs(s["t"] * st.fps - f) < 0.5]
        t = rows[0]["t"] if rows else f / st.fps
        subj = dict(_animated_subjects(st, t, t + 1e-3)[a.id])
        specs[a.id] = {k: v for k, v in subj.items() if k != "gaze"}
        # a 3/4 portrait view from the fill side (the face turned toward the key): the angle at which a
        # short-side key must model cheek and jaw. A flat-fronted stylized face seen square-on shows the
        # same irradiance on both halves whatever the rig, so a frontal view cannot measure key/fill.
        key = next((l for l in st.light_plan["lights"] if l["role"] == "key" and l.get("subject") == a.id), None)
        best = None
        for sgn in (1.0, -1.0):
            sp = framing.frame_shot("med_single", [subj], aspect=aspect, camera_zone=st.anchors.get("camera_zone"),
                                    overrides={"azimuth_deg": sgn * QA_VIEW_DEG})
            d = math.dist(sp["position"], key["location"]) if key else 0.0
            if best is None or d > best[0]:
                best = (d, sp)
        cam = bpy_camera.ensure_camera(scene, f"QA camera {a.id}")
        bpy_camera.apply_camera(cam, best[1])
        cams[a.id] = cam
        # the desk top in front of the presenter, seen from the audience side and above
        dk = (getattr(st, "desk_of", {}) or {}).get(a.id)
        if dk:
            mark = st.anchors["marks"][st.mark_of[a.id]]
            fa = math.radians(float(mark.get("facing_deg", 0.0)))
            fwd = (-math.sin(fa), math.cos(fa))
            p0 = mark["position"]
            dn = float(dk["near_dist"]) + 0.5 * QA_DESK_PATCH[1]
            c = [p0[0] + fwd[0] * dn, p0[1] + fwd[1] * dn, float(dk["top_z"])]
            desk_patch[a.id] = {"center": c, "fwd": fwd}
            dspec = framing.frame_shot("insert", [{"id": "desk", "center": c, "size": [1.1, 0.62],
                                                   "normal": [fwd[0], fwd[1], 0.0]}],
                                       aspect=aspect, overrides={"elevation_deg": 38.0, "fill": 0.9, "fstop": 11.0})
            dcam = bpy_camera.ensure_camera(scene, f"QA desk camera {a.id}")
            bpy_camera.apply_camera(dcam, dspec)
            desk_cams[a.id] = dcam
    main_cam = scene.camera
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    paths = {a.id: {"on": qa_dir / f"light_on_{a.id}.png", "off": qa_dir / f"light_off_{a.id}.png",
                    "clay": qa_dir / f"light_clay_{a.id}.png", "desk_on": qa_dir / f"desk_top_on_{a.id}.png",
                    "desk_off": qa_dir / f"desk_top_off_{a.id}.png"} for a in st.actors}

    def shoot(aid, cam, which):
        scene.frame_set(qa_frame[aid])
        scene.camera = cam
        scene.render.filepath = str(paths[aid][which])
        bpy.ops.render.render(write_still=True)

    try:
        for a in st.actors:
            shoot(a.id, cams[a.id], "on")
        # the desk patch with the presenter's own downlight on and off, rendered scene-linear (Standard view,
        # no look) so the share is a share of light, not of AgX-compressed display values
        vs = scene.view_settings
        view = (vs.view_transform, vs.look)
        vs.view_transform, vs.look = "Standard", "None"
        try:
            for a in st.actors:
                if a.id not in desk_cams:
                    continue
                shoot(a.id, desk_cams[a.id], "desk_on")
                tops = [o for o in lights if o.get("sf_light") == f"{a.id}.top"]
                prev = [(o, o.hide_render) for o in tops]
                for o in tops:
                    o.hide_render = True
                try:
                    shoot(a.id, desk_cams[a.id], "desk_off")
                finally:
                    for o, h in prev:
                        o.hide_render = h
        finally:
            vs.view_transform, vs.look = view
        hidden = [(o, o.hide_render) for o in lights]
        for o in lights:
            o.hide_render = True
        try:
            for a in st.actors:
                shoot(a.id, cams[a.id], "off")
        finally:
            for o, h in hidden:
                o.hide_render = h
        # clay pass (lights on, the actors one neutral grey): key/fill modelling measured without the
        # avatars' albedo (white make-up, black hair, a pink beard) deciding which half is brighter
        # (EEVEE Next ignores the view-layer material override: swap the actors' slots instead).
        # Everything that is not an actor is held out (it still shadows and bounces) and the film is
        # transparent, so the alpha of the clay frame is the actor's silhouette.
        clay = _qa_clay_material()
        prev = [(slot, slot.material) for a in st.actors for m in a.meshes for slot in m.material_slots]
        actor_objs = {m.name for a in st.actors for m in a.meshes}
        film = (scene.render.film_transparent, scene.render.image_settings.color_mode)
        for slot, _ in prev:
            slot.material = clay
        held = _holdout_all_but(scene, actor_objs)
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        try:
            for a in st.actors:
                shoot(a.id, cams[a.id], "clay")
        finally:
            for slot, m in prev:
                slot.material = m
            for o, h in held:
                o.is_holdout = h
            scene.render.film_transparent, scene.render.image_settings.color_mode = film
    finally:
        scene.camera = main_cam
    bpy.context.view_layer.update()
    W, H = st.resolution
    th = dict(LIGHT_QA_THRESHOLDS)
    per = {}
    for a in st.actors:
        cam, subj, f = cams[a.id], specs[a.id], qa_frame[a.id]
        scene.frame_set(f)

        def px(p, c=cam):
            v = world_to_camera_view(scene, c, Vector(p))
            return v.x * W, (1.0 - v.y) * H

        right = (cam.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()
        eye = Vector(subj["eye"])
        xl, _ = px(eye - right * QA_FACE_HALF_W)
        xr, _ = px(eye + right * QA_FACE_HALF_W)
        _, ytop = px(Vector((eye.x, eye.y, (subj["eye"][2] + subj["head_top"][2]) / 2)))
        _, ybot = px(subj["chin"])
        sw = subj["shoulder_width"] * 0.4
        bxl, _ = px(Vector(subj["hip"]) + Vector((0, 0, 0.25)) - right * sw)
        bxr, _ = px(Vector(subj["hip"]) + Vector((0, 0, 0.25)) + right * sw)
        _, by0 = px(Vector(subj["chin"]) - Vector((0, 0, 0.12)))
        _, by1 = px(Vector(subj["hip"]) + Vector((0, 0, 0.15)))
        key = next((l for l in st.light_plan["lights"] if l["role"] == "key" and l.get("subject") == a.id), None)
        key_right = key is not None and (Vector(key["location"]) - eye).dot(right) > 0
        img = {k: _read_png(p) for k, p in paths[a.id].items() if p.is_file()}

        def box(arr, x0, x1, y0, y1):
            x0, x1 = sorted((int(round(x0)), int(round(x1))))
            y0, y1 = sorted((int(round(y0)), int(round(y1))))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
            return float(_luma(arr[y0:y1, x0:x1]).mean())

        face_on, face_off = box(img["on"], xl, xr, ytop, ybot), box(img["off"], xl, xr, ytop, ybot)
        body_on, body_off = box(img["on"], bxl, bxr, by0, by1), box(img["off"], bxl, bxr, by0, by1)
        # key/fill on the clay render, inside the actor's silhouette: per pixel row of the cheek band (eye
        # line to half-way to the chin) the head's width is split into the key-side and the fill-side
        # QA_SIDE_FRAC; the key side is the lit short side, the fill side the broad side toward the camera.
        # The same spans are measured on the beauty (colour) frame.
        _, cy0 = px(eye)
        _, cy1 = px(Vector(subj["eye"]) * 0.5 + Vector(subj["chin"]) * 0.5)
        wx0, _ = px(eye - right * QA_HEAD_SEARCH_M)
        wx1, _ = px(eye + right * QA_HEAD_SEARCH_M)
        args = (int(round(min(cy0, cy1))), int(round(max(cy0, cy1))), int(round(min(wx0, wx1))),
                int(round(max(wx0, wx1))), px(eye)[0], key_right)
        kf = _silhouette_key_fill(img["clay"], *args)
        kb = _silhouette_key_fill(img["clay"], *args, beauty=img["on"])
        key_l, fill_l = kf["key"], kf["fill"]
        kx0, kx1, fx0, fx1 = kf["key_x"][0], kf["key_x"][1], kf["fill_x"][0], kf["fill_x"][1]
        # lit-side face exposure on the beauty pass (display 0..255): key-side spans from brow to chin
        _, fy0 = px(Vector(subj["eye"]) + Vector((0, 0, 0.3 * (subj["head_top"][2] - subj["eye"][2]))))
        sp_face = _silhouette_spans(img["clay"][..., 3], int(round(min(fy0, ybot))), int(round(max(fy0, ybot))),
                                    args[2], args[3], args[4], key_right)
        lit = _span_values(_luma(img["on"]), sp_face["key"]) * 255.0
        lit_mean = float(lit.mean()) if lit.size else 0.0
        lit_p95 = float(np.percentile(lit, 95)) if lit.size else 0.0
        res = {
            "actor": a.id, "frame": f, "shot": "med_single", "view_deg": QA_VIEW_DEG,
            "exposure": scene.view_settings.exposure,
            "images": {k: str(p.relative_to(ROOT).as_posix()) for k, p in paths[a.id].items() if p.is_file()},
            "boxes_px": {"face": [round(xl), round(ytop), round(xr), round(ybot)],
                         "body": [round(bxl), round(by0), round(bxr), round(by1)],
                         "key": [round(min(kx0, kx1)), round(min(cy0, cy1)), round(max(kx0, kx1)), round(max(cy0, cy1))],
                         "fill": [round(min(fx0, fx1)), round(min(cy0, cy1)), round(max(fx0, fx1)), round(max(cy0, cy1))]},
            "key_fill_source": "clay+beauty",
            "face": {"on": round(face_on, 4), "off": round(face_off, 4),
                     "ratio": round(face_on / max(face_off, 1e-4), 3)},
            "body": {"on": round(body_on, 4), "off": round(body_off, 4),
                     "ratio": round(body_on / max(body_off, 1e-4), 3)},
            "key_side": "camera_right" if key_right else "camera_left",
            "key_half": round(key_l, 4), "fill_half": round(fill_l, 4),
            "key_fill_ratio": round(key_l / max(fill_l, 1e-4), 3),
            "beauty_key_half": round(kb["key"], 4), "beauty_fill_half": round(kb["fill"], 4),
            "beauty_key_fill_ratio": round(kb["key"] / max(kb["fill"], 1e-4), 3),
            "face_lit_mean_255": round(lit_mean, 1), "face_lit_p95_255": round(lit_p95, 1),
            "face_albedo": (getattr(st, "face_albedo", {}) or {}).get(a.id),
            "albedo_gain": (st.light_plan.get("albedo_gain") or {}).get(a.id),
        }
        lo, hi = th["face_lit_mean_range"]
        res["face_exposure_ok"] = bool(lo <= lit_mean <= hi and lit_p95 <= th["face_lit_p95_max"])
        # desk shadow pool: the patch in front of the presenter with their downlight on vs off
        if a.id in desk_patch and "desk_on" in img and "desk_off" in img:
            dc, dfwd = desk_patch[a.id]["center"], desk_patch[a.id]["fwd"]
            sx, sy = dfwd[1], -dfwd[0]
            hw, hd = 0.5 * QA_DESK_PATCH[0], 0.5 * QA_DESK_PATCH[1]
            corners = [px([dc[0] + sx * u * hw + dfwd[0] * v * hd, dc[1] + sy * u * hw + dfwd[1] * v * hd, dc[2]],
                          desk_cams[a.id]) for u in (-1, 1) for v in (-1, 1)]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            d_on = box(_srgb_to_linear(img["desk_on"]), min(xs), max(xs), min(ys), max(ys))
            d_off = box(_srgb_to_linear(img["desk_off"]), min(xs), max(xs), min(ys), max(ys))
            res["desk"] = {"on": round(d_on, 4), "off": round(d_off, 4),
                           "downlight_share": round((d_on - d_off) / max(d_on, 1e-4), 3),
                           "box_px": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]}
        res["pass"] = bool(res["face"]["ratio"] >= th["on_off_ratio_min"] and
                           res["body"]["ratio"] >= th["on_off_ratio_min"] and
                           res["key_fill_ratio"] >= th["key_fill_ratio_min"] and
                           res["beauty_key_fill_ratio"] >= th["beauty_key_fill_ratio_min"] and
                           ("desk" not in res or res["desk"]["downlight_share"] >= th["desk_shadow_min"]))
        per[a.id] = res
    out = {"thresholds": th, "actors": per, "pass": all(r["pass"] for r in per.values())}
    out["status"] = "pass" if out["pass"] else "fail"
    out["failed"] = [k for k, r in per.items() if not r["pass"]]
    out["face_exposure_off"] = [k for k, r in per.items() if not r["face_exposure_ok"]]
    if out["face_exposure_off"]:
        _warn(st, "W_STAGE_LIGHT_QA", "/qa/light_response", "Lit-side face exposure outside the broadcast range for "
              + ", ".join(out["face_exposure_off"]) + " (see face_lit_mean_255 / face_lit_p95_255).")
    return out


def mood_render_qa(st: Stage) -> list:
    """For each timed mood cue: re-render the first framed single at or after the cue's full blend with the
    rig from BEFORE the cue (same frame, same pose) and compare the face's lit-side over shadow-side ratio
    (stops) with the shipped frame. A cue must move the face contrast by ``mood_face_stops_min``."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from starforge.stage import bpy_lighting, light_rig
    out = []
    singles = ("med_single", "mcu_single", "cu_single", "ecu_reaction")
    base = st.light_plan.get("set_levels") or {}
    W, H = st.resolution
    scene = st.scene
    for cue in st.moods:
        t_full = float(cue["time"]) + float(cue.get("blend_s", 0.35))
        f = next((g for g in st.frames if g / st.fps >= t_full - 1e-6 and
                  st.track[min(g, len(st.track) - 1)]["shot"] in singles), None)
        if f is None:
            out.append({"time": cue["time"], "preset": cue["preset"], "status": "skipped",
                        "reason": "no rendered single after the cue"})
            continue
        e = st.track[min(f, len(st.track) - 1)]
        aid = e["subjects"][0]
        t = f / st.fps
        before = light_rig.mood_at(st.light_plan, [c for c in st.moods if c["time"] < cue["time"]], t)
        after = light_rig.mood_at(st.light_plan, st.moods, t)
        before["render"]["light_linking"] = []
        after["render"]["light_linking"] = []
        qa_dir = st.out / "qa"
        qa_dir.mkdir(exist_ok=True)
        p_before = qa_dir / f"mood_before_{f:05}.png"
        bpy_lighting.apply_lights(scene, before, root=ROOT, frame=f)
        _key_set_emission(st, before.get("set_levels") or {}, base, f)
        try:
            scene.frame_set(f)
            _apply_screens(st, t)
            scene.render.filepath = str(p_before)
            bpy.ops.render.render(write_still=True)
        finally:
            bpy_lighting.apply_lights(scene, after, root=ROOT, frame=f)
            _key_set_emission(st, after.get("set_levels") or {}, base, f)
        scene.frame_set(f)
        cam = scene.camera
        subj = _animated_subjects(st, t, t + 1e-3)[aid]
        right = (cam.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()

        def px(p):
            v = world_to_camera_view(scene, cam, Vector(p))
            return v.x * W, (1.0 - v.y) * H

        eye = Vector(subj["eye"])
        xl, _ = px(eye - right * 0.06)
        xr, _ = px(eye + right * 0.06)
        xe, ye = px(eye)
        _, yb = px(Vector(subj["eye"]) * 0.4 + Vector(subj["chin"]) * 0.6)
        key = next((l for l in after["lights"] if l["role"] == "key" and l.get("subject") == aid), None)
        key_right = key is not None and (Vector(key["location"]) - eye).dot(right) > 0

        def halves(path):
            arr = _read_png(path)
            y0, y1 = int(round(min(ye, yb))), int(round(max(ye, yb))) + 1
            lft = float(_luma(arr[y0:y1, max(0, int(xl)):max(int(xe), int(xl) + 1)]).mean())
            rgt = float(_luma(arr[y0:y1, int(xe):min(W, max(int(xr) + 1, int(xe) + 1))]).mean())
            return (rgt, lft) if key_right else (lft, rgt)

        kb, fb = halves(p_before)
        ka, fa = halves(st.out / "frames" / f"{f:05}.png")
        stops = math.log2(max(ka, 1e-4) / max(fa, 1e-4)) - math.log2(max(kb, 1e-4) / max(fb, 1e-4))
        need = float(LIGHT_QA_THRESHOLDS.get("mood_face_stops_min", 0.5))
        rec = {"time": cue["time"], "preset": cue["preset"], "frame": f, "subject": aid, "shot": e["shot"],
               "before": {"key": round(kb, 4), "fill": round(fb, 4)}, "after": {"key": round(ka, 4), "fill": round(fa, 4)},
               "face_contrast_change_stops": round(stops, 3), "pass": abs(stops) >= need,
               "images": {"before": p_before.relative_to(ROOT).as_posix(),
                          "after": (st.out / "frames" / f"{f:05}.png").relative_to(ROOT).as_posix()}}
        if not rec["pass"]:
            _warn(st, "W_STAGE_LIGHT_QA", "/lighting/moods", f"Mood cue {cue['preset']!r} at {cue['time']}s changes the "
                  f"face contrast on {aid}'s {e['shot']} by only {stops:.2f} stops.", got=rec)
        out.append(rec)
    return out
