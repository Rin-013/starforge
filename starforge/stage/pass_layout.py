"""Layout pass of a stage render: actors on their marks and at the desk, their measured landmarks and face albedo."""
from __future__ import annotations

import json
import math
from pathlib import Path
from starforge.project import ROOT  # noqa: E402

from .render_job import _warn, assign_marks, Stage


def set_top(spec: dict, marks: dict) -> float | None:
    """Top (z) of the backdrop dressing behind the presenters - LED wall, header, signage - within the
    presenters' width + 3 m, so an establishing wide can keep the show's sign in frame."""
    xs = [float(m["position"][0]) for m in marks.values()] or [0.0]
    ys = [float(m["position"][1]) for m in marks.values()] or [0.0]
    x0, x1, ymax = min(xs) - 3.0, max(xs) + 3.0, max(ys) + 0.5
    top = None
    for m in spec.get("modules") or []:
        if not m.get("visible", True) or m["type"] not in ("signage", "led_wall", "back_wall", "logo_plane"):
            continue
        x, y, z = (float(v) for v in m["position"])
        if not (x0 <= x <= x1 and y <= ymax):
            continue
        size = m["params"].get("size")
        if m["type"] == "signage":
            t = z + 0.6 * float(size or 0.3)
        elif isinstance(size, (list, tuple)) and len(size) >= 2:
            t = z + float(size[1])
        else:
            continue
        top = t if top is None else max(top, t)
    return top


def wide_overrides(spec: dict, marks: dict, head_top: float) -> dict | None:
    """Framing overrides for ``ext_wide`` on a set: floor at the bottom of frame, the backdrop's sign/header
    inside the top (instead of the generic 'head to toe' wide that crops the set)."""
    top = set_top(spec, marks)
    if top is None or top <= head_top + 0.2:
        return None
    a = top + 0.25
    frac = 0.97
    hr = min(0.62, max(0.12, (a - head_top) / (a / frac)))
    return {"headroom": round(hr, 4), "headroom_max": round(hr + 0.05, 4), "headroom_min": 0.12,
            "bottom": "floor", "bottom_frac": frac, "weights": {"headroom": 2.0, "eye": 0.0, "bottom": 2.0}}


def desk_for_mark(desk: dict | None, mark: dict, *, max_distance: float = 0.9) -> dict | None:
    """The desk a presenter stands at: ``{top_z, near_dist, back_y}`` in the mark's frame (``near_dist`` =
    metres from the mark, along its facing, to the desk's near/back edge, following a curved desk's arc),
    or None when there is no desk within ``max_distance`` in front of the mark."""
    if not desk:
        return None
    x0, y0 = float(mark["position"][0]), float(mark["position"][1])
    f = math.radians(float(mark.get("facing_deg", 0.0)))
    fx, fy = -math.sin(f), math.cos(f)
    arc = desk.get("arc")

    def back_y(x):
        if arc:
            cx, cy, rb = float(arc["center"][0]), float(arc["center"][1]), float(arc["radius_back"])
            dx = x - cx
            if abs(dx) >= rb:
                return None
            s = math.sqrt(rb * rb - dx * dx)
            return cy - s if arc.get("concave_toward_camera", True) else cy + s
        return float(desk["back_y"])

    d = None
    for k in range(1, 401):                      # march along the facing until we cross the back edge
        t = k * 0.005
        by = back_y(x0 + fx * t)
        if by is not None and y0 + fy * t >= by:
            d = t
            break
    if d is None or d > max_distance:
        return None
    return {"top_z": float(desk["top_z"]), "near_dist": round(d, 4), "back_y": round(y0 + fy * d, 4)}


def desk_fit_shift(hip_z: float, top_z: float, fit: dict) -> float:
    """Vertical shift (m) that puts a desk top ``belt_above_hip_m`` above the hip joint - a trench for long
    legs (negative), an apple box for short ones (positive) - capped by ``max_lower_m``/``max_raise_m``."""
    want = float(top_z) - float(fit.get("belt_above_hip_m", 0.1)) - float(hip_z)
    return max(-float(fit.get("max_lower_m", 0.24)), min(float(fit.get("max_raise_m", 0.1)), want))


def level_lifts(head_tops: dict, tolerance: float, max_raise: float) -> dict:
    """``{actor id: lift (m)}``: an apple box for every presenter whose head top sits more than
    ``tolerance`` under the median head top of the presenters at the desk (up to ``max_raise``)."""
    if len(head_tops) < 2:
        return {}
    vals = sorted(head_tops.values())
    n = len(vals)
    med = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return {k: round(min(max_raise, med - tolerance - z), 4) for k, z in head_tops.items() if z < med - tolerance}


def cast_landmarks(set_path, *, root: Path = ROOT) -> dict:
    """Per-avatar landmark corrections shipped next to a set (``cast_landmarks.json``:
    ``{"actors": {actor id or presenter: {"eye_dz_m": f}}}``), e.g. when a stylized blink morph moves the
    brows with the lids and puts the measured eye line above the painted eyes."""
    p = Path(set_path).parent / "cast_landmarks.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    acts = doc.get("actors") if isinstance(doc, dict) else None
    return {str(k).lower(): v for k, v in (acts or {}).items() if isinstance(v, dict)}


def pass_layout(st: Stage) -> None:
    """2. Actors on marks (height-normalized), measured; skeletons and look targets registered."""
    import bpy
    from starforge.stage.bpy_actor import load_actor
    scene = st.scene
    marks = st.anchors["marks"]
    st.mark_of = {k.lower(): v for k, v in assign_marks(st.cast, marks).items()}
    coll = bpy.data.collections.new("Stage actors")
    scene.collection.children.link(coll)
    st.actors = []
    for c in st.cast:
        mark = dict(marks[st.mark_of[c["id"]]])
        sa = load_actor(scene, c, mark, collection=coll)
        sa.id = c["id"].lower()
        st.actors.append(sa)
    bpy.context.view_layer.update()
    # standing at a desk: desk stance (hands on the top) and a trench / apple box so the desk top cuts
    # every presenter at the belt line whatever their leg length (the desk front hides the feet)
    from starforge.stage.controller import load_rules
    fit = load_rules().get("desk_fit") or {}
    st.desk_of, st.layout_shift = {}, {}
    desk = st.anchors.get("desk")
    for a in st.actors:
        mark = marks[st.mark_of[a.id]]
        info = desk_for_mark(desk, mark, max_distance=float(fit.get("max_mark_distance_m", 0.9))) \
            if desk and mark.get("seat", "stand") in ("stand", "desk") else None
        if info is None:
            continue
        st.desk_of[a.id] = info
        hip = a.world_bone_head("hips").z if "hips" in a.bones else None
        if hip is None or not fit:
            continue
        dz = desk_fit_shift(hip, info["top_z"], fit)
        if abs(dz) > 0.005:
            a.position.z += dz
            a.root.location.z += dz
            st.layout_shift[a.id] = round(dz, 4)
    bpy.context.view_layer.update()
    # presenters at one desk read level: an apple box lifts anyone whose head top sits more than
    # level_head_tolerance_m under the others' median (a short-torso / small-head avatar cut at the belt
    # otherwise looks sunk into the desk), within max_raise_m of extra lift
    at_desk = [a for a in st.actors if a.id in st.desk_of]
    if fit and len(at_desk) >= 2 and fit.get("level_head_tolerance_m") is not None:
        tops = {a.id: a.measure()["head_top"][2] for a in at_desk}
        lift = level_lifts(tops, float(fit["level_head_tolerance_m"]), float(fit.get("level_max_raise_m", 0.15)))
        for a in at_desk:
            dz = lift.get(a.id, 0.0)
            if dz > 0.005:
                a.position.z += dz
                a.root.location.z += dz
                st.layout_shift[a.id] = round(st.layout_shift.get(a.id, 0.0) + dz, 4)
                st.desk_of[a.id]["level_lift_m"] = round(dz, 4)
        bpy.context.view_layer.update()
    st.measure = {a.id: a.measure() for a in st.actors}
    _apply_landmark_overrides(st)
    st.head_rest = {a.id: (a.rig.matrix_world @ a.rig.data.bones[a.bones["head"]].matrix_local).copy()
                    for a in st.actors}
    st.collar = {a.id: _collar_candidates(a, st.measure[a.id]) for a in st.actors}
    # the face's albedo is sampled at rest (the lighting pass runs after the animation, when the meshes are
    # posed) and feeds the light plan
    st.face_albedo, st.face_albedo_hi = {}, {}
    for a in st.actors:
        try:
            st.face_albedo[a.id], st.face_albedo_hi[a.id] = face_albedo_stats(a, st.measure[a.id])
        except Exception as exc:  # a texture we cannot read: plan at the preset's reference albedo
            st.face_albedo[a.id] = st.face_albedo_hi[a.id] = None
            _warn(st, "W_STAGE_LIGHT_QA", "/qa/face_albedo", f"Could not sample {a.id}'s face albedo: {exc}")
    st.skeleton = {a.id: a.skeleton() for a in st.actors}
    st.rest_joint = {a.id: {h: list(a.world_bone_head(h)) for h in ("head", "hips") if h in a.bones}
                     for a in st.actors}
    lt = dict(st.anchors.get("look_targets") or {})
    targets = {k: list(v) for k, v in lt.items()}
    targets.setdefault("camera", targets.get("camera_main", [0.0, 7.0, 1.7]))
    for pid, p in st.props.items():
        if pid == "fan_look":
            targets["fan"] = list(p)
        elif isinstance(p, dict) and "center" in p and pid not in targets:
            targets[pid] = list(p["center"])
    if "fan" not in targets and "demo" in targets:
        targets["fan"] = list(targets["demo"])
    st.targets = targets
    desk = st.anchors.get("desk")
    st.desk = {"top_z": desk["top_z"], "front_y": desk["front_y"], "depth": desk.get("depth", 0.7)} if desk else None


def _apply_landmark_overrides(st: Stage) -> None:
    """``cast_landmarks.json`` next to the set: shift the measured eye line per avatar."""
    over = cast_landmarks(st.set_path)
    st.landmark_overrides = {}
    for c in st.cast:
        o = over.get(str(c["id"]).lower()) or over.get(str(c.get("presenter") or "").lower())
        if not o:
            continue
        aid = str(c["id"]).lower()
        dz = float(o.get("eye_dz_m", 0.0) or 0.0)
        if aid in st.measure and dz:
            st.measure[aid]["eye"][2] += dz
            st.landmark_overrides[aid] = {"eye_dz_m": dz}


def _head_bones(a) -> set:
    out, stack = set(), [a.rig.data.bones[a.bones["head"]]]
    while stack:
        b = stack.pop()
        out.add(b.name)
        stack.extend(b.children)
    return out


def _collar_candidates(a, measure: dict, radius: float = 0.2) -> dict:
    """Vertices of the actor's own body/clothing (not head-weighted) near the chin at rest, and the rest
    chin clearance to them: what the posed chin must not dig into (a tall collar, the chest)."""
    import numpy as np
    from mathutils import Vector
    heads = _head_bones(a)
    chin = Vector(measure["chin"])
    dg = bpy_context().evaluated_depsgraph_get()
    out = {}
    best = None
    for m in a.meshes:
        if not m.vertex_groups:
            continue
        head_idx = {g.index for g in m.vertex_groups if g.name in heads}
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        idx = []
        for v in me.vertices:
            p = mw @ v.co
            if (p - chin).length > radius or p.z < chin.z - 0.18:
                continue
            w_head = sum(g.weight for g in v.groups if g.group in head_idx)
            if w_head < 0.3:
                idx.append(v.index)
                d = (p - chin).length
                best = d if best is None or d < best else best
        ev.to_mesh_clear()
        if idx:
            out[m.name] = np.array(idx, dtype=np.int64)
    return {"verts": out, "rest_clearance": best}


def bpy_context():
    import bpy
    return bpy.context


def _collar_clearance(st: Stage, a, chin) -> float | None:
    """Distance (m) from the posed chin point to the nearest collar/torso candidate vertex (evaluated mesh)."""
    import numpy as np
    cand = (getattr(st, "collar", {}) or {}).get(a.id) or {}
    if not cand.get("verts"):
        return None
    dg = bpy_context().evaluated_depsgraph_get()
    best = None
    c = np.array(chin, dtype=np.float64)
    for m in a.meshes:
        idx = cand["verts"].get(m.name)
        if idx is None:
            continue
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3)[idx]
        M = np.array(ev.matrix_world, dtype=np.float64)
        p = co @ M[:3, :3].T + M[:3, 3]
        d = float(np.sqrt(((p - c) ** 2).sum(axis=1)).min())
        best = d if best is None or d < best else best
    return best


def face_albedo(a, measure: dict) -> float | None:
    """Mean linear luminance of the base-colour texture over the face (head-weighted polygons facing
    forward between the chin and just above the eyes, near the mid-line) - what the key must be scaled by
    so a white-painted face is not driven into clipping and a dark one is not starved."""
    return face_albedo_stats(a, measure)[0]


def face_albedo_stats(a, measure: dict) -> tuple:
    """``(mean, p90)`` linear luminance of the face's base colour (see :func:`face_albedo`); the 90th
    percentile (area-weighted) is the bright paint the key's highlight lands on."""
    import numpy as np
    from mathutils import Matrix, Vector
    heads = _head_bones(a)
    fwd = Matrix.Rotation(a.facing, 3, "Z") @ Vector((0, 1, 0))
    side = Matrix.Rotation(a.facing, 3, "Z") @ Vector((1, 0, 0))
    eye, chin = Vector(measure["eye"]), Vector(measure["chin"])
    z0, z1 = chin.z, eye.z + 0.25 * (eye.z - chin.z)
    half_w = 0.6 * max(0.04, eye.z - chin.z)
    dg = bpy_context().evaluated_depsgraph_get()
    cache: dict = {}
    total, wsum = 0.0, 0.0
    vals = []
    for m in a.meshes:
        if not m.vertex_groups:
            continue
        head_idx = {g.index for g in m.vertex_groups if g.name in heads}
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        uvl = me.uv_layers.active.data if me.uv_layers.active else None
        if uvl is None:
            ev.to_mesh_clear()
            continue
        for poly in me.polygons:
            c = mw @ poly.center
            if not (z0 <= c.z <= z1) or abs((c - eye).dot(side)) > half_w:
                continue
            n = (mw.to_3x3() @ poly.normal).normalized()
            if n.dot(fwd) < 0.45:
                continue
            vs = poly.vertices
            if sum(1 for vi in vs if any(g.group in head_idx and g.weight > 0.5 for g in me.vertices[vi].groups)) < len(vs) / 2:
                continue
            mat = m.material_slots[poly.material_index].material if poly.material_index < len(m.material_slots) else None
            tex = None
            if mat is not None and mat.use_nodes:
                tex = next((nd.image for nd in mat.node_tree.nodes if nd.bl_idname == "ShaderNodeTexImage" and nd.image), None)
            if tex is None:
                continue
            if tex.name not in cache:
                w, h = tex.size
                if not w or not h:
                    continue
                px = np.empty(w * h * tex.channels, dtype=np.float32)
                tex.pixels.foreach_get(px)
                cache[tex.name] = (px.reshape(h, w, -1), w, h,
                                   tex.colorspace_settings.name.lower().startswith("srgb") and not tex.is_float)
            px, w, h, srgb = cache[tex.name]
            # sample the texture at each corner and the centre of the polygon (UV)
            uvs = [uvl[li].uv for li in poly.loop_indices]
            uc = sum(u[0] for u in uvs) / len(uvs)
            vc = sum(u[1] for u in uvs) / len(uvs)
            samples = [(uc, vc)] + [(0.5 * (u[0] + uc), 0.5 * (u[1] + vc)) for u in uvs]
            texels = px[[int((sv % 1.0) * (h - 1)) for _, sv in samples],
                        [int((su % 1.0) * (w - 1)) for su, _ in samples], :3]
            if srgb:            # -> linear albedo, only where the face is sampled (a 2K texture is 4 million texels)
                texels = _srgb_to_linear(texels)
            for rgb in texels:
                lum = float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                total += lum * poly.area
                wsum += poly.area
                vals.append((lum, poly.area))
        ev.to_mesh_clear()
    if wsum <= 0:
        return None, None
    vals.sort()
    acc, p90 = 0.0, vals[-1][0]
    for lum, w in vals:
        acc += w
        if acc >= 0.9 * wsum:
            p90 = lum
            break
    return round(total / wsum, 4), round(p90, 4)


def _srgb_to_linear(px):
    import numpy as np
    rgb = np.clip(px[..., :3], 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
