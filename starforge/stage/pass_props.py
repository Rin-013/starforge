"""Moving and held props of a stage render: the desk fan, its dial, cards and what a hand carries."""
from __future__ import annotations

import math

from .render_job import _warn, fan_setting, Stage
from .keyframes import _constant_keys, _fcurves
from .pass_camera import _hand_point

FAN_SPEEDS_RPS = (0.0, 0.9, 1.5, 2.1)     # visual rotor speeds per dial setting (rev/s, alias-safe at 24 fps)
FAN_TAU_S = (0.6, 2.4)                    # spin-up / coast-down time constants


def fan_schedule(events: list, initial: int) -> list[tuple[float, int]]:
    """``[(time, setting)]`` from render-doc ``fan`` events (sorted), starting at ``initial`` at t=0."""
    out = [(0.0, int(initial))]
    for e in sorted((e for e in events or () if isinstance(e, dict) and e.get("type") == "fan"),
                    key=lambda e: float(e.get("time", 0.0) or 0.0)):
        s = fan_setting(e.get("setting", e.get("value")))
        if s is not None:
            out.append((max(0.0, float(e.get("time", 0.0) or 0.0)), s))
    return out


def fan_rotor_state(schedule: list[tuple[float, int]], t: float, speeds=FAN_SPEEDS_RPS, tau=FAN_TAU_S):
    """``(angle_rad, speed_rps, setting)`` of the rotor at ``t``: first-order spin-up/coast-down toward each
    setting's speed, integrated exactly per segment (a pure function of t)."""
    ang, w, t0 = 0.0, float(speeds[schedule[0][1]]), 0.0      # already at speed when the show starts
    setting = schedule[0][1]
    for i, (ts, s) in enumerate(schedule):
        t_end = min(t, schedule[i + 1][0]) if i + 1 < len(schedule) else t
        if t_end <= ts:
            if ts > t:
                break
            setting = s
            continue
        target = float(speeds[min(max(s, 0), len(speeds) - 1)])
        k = tau[0] if target > w else tau[1]
        dt = t_end - max(ts, t0)
        e = math.exp(-dt / k)
        ang += 2 * math.pi * (target * dt + (w - target) * k * (1 - e))
        w = target + (w - target) * e
        t0 = t_end
        setting = s
    return ang, w, setting


def _animate_props(st: Stage) -> None:
    """Desk-fan rotor and dial pointer keyed per baked frame from the doc's ``fan`` events (the dial's own
    setting is the state before the first event)."""
    st.prop_trace = {}
    if st.rotor is None and st.dial_pointer is None:
        return
    angs = list(st.dial_pointer["stage_dial_angles"]) if st.dial_pointer is not None else [0.0, 0.0, 0.0, 0.0]
    initial = 1
    for m in st.set_spec.get("modules") or []:
        if m.get("id") == "prop_fan_dial":
            initial = int(m["params"].get("setting", 1))
    sched = fan_schedule(st.doc.get("events") or [], initial)
    st.fan_schedule = sched
    for f in st.baked:
        ang, speed, setting = fan_rotor_state(sched, f / st.fps)
        if st.rotor is not None:
            st.rotor.rotation_euler = (0.0, -ang, 0.0)
            st.rotor.keyframe_insert("rotation_euler", frame=f)
        if st.dial_pointer is not None:
            st.dial_pointer.rotation_euler = (0.0, -angs[min(setting, len(angs) - 1)], 0.0)
            st.dial_pointer.keyframe_insert("rotation_euler", frame=f)
        if f in st.frames:
            st.prop_trace[f] = {"fan_setting": setting, "fan_speed_rps": round(speed, 3),
                                "fan_angle_deg": round(math.degrees(ang) % 360.0, 2)}
    for o in (st.rotor, st.dial_pointer):        # hard steps for the dial, linear for the rotor
        ad = getattr(o, "animation_data", None) if o is not None else None
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT" if o is st.dial_pointer else "LINEAR"


def _card_text_object(name: str, text: str, height: float, color):
    import bpy
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = text
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    cu.size = height
    cu.extrude = 0.0006
    obj = bpy.data.objects.new(name, cu)
    obj.data.materials.append(_flat_material(name + " ink", color, roughness=0.6))
    return obj


def _flat_material(name: str, color, *, roughness: float = 0.45):
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*[float(c) for c in color[:3]], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _box_mesh(name: str, sx: float, sy: float, sz: float, z0: float = 0.0):
    import bpy
    x, y = sx / 2, sy / 2
    vs = [(-x, -y, z0 - sz / 2), (x, -y, z0 - sz / 2), (x, y, z0 - sz / 2), (-x, y, z0 - sz / 2),
          (-x, -y, z0 + sz / 2), (x, -y, z0 + sz / 2), (x, y, z0 + sz / 2), (-x, y, z0 + sz / 2)]
    fs = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.update()
    return me


def _hand_props(st: Stage) -> None:
    """Props held in a hand while a gesture runs (gesture ``prop``; e.g. ``card_reveal``'s score card): built
    once per cue, parented to the hand bone so they follow the arm, posed upright and facing the main camera
    at the middle of the hold, and shown (scale keys) only while the gesture runs."""
    import re
    import bpy
    from mathutils import Vector
    st.hand_props = []
    ctrl = getattr(st, "ctrl", None)
    if ctrl is None:
        return
    perf = st.doc.get("performance") or []
    coll = None
    for a in st.actors:
        for n, cu in enumerate(ctrl.cues.get(a.id, [])):
            spec = cu.gdef.get("prop")
            if not isinstance(spec, dict) or spec.get("kind") != "card":
                continue
            side = cu.side if cu.side in ("left", "right") else "right"
            if f"{side}Hand" not in a.bones:
                _warn(st, "W_BACKEND_UNSUPPORTED", cu.source or "/performance", f"{a.id} has no {side} hand bone "
                      "to hold the card.", got=cu.name)
                continue
            m = re.match(r"/performance/(\d+)$", str(cu.source or ""))
            over = perf[int(m.group(1))].get("card") if m and int(m.group(1)) < len(perf) else None
            over = over if isinstance(over, dict) else {}
            text = str(over.get("text", spec.get("text", "10")))[:8]
            w, h = (float(v) for v in spec.get("size", [0.3, 0.22]))
            lift, fwd_m = float(spec.get("lift_m", 0.12)), float(spec.get("forward_m", 0.04))
            if coll is None:
                coll = bpy.data.collections.new("Stage hand props")
                st.scene.collection.children.link(coll)
            name = f"card.{a.id}.{n}"
            card = bpy.data.objects.new(name, _box_mesh(name, w, 0.006, h))
            card.data.materials.append(_flat_material(name + " face", over.get("color") or spec.get("color")
                                                      or [0.92, 0.92, 0.9]))
            handle = bpy.data.objects.new(name + ".handle", _box_mesh(name + ".handle", 0.022, 0.014, lift + 0.04,
                                                                      z0=-h / 2 - lift / 2 + 0.02))
            handle.data.materials.append(_flat_material(name + " handle", [0.03, 0.03, 0.035], roughness=0.5))
            label = _card_text_object(name + ".text", text, 0.62 * h, over.get("text_color") or spec.get("text_color")
                                      or [0.02, 0.02, 0.025])
            label.location = (0.0, 0.0036, 0.0)
            label.rotation_euler = (math.pi / 2, 0.0, math.pi)
            for o in (card, handle, label):
                coll.objects.link(o)
            handle.parent = label.parent = card
            # pose the actor at the middle of the hold, then hang the card on the hand bone there
            t_mid = 0.5 * (cu.t_peak + cu.t_hold_end)
            a.apply(ctrl.evaluate(t_mid)[a.id])
            bpy.context.view_layer.update()
            hp = Vector(_hand_point(a)["hand_" + side[0]])
            cam = Vector(st.targets.get("camera") or [0.0, 7.0, 1.7])
            d = cam - hp
            d.z = 0.0
            d = d.normalized() if d.length > 1e-6 else Vector((0.0, 1.0, 0.0))
            up = Vector((0.0, 0.0, 1.0))
            x = d.cross(up)
            centre = hp + up * (lift + h / 2) + d * fwd_m
            from mathutils import Matrix
            W = Matrix((
                (x.x, d.x, up.x, centre.x),
                (x.y, d.y, up.y, centre.y),
                (x.z, d.z, up.z, centre.z),
                (0.0, 0.0, 0.0, 1.0)))
            card.parent = a.rig
            card.parent_type = "BONE"
            card.parent_bone = a.bones[f"{side}Hand"]
            bpy.context.view_layer.update()
            card.matrix_world = W
            bpy.context.view_layer.update()
            base_scale = card.scale.copy()
            t_on, t_off = cu.t, cu.t_end - 0.15
            shown = []
            for f in st.baked:
                t = f / st.fps
                on = t_on <= t <= t_off
                card.scale = base_scale if on else base_scale * 0.0
                card.keyframe_insert("scale", frame=f)
                if on and f in st.frames:
                    shown.append(f)
            _constant_keys(card, lambda dp: dp == "scale")
            st.hand_props.append({"actor": a.id, "kind": "card", "gesture": cu.name, "side": side, "text": text,
                                  "cue": cu.source, "time": [round(t_on, 3), round(t_off, 3)], "frames": shown,
                                  "pose_time": round(t_mid, 3)})
    if st.hand_props:
        # the bake loop's last pose wins again (the cards were posed at their hold times)
        for f in st.baked[-1:]:
            st.scene.frame_set(f)
