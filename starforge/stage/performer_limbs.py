"""Legs, arms and fingers of one evaluated moment (part of ``PerformanceController``)."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from . import ik
from .ik import (
    qconj, qidentity, qmul, qnormalize, qrot, quat_align, quat_axis_angle, quat_between, quat_from_rotvec, normalize,
    vec)
from .performer_rig import _clamp, _Cue, _euler, _mirror_axial, _mirror_dir, _Rig, ArmPose, FINGERS, SIDES


class LimbPosing:
    """Legs, arms and fingers of ``PerformanceController``."""

    # legs ----------------------------------------------------------------------------------
    def _legs(self, r: _Rig, q: dict, root_off: np.ndarray, stance: Mapping):
        hips_q = q.get("hips", qidentity())
        inv_h = qconj(hips_q)
        legs = stance.get("legs")
        for s in SIDES:
            ul, ll, ft = f"{s}UpperLeg", f"{s}LowerLeg", f"{s}Foot"
            if ul not in r.J:
                continue
            if legs:
                W = quat_from_rotvec(_euler(legs.get("upper", [0, 0, 0]), s))
                lower_local = quat_from_rotvec(_euler(legs.get("lower", [0, 0, 0]), s))
            else:
                L = r.leg_len.get(s, 0.9 * r.scale)
                phi = math.asin(_clamp(root_off[0] / L, -0.3, 0.3))
                W = quat_axis_angle((0, 1, 0), phi)
                lower_local = qidentity()
            q[ul] = qmul(inv_h, W)
            if ll in r.J:
                q[ll] = lower_local
            if ft in r.J:
                # keep the foot level: undo thigh + shin world rotation
                q[ft] = qconj(qmul(W, lower_local))

    # arms ----------------------------------------------------------------------------------
    def _frame_q(self, Q: Mapping, which: str) -> np.ndarray:
        for b in ("upperChest", "chest", "spine", "hips"):
            if b in Q:
                return Q[b]
        return qidentity()

    def _arm(self, r: _Rig, side: str, t: float, q: dict, Q: dict, pos: dict, cues, stance):
        a = r.arm[side]
        S = pos[a["U"]]
        Qpar = Q[a["shoulder"]] if a["shoulder"] else Q.get(r.parent[a["U"]], qidentity())
        # actor frame (with root yaw only)
        root_yaw_q = qmul(Q["hips"], qconj(q.get("hips", qidentity())))
        Qf_chest = self._frame_q(Q, "chest")
        frames = {"actor": root_yaw_q, "chest": Qf_chest}
        ctx = dict(r=r, side=side, a=a, S=S, Q=Q, pos=pos, frames=frames)

        base_spec = stance.get("arm") or {}
        if r.seat == "desk" and stance.get("desk_arm") and r.desk and r.desk.get("usable")                 and max(self._desk_lean_deg(r, s) for s in SIDES if s in r.arm) <=                 self.rules["seats"].get("max_rest_lean_deg", 10.0):
            base_spec = stance["desk_arm"]
        base = self._arm_pose_from_spec(ctx, base_spec, None)
        if base is None:
            base = self._arm_pose_from_spec(ctx, self.library["base_stances"]["stand"]["arm"], None)
        # idle drift
        ip = self.idle_params[r.id]["arm"]
        k = 0 if side == "left" else 2
        drift = math.radians(self.rules["idle"]["arm_drift_deg"])
        ax_lat = qrot(root_yaw_q, np.array([1.0, 0, 0]))
        rot1 = quat_axis_angle(ax_lat, -drift * math.sin(2 * math.pi * t / ip[k][0] + ip[k][1]))
        rot2 = quat_axis_angle(ax_lat, -drift * 1.6 * math.sin(2 * math.pi * t / ip[k + 1][0] + ip[k + 1][1]))
        base.d1 = qrot(rot1, base.d1)
        base.d2 = qrot(rot2, qrot(rot1, base.d2))
        if base.Qu is not None:
            base.Qu = qmul(rot1, base.Qu)

        pose = base
        for cu, (arm_scale, add_scale) in cues:
            arm_keys = []
            for key_name, key, knots in cu.keys:
                spec = self._arm_spec_for(key, cu, side)
                if spec is None:
                    continue
                arm_keys.append((key, spec, knots))
            if not arm_keys:
                continue
            fs = cu.spring_scale
            for key, spec, knots in arm_keys:
                target_pose = self._arm_pose_from_spec(ctx, spec, cu)
                if target_pose is None:
                    continue
                contact = bool((spec.get("ik") or {}).get("contact"))
                hi = 1.0 if contact else None
                aw = arm_scale * float(key.get("arm_weight", 1.0))
                wu = self._filtered(knots, t, "upper_arm", fs, hi) * aw
                wf = self._filtered(knots, t, "forearm", fs, hi) * aw
                wh = self._filtered(knots, t, "hand", fs, hi) * aw
                wfi = _clamp(self._filtered(knots, t, "fingers", fs), 0.0, 1.0) * aw
                pose = pose.blend(target_pose, wu, wf, wh, wfi)
            # arm oscillations
            for osc in cu.gdef.get("osc") or []:
                ch = str(osc.get("channel", ""))
                if not ch.startswith("arm."):
                    continue
                if cu.side not in (side, "both"):
                    continue
                v = math.radians(self._osc_value(cu, osc, t) * add_scale)
                if osc.get("twist"):
                    pose.twist += v * a["sgn"]
                    continue
                axis = qrot(Qf_chest, _mirror_axial(osc.get("axis", [1, 0, 0]), side))
                rq = quat_axis_angle(axis, v)
                if ch == "arm.upper":
                    pose.d1 = qrot(rq, pose.d1)
                pose.d2 = qrot(rq, pose.d2)
            # finger sequences (counting)
            seq = cu.gdef.get("fingers_seq")
            if seq and cu.side in (side, "both"):
                n = max(1, min(len(seq), cu.count or 3))
                span = max(0.2, cu.t_hold_end - cu.t_peak)
                k = int(_clamp((t - cu.t_peak) / span * n, 0, n - 1)) if t > cu.t_peak else 0
                shape = self._finger_shape(seq[k])
                if k > 0:
                    # each count flicks over ~0.12 s instead of snapping the fingers in one frame
                    s = ik.smoothstep((t - (cu.t_peak + k * span / n)) / 0.12)
                    prev = self._finger_shape(seq[k - 1])
                    shape = {f: list(np.asarray(prev[f], dtype=float) + (np.asarray(shape[f], dtype=float)
                                                                          - np.asarray(prev[f], dtype=float)) * s)
                             for f in shape}
                wfi = _clamp(ik.pwl(cu.keys[-1][2], t), 0, 1)
                for f in pose.curls:
                    pose.curls[f] = np.asarray(pose.curls[f]) + (np.asarray(shape[f]) - np.asarray(pose.curls[f])) * wfi

        ql, qlow, qh = self._arm_local(r, side, Qpar, pose)
        q[a["U"]] = ql
        q[a["L"]] = qlow
        q[a["H"]] = qh
        self._fingers(r, side, q, pose.curls)

    def _arm_spec_for(self, key: Mapping, cu: _Cue, side: str) -> Mapping | None:
        if cu.side == "both":
            if side == "right" and "arm_r" in key:
                return key["arm_r"]
            if side == "left" and "arm_l" in key:
                return key["arm_l"]
            return key.get("arms")
        if side == cu.side:
            return key.get("arm") or key.get("arms")
        other = key.get("arm_other")
        if other is not None:
            return other
        return key.get("arms")

    def _finger_shape(self, name) -> dict:
        shapes = self.library["finger_shapes"]
        sh = shapes.get(name) or shapes["relaxed"]
        return {f: list(sh.get(f, [0, 0, 0])) for f in (*FINGERS, "thumb")} | {
            "splay": list(sh.get("splay", [0, 0, 0, 0])), "thumb_in": [float(sh.get("thumb_in", 0.0))]}

    def _anchor(self, ctx, at: str, cu: _Cue | None) -> tuple[np.ndarray, np.ndarray] | None:
        """(point, frame quat for offsets) in the actor frame."""
        r, side, Q, pos = ctx["r"], ctx["side"], ctx["Q"], ctx["pos"]
        fr = ctx["frames"]
        if at == "target":
            tp = self._target_pos(cu.target if cu else None)
            if tp is None:
                tp = self._target_pos("camera")
            if tp is None:
                tp = r.to_world(r.eye + np.array([0, 3.0, 0]))
            return r.to_actor(tp), fr["actor"]
        if at == "desk":
            p, _ = self._desk_point(r, side)
            return p, fr["actor"]
        if at == "face":
            return pos["head"] + qrot(Q["head"], r.eye_offset_head), Q["head"]
        if at == "chin":
            return pos["head"] + qrot(Q["head"], r.chin_offset), Q["head"]
        if at in ("midline", "chest"):
            b = "upperChest" if "upperChest" in pos else "chest" if "chest" in pos else "spine"
            return pos[b], fr["chest"]
        if at == "belly":
            b = "spine" if "spine" in pos else "hips"
            return pos[b] + qrot(fr["chest"], np.array([0, 0.13 * r.scale, 0])), fr["chest"]
        if at == "hip":
            ul = f"{side}UpperLeg"
            return (pos[ul] if ul in pos else pos["hips"]), fr["actor"]
        if at == "thigh":
            ul, ll = f"{side}UpperLeg", f"{side}LowerLeg"
            if ul in pos and ll in pos:
                return 0.45 * pos[ul] + 0.55 * pos[ll], fr["actor"]
            return pos["hips"], fr["actor"]
        return None

    def _arm_pose_from_spec(self, ctx, spec: Mapping, cu: _Cue | None) -> ArmPose | None:
        r, side, a, S = ctx["r"], ctx["side"], ctx["a"], ctx["S"]
        armr = self.rules["arm"]
        frame_q = ctx["frames"].get(spec.get("frame", "chest"), ctx["frames"]["chest"])
        hand_spec = spec.get("hand") or {}
        target_world = None
        if cu is not None and cu.target is not None:
            target_world = self._target_pos(cu.target)
        if "ik" in spec:
            iks = spec["ik"]
            anc = self._anchor(ctx, iks.get("at", "target"), cu)
            if anc is None:
                return None
            point, oq = anc
            off = _mirror_dir(iks.get("offset", [0, 0, 0]), side) * r.scale
            point = point + qrot(oq, off)
            L = a["l1"] + a["l2"]
            if iks.get("at") == "target" and not iks.get("contact"):
                d = point - S
                dist = float(np.linalg.norm(d))
                dn = normalize(d, (0, 1, 0))
                dn_chest = qrot(qconj(frame_q), dn)
                if dn_chest[1] < armr["max_back_y"]:
                    dn_chest[1] = armr["max_back_y"]
                    dn = qrot(frame_q, normalize(dn_chest))
                wrist = S + dn * min(dist, float(iks.get("reach", armr["point_reach"])) * L)
                aim_dir = dn
            else:
                if iks.get("standoff"):
                    dn = normalize(point - S, (0, 1, 0))
                    point = point - dn * float(iks["standoff"]) * r.scale
                aim_dir = normalize(point - S, (0, 1, 0))
                # contact point is the palm; the IK end is the wrist
                R_hand = self._hand_abs(ctx, hand_spec, frame_q, point if target_world is None else r.to_actor(target_world), point)
                if R_hand is not None and iks.get("contact"):
                    pc = float(self.rules["arm"].get("palm_center", 0.8)) * a["hand_len"] * a["f0"]
                    thick = 0.016 * r.scale
                    n_now = qrot(R_hand, a["n0"])
                    wrist = point - qrot(R_hand, pc) - n_now * thick
                else:
                    wrist = point
            pole_dir = _mirror_dir(iks.get("pole", [0.55, -0.3, -0.8]), side)
            pole = S + qrot(frame_q, normalize(pole_dir)) * 0.5
            mid, end, _ = ik.solve_two_bone(S, a["l1"], a["l2"], wrist, pole,
                                            max_reach=armr["reach_fraction"])
            d1 = normalize(mid - S)
            d2 = normalize(end - mid)
            hand_ctx_target = r.to_actor(target_world) if target_world is not None else S + aim_dir * 3
            R_hand = self._hand_abs(ctx, hand_spec, frame_q, hand_ctx_target, end)
        else:
            if "upper" not in spec or "fore" not in spec:
                return None
            d1 = qrot(frame_q, normalize(_mirror_dir(spec["upper"], side)))
            d2 = qrot(frame_q, normalize(_mirror_dir(spec["fore"], side)))
            hand_ctx_target = r.to_actor(target_world) if target_world is not None else None
            R_hand = None
            if "palm" in hand_spec or "point_at" in hand_spec:
                wrist_guess = S + d1 * a["l1"] + d2 * a["l2"]
                R_hand = self._hand_abs(ctx, hand_spec, frame_q, hand_ctx_target, wrist_guess)
        hinge = self._hinge_for(a, d1, d2)
        Qu, Ql0 = self._upper_lower(a, d1, d2, hinge=hinge)
        if R_hand is None:
            R_hand = qmul(Ql0, self._hand_rel(a, side, hand_spec))
        q_hand = qmul(qconj(Ql0), R_hand)
        twist_axis = a["b0"]
        swing, tw = ik.swing_twist(q_hand, twist_axis)
        tw_ang = 2 * math.atan2(float(np.dot(tw[1:], twist_axis)), float(tw[0]))
        if tw_ang > math.pi:
            tw_ang -= 2 * math.pi
        share = armr["forearm_twist_share"]
        fore_tw = _clamp(tw_ang * share, -math.radians(armr["max_forearm_twist_deg"]),
                         math.radians(armr["max_forearm_twist_deg"]))
        resid = qmul(quat_axis_angle(twist_axis, -fore_tw), q_hand)
        resid = self._clamp_wrist(a, resid)
        curls = self._finger_shape(spec.get("fingers", "relaxed"))
        return ArmPose(d1, d2, fore_tw, resid, curls, Qu)

    def _clamp_wrist(self, a, q_local):
        armr = self.rules["arm"]
        swing, tw = ik.swing_twist(q_local, a["b0"])
        ang = ik.quat_angle(swing)
        lim = math.radians(armr["max_wrist_swing_deg"])
        if ang > lim:
            swing = ik.qpow(swing, lim / ang)
        tang = ik.quat_angle(tw)
        tl = math.radians(armr["max_wrist_twist_deg"])
        if tang > tl:
            tw = ik.qpow(tw, tl / tang)
        return qnormalize(qmul(swing, tw))

    def _hand_rel(self, a, side, hs: Mapping) -> np.ndarray:
        flex = math.radians(float(hs.get("flex", 0.0)))
        dev = math.radians(float(hs.get("dev", 0.0)))
        twist = math.radians(float(hs.get("twist", 0.0)))
        q_tw = quat_axis_angle(a["b0"], twist * a["sgn"])
        q_fx = quat_axis_angle(ik.cross(a["f0"], a["n0"]), flex)
        q_dv = quat_axis_angle(ik.cross(a["f0"], a["thumb_side"]), dev)
        return qmul(q_tw, qmul(q_fx, q_dv))

    def _hand_abs(self, ctx, hs: Mapping, frame_q, target_actor, wrist) -> np.ndarray | None:
        side, a = ctx["side"], ctx["a"]
        if "palm" not in hs and "point_at" not in hs:
            return None
        palm = qrot(frame_q, normalize(_mirror_dir(hs.get("palm", [0, 0, -1]), side)))
        if hs.get("point_at") and target_actor is not None:
            fingers = normalize(vec(target_actor) - vec(wrist), (0, 1, 0))
        elif "fingers" in hs:
            fingers = qrot(frame_q, normalize(_mirror_dir(hs["fingers"], side)))
        else:
            fingers = normalize(ik.cross(palm, (1, 0, 0)), (0, 1, 0))
        return quat_align(a["f0"], a["n0"], fingers, palm)

    def _hinge_for(self, a, d1, d2):
        armr = self.rules["arm"]
        side_sgn = a["sgn"]
        pit = _mirror_dir(armr["pit_preference"], "right" if side_sgn > 0 else "left")
        pit_perp = ik.project_perp(normalize(pit), d1)
        if np.linalg.norm(pit_perp) < 1e-3:
            pit_perp = ik.project_perp(np.array([0, 0, 1.0]), d1)
        h_pref = normalize(ik.cross(d1, normalize(pit_perp)))
        bend = math.acos(_clamp(float(np.dot(normalize(d1), normalize(d2))), -1, 1))
        cr = ik.cross(d1, d2)
        hb = math.radians(armr["hinge_blend_deg"])
        if np.linalg.norm(cr) > 1e-6:
            h_bend = normalize(cr)
            d1n = normalize(d1)
            phi = math.atan2(float(np.dot(ik.cross(h_pref, h_bend), d1n)), float(np.dot(h_pref, h_bend)))
            w = ik.smoothstep(bend / hb)
            return normalize(qrot(quat_axis_angle(d1n, phi * w), h_pref), h_bend)
        return h_pref

    def _upper_lower(self, a, d1, d2, hinge=None):
        h = None
        if hinge is not None:
            hp = ik.project_perp(hinge, d1)
            if np.linalg.norm(hp) > 1e-6:
                h = normalize(hp)
        if h is None:
            h = self._hinge_for(a, d1, d2)
        Qu = quat_align(a["a0"], a["h0"], d1, h)
        Ql0 = qmul(quat_between(qrot(Qu, a["b0"]), d2), Qu)
        return Qu, Ql0

    def _arm_local(self, r: _Rig, side: str, Qpar, pose: ArmPose):
        a = r.arm[side]
        if pose.Qu is not None:
            Qu = qnormalize(pose.Qu)
            Ql0 = qmul(quat_between(qrot(Qu, a["b0"]), pose.d2), Qu)
        else:
            Qu, Ql0 = self._upper_lower(a, pose.d1, pose.d2)
        Ql = qmul(Ql0, quat_axis_angle(a["b0"], pose.twist))
        ql = qmul(qconj(Qpar), Qu)
        qlow = qmul(qconj(Qu), Ql)
        return qnormalize(ql), qnormalize(qlow), qnormalize(pose.wrist)

    def _fingers(self, r: _Rig, side: str, q: dict, curls: Mapping):
        a = r.arm[side]
        n0 = a["n0"]
        splay = curls.get("splay", [0, 0, 0, 0])
        for fname, (chain, dirs) in a["fingers"].items():
            vals = curls.get(fname, [0, 0, 0])
            for i, b in enumerate(chain[-3:]):
                fdir = dirs[len(chain) - min(3, len(chain)) + i]
                ang = math.radians(float(vals[min(i, 2)]))
                if fname == "thumb":
                    # thumbs fold across the palm toward the little finger
                    axis = normalize(ik.cross(fdir, n0 - 0.5 * a["thumb_side"]), (0, 0, 1))
                    if i == 0:
                        tin = math.radians(float(curls.get("thumb_in", [0.0])[0]))
                        qin = quat_axis_angle(normalize(ik.cross(fdir, a["f0"]), (0, 0, 1)), tin)
                        q[b] = qnormalize(qmul(quat_axis_angle(axis, ang), qin))
                        continue
                else:
                    axis = normalize(ik.cross(fdir, n0), (0, 0, 1))
                qq = quat_axis_angle(axis, ang)
                if i == 0 and fname in FINGERS:
                    # positive splay spreads the finger away from the thumb (about the palm normal)
                    sp = math.radians(float(splay[FINGERS.index(fname)]))
                    qq = qmul(quat_axis_angle(n0, -sp * a["sgn"]), qq)
                q[b] = qnormalize(qq)
