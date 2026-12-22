"""Camera pass of a stage render: shots framed on the animated presenters, their hands and the desk, and how they hold
their heads."""
from __future__ import annotations

import math

from .render_job import _warn, Stage
from .pass_layout import wide_overrides


def _actor_mark(st: Stage, actor_id: str) -> dict:
    """The mark as the controller sees it: layout shift (trench / apple box) applied, 'desk' stance when
    the presenter stands at a desk."""
    mark = dict(st.anchors["marks"][st.mark_of[actor_id]])
    dz = st.layout_shift.get(actor_id, 0.0)
    if dz:
        p = list(mark["position"])
        p[2] = float(p[2]) + dz
        mark["position"] = p
    if actor_id in st.desk_of and mark.get("seat", "stand") == "stand":
        mark["seat"] = "desk"
    return mark


def _subject(st: Stage, a, delta_head, delta_hips, yaw: float) -> dict:
    m = st.measure[a.id]
    mark = st.anchors["marks"][st.mark_of[a.id]]
    add = lambda p, d: [p[i] + d[i] for i in range(3)]  # noqa: E731
    return {"id": a.id, "eye": add(m["eye"], delta_head), "head_top": add(m["head_top"], delta_head),
            "chin": add(m["chin"], delta_head), "hip": add(m["hip"], delta_hips),
            "shoulder_width": m["shoulder_width"], "facing_deg": float(mark.get("facing_deg", 0.0)) + yaw}


def _animated_subjects(st: Stage, t0: float, t1: float) -> dict:
    """Mean animated landmarks of every actor over the program samples in ``[t0, t1)``."""
    rows = [s for s in st.samples if t0 - 1e-9 <= s["t"] < t1] or \
        [min(st.samples, key=lambda s: abs(s["t"] - 0.5 * (t0 + t1)))]
    out = {}
    for a in st.actors:
        rest = st.rest_joint[a.id]
        dh = [sum(r[a.id]["head"][i] - rest["head"][i] for r in rows) / len(rows) for i in range(3)]
        dp = [sum(r[a.id]["hips"][i] - rest["hips"][i] for r in rows) / len(rows) for i in range(3)] \
            if "hips" in rest else [0.0, 0.0, 0.0]
        yaw = sum(r[a.id]["yaw_deg"] for r in rows) / len(rows)
        out[a.id] = _subject(st, a, dh, dp, yaw)
        if all("posed" in r[a.id] for r in rows):
            # the face points of the posed head (a turned head moves its eye sideways, a nod moves it down)
            for k in ("eye", "head_top", "chin"):
                out[a.id][k] = [sum(r[a.id]["posed"][k][i] for r in rows) / len(rows) for i in range(3)]
        for k in ("hand_l", "hand_r", "arm_l", "arm_r"):
            # everywhere the hand / forearm (elbow to hand) goes during the shot, not its mean position: a
            # gesturing arm must be wholly in or out of the frame for the whole shot
            seg = "seg_" + k[-1] if k.startswith("arm") else k
            pts = []
            for r in rows:
                h = r[a.id].get("hands") or {}
                if seg in h:
                    pts.extend(h[seg] if seg.startswith("seg") else [h[seg]])
                elif k in h:
                    pts.append(h[k])
            box = occluder_box(pts)
            if box:
                out[f"{a.id}.{k}"] = box
        arms = [p for r in rows for p in r[a.id].get("arms") or ()]
        if arms:
            # elbows and hands: how far they reach sideways of the head (a group shot keeps them in frame)
            f = math.radians(float(out[a.id]["facing_deg"]))
            sx, sy = math.cos(f), math.sin(f)
            e = out[a.id]["eye"]
            out[a.id]["arm_half_width"] = round(max(abs((p[0] - e[0]) * sx + (p[1] - e[1]) * sy) for p in arms), 4)
        hd = [sum(r[a.id].get("head_dir", [0, 1, 0])[i] for r in rows) / len(rows) for i in range(2)]
        n = math.hypot(hd[0], hd[1])
        if n > 1e-3:                       # where the face points over the shot (framing follows it)
            e = out[a.id]["eye"]
            out[a.id]["gaze"] = [e[0] + 3.0 * hd[0] / n, e[1] + 3.0 * hd[1] / n, e[2]]
    return out


HAND_BOX_M = 0.16          # a presenter's hand as a framing occluder box (m)


def _hand_point(a) -> dict:
    """Current world centre of each hand (wrist + half way to the middle finger root when it exists)."""
    out = {}
    for side, k in (("left", "hand_l"), ("right", "hand_r")):
        if f"{side}Hand" not in a.bones:
            continue
        w = a.world_bone_head(f"{side}Hand")
        tip = a.world_bone_head(f"{side}MiddleProximal") if f"{side}MiddleProximal" in a.bones else w
        out[k] = [float(0.5 * (w[i] + tip[i])) for i in range(3)]
        if f"{side}LowerArm" in a.bones:          # the forearm too (an arm poking in from a frame edge)
            e = a.world_bone_head(f"{side}LowerArm")
            out["arm_" + k[-1]] = [float(0.5 * (w[i] + e[i])) for i in range(3)]
            seg = [[float(v) for v in e], [float(v) for v in w], out[k]]
            if f"{side}UpperArm" in a.bones:      # the whole arm hangs off the shoulder: shoulder to hand
                seg.insert(0, [float(v) for v in a.world_bone_head(f"{side}UpperArm")])
            out["seg_" + k[-1]] = seg
    return out


def union_box(boxes) -> dict:
    """The box ``{center, size: [x, z], depth: y}`` around prop boxes (``depth`` defaults to 0.7 x width,
    as in ``framing``)."""
    pts = []
    for b in boxes:
        c, (w, h) = b["center"], b["size"]
        d = float(b.get("depth", 0.7 * float(w)))
        pts += [[c[0] - w / 2, c[1] - d / 2, c[2] - h / 2], [c[0] + w / 2, c[1] + d / 2, c[2] + h / 2]]
    return occluder_box(pts, pad=0.0)


def occluder_box(points, pad: float = HAND_BOX_M) -> dict | None:
    """A framing occluder covering ``points`` (e.g. a forearm's elbow, wrist and hand over a shot): the
    axis-aligned box around them grown by ``pad`` (``{center, size: [x, z], depth: y}``)."""
    pts = [p for p in points if p is not None]
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    return {"center": [round(0.5 * (lo[i] + hi[i]), 5) for i in range(3)],
            "size": [round(hi[0] - lo[0] + pad, 5), round(hi[2] - lo[2] + pad, 5)],
            "depth": round(hi[1] - lo[1] + pad, 5)}


def _rest_hand(st: Stage, a, k: str) -> list | None:
    """Mean hand/forearm position over the program samples (None when it was never sampled)."""
    pts = [s[a.id]["hands"][k] for s in getattr(st, "samples", []) if k in (s[a.id].get("hands") or {})]
    if pts:
        return [sum(p[i] for p in pts) / len(pts) for i in range(3)]
    return None


def _camera_setup(st: Stage) -> dict:
    """Camera events (with the set-aware wide and desk-medium framings), the rest subjects (actors, props,
    screens), the line of action, aspect and the occluder ids every shot must show whole or not at all."""
    rest = {a.id: _subject(st, a, [0, 0, 0], [0, 0, 0], 0.0) for a in st.actors}
    wide = wide_overrides(st.set_spec, st.anchors["marks"], max(s["head_top"][2] for s in rest.values()))
    events = []
    for e in st.doc.get("events") or []:
        if e.get("type") != "camera":
            continue
        name = str(e.get("shot") or e.get("camera") or "").lower()
        if wide and name in ("ext_wide", "wide"):
            e = {**e, "framing": {**wide, **(e.get("framing") or {})}}
        dm = desk_medium_overrides(e, st)
        if dm and not e.get("framing"):
            e = {**e, "framing": dm}
        events.append(e)
    st.wide_overrides = wide
    subjects = dict(rest)
    for pid, p in st.props.items():
        if isinstance(p, dict) and "center" in p:
            subjects[pid] = p
    for name, s in (st.anchors.get("screens") or {}).items():
        # screen: true -> an insert frames it square-on and whole (framing.screen_insert_rules)
        subjects.setdefault(name, {"center": s["center"], "size": s["size"], "normal": s["normal"], "screen": True})
    if st.primary_screen:
        s = st.anchors["screens"][st.primary_screen]
        subjects.setdefault("photo", {"center": s["center"], "size": s["size"], "normal": s["normal"]})
    marks = st.anchors["marks"]
    xs = [float(m["position"][0]) for m in marks.values()]
    ys = [float(m["position"][1]) for m in marks.values()]
    line = {"origin": [sum(xs) / len(xs), sum(ys) / len(ys), 0.0], "direction": [1.0, 0.0, 0.0]}
    occluders = [a.id for a in st.actors]
    if "fan" in subjects and "dial" in subjects:
        # one desk assembly: an insert of the fan frames its dial too (a dial cut by the frame edge, or a
        # tighter fan insert that slices it, reads as a mistake); each stays the other's occluder in every
        # other shot under a "<owner>.<part>" id, which a shot of the owner ignores
        fan, dial = subjects["fan"], subjects["dial"]
        subjects["fan.dial"], subjects["dial.fan"] = dict(dial), dict(fan)
        subjects["fan"] = {**union_box([fan, dial]), "normal": fan.get("normal", [0.0, 1.0, 0.0])}
        occluders += ["fan.dial", "dial.fan"]
    else:
        occluders += [p for p in ("fan", "dial") if p in subjects]
    return {"events": events, "subjects": subjects, "rest": rest, "line": line,
            "aspect": st.resolution[0] / st.resolution[1], "occluders": occluders}


def desk_medium_overrides(event: dict, st: Stage) -> dict | None:
    """A medium single of a presenter standing at a desk cuts low enough to hold both hands and the desk
    edge (instead of slicing the planted hands through the wrists at the waist line)."""
    from starforge.stage import framing, moves
    if framing.canonical_shot(str(event.get("shot") or "")) not in ("med_single", None):
        return None
    ids = {a.id: {"eye": [0, 0, 1.6]} for a in st.actors}
    r = moves.resolve_shot(event, ids)
    if r["shot_type"] != "med_single" or len(r["subjects"]) != 1:
        return None
    d = (getattr(st, "desk_of", {}) or {}).get(r["subjects"][0])
    if not d:
        return None
    return {"bottom_z": round(float(d["top_z"]) - 0.1, 4), "bottom_frac": 1.0}


def glance_hints(st: Stage) -> dict:
    """Which props each presenter's single shots show: ``{actor: [{t0, t1, shot, visible}]}`` for the
    controller (a prop glance in a single that does not show the prop becomes a subtle glance). Framed on
    the rest landmarks, before the animation exists (the final camera follows the animated heads, which
    the subtle glance hardly moves)."""
    from starforge.stage import framing, moves
    from starforge.stage.controller import load_rules
    sub = ((load_rules().get("gaze") or {}).get("prop_glance") or {}).get("subtle") or {}
    shots = set(sub.get("shots") or ("med_single", "mcu_single", "cu_single", "ecu_reaction"))
    need = float(sub.get("min_inside", 0.6))
    cs = _camera_setup(st)
    props = {k: v for k, v in cs["subjects"].items() if isinstance(v, dict) and "center" in v and k in st.props}
    out: dict = {}
    for c in moves.plan_cuts(cs["events"], duration=st.duration):
        r = moves.resolve_shot(c["event"], cs["subjects"])
        if r["shot_type"] not in shots or len(r["subjects"]) != 1 or r["subjects"][0] not in cs["rest"]:
            continue
        aid = r["subjects"][0]
        try:
            spec = framing.frame_shot(r["shot_type"], [dict(cs["rest"][aid], id=aid)], aspect=cs["aspect"],
                                      line_of_action=cs["line"], camera_zone=st.anchors.get("camera_zone"),
                                      overrides=c["event"].get("framing") or None)
        except framing.FramingError:
            continue
        vis = [pid for pid, p in props.items() if framing.inside_fraction(spec, p, cs["aspect"]) >= need]
        out.setdefault(aid, []).append({"t0": c["time"], "t1": c["until"], "shot": r["shot_type"], "visible": vis})
    return out


def pass_camera(st: Stage) -> None:
    """5. Camera track framed on the animated landmarks (per shot), baked to keys with hard cuts."""
    from starforge.stage import bpy_camera, moves
    cs = _camera_setup(st)
    events, subjects, line, aspect = cs["events"], cs["subjects"], cs["line"], cs["aspect"]
    occluders = list(cs["occluders"])
    # every presenter's hands are occluders too (a hand poking into an insert or another presenter's
    # single at the frame edge); a shot's own subject's hands are left to its bottom cut
    for a in st.actors:
        for k in ("hand_l", "hand_r", "arm_l", "arm_r"):
            c = _rest_hand(st, a, k)
            if c is None:
                continue
            subjects[f"{a.id}.{k}"] = {"center": c, "size": [HAND_BOX_M, HAND_BOX_M]}
            occluders.append(f"{a.id}.{k}")
    st.track = moves.plan_camera_track(events, subjects, fps=st.fps, duration=st.duration, aspect=aspect,
                                       line_of_action=line, camera_zone=st.anchors.get("camera_zone"),
                                       subjects_at=lambda t0, t1: _animated_subjects(st, t0, t1),
                                       occluders=occluders)
    for e in st.track:
        if not e["resolved"] and e["cut"]:
            _warn(st, "W_BACKEND_UNSUPPORTED", "/events", f"Camera {e['camera_id']!r} could not be framed; "
                  "showing ext_wide.", got=e["camera_id"])
    entries = [st.track[min(f, len(st.track) - 1)] for f in st.baked]
    entries = [dict(e, frame=f) for e, f in zip(entries, st.baked)]
    st.camera = bpy_camera.bake_track(st.scene, entries, name="Stage camera")
    st.perf_qa = performance_qa(st)


def _speaker_at(st: Stage, t: float) -> str | None:
    for ln in st.lines:
        if ln["start"] <= t < ln["start"] + ln["duration"]:
            return str(ln["speaker"]).lower()
    return None


def performance_qa(st: Stage) -> dict:
    """Head-pitch guard: a speaking presenter framed in a single (med/mcu/cu/ecu) must not point the face
    more than ``qa.head_pitch_down_max_deg`` below the horizontal (a broken-neck read)."""
    from starforge.stage.controller import load_rules
    q = load_rules().get("qa") or {}
    lim = float(q.get("head_pitch_down_max_deg", 25.0))
    rlim = float(q.get("head_roll_max_deg", 10.0))
    cmin = float(q.get("collar_clearance_min_m", 0.012))
    cfrac = float(q.get("collar_clearance_frac", 0.5))
    shots = set(q.get("shots") or ("med_single", "mcu_single", "cu_single", "ecu_reaction"))
    flagged, rolled, buried, worst, worst_roll, worst_clear = [], [], [], {}, {}, {}
    rest_clear = {k: (v or {}).get("rest_clearance") for k, v in (getattr(st, "collar", {}) or {}).items()}
    for f in st.frames:
        e = st.track[min(f, len(st.track) - 1)]
        spk = _speaker_at(st, f / st.fps)
        pitches = st.head_pitch.get(f, {})
        rolls = (getattr(st, "head_roll", {}) or {}).get(f, {})
        clear = (getattr(st, "collar_clear", {}) or {}).get(f, {})
        for aid, p in pitches.items():
            worst[aid] = min(worst.get(aid, 0.0), p)
        for aid, r in rolls.items():
            worst_roll[aid] = max(worst_roll.get(aid, 0.0), abs(r))
        for aid, c in clear.items():
            worst_clear[aid] = min(worst_clear.get(aid, 9.0), c)
        framed = set(e.get("subjects") or []) if e["shot"] in shots else set()
        if spk and spk in framed and pitches.get(spk, 0.0) < -lim:
            flagged.append({"frame": f, "actor": spk, "shot": e["shot"], "head_pitch_deg": pitches[spk]})
        for aid in framed:
            if abs(rolls.get(aid, 0.0)) > rlim:
                rolled.append({"frame": f, "actor": aid, "shot": e["shot"], "head_roll_deg": rolls[aid]})
            c, c0 = clear.get(aid), rest_clear.get(aid)
            if c is not None and c < cmin and (c0 is None or c < cfrac * c0):
                buried.append({"frame": f, "actor": aid, "shot": e["shot"], "chin_clearance_m": c,
                               "rest_clearance_m": None if c0 is None else round(c0, 4)})
    if flagged:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/head_pitch", f"A speaking presenter faces the floor (more than {lim:g} "
              f"deg down) in {len(flagged)} framed single(s).", got=flagged[:5])
    if rolled:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/head_roll", f"A framed presenter's head rolls more than {rlim:g} deg "
              f"onto a shoulder in {len(rolled)} frame(s).", got=rolled[:5])
    if buried:
        _warn(st, "W_STAGE_HEAD_PITCH", "/qa/collar", f"A framed presenter's chin digs into the collar/chest "
              f"(under {cmin * 100:.1f} cm) in {len(buried)} frame(s).", got=buried[:5])
    bad = flagged or rolled or buried
    return {"limit_deg": lim, "roll_limit_deg": rlim, "collar_min_m": cmin, "flagged": flagged, "rolled": rolled,
            "collar": buried, "status": "fail" if bad else "pass",
            "min_head_pitch_deg": {k: round(v, 2) for k, v in worst.items()},
            "max_head_roll_deg": {k: round(v, 2) for k, v in worst_roll.items()},
            "min_chin_clearance_m": {k: round(v, 4) for k, v in worst_clear.items()},
            "rest_chin_clearance_m": {k: (None if v is None else round(v, 4)) for k, v in rest_clear.items()}}
