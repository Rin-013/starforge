"""Keyframes of a stage render: the curves of an action, all keys of an actor added at once, held (constant) keys."""
from __future__ import annotations


def _fcurves(action):
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def _key_channels(a) -> list:
    """Every animated property of an actor: ``[(owner, property)]``."""
    out = [(a.root, "location"), (a.root, "rotation_euler")]
    for bn in a.bones.values():
        pb = a.rig.pose.bones[bn]
        out += [(pb, "rotation_quaternion"), (pb, "location")]
    seen = set()
    for kb in a.morph_bindings.values():
        if id(kb) not in seen:
            seen.add(id(kb))
            out.append((kb, "value"))
    return out


def _add_keys(channels: list, frames: list, rows: list) -> None:
    """Key ``rows[i]`` (one tuple per channel) at ``frames[i]``. The first frame is already keyed, which made the
    curves; the others are added to each curve in one go, as copies of that first key: inserting them one by one
    has Blender search the action for every number of every frame."""
    import numpy as np
    if len(frames) < 2:
        return
    values = {(o.id_data.as_pointer(), o.path_from_id(path)): np.array(col, dtype=np.float32)
              for (o, path), col in zip(channels, zip(*rows))}
    owners = {o.id_data.as_pointer(): o.id_data for o, _ in channels}
    for ptr, owner in owners.items():
        for fc in _fcurves(owner.animation_data.action):
            col = values.get((ptr, fc.data_path))
            if col is None:
                continue
            kps = fc.keyframe_points
            kps.add(len(frames) - 1)
            co = np.empty((len(frames), 2), dtype=np.float32)
            co[:, 0], co[:, 1] = frames, col[:, fc.array_index]
            kps.foreach_set("co", co.ravel())
            for kind in ("interpolation", "easing", "handle_left_type", "handle_right_type"):
                ids = np.empty(len(frames), dtype=np.int32)
                kps.foreach_get(kind, ids)
                ids[:] = ids[0]
                kps.foreach_set(kind, ids)
            fc.update()


def _constant_keys(owner, match) -> None:
    ad = getattr(owner, "animation_data", None)
    if ad and ad.action:
        for fc in _fcurves(ad.action):
            if match(fc.data_path):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
