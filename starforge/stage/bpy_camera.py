"""Blender side of stage cameras: create cameras and apply CamSpecs (import only inside Blender).

``apply_camera`` uses the same conventions as ``framing.project``: the camera looks down its -Z axis at
``target`` with +Y up (track-to), then rolls ``roll_deg`` about the view axis; the sensor is 36x24 mm
with **vertical** fit so the framing does not change with the output aspect.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import bpy  # noqa: F401  (Blender only)
from mathutils import Quaternion, Vector


def ensure_camera(scene, name: str, *, collection=None):
    """The camera object ``name`` in ``scene`` (created with its own data block when missing)."""
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "CAMERA":
        data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, data)
    coll = collection or scene.collection
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    obj.data.sensor_fit = "VERTICAL"
    obj.data.sensor_width = 36.0
    obj.data.sensor_height = 24.0
    obj.data.clip_start = 0.05
    obj.data.clip_end = 200.0
    return obj


def camera_rotation(position: Sequence[float], target: Sequence[float], roll_deg: float = 0.0) -> Quaternion:
    d = Vector(target) - Vector(position)
    if d.length < 1e-9:
        raise ValueError("camera target coincides with its position")
    q = d.to_track_quat("-Z", "Y")
    if roll_deg:
        q = q @ Quaternion((0.0, 0.0, 1.0), math.radians(roll_deg))
    return q


def apply_camera(cam_obj, spec: Mapping) -> None:
    """Set location, track rotation (+roll), lens, sensor (vertical fit) and depth of field."""
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.location = Vector([float(v) for v in spec["position"]])
    q = camera_rotation(spec["position"], spec["target"], float(spec.get("roll_deg", 0.0) or 0.0))
    if cam_obj.rotation_quaternion.dot(q) < 0:      # keep consecutive keys in one hemisphere (no flip between keys)
        q.negate()
    cam_obj.rotation_quaternion = q
    cam = cam_obj.data
    cam.type = "PERSP"
    cam.lens = float(spec["lens_mm"])
    cam.sensor_fit = "VERTICAL"
    cam.sensor_height = float(spec.get("sensor_height_mm", 24.0))
    cam.sensor_width = float(spec.get("sensor_width_mm", 36.0))
    cam.shift_x = float(spec.get("shift_x", 0.0) or 0.0)
    cam.shift_y = float(spec.get("shift_y", 0.0) or 0.0)
    use_dof = bool(spec.get("use_dof", spec.get("fstop") is not None)) and spec.get("fstop") is not None
    cam.dof.use_dof = use_dof
    if spec.get("focus_distance") is not None:
        cam.dof.focus_distance = max(0.01, float(spec["focus_distance"]))
    if spec.get("fstop") is not None:
        cam.dof.aperture_fstop = max(0.5, float(spec["fstop"]))
    cam.dof.aperture_blades = int(spec.get("aperture_blades", 7))
    cam.dof.aperture_rotation = math.radians(float(spec.get("aperture_rotation_deg", 15.0)))


def keyframe_camera(cam_obj, frame: int, *, constant: bool = False) -> None:
    """Key the current camera state at ``frame`` (``constant=True`` for a hard cut on that key)."""
    keys = [(cam_obj, "location"), (cam_obj, "rotation_quaternion"), (cam_obj.data, "lens"),
            (cam_obj.data.dof, "focus_distance"), (cam_obj.data.dof, "aperture_fstop")]
    for owner, path in keys:
        owner.keyframe_insert(path, frame=frame)
    if constant:
        for owner in (cam_obj, cam_obj.data):
            ad = owner.animation_data
            if ad and ad.action:
                for fc in _fcurves(ad.action):
                    for kp in fc.keyframe_points:
                        if int(round(kp.co.x)) == frame:
                            kp.interpolation = "CONSTANT"


def _fcurves(action):
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    out = []  # layered actions (Blender 4.4+): walk layers -> strips -> channelbags
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out += list(bag.fcurves)
    return out


def bake_track(scene, track: Sequence[Mapping], *, name: str = "Stage camera", collection=None):
    """One camera keyed every frame of a ``plan_camera_track`` result; cuts use constant keys.

    Returns the camera object and makes it the scene camera.
    """
    cam = ensure_camera(scene, name, collection=collection)
    prev = None
    for entry in track:
        apply_camera(cam, entry["spec"])
        f = int(entry["frame"])
        keyframe_camera(cam, f, constant=False)
        if entry.get("cut") and prev is not None:
            keyframe_camera_previous_constant(cam, prev)
        prev = f
    scene.camera = cam
    return cam


def keyframe_camera_previous_constant(cam_obj, frame: int) -> None:
    """Make the key at ``frame`` hold until the next key (so the following key is a hard cut)."""
    for owner in (cam_obj, cam_obj.data):
        ad = owner.animation_data
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for kp in fc.keyframe_points:
                    if int(round(kp.co.x)) == frame:
                        kp.interpolation = "CONSTANT"


__all__ = ["ensure_camera", "apply_camera", "camera_rotation", "keyframe_camera", "bake_track"]
