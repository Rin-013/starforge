"""Blender side of stage performance: load a VRM actor at a mark and apply controller poses.

Imported only inside Blender (``bpy``/``mathutils``). The pure math lives in ``controller.py`` and
``ik.py``; this module only converts between the normalized actor-frame convention and Blender
pose bones.

Conversion (derivation)
-----------------------
Blender composes pose bones as ``M_b = M_parent @ (Rest_parent^-1 @ Rest_b) @ Basis_b`` in armature
space. Writing every posed bone orientation as ``W_b = Qa_b @ Rest_b`` (``Qa_b`` the bone's delta
from rest, in armature axes) and ``Qa_b = Qa_parent @ qa_b`` (hierarchical delta) gives

    Qa_b @ Rest_b = Qa_parent @ Rest_b @ Basis_b   =>   Basis_b = Rest_b^-1 @ qa_b @ Rest_b

so the parent chain cancels and only the bone's own rest rotation matters. The controller's
quaternions are expressed in the actor frame, so ``qa_b = K @ q_b @ K^-1`` with ``K`` the rotation
from actor axes to armature axes (measured from the skeleton at load time, which also makes VRM
0.x (+Y facing after import) and VRM 1.0 (-Y facing) behave identically).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import bpy  # noqa: F401  (Blender only)
from mathutils import Matrix, Quaternion, Vector

from starforge.stage.controller import load_rules
from starforge.stage.ik import normalized_to_basis
from starforge.core.expressions import (evaluate_expression_weights, evaluate_morph_targets,
                                              resolve_shape_key_index)

HUMANOID_BONES = (
    "hips", "spine", "chest", "upperChest", "neck", "head", "leftEye", "rightEye", "jaw",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
    "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
) + tuple(f"{s}{f}{j}" for s in ("left", "right")
          for f in ("Thumb", "Index", "Middle", "Ring", "Little")
          for j in ("Metacarpal", "Proximal", "Intermediate", "Distal"))

TARGET_HEIGHT_M = 1.85

# primary child used to give each bone a meaningful "tail" for the controller skeleton
_TAIL_CHILD = {
    "hips": "spine", "spine": "chest", "chest": "upperChest", "upperChest": "neck", "neck": "head",
}
for _s in ("left", "right"):
    _TAIL_CHILD.update({f"{_s}Shoulder": f"{_s}UpperArm", f"{_s}UpperArm": f"{_s}LowerArm",
                        f"{_s}LowerArm": f"{_s}Hand", f"{_s}Hand": f"{_s}MiddleProximal",
                        f"{_s}UpperLeg": f"{_s}LowerLeg", f"{_s}LowerLeg": f"{_s}Foot",
                        f"{_s}Foot": f"{_s}Toes"})
    for _f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        _TAIL_CHILD[f"{_s}{_f}Proximal"] = f"{_s}{_f}Intermediate"
        _TAIL_CHILD[f"{_s}{_f}Intermediate"] = f"{_s}{_f}Distal"
        _TAIL_CHILD[f"{_s}{_f}Metacarpal"] = f"{_s}{_f}Proximal"
    _TAIL_CHILD[f"{_s}ThumbProximal"] = f"{_s}ThumbIntermediate"


class ActorLoadError(RuntimeError):
    def __init__(self, code: str, path: str, message: str):
        super().__init__(f"[{code}] {path}: {message}")
        self.issue = {"code": code, "severity": "error", "path": path, "message": message}


def _q(v) -> Quaternion:
    return Quaternion((float(v[0]), float(v[1]), float(v[2]), float(v[3])))


def _rot3(m: Matrix) -> Matrix:
    """Pure rotation part of a 3x3/4x4 matrix (scale removed)."""
    m3 = m.to_3x3()
    return m3.to_quaternion().to_matrix()


class StageActor:
    """A loaded VRM actor. Create with :func:`load_actor`."""

    def __init__(self, *, actor_id: str, name: str, root, fit, rig, bones: dict, meshes: list,
                 mark: Mapping, cast_entry: Mapping, morph_bindings: dict):
        self.id = actor_id
        self.name = name
        self.root = root
        self.fit = fit
        self.rig = rig
        self.bones = bones  # humanoid -> blender bone name (present only)
        self.meshes = meshes
        self.mark = dict(mark)
        self.cast_entry = cast_entry
        meta = cast_entry.get("metadata") or {}
        self.groups = meta.get("groups") or {}
        self.expression_settings = meta.get("expression_settings") or {}
        self.morph_bindings = morph_bindings
        self.position = Vector(mark.get("position", (0, 0, 0)))
        self.facing = math.radians(float(mark.get("facing_deg", 0.0)))
        self._pose_layer: dict[str, float] = {}
        bpy.context.view_layer.update()
        # rest data
        self._rest_rot: dict[str, Quaternion] = {}
        for h, bn in self.bones.items():
            self._rest_rot[h] = rig.data.bones[bn].matrix_local.to_quaternion()
        # K: actor axes -> armature axes
        R_root = Matrix.Rotation(self.facing, 3, "Z")
        R_arm = _rot3(rig.matrix_world)
        self._K = (R_arm.inverted() @ R_root).to_quaternion()
        self._Kinv = self._K.inverted()
        self._Kv = (self._K.w, self._K.x, self._K.y, self._K.z)
        for pb in rig.pose.bones:
            pb.rotation_mode = "QUATERNION"
        self.eye_mode = "bones" if ("leftEye" in self.bones and "rightEye" in self.bones) else \
            ("morph" if any(k in self.groups for k in ("lookleft", "lookLeft")) else "none")

    # ------------------------------------------------------------------------------------------
    def _world_rest(self, humanoid: str) -> Vector:
        b = self.rig.data.bones[self.bones[humanoid]]
        return self.rig.matrix_world @ b.head_local

    def skeleton(self) -> dict:
        """Rest skeleton in world space (``{bone: {head, tail, length}}``); tails point at the
        primary child joint when it exists."""
        out = {}
        for h in self.bones:
            head = self._world_rest(h)
            child = _TAIL_CHILD.get(h)
            if child and child in self.bones:
                tail = self._world_rest(child)
            else:
                b = self.rig.data.bones[self.bones[h]]
                tail = self.rig.matrix_world @ b.tail_local
            out[h] = {"head": [head.x, head.y, head.z], "tail": [tail.x, tail.y, tail.z],
                      "length": float((tail - head).length)}
        return out

    def measure(self) -> dict:
        """World-space landmarks for framing: eye, head_top, chin, hip, shoulder_width."""
        dg = bpy.context.evaluated_depsgraph_get()
        head_name = self.bones.get("head")
        head_j = self._world_rest("head")
        neck_j = self._world_rest("neck") if "neck" in self.bones else head_j - Vector((0, 0, 0.1))
        fwd = Matrix.Rotation(self.facing, 3, "Z") @ Vector((0, 1, 0))
        # bones whose vertices belong to the head (head and its descendants, e.g. hair/eyes/jaw)
        head_bones = set()
        if head_name:
            stack = [self.rig.data.bones[head_name]]
            while stack:
                b = stack.pop()
                head_bones.add(b.name)
                stack.extend(b.children)
        pts = []
        for m in self.meshes:
            if not m.vertex_groups:
                continue
            idx = {g.index for g in m.vertex_groups if g.name in head_bones}
            if not idx:
                continue
            ev = m.evaluated_get(dg)
            mesh = ev.to_mesh()
            mw = ev.matrix_world
            for v in mesh.vertices:
                w = sum(g.weight for g in v.groups if g.group in idx)
                if w > 0.5:
                    pts.append(mw @ v.co)
            ev.to_mesh_clear()
        if not pts:  # fall back to the bounding box above the neck
            for m in self.meshes:
                ev = m.evaluated_get(dg)
                pts.extend(ev.matrix_world @ Vector(c) for c in ev.bound_box)
            pts = [p for p in pts if p.z > neck_j.z] or [head_j + Vector((0, 0, 0.25))]
        top = max(p.z for p in pts)
        span = max(0.05, top - head_j.z)
        lids = self._morph_points("blink")
        jaw = self._morph_points("a")
        if "leftEye" in self.bones and "rightEye" in self.bones:
            eye = (self._world_rest("leftEye") + self._world_rest("rightEye")) / 2
        elif lids:
            # eyelid vertices moved by the blink morph: weighted centroid ~ eye centre on the face
            tw = sum(w for _, w in lids)
            eye = sum((p * w for p, w in lids), Vector()) / tw
            # the moving lid sits above the eye's centre (stylized blink morphs often include the brow-lid
            # mass): take the eye line halfway between the lid centroid and the lowest lid vertex
            eye.z = 0.5 * (eye.z + min(p.z for p, _ in lids))
            # eyes sit on the head's mid-sagittal plane (facing-aware), on the eyelid surface
            side = Matrix.Rotation(self.facing, 3, "Z") @ Vector((1, 0, 0))
            eye = eye - side * (eye - head_j).dot(side)
            front = max((p - head_j).dot(fwd) for p, _ in lids)
            eye = eye + fwd * (front - (eye - head_j).dot(fwd))
        else:
            ez = head_j.z + 0.40 * span
            band = [p for p in pts if abs(p.z - ez) < 0.12 * span] or pts
            front = max((p - head_j).dot(fwd) for p in band)
            eye = Vector((head_j.x, head_j.y, ez)) + fwd * max(0.0, front)
        max_front = max(0.01, max((q - head_j).dot(fwd) for q in pts))
        if jaw:
            # the jaw-open morph moves the lips: the chin is the lowest front-of-face head vertex
            # below the mouth (falls back to just under the mouth)
            mouth = min(p.z for p, _ in jaw)
            cands = [p for p in pts if (p - head_j).dot(fwd) > 0.35 * max_front and neck_j.z - 0.02 < p.z < mouth]
            chin_z = min((p.z for p in cands), default=mouth - 0.03)
            near = [p for p in cands if p.z < chin_z + 0.02] or [p for p, _ in jaw]
            front = max((p - head_j).dot(fwd) for p in near)
            chin = Vector((head_j.x, head_j.y, chin_z)) + fwd * front
        else:
            front_pts = [p for p in pts if (p - head_j).dot(fwd) > 0.3 * max(0.01, max((q - head_j).dot(fwd) for q in pts))]
            chin_z = min((p.z for p in front_pts), default=head_j.z)
            chin_z = min(max(chin_z, neck_j.z), head_j.z + 0.25 * span)
            chin_front = max(((p - head_j).dot(fwd) for p in front_pts), default=0.06)
            chin = Vector((head_j.x, head_j.y, chin_z)) + fwd * (0.75 * chin_front)
        hip = self._world_rest("hips")
        if "leftUpperArm" in self.bones and "rightUpperArm" in self.bones:
            sw = (self._world_rest("leftUpperArm") - self._world_rest("rightUpperArm")).length * 1.3
        else:
            sw = 0.45
        return {"eye": list(eye), "head_top": [head_j.x, head_j.y, top], "chin": list(chin),
                "hip": list(hip), "shoulder_width": float(sw)}

    def _morph_points(self, group: str) -> list:
        """World rest positions (and displacement weights) of vertices moved by an expression."""
        names = {n.lower(): n for n in self.groups}
        g = names.get(group.lower())
        if g is None:
            return []
        out = []
        for bind in self.groups[g]:
            kb = self.morph_bindings.get((bind.get("node"), bind.get("mesh"), bind.get("index")))
            if kb is None:
                continue
            mesh = next((m for m in self.meshes if m.data.shape_keys == kb.id_data), None)
            if mesh is None:
                continue
            basis = kb.relative_key
            mw = mesh.matrix_world
            for i, (a, b) in enumerate(zip(basis.data, kb.data)):
                d = (b.co - a.co).length
                if d > 1e-5:
                    out.append((mw @ a.co, d))
        if not out:
            return []
        mx = max(w for _, w in out)
        return [(p, w) for p, w in out if w > 0.2 * mx]

    # ------------------------------------------------------------------------------------------
    def apply(self, pose: Mapping) -> None:
        """Apply one controller pose (``evaluate(t)[actor_id]``)."""
        root = pose.get("root") or {}
        off = Vector(root.get("offset", (0, 0, 0)))
        yaw = math.radians(float(root.get("yaw_deg", 0.0)))
        Rf = Matrix.Rotation(self.facing, 3, "Z")
        self.root.location = self.position + Rf @ off
        self.root.rotation_euler = (0.0, 0.0, self.facing + yaw)
        bones = pose.get("bones") or {}
        for h, bn in self.bones.items():
            pb = self.rig.pose.bones[bn]
            q = bones.get(h)
            if q is None:
                pb.rotation_quaternion = Quaternion()
                continue
            rest = self._rest_rot[h]
            basis = normalized_to_basis(q, self._Kv, (rest.w, rest.x, rest.y, rest.z))
            qb = Quaternion((float(basis[0]), float(basis[1]), float(basis[2]), float(basis[3])))
            if pb.rotation_quaternion.dot(qb) < 0:   # same rotation, same hemisphere as the previous key, so
                qb.negate()                          # interpolated subframes (motion blur) never flip
            pb.rotation_quaternion = qb
            pb.location = (0.0, 0.0, 0.0)
        # eyes / expressions / blink go into the pose layer merged by set_expressions()
        layer: dict[str, float] = {}
        for k, v in (pose.get("expressions") or {}).items():
            layer[k] = float(v)
        if "blink" in pose:
            layer["blink"] = float(pose["blink"])
        eyes = pose.get("eyes") or {}
        if self.eye_mode == "morph" and eyes:
            rng = math.radians(float(load_rules()["gaze"].get("eye_morph_range_deg", 22.0)))
            y = float(eyes.get("yaw", 0.0)) / rng
            p = float(eyes.get("pitch", 0.0)) / rng
            names = {n.lower(): n for n in self.groups}
            for key, val in (("lookleft", max(0.0, y)), ("lookright", max(0.0, -y)),
                             ("lookup", max(0.0, p)), ("lookdown", max(0.0, -p))):
                if key in names:
                    layer[names[key]] = min(1.0, val)
        self._pose_layer = layer

    def set_expressions(self, weights: Mapping[str, float] | None = None, *, include_pose: bool = True) -> dict:
        """Drive morph targets. ``weights`` (e.g. visemes + mood) override the pose layer
        (expressions, blink, eye look-at morphs) stored by :meth:`apply`. Returns the effective
        expression weights (after VRM override rules)."""
        merged: dict[str, float] = dict(self._pose_layer) if include_pose else {}
        for k, v in (weights or {}).items():
            merged[k] = float(v)
        supported = {k: v for k, v in merged.items() if k in self.groups}
        for key, value in evaluate_morph_targets(supported, self.groups, self.expression_settings).items():
            kb = self.morph_bindings.get(key)
            if kb is not None:
                kb.value = max(0.0, min(1.0, float(value)))
        return evaluate_expression_weights(supported, {k: self.expression_settings.get(k, {})
                                                       for k in self.groups})

    def world_bone_head(self, humanoid: str) -> Vector:
        """Current (posed) world position of a humanoid joint (for debugging and props)."""
        pb = self.rig.pose.bones[self.bones[humanoid]]
        return self.rig.matrix_world @ pb.head


# ----------------------------------------------------------------------------------------------

def _morph_bindings(cast_entry: Mapping, meshes: list) -> dict:
    meta = cast_entry.get("metadata") or {}
    groups = meta.get("groups") or {}
    doc = meta.get("doc") or {}
    out = {}
    keyed = [m for m in meshes if m.data.shape_keys]
    for binds in groups.values():
        for bind in binds:
            mi = bind.get("mesh")
            ni = bind.get("node")
            ti = bind.get("index")
            key = (ni, mi, ti)
            if key in out or mi is None:
                continue
            try:
                gm = doc["meshes"][mi]
            except (KeyError, IndexError, TypeError):
                continue
            gn = gm.get("name", "")
            matches = [m for m in keyed if gn and (m.data.name == gn or m.name == gn or
                                                    m.data.name.startswith(gn + ".") or m.name.startswith(gn + "."))]
            if len(matches) != 1:
                continue
            mesh = matches[0]
            keys = mesh.data.shape_keys.key_blocks
            count = len(gm["primitives"][0].get("targets", []))
            try:
                ki = resolve_shape_key_index(ti, count, [k.name for k in keys],
                                             gm.get("extras", {}).get("targetNames"))
            except ValueError:
                continue
            out[key] = keys[ki]
    return out


def load_actor(scene, cast_entry: Mapping, mark: Mapping, *, collection=None) -> StageActor:
    """Import ``cast_entry['path']`` (a VRM, imported as glTF) and place it at ``mark``.

    ``cast_entry`` is one element of ``starforge.stage.inputs.load_cast`` (needs ``id``,
    ``path``, ``metadata.bone_names``; optional ``scale``, ``name``). ``mark`` is
    ``{"position":[x,y,z], "facing_deg": f, "seat": ...}``. The actor is height-normalized to
    1.85 m x scale, faces ``facing_deg`` (0 = +Y) regardless of VRM version, and stands on the
    mark's z.
    """
    actor_id = str(cast_entry.get("id"))
    path = Path(cast_entry["path"])
    meta = cast_entry.get("metadata") or {}
    bone_names = {k: v for k, v in (meta.get("bone_names") or {}).items() if v}
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [o for o in bpy.data.objects if o not in before]
    rigs = [o for o in imported if o.type == "ARMATURE"]
    if not rigs:
        raise ActorLoadError("E_AVATAR_INVALID", "/stage/cast", f"{path.name}: no armature")
    rig = rigs[0]
    coll = collection or scene.collection
    for o in imported:
        for c in list(o.users_collection):
            if c is not coll:
                c.objects.unlink(o)
        if coll not in o.users_collection:
            coll.objects.link(o)
    meshes = []
    for o in imported:
        if o.type != "MESH":
            continue
        skinned = any(md.type == "ARMATURE" for md in o.modifiers) or o.parent == rig
        if skinned and (o.vertex_groups or o.parent == rig):
            meshes.append(o)
        else:
            o.hide_render = True
            o.hide_viewport = True
    bones = {h: bn for h, bn in bone_names.items() if h in HUMANOID_BONES and bn in rig.data.bones}
    for need in ("hips", "head", "leftUpperArm", "rightUpperArm"):
        if need not in bones:
            raise ActorLoadError("E_AVATAR_INVALID", "/stage/cast", f"{path.name}: humanoid bone {need} missing")
    bpy.context.view_layer.update()

    # model axes in current world: right = rightUpperArm - leftUpperArm, up = +Z
    mw = rig.matrix_world
    lr = (mw @ rig.data.bones[bones["rightUpperArm"]].head_local) - (mw @ rig.data.bones[bones["leftUpperArm"]].head_local)
    right = Vector((lr.x, lr.y, 0.0)).normalized()
    up = Vector((0.0, 0.0, 1.0))
    fwd = up.cross(right)
    M_model = Matrix((right, fwd, up)).transposed()  # columns = model axes in world
    C = M_model.inverted()  # world(model) -> root-local actor axes

    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for m in meshes:
        ev = m.evaluated_get(dg)
        pts.extend(ev.matrix_world @ Vector(c) for c in ev.bound_box)
    if not pts:
        raise ActorLoadError("E_AVATAR_INVALID", "/stage/cast", f"{path.name}: no visible skinned mesh")
    rpts = [C @ p for p in pts]
    low = min(p.z for p in rpts)
    high = max(p.z for p in rpts)
    scale = TARGET_HEIGHT_M * float(cast_entry.get("scale", 1.0)) / max(1e-6, high - low)
    hips_w = C @ (mw @ rig.data.bones[bones["hips"]].head_local)
    feet = [b for b in ("leftFoot", "rightFoot") if b in bones]
    if feet:
        fc = sum((C @ (mw @ rig.data.bones[bones[b]].head_local) for b in feet), Vector()) / len(feet)
        cx, cy = fc.x, fc.y
    else:
        cx, cy = hips_w.x, hips_w.y
    fit_m = (Matrix.Translation((-scale * cx, -scale * cy, -scale * low)) @
             Matrix.Diagonal((scale, scale, scale, 1.0)) @ C.to_4x4())

    root = bpy.data.objects.new(f"{actor_id} stage root", None)
    coll.objects.link(root)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 0.3
    root.location = Vector(mark.get("position", (0, 0, 0)))
    root.rotation_euler = (0.0, 0.0, math.radians(float(mark.get("facing_deg", 0.0))))
    fit = bpy.data.objects.new(f"{actor_id} fit", None)
    coll.objects.link(fit)
    fit.parent = root
    fit.matrix_parent_inverse = Matrix.Identity(4)
    fit.matrix_basis = fit_m
    for o in imported:
        if o.parent is None:
            o.parent = fit
            o.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.view_layer.update()
    rig.name = f"{actor_id} rig"
    morph = _morph_bindings(cast_entry, meshes)
    return StageActor(actor_id=actor_id, name=str(cast_entry.get("name", actor_id)), root=root, fit=fit,
                      rig=rig, bones=bones, meshes=meshes, mark=mark, cast_entry=cast_entry,
                      morph_bindings=morph)
