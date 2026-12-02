"""Pure-data VRM 0.x/1.0 ingestion for Starforge's upper-body studio profile.

This is not a complete glTF/VRM conformance validator or a license clearance tool.
It reads no external buffers/images and imports neither Blender nor Newton.
References: vrm-c/vrm-specification, VRMC_vrm-1.0 expressions.md and meta.md.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_BONES = ("hips", "spine", "chest", "neck", "head", "leftUpperArm",
                  "rightUpperArm", "leftLowerArm", "rightLowerArm", "leftHand", "rightHand")
ALIASES = {"aa": "a", "ih": "i", "ou": "u", "ee": "e", "oh": "o",
           "happy": "joy", "sad": "sorrow", "relaxed": "fun",
           "blinkLeft": "blink_l", "blinkRight": "blink_r"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(value, count, label):
    _require(type(value) is int and 0 <= value < count, f"Invalid {label}: {value}")
    return value


def _object(value, label):
    _require(isinstance(value, dict), f"Expected object: {label}")
    return value


def _list(value, label):
    _require(isinstance(value, list), f"Expected list: {label}")
    return value


def parse_glb_json(raw: bytes, *, warnings: list[str] | None = None) -> dict:
    """Validate GLB2 framing, then return the first JSON chunk only."""
    _require(len(raw) >= 20, "Truncated GLB header")
    magic, version, length = struct.unpack_from("<4sII", raw)
    _require(magic == b"glTF" and version == 2, "Expected GLB version 2")
    _require(length == len(raw), "GLB length mismatch")
    offset = 12
    document = None
    while offset < length:
        _require(offset + 8 <= length, "Truncated GLB chunk header")
        size, kind = struct.unpack_from("<II", raw, offset)
        offset += 8
        _require(offset + size <= length, "Invalid GLB chunk length")
        if size % 4:
            _require(warnings is not None, "Unaligned GLB chunk length")
            warnings.append("Legacy GLB chunk is not four-byte padded")
        if document is None:
            _require(kind == 0x4E4F534A, "First GLB chunk must be JSON")
            document = _object(json.loads(raw[offset:offset + size].decode("utf-8")), "glTF JSON")
        else:
            _require(kind != 0x4E4F534A, "Duplicate JSON chunk")
        offset += size
    _require(document is not None, "Missing JSON chunk")
    _require(document.get("asset", {}).get("version") == "2.0", "Expected glTF 2.0 asset")
    return document


def parse_vrm_metadata(raw: bytes, *, require_commercial: bool = True) -> dict:
    """Normalize morph binds to mesh/index/weight(0..100), retaining VRM1 node.

    bone_nodes contains authoritative glTF indices. bone_names may contain None;
    the renderer must resolve nodes explicitly instead of inventing name matches.
    require_commercial checks declared profit usage, not ownership or other terms.
    """
    container_warnings = []
    doc = parse_glb_json(raw, warnings=container_warnings)
    extensions = _object(doc.get("extensions"), "extensions")
    _require(("VRM" in extensions) != ("VRMC_vrm" in extensions), "Expected exactly one VRM extension")
    is_v1 = "VRMC_vrm" in extensions
    _require(not is_v1 or not container_warnings, "Unaligned VRM1 GLB chunk")
    vrm = _object(extensions["VRMC_vrm" if is_v1 else "VRM"], "VRM extension")
    if is_v1:
        _require(vrm.get("specVersion") == "1.0", "Unsupported VRM1 specVersion")
    meta = _object(vrm.get("meta"), "meta")
    commercial = (meta.get("commercialUsage", "personalNonProfit") in ("personalProfit", "corporation")
                  if is_v1 else meta.get("commercialUssageName") == "Allow")
    _require(not require_commercial or commercial, "Declared commercial usage does not allow profit")
    nodes = _list(doc.get("nodes"), "nodes")
    meshes = _list(doc.get("meshes", []), "meshes")
    human = _object(vrm.get("humanoid"), "humanoid").get("humanBones")
    if is_v1:
        entries = list(_object(human, "humanBones").items())
    else:
        entries = [(b.get("bone"), b) for b in _list(human, "humanBones") if isinstance(b, dict)]
        _require(len(entries) == len(human), "Invalid bone object")
    bone_nodes = {}
    bone_names = {}
    warnings = list(container_warnings)
    for name, bone in entries:
        _require(isinstance(name, str) and bool(name) and name not in bone_nodes, "Invalid/duplicate humanoid bone")
        node = _index(_object(bone, "bone").get("node"), len(nodes), "bone node")
        bone_nodes[name] = node
        node_doc = _object(nodes[node], "bone node")
        node_name = node_doc.get("name")
        _require(node_name is None or isinstance(node_name, str), "Invalid node name")
        bone_names[name] = node_name or None
        if not node_name:
            warnings.append(f"Bone {name} requires node-index resolution; no node name")
    named = [name for name in bone_names.values() if name]
    if len(named) != len(set(named)):
        warnings.append("Duplicate humanoid node names require node-index resolution")
    missing = set(REQUIRED_BONES) - set(bone_nodes)
    _require(not missing, f"Missing Starforge studio bones: {sorted(missing)}")
    _require(len(set(bone_nodes.values())) == len(bone_nodes), "Humanoid bones reuse node indices")
    groups = {}
    settings = {}

    def add_expression(key, expression, v1):
        _require(key not in groups, f"Duplicate expression: {key}")
        expression = _object(expression, "expression")
        binds = []
        for bind in _list(expression.get("morphTargetBinds" if v1 else "binds", []), "morph binds"):
            bind = _object(bind, "morph bind")
            node = _index(bind.get("node"), len(nodes), "morph node") if v1 else None
            mesh = _object(nodes[node], "morph node").get("mesh") if v1 else bind.get("mesh")
            mesh = _index(mesh, len(meshes), "morph mesh")
            index = bind.get("index")
            primitives = _list(_object(meshes[mesh], "mesh").get("primitives"), "primitives")
            _require(bool(primitives), "Morph mesh has no primitives")
            for primitive in primitives:
                targets = _list(_object(primitive, "primitive").get("targets", []), "morph targets")
                _index(index, len(targets), "morph target")
            weight = bind.get("weight")
            maximum = 1.0 if v1 else 100.0
            _require(type(weight) in (int, float) and math.isfinite(weight) and 0 <= weight <= maximum,
                     "Invalid morph weight")
            binds.append({"node": node, "mesh": mesh, "index": index,
                          "weight": float(weight) * (100.0 if v1 else 1.0)})
        groups[key] = binds
        binary = expression.get("isBinary", False)
        _require(type(binary) is bool, "isBinary must be boolean")
        settings[key] = {"isBinary": binary}
        for field in ("overrideMouth", "overrideBlink", "overrideLookAt"):
            value = expression.get(field, "none") if v1 else "none"
            _require(value in ("none", "block", "blend"), f"Invalid {field}")
            settings[key][field] = value
            if value != "none":
                warnings.append(f"{key} requires renderer expression evaluation: {field}={value}")
        if binary:
            warnings.append(f"{key} requires binary expression evaluation")
        for field in ("materialColorBinds", "textureTransformBinds", "materialValues"):
            if expression.get(field):
                warnings.append(f"{key}: {field} is not normalized by this morph-only helper")

    if is_v1:
        expressions = _object(vrm.get("expressions", {}), "expressions")
        for namespace in ("preset", "custom"):
            for name, expression in _object(expressions.get(namespace, {}), namespace).items():
                key = ALIASES.get(name, name) if namespace == "preset" else f"custom:{name}"
                add_expression(key, expression, True)
    else:
        master = _object(vrm.get("blendShapeMaster", {}), "blendShapeMaster")
        for expression in _list(master.get("blendShapeGroups", []), "blendShapeGroups"):
            expression = _object(expression, "blendshape group")
            preset = expression.get("presetName", "unknown")
            _require(isinstance(preset, str), "Invalid presetName")
            key = preset.lower() if preset != "unknown" else f"custom:{expression.get('name', '')}"
            _require(key != "custom:", "Unnamed custom expression")
            add_expression(key, expression, False)
    if is_v1:
        warnings.append("Usage declaration alone does not clear avatarPermission, credit, modification or third-party terms")
    else:
        warnings.append("Usage declaration alone does not clear licenseName, attribution or third-party terms")
    return {"version": "1.0" if is_v1 else "0.x", "doc": doc, "meta": copy.deepcopy(meta),
            "commercial_allowed": commercial, "bone_nodes": bone_nodes, "bone_names": bone_names,
            "groups": groups, "expression_settings": settings, "warnings": warnings}


def load_vrm_metadata(path: str | Path, *, project_root: str | Path = ROOT,
                      require_commercial: bool = True) -> dict:
    """Enforce project containment, including links, before opening a VRM."""
    root = Path(project_root).absolute()
    path = Path(path)
    path = path if path.is_absolute() else root / path
    _require(path.is_relative_to(root), "VRM path outside project")
    cursor = root
    for part in path.relative_to(root).parts:
        _require(part not in ("..", "."), "Path traversal unsupported")
        cursor = cursor / part
        _require(cursor.resolve().is_relative_to(root), "VRM link outside project")
    return parse_vrm_metadata(path.read_bytes(), require_commercial=require_commercial)
