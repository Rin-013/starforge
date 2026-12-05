"""A synthetic VRM with the live avatar's proportions (numbers only, no private asset), for the live tests."""
import json
import struct

import numpy as np
import pytest

# Engine-convention rest world positions (+Z up, +Y front, +X her right), a small anime-style build.
_BODY = {
    "hips": (None, (0.0, 0.0, 0.952)),
    "spine": ("hips", (0.0, 0.0, 1.006)),
    "chest": ("spine", (0.0, -0.002, 1.091)),
    "neck": ("chest", (0.0, -0.017, 1.273)),
    "head": ("neck", (0.0, -0.015, 1.311)),
}
for _s, _x in (("left", -1.0), ("right", 1.0)):
    _BODY.update({
        f"{_s}UpperLeg": ("hips", (0.064 * _x, -0.002, 0.880)),
        f"{_s}LowerLeg": (f"{_s}UpperLeg", (0.060 * _x, 0.018, 0.495)),
        f"{_s}Foot": (f"{_s}LowerLeg", (0.049 * _x, -0.017, 0.097)),
        f"{_s}Toes": (f"{_s}Foot", (0.049 * _x, 0.060, 0.024)),
        f"{_s}Shoulder": ("chest", (0.056 * _x, -0.009, 1.229)),
        f"{_s}UpperArm": (f"{_s}Shoulder", (0.094 * _x, -0.009, 1.228)),
        f"{_s}LowerArm": (f"{_s}UpperArm", (0.307 * _x, -0.011, 1.231)),
        f"{_s}Hand": (f"{_s}LowerArm", (0.550 * _x, -0.005, 1.235)),
    })
    for _f, _y, _parts in (("Thumb", 0.024, ("Proximal", "Intermediate", "Distal")),
                           ("Index", 0.017, ("Proximal", "Intermediate", "Distal")),
                           ("Middle", 0.005, ("Proximal", "Intermediate", "Distal")),
                           ("Ring", -0.008, ("Proximal", "Intermediate", "Distal")),
                           ("Little", -0.018, ("Proximal", "Intermediate", "Distal"))):
        _parent = f"{_s}Hand"
        for _k, _p in enumerate(_parts):  # VRM 0.x finger names; rig.py renames the thumbs
            _BODY[f"{_s}{_f}{_p}"] = (_parent, ((0.600 + 0.025 * _k) * _x, _y + (0.01 * _k if _f == "Thumb" else 0.0), 1.233))
            _parent = f"{_s}{_f}{_p}"


def vrm_doc(version: int) -> dict:
    """A VRM glTF document: an armature node scaled by 0.01 holding the bones in centimetres, and a rotated
    non-humanoid node between chest and neck, so world positions need translation, rotation and scale composed."""
    # engine -> glTF: VRM 0.x faces -Z, VRM 1.0 faces +Z.
    def to_gltf(p):
        x, y, z = p
        return (x, z, -y) if version == 0 else (-x, z, y)

    names = list(_BODY)
    nodes = [{"name": "Armature", "scale": [0.01, 0.01, 0.01], "translation": [0.0, 0.0, 0.0], "children": []}]
    index = {}
    for n in names:
        index[n] = len(nodes)
        nodes.append({"name": n, "children": []})
    nodes.append({"name": "neck_twist", "rotation": [0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)], "children": []})
    twist = len(nodes) - 1
    for n in names:
        parent, pos = _BODY[n]
        local = np.array(to_gltf(pos)) - (np.array(to_gltf(_BODY[parent][1])) if parent else 0.0)
        local *= 100.0
        if n in ("neck", "head"):  # inside the twist node's +90 deg about glTF Y: undo it on the translation
            local = np.array([-local[2], local[1], local[0]])
        if n == "neck":
            nodes[twist]["children"].append(index[n])
            nodes[index["chest"]]["children"].append(twist)
        else:
            (nodes[index[parent]] if parent else nodes[0])["children"].append(index[n])
        nodes[index[n]]["translation"] = local.tolist()
    if version == 0:
        ext = {"VRM": {"specVersion": "0.0", "humanoid": {"humanBones": [{"bone": n, "node": index[n]} for n in names]}}}
    else:
        v1 = {"Proximal": "Metacarpal", "Intermediate": "Proximal", "Distal": "Distal"}
        bones = {}
        for n in names:
            if "Thumb" in n:
                for a, b in v1.items():
                    if n.endswith(a):
                        n1 = n[: -len(a)] + b
                bones[n1] = {"node": index[n]}
            else:
                bones[n] = {"node": index[n]}
        ext = {"VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": bones}}}
    return {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "extensions": ext}


def glb_bytes(doc: dict) -> bytes:
    """`doc` as a GLB file with only its JSON chunk."""
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    return struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js)) + struct.pack("<II", len(js), 0x4E4F534A) + js


@pytest.fixture(scope="session")
def her_rig():
    from starforge_live.rig import rig_from_gltf
    return rig_from_gltf(vrm_doc(0))
