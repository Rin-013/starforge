# SPDX-License-Identifier: Apache-2.0

"""The live rig: a VRM's humanoid skeleton in engine convention (+Z up, +Y front, +X her right), T-pose.

Reads the GLB's JSON chunk, and from its mesh only the tip of each shoe and her outline about the hips (numpy and the
standard library). VRM 0.x
models face -Z in glTF space, VRM 1.0 models face +Z; both are turned so she faces +Y.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starforge.core.vrm_validation import parse_glb_json

# Every VRM 1.0 humanoid bone, parents before children. VRM 0.x thumbs are renamed to their 1.0 names (V0_THUMBS),
# the names three-vrm uses for a normalized humanoid.
HUMANOID_ORDER: tuple[str, ...] = (
    "hips", "spine", "chest", "upperChest", "neck", "head", "leftEye", "rightEye", "jaw",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
    "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
) + tuple(
    f"{side}{finger}{part}"
    for side in ("left", "right")
    for finger, parts in (
        ("Thumb", ("Metacarpal", "Proximal", "Distal")),
        ("Index", ("Proximal", "Intermediate", "Distal")),
        ("Middle", ("Proximal", "Intermediate", "Distal")),
        ("Ring", ("Proximal", "Intermediate", "Distal")),
        ("Little", ("Proximal", "Intermediate", "Distal")),
    )
    for part in parts
)
V0_THUMBS = {f"{s}Thumb{a}": f"{s}Thumb{b}" for s in ("left", "right")
             for a, b in (("Proximal", "Metacarpal"), ("Intermediate", "Proximal"), ("Distal", "Distal"))}


@dataclass
class Rig:
    """Humanoid bones in HUMANOID_ORDER, each with its nearest humanoid ancestor; identity on every bone = T-pose."""

    names: tuple[str, ...]
    parents: np.ndarray  # (J,) int32, -1 for hips
    offsets: np.ndarray  # (J, 3) rest offset from the parent (hips: its world position)
    rest_world: np.ndarray  # (J, 3) rest world positions
    vrm_version: int  # 0 or 1
    toe_tip: np.ndarray | None = None  # (2, 3) left, right: from the toes joint to the tip of the shoe; None = unknown
    hip_skin: np.ndarray | None = None  # (N, 3) rest points of her outline about the hips, what she wears included
    trunk_skin: np.ndarray | None = None  # (N, 3) rest points of her whole trunk with what she wears on it
    arm_radius: float = 0.0  # how far her forearm's skin stands from its bone
    thigh_radius: float = 0.0  # and how far the outer side of her thigh stands from its own, by the hand

    def index(self, name: str) -> int:
        return self.names.index(name)

    def subset(self, names: tuple[str, ...]) -> Rig:
        """The same rig restricted to `names` (in rig order), parents re-linked to the nearest kept ancestor."""
        keep = [n for n in self.names if n in names]
        parents = []
        for n in keep:
            p = int(self.parents[self.index(n)])
            while p >= 0 and self.names[p] not in keep:
                p = int(self.parents[p])
            parents.append(keep.index(self.names[p]) if p >= 0 else -1)
        idx = [self.index(n) for n in keep]
        world = self.rest_world[idx]
        parents_arr = np.array(parents, dtype=np.int32)
        offsets = world - np.where(parents_arr[:, None] >= 0, world[np.maximum(parents_arr, 0)], 0.0)
        return Rig(tuple(keep), parents_arr, offsets.astype(np.float32), world, self.vrm_version, self.toe_tip,
                   self.hip_skin, self.trunk_skin, self.arm_radius, self.thigh_radius)


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF stores column-major
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64)[None, :]
    m[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return m


_COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _accessor(doc: dict, raw: bytes, start: int, i: int) -> np.ndarray:
    """A glTF accessor's values (count, width) as floats, read from the GLB's binary chunk that starts at `start`."""
    a = doc["accessors"][i]
    view = doc["bufferViews"][a["bufferView"]]
    kind, width = np.dtype(_COMPONENT[a["componentType"]]), _WIDTH[a["type"]]
    out = np.ndarray((a["count"], width), kind, raw, start + view.get("byteOffset", 0) + a.get("byteOffset", 0),
                     (view.get("byteStride", kind.itemsize * width), kind.itemsize))
    return out / np.iinfo(kind).max if a.get("normalized") else out.astype(np.float64)


def _toe_tips(doc: dict, raw: bytes, bones: dict[str, int], to_engine: np.ndarray, rig: Rig) -> np.ndarray | None:
    """(2, 3) from the left and the right toes joint to the tip of that shoe at rest: the foremost vertex that follows
    the toes bone. Mesh positions are taken as rest-pose world positions, which is how a VRM stores them."""
    start = 28 + struct.unpack_from("<I", raw, 12)[0]
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", ())}

    def under(node: int | None, top: int) -> bool:
        while node is not None and node != top:
            node = parent.get(node)
        return node == top

    tips = []
    for side in ("left", "right"):
        if f"{side}Toes" not in bones:
            return None
        ball = rig.rest_world[rig.index(f"{side}Toes")].astype(np.float64)
        ahead = (ball - rig.rest_world[rig.index(f"{side}Foot")]) * [1.0, 1.0, 0.0]
        tip = None
        for node in doc["nodes"]:
            if "mesh" not in node or "skin" not in node:
                continue
            follows = np.array([under(j, bones[f"{side}Toes"]) for j in doc["skins"][node["skin"]]["joints"]])
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                at = prim["attributes"]
                if "JOINTS_0" not in at:
                    continue
                weight = (_accessor(doc, raw, start, at["WEIGHTS_0"]) * follows[_accessor(doc, raw, start, at["JOINTS_0"]).astype(int)]).sum(axis=1)
                p = (_accessor(doc, raw, start, at["POSITION"]) @ to_engine.T)[weight > 0.5]
                if len(p):
                    far = p[np.argmax((p - ball) @ ahead)]
                    if tip is None or (far - tip) @ ahead > 0.0:
                        tip = far
        if tip is None:
            return None
        tips.append(tip - ball)
    return np.array(tips)


def _hip_skin(doc: dict, raw: bytes, bones: dict[str, int], to_engine: np.ndarray, rig: Rig) -> tuple[np.ndarray | None, np.ndarray | None, float, float]:
    """Rest points of the mesh whose strongest joint is the hips or a joint under them that no other humanoid bone is
    over (what she wears there), up to 10 cm over the hips joint, at most 2000 of them; the same of her whole trunk
    (at most 8000); and the median distance of the
    forearm's own vertices from its bone, and how far the outer side of the thigh stands from its own."""
    start = 28 + struct.unpack_from("<I", raw, 12)[0]
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", ())}
    named = {node: name for name, node in bones.items()}

    def owner(node: int | None) -> str | None:
        while node is not None and node not in named:
            node = parent.get(node)
        return named.get(node)

    hips, trunk, arm, thigh = [], [], [], []
    for node in doc["nodes"]:
        if "mesh" not in node or "skin" not in node:
            continue
        own = np.array([owner(j) or "" for j in doc["skins"][node["skin"]]["joints"]])
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            at = prim["attributes"]
            if "JOINTS_0" not in at:
                continue
            joints, weights = _accessor(doc, raw, start, at["JOINTS_0"]).astype(int), _accessor(doc, raw, start, at["WEIGHTS_0"])
            strongest = own[joints[np.arange(len(joints)), np.argmax(weights, axis=1)]]
            p = _accessor(doc, raw, start, at["POSITION"]) @ to_engine.T
            hips.append(p[strongest == "hips"])
            trunk.append(p[np.isin(strongest, ("hips", "spine", "chest", "upperChest"))])
            arm.append(p[strongest == "leftLowerArm"])
            thigh.append(p[strongest == "leftUpperLeg"])
    hips, arm = np.concatenate(hips) if hips else np.zeros((0, 3)), np.concatenate(arm) if arm else np.zeros((0, 3))
    hips = hips[hips[:, 2] < rig.rest_world[0, 2] + 0.1]
    if not len(hips) or not len(arm) or "leftHand" not in bones:
        return None, None, 0.0, 0.0

    def around(p: np.ndarray, bone: str, child: str) -> tuple[np.ndarray, np.ndarray]:
        a, b = (rig.rest_world[rig.index(n)].astype(float) for n in (bone, child))
        along = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        return along, np.linalg.norm(p - a - along[:, None] * (b - a), axis=1)

    # the outer side of the upper quarter, where a hand hangs: her leg is widest there, and the hem of a skirt, a dense
    # ring far from it, is lower
    skin = np.concatenate(thigh)
    along, far = around(skin, "leftUpperLeg", "leftLowerLeg")
    hip, knee = (rig.rest_world[rig.index(n)].astype(float) for n in ("leftUpperLeg", "leftLowerLeg"))
    off = skin - hip - along[:, None] * (knee - hip)
    far = far[(along < 0.25) & (-off[:, 0] > np.abs(off[:, 1]))]
    trunk = np.concatenate(trunk)
    return (hips[::-(-len(hips) // 2000)], trunk[::-(-len(trunk) // 8000)], float(np.median(around(arm, "leftLowerArm", "leftHand")[1])),
            float(np.median(far)) if len(far) else 0.0)


def rig_from_gltf(doc: dict, raw: bytes | None = None) -> Rig:
    """The live rig from a VRM's glTF JSON; with the file's bytes `raw`, also the tip of each shoe and her outline
    about the hips from its mesh."""
    ext = doc.get("extensions", {})
    if "VRMC_vrm" in ext:
        version = 1
        bones = {name: b["node"] for name, b in ext["VRMC_vrm"]["humanoid"]["humanBones"].items()}
    else:
        version = 0
        bones = {V0_THUMBS.get(b["bone"], b["bone"]): b["node"] for b in ext["VRM"]["humanoid"]["humanBones"] if "node" in b}
    nodes = doc["nodes"]
    node_parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", ())}
    world: dict[int, np.ndarray] = {}

    def world_of(i: int) -> np.ndarray:
        if i not in world:
            local = _node_matrix(nodes[i])
            world[i] = world_of(node_parent[i]) @ local if i in node_parent else local
        return world[i]

    # glTF (+Y up) to engine: 1.0 faces +Z, so front = +gz, her right = -gx; 0.x faces -Z, the other way round.
    to_engine = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) if version == 1 else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    names = tuple(n for n in HUMANOID_ORDER if n in bones)
    node_to_name = {bones[n]: n for n in names}
    parents = []
    for n in names:
        p = node_parent.get(bones[n])
        while p is not None and p not in node_to_name:
            p = node_parent.get(p)
        parents.append(names.index(node_to_name[p]) if p is not None else -1)
    pos = np.array([to_engine @ world_of(bones[n])[:3, 3] for n in names])
    parents_arr = np.array(parents, dtype=np.int32)
    offsets = pos - np.where(parents_arr[:, None] >= 0, pos[np.maximum(parents_arr, 0)], 0.0)
    rig = Rig(names, parents_arr, offsets.astype(np.float32), pos.astype(np.float32), version)
    if raw is not None:
        rig.toe_tip = _toe_tips(doc, raw, bones, to_engine, rig)
        rig.hip_skin, rig.trunk_skin, rig.arm_radius, rig.thigh_radius = _hip_skin(doc, raw, bones, to_engine, rig)
    return rig


def load_rig(path: str | Path) -> Rig:
    """The live rig of a .vrm file."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:  # only the parts it reads
        return rig_from_gltf(parse_glb_json(raw), raw)
