# SPDX-License-Identifier: Apache-2.0

"""The live rig: a VRM's humanoid skeleton in engine convention (+Z up, +Y front, +X her right), T-pose.

Reads the GLB's JSON chunk only (numpy and the standard library). VRM 0.x models face -Z in glTF space,
VRM 1.0 models face +Z; both are turned so she faces +Y.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starforge_core.vrm_validation import parse_glb_json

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
        return Rig(tuple(keep), parents_arr, offsets.astype(np.float32), world, self.vrm_version)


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


def rig_from_gltf(doc: dict) -> Rig:
    """The live rig from a VRM's glTF JSON."""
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
    return Rig(names, parents_arr, offsets.astype(np.float32), pos.astype(np.float32), version)


def load_rig(path: str | Path) -> Rig:
    """The live rig of a .vrm file."""
    return rig_from_gltf(parse_glb_json(Path(path).read_bytes()))
