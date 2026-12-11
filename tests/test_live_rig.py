"""The live rig from a synthetic VRM: facing per version, node transforms composed, parents, 1.0 thumb names."""
import json
import struct

import numpy as np
import pytest

from conftest import _BODY, glb_bytes, vrm_doc
from starforge_live.rig import load_rig


@pytest.mark.parametrize("version", [0, 1])
def test_rig_faces_front_in_engine_convention(tmp_path, version):
    path = tmp_path / "her.vrm"
    path.write_bytes(glb_bytes(vrm_doc(version)))
    rig = load_rig(path)
    assert rig.vrm_version == version
    w = {n: rig.rest_world[i] for i, n in enumerate(rig.names)}
    assert w["leftHand"][0] < -0.5 and w["rightHand"][0] > 0.5  # her left is -X
    assert w["leftToes"][1] > w["leftFoot"][1] + 0.05  # toes in front (+Y)
    assert w["head"][2] > w["hips"][2] + 0.3
    assert abs(w["hips"][2] - 0.952) < 1e-5
    # every position composed through the scaled armature and the rotated neck node
    for n, (_, pos) in _BODY.items():
        n1 = n.replace("ThumbProximal", "ThumbMetacarpal").replace("ThumbIntermediate", "ThumbProximal")
        assert np.allclose(w[n1], pos, atol=1e-5), n


def test_rig_parents_offsets_and_names(her_rig):
    r = her_rig
    assert r.names[0] == "hips" and r.parents[0] == -1
    assert r.names[r.parents[r.index("neck")]] == "chest"  # the non-humanoid twist node is skipped
    assert "leftThumbMetacarpal" in r.names and "leftThumbIntermediate" not in r.names
    child = r.rest_world[1:]
    assert np.allclose(child, r.rest_world[r.parents[1:]] + r.offsets[1:], atol=1e-6)
    sub = r.subset(("hips", "leftUpperLeg", "leftFoot"))
    assert sub.names == ("hips", "leftUpperLeg", "leftFoot") and sub.parents.tolist() == [-1, 0, 1]
    assert np.allclose(sub.offsets[2], r.rest_world[r.index("leftFoot")] - r.rest_world[r.index("leftUpperLeg")])


def test_rig_reads_the_tip_of_each_shoe(tmp_path):
    """The foremost vertex that follows a toes bone is the tip of that shoe; a file without a mesh has none."""
    doc = vrm_doc(1)
    node = {s: doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"][f"{s}Toes"]["node"] for s in ("left", "right")}
    tip = np.array([0.0, 0.045, -0.019])
    engine = np.array([np.array(_BODY[f"{s}Toes"][1]) + d for s in ("left", "right") for d in ([0.0, 0.02, -0.01], tip)])
    blob = ((engine @ np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])).astype("<f4").tobytes()  # engine -> glTF axes
            + np.array([[0, 0, 0, 0]] * 2 + [[1, 0, 0, 0]] * 2, dtype="u1").tobytes()
            + np.tile(np.array([1, 0, 0, 0], dtype="<f4"), (4, 1)).tobytes())
    doc["buffers"] = [{"byteLength": len(blob)}]
    doc["bufferViews"] = [{"buffer": 0, "byteOffset": a, "byteLength": n} for a, n in ((0, 48), (48, 16), (64, 64))]
    doc["accessors"] = [{"bufferView": i, "componentType": c, "count": 4, "type": t}
                        for i, (c, t) in enumerate(((5126, "VEC3"), (5121, "VEC4"), (5126, "VEC4")))]
    doc["skins"] = [{"joints": [node["left"], node["right"]]}]
    doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}]
    doc["nodes"].append({"mesh": 0, "skin": 0})
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    path = tmp_path / "her.vrm"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    assert np.allclose(load_rig(path).toe_tip, [tip, tip], atol=1e-6)
    path.write_bytes(glb_bytes(vrm_doc(1)))
    assert load_rig(path).toe_tip is None


def test_rig_reads_her_outline_about_the_hips(tmp_path):
    """Vertices that follow the hips, up to 10 cm over them, are her outline there; the forearm's skin stands as far
    from its bone as its own vertices do. A file without a mesh has neither."""
    doc = vrm_doc(1)
    bones = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    hips, elbow, wrist = (np.array(_BODY[b][1]) for b in ("hips", "leftLowerArm", "leftHand"))
    mid = 0.5 * (elbow + wrist)
    engine = np.array([hips + [0.15, 0.0, -0.1], hips + [-0.15, 0.0, 0.05], hips + [0.0, 0.0, 0.2],
                       mid + [0.0, 0.03, 0.0], mid + [0.0, 0.0, -0.03]])
    blob = ((engine @ np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])).astype("<f4").tobytes()
            + np.array([[0, 0, 0, 0]] * 3 + [[1, 0, 0, 0]] * 2, dtype="u1").tobytes()
            + np.tile(np.array([1, 0, 0, 0], dtype="<f4"), (5, 1)).tobytes())
    doc["buffers"] = [{"byteLength": len(blob)}]
    doc["bufferViews"] = [{"buffer": 0, "byteOffset": a, "byteLength": n} for a, n in ((0, 60), (60, 20), (80, 80))]
    doc["accessors"] = [{"bufferView": i, "componentType": c, "count": 5, "type": t}
                        for i, (c, t) in enumerate(((5126, "VEC3"), (5121, "VEC4"), (5126, "VEC4")))]
    doc["skins"] = [{"joints": [bones["hips"]["node"], bones["leftLowerArm"]["node"]]}]
    doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}]
    doc["nodes"].append({"mesh": 0, "skin": 0})
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    path = tmp_path / "her.vrm"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    rig = load_rig(path)
    assert np.allclose(rig.hip_skin, engine[:2], atol=1e-6) and abs(rig.arm_radius - 0.03) < 1e-5
    assert np.allclose(rig.subset(rig.names[:30]).hip_skin, engine[:2], atol=1e-6)
    path.write_bytes(glb_bytes(vrm_doc(1)))
    assert load_rig(path).hip_skin is None
