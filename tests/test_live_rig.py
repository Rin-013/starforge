"""The live rig from a synthetic VRM: facing per version, node transforms composed, parents, 1.0 thumb names."""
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
