"""In-memory GLB fixtures. No temporary files, external assets or cleanup."""
import json
from pathlib import Path
import struct

import pytest

from starforge_core import vrm_validation as vrm

ROOT = Path(__file__).resolve().parents[1]


def glb(document):
    data = json.dumps(document).encode("utf-8")
    data += b" " * (-len(data) % 4)
    return struct.pack("<4sIIII", b"glTF", 2, 20 + len(data), len(data), 0x4E4F534A) + data


def fixture(version):
    nodes = [{"name": bone} for bone in vrm.REQUIRED_BONES] + [{"name": "face", "mesh": 0}]
    doc = {"asset": {"version": "2.0"}, "nodes": nodes,
           "meshes": [{"primitives": [{"targets": [{}, {}]}]}]}
    if version == 1:
        extension = {"specVersion": "1.0", "meta": {"commercialUsage": "corporation"},
                     "humanoid": {"humanBones": {bone: {"node": i} for i, bone in enumerate(vrm.REQUIRED_BONES)}},
                     "expressions": {"preset": {"aa": {"morphTargetBinds": [
                         {"node": len(nodes) - 1, "index": 0, "weight": .75}]}},
                         "custom": {"aa": {"morphTargetBinds": []}}}}
        doc["extensions"] = {"VRMC_vrm": extension}
    else:
        extension = {"meta": {"commercialUssageName": "Allow", "licenseName": "CC0"},
                     "humanoid": {"humanBones": [{"bone": bone, "node": i} for i, bone in enumerate(vrm.REQUIRED_BONES)]},
                     "blendShapeMaster": {"blendShapeGroups": [
                         {"presetName": "a", "binds": [{"mesh": 0, "index": 0, "weight": 75}]}]}}
        doc["extensions"] = {"VRM": extension}
    return doc, extension


@pytest.mark.parametrize("version", [0, 1])
def test_normalizes_bones_and_morphs(version):
    doc, _ = fixture(version)
    result = vrm.parse_vrm_metadata(glb(doc))
    assert result["doc"]["asset"]["version"] == "2.0"
    assert result["groups"]["a"][0]["weight"] == 75
    assert result["groups"]["a"][0]["mesh"] == 0
    assert result["bone_names"]["head"] == "head"
    assert result["groups"]["a"][0]["node"] == (len(doc["nodes"]) - 1 if version else None)
    if version:
        assert "custom:aa" in result["groups"]


@pytest.mark.parametrize("version", [0, 1])
def test_rejects_unapproved_or_missing_commercial_usage(version):
    doc, ext = fixture(version)
    ext["meta"] = {}
    with pytest.raises(ValueError, match="commercial"):
        vrm.parse_vrm_metadata(glb(doc))
    assert not vrm.parse_vrm_metadata(glb(doc), require_commercial=False)["commercial_allowed"]


@pytest.mark.parametrize("version", [0, 1])
def test_rejects_missing_studio_bone(version):
    doc, ext = fixture(version)
    if version:
        ext["humanoid"]["humanBones"].pop("head")
    else:
        ext["humanoid"]["humanBones"] = [b for b in ext["humanoid"]["humanBones"] if b["bone"] != "head"]
    with pytest.raises(ValueError, match="Missing Starforge"):
        vrm.parse_vrm_metadata(glb(doc))


@pytest.mark.parametrize("case", ["bad_node", "bad_mesh", "bad_target", "bad_weight", "bad_binary", "bad_override"])
def test_rejects_invalid_expression_reference(case):
    doc, ext = fixture(1)
    expression = ext["expressions"]["preset"]["aa"]
    bind = expression["morphTargetBinds"][0]
    if case == "bad_node": bind["node"] = 999
    elif case == "bad_mesh": doc["nodes"][-1]["mesh"] = 999
    elif case == "bad_target": bind["index"] = 999
    elif case == "bad_weight": bind["weight"] = float("nan")
    elif case == "bad_binary": expression["isBinary"] = "true"
    elif case == "bad_override": expression["overrideMouth"] = "invalid"
    with pytest.raises(ValueError):
        vrm.parse_vrm_metadata(glb(doc))


def test_retains_expression_controls_and_node_identity():
    doc, ext = fixture(1)
    doc["nodes"].append({"mesh": 0})
    expression = ext["expressions"]["preset"]["aa"]
    expression.update(isBinary=True, overrideMouth="block")
    expression["morphTargetBinds"].append({"node": len(doc["nodes"]) - 1, "index": 1, "weight": .25})
    result = vrm.parse_vrm_metadata(glb(doc))
    assert result["groups"]["a"][0]["node"] != result["groups"]["a"][1]["node"]
    assert result["expression_settings"]["a"]["overrideMouth"] == "block"
    assert result["expression_settings"]["a"]["isBinary"] is True


def test_unnamed_nodes_are_not_guessed():
    doc, _ = fixture(1)
    del doc["nodes"][0]["name"]
    result = vrm.parse_vrm_metadata(glb(doc))
    assert result["bone_names"]["hips"] is None
    assert result["warnings"]


@pytest.mark.parametrize("case", ["truncated", "magic", "length", "chunk", "missing_vrm", "ambiguous_vrm"])
def test_rejects_invalid_glb(case):
    doc, _ = fixture(1)
    if case == "missing_vrm": doc["extensions"] = {}
    if case == "ambiguous_vrm": doc["extensions"]["VRM"] = {}
    raw = glb(doc)
    if case == "truncated": raw = raw[:10]
    elif case == "magic": raw = b"FAIL" + raw[4:]
    elif case == "length": raw = raw[:-4]
    elif case == "chunk": raw = raw[:16] + struct.pack("<I", 0) + raw[20:]
    with pytest.raises(ValueError):
        vrm.parse_vrm_metadata(raw)


def test_outside_root_is_refused_before_read(monkeypatch):
    def forbidden_read(*args, **kwargs):
        raise AssertionError("Path was read before containment check")
    monkeypatch.setattr(Path, "read_bytes", forbidden_read)
    with pytest.raises(ValueError, match="outside"):
        vrm.load_vrm_metadata(ROOT.parent / "outside.vrm", project_root=ROOT)


def test_project_local_loader(monkeypatch):
    doc, _ = fixture(1)
    monkeypatch.setattr(Path, "read_bytes", lambda self: glb(doc))
    assert vrm.load_vrm_metadata(ROOT / "synthetic.vrm")["version"] == "1.0"


@pytest.mark.parametrize("version", [0, 1])
def test_unpadded_chunks_are_legacy_only(version):
    doc, _ = fixture(version)
    data = json.dumps(doc).encode("utf-8")
    if len(data) % 4 == 0:
        data += b" "
    raw = struct.pack("<4sIIII", b"glTF", 2, 20 + len(data), len(data), 0x4E4F534A) + data
    if version:
        with pytest.raises(ValueError, match="Unaligned VRM1"):
            vrm.parse_vrm_metadata(raw)
    else:
        assert any("padded" in warning for warning in vrm.parse_vrm_metadata(raw)["warnings"])
