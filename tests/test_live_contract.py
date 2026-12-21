"""The live wire contract: axes, byte layout, round trip. No private assets."""
import json
from pathlib import Path

import numpy as np

from starforge.core.schema import quat_from_axis_angle
from starforge.live import contract

ROOT = Path(__file__).resolve().parents[1]


def test_axes_map_right_front_up_to_stage():
    assert contract.convert_vec([1, 0, 0]).tolist() == [-1, 0, 0]  # her right is stage -X
    assert contract.convert_vec([0, 1, 0]).tolist() == [0, 0, 1]  # front is stage +Z
    assert contract.convert_vec([0, 0, 1]).tolist() == [0, 1, 0]  # up is stage +Y


def test_left_turn_stays_a_left_turn():
    engine = quat_from_axis_angle(np.array([0, 0, 1]), np.pi / 2)  # about engine up
    stage = quat_from_axis_angle(np.array([0, 1, 0]), np.pi / 2)  # about stage up
    assert np.allclose(contract.convert_quat(engine), stage, atol=1e-6)


def test_convert_is_its_own_inverse():
    rng = np.random.default_rng(0)
    v, q = rng.normal(size=(5, 3)), rng.normal(size=(5, 4))
    assert np.allclose(contract.convert_vec(contract.convert_vec(v)), v, atol=1e-6)
    assert np.allclose(contract.convert_quat(contract.convert_quat(q)), q, atol=1e-6)


def test_pack_layout_and_round_trip():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(3, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    frame = contract.LiveFrame(1.5, np.array([0.2, -0.4, 0.95], dtype=np.float32), q)
    data = contract.pack(frame)
    assert len(data) == 4 * (4 + 4 * 3)
    wire = np.frombuffer(data, dtype="<f4")
    assert wire[0] == 1.5 and np.allclose(wire[1:4], [-0.2, 0.95, -0.4])
    back = contract.unpack(data, 3)
    assert back.time == 1.5
    assert np.allclose(back.root_position, frame.root_position) and np.allclose(back.rotations, q)


def test_hello_names_the_bones_in_order():
    msg = json.loads(contract.hello(("hips", "spine"), 60))
    assert msg == {"type": "hello", "version": contract.WIRE_VERSION, "fps": 60.0, "bones": ["hips", "spine"]}


def test_gaze_names_the_point_she_looks_at_in_the_stage_s_convention():
    assert json.loads(contract.gaze((0.5, -2.0, 1.25))) == {"type": "gaze", "point": [-0.5, 1.25, -2.0]}
    assert json.loads(contract.gaze(None)) == {"type": "gaze", "point": None}


def test_default_room_is_well_formed():
    room = json.loads((ROOT / "starforge" / "live" / "room.json").read_text(encoding="utf-8"))
    lo, hi = np.array(room["walkable"]["min"]), np.array(room["walkable"]["max"])
    assert np.all(lo < hi)
    for spot in room["spots"].values():
        p = np.array(spot["pos"])
        assert np.all(p >= lo) and np.all(p <= hi)
        assert not any(np.all(p >= o["min"]) and np.all(p <= o["max"]) for o in room["obstacles"])
