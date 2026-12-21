# SPDX-License-Identifier: Apache-2.0

import io

import pytest
from PIL import Image

from starforge_live.record import adapter_flag, parse_script, sheet


def test_adapter_flag_splits_the_luid_into_high_and_low_decimal():
    adapters = [("NVIDIA GeForce RTX 5080", 0x0000_0001_0000_1234),
                ("NVIDIA GeForce RTX 5060 Ti", 0x0000_0002_8000_0001),
                ("Microsoft Basic Render Driver", 0x0000_0000_0000_9999)]
    assert adapter_flag(adapters, "5060 Ti") == f"2,{0x8000_0001}"
    assert adapter_flag(adapters, "5080") == f"1,{0x1234}"


def test_adapter_flag_refuses_when_the_card_is_missing():
    with pytest.raises(RuntimeError, match="5060 Ti"):
        adapter_flag([("NVIDIA GeForce RTX 5080", 5)], "5060 Ti")


def test_parse_script_defaults_and_sorts():
    assert parse_script(None) == ("wide", [])
    cam, cmds = parse_script({"cam": "follow", "commands": [
        {"t": 2.0, "type": "walk_to", "x": 0, "y": 0}, {"t": 0.5, "type": "walk_to", "x": 1.5, "y": 0.5}]})
    assert cam == "follow"
    assert [c["t"] for c in cmds] == [0.5, 2.0]


def test_portrait_script():
    assert parse_script({"cam": "portrait"}) == ("portrait", [])


@pytest.mark.parametrize("bad", [{"cam": "top"}, {"commands": [{"t": 1.0}]}])
def test_parse_script_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_script(bad)


def test_sheet_tiles_eight_frames_two_across(tmp_path):
    frames = []
    for i in range(20):
        buf = io.BytesIO()
        Image.new("RGB", (192, 108), (i * 12, 0, 0)).save(buf, "PNG")
        frames.append(buf.getvalue())
    out = tmp_path / "s.png"
    sheet(frames, out, width=96)
    img = Image.open(out)
    assert img.size == (192, 4 * 54)
    assert img.getpixel((10, 10))[0] == 0  # first frame top left
    assert img.getpixel((96 + 10, 3 * 54 + 10))[0] == 19 * 12  # last frame bottom right
