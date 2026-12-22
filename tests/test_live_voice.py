"""Her mouth from the sound of her voice (starforge/live/voice.py) and the socket that takes it. Made-up sounds only."""
import asyncio
import base64
import json
import time

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from starforge.live import server
from starforge.live.voice import LEAD, SHAPES, Voice
from test_live_server import Fake

RATE = 24000


def vowel(first, second, seconds, pitch=200.0, level=0.1):
    """A buzz at pitch through two resonances: a vowel, near enough."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * f * t) * (np.exp(-((f - first) / 120) ** 2) + 0.12 * np.exp(-((f - second) / 200) ** 2) + 0.003)
            for f in np.arange(pitch, 4000, pitch))
    return level * x / np.sqrt((x ** 2).mean())


def piece(x, at, rate=RATE):
    return {"type": "sound", "at": at, "rate": rate, "pcm": base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()}


def heard(x, at=100.0, size=0.1, voice=None):
    """(times, rows) of the mouth for a sound handed over in pieces."""
    voice, n, times, rows = voice or Voice(), int(size * RATE), [], []
    for i in range(0, len(x), n):
        if message := voice.hear(piece(x[i:i + n], at + i / RATE), at - 1):
            m = json.loads(message)
            times += [m["at"] + k * m["every"] for k in range(len(m["shapes"]))]
            rows += m["shapes"]
    return np.array(times) - at, np.array(rows)


def test_each_vowel_has_its_own_shape():
    for shape, first, second in (("aa", 800, 1300), ("ih", 300, 2600), ("ou", 320, 900), ("ee", 500, 2300), ("oh", 500, 900)):
        _, rows = heard(vowel(first, second, 0.5))
        assert SHAPES[int(rows[-1].argmax())] == shape, (shape, rows[-1])
        assert 0.5 < rows[-1].sum() < 1.01


def test_the_mouth_opens_with_the_sound_and_shuts_between():
    quiet = np.zeros(int(0.3 * RATE))
    times, rows = heard(np.concatenate([quiet, vowel(800, 1300, 0.3), quiet]))
    opened = rows.sum(1)
    assert np.allclose(np.diff(times), 0.01) and abs(times[0] + LEAD) < 1e-3
    assert opened[times < 0.24].max() == 0
    assert abs(times[opened > 0.5][0] - 0.3) < 0.05 and abs(times[opened > 0.5][-1] - 0.6) < 0.05
    assert opened[times > 0.68].max() < 0.05
    assert not Voice().hear(piece(np.zeros(10), 100.0), 100.0)  # too short to say anything yet


def test_a_short_fall_of_the_level_shuts_the_lips():
    a = vowel(800, 1300, 0.2)
    times, rows = heard(np.concatenate([a, 0.1 * vowel(300, 900, 0.07), a]))
    assert rows.sum(1)[(times > 0.2) & (times < 0.27)].min() < 0.1


def test_noise_and_a_steady_vowel_do_not_flutter_and_quiet_speech_opens_little():
    noise = np.random.default_rng(1).normal(0, 0.1, RATE)
    for sound, most in ((noise, 0.4), (0.02 * noise, 0.0), (vowel(800, 1300, 1.0), 1.0)):
        opened = heard(sound)[1].sum(1)[40:]
        assert opened.max() <= most and np.abs(np.diff(opened)).max() < 0.02
    loud, soft = (heard(vowel(800, 1300, 0.5, level=v))[1].sum(1)[-1] for v in (0.1, 0.01))
    assert 0 < soft < 0.6 * loud


def test_how_the_sound_is_cut_into_pieces_changes_nothing():
    x = np.concatenate([vowel(800, 1300, 0.3), vowel(300, 2600, 0.33)])
    whole, cut = heard(x, size=1.0), heard(x, size=0.013)
    assert np.allclose(whole[0], cut[0], atol=1e-3) and np.abs(whole[1] - cut[1]).max() < 0.002


def test_a_sender_without_a_lead_is_followed_as_it_comes():
    x, voice, n, ends = vowel(800, 1300, 1.0), Voice(), int(0.02 * RATE), []
    for i in range(0, len(x), n):
        now = 100.0 + i / RATE + 0.02  # the piece has just been played
        if message := voice.hear(piece(x[i:i + n], 100.0 + i / RATE), now):
            m = json.loads(message)
            assert m["at"] >= now - (1e-3 if ends else 0.051) and (not ends or abs(m["at"] - ends[-1]) < (0.02 if len(ends) > 1 else 0.06))  # not over before it comes, no gap to see
            ends.append(m["at"] + m["every"] * len(m["shapes"]))
    assert ends[-1] - 101.0 < 0.06
    m = json.loads(voice.hear(piece(x, 200.0), 205.0))  # long over: it stays where it belongs
    assert m["at"] < 200.0


def test_a_line_whose_first_piece_barely_leads_its_sound_is_on_time():
    x, n = vowel(800, 1300, 0.8), int(0.08 * RATE)
    for lead in (0.0, 0.01, 0.03, 0.05):
        voice = Voice()
        for i in range(0, len(x), n):
            now = 100.0 - lead if i == 0 else 99.9 + i / RATE  # what follows is queued ahead again
            m = json.loads(voice.hear(piece(x[i:i + n], 100.0 + i / RATE), now))
            assert abs(m["at"] - (100.0 + i / RATE - LEAD)) < 0.04 and (i == 0) <= (abs(m["at"] - 100.0 + LEAD) < 1e-3)


def test_of_two_senders_the_one_whose_line_began_last_is_heard():
    voice, x, y, heard_ = Voice(), vowel(800, 1300, 2.0), vowel(300, 2600, 0.6), []
    n = int(0.08 * RATE)
    for i in range(0, len(x), n):  # one speaks for two seconds, the other from 0.8 to 1.4
        at = 100.0 + i / RATE
        for who, sound, since in (("a", x, 0), ("b", y, int(0.8 * RATE))):
            if 0 <= i - since < len(sound):
                if message := voice.hear(piece(sound[i - since:i - since + n], at), at - 0.2, who):
                    heard_.append((who, i / RATE, json.loads(message)))
    assert "".join(who for who, *_ in heard_).strip("a") == "b" * 8 and heard_[0][0] == heard_[-1][0] == "a"
    turns = [(who, "fresh" in m) for who, _, m in heard_ if "fresh" in m]
    assert turns == [("a", True), ("b", True), ("a", True)]
    assert np.sum(heard_[-1][2]["shapes"], 1).min() > 0.9
    assert voice.hush("b") is None and json.loads(voice.hush("a"))["shapes"] == []


def test_dates_that_are_a_little_off_do_not_shut_her_mouth():
    x, voice, off = vowel(800, 1300, 6.0), Voice(), np.random.default_rng(2)
    n, starts, rows = int(0.08 * RATE), [], []
    for i in range(0, len(x), n):
        m = json.loads(voice.hear(piece(x[i:i + n], 100.0 + 1.0002 * i / RATE + off.uniform(-0.02, 0.02)), 99.0))
        starts.append(m["at"] - 100.0 - 0.01 * len(rows))
        rows += m["shapes"]
    assert np.sum(rows, 1)[30:].min() > 0.95
    assert np.abs(np.diff(starts)).max() < 0.005 and abs(np.mean(starts[-20:]) + LEAD) < 0.01


def test_after_one_late_piece_the_mouth_comes_back_on_time():
    x, voice, n, late = vowel(800, 1300, 4.0), Voice(), int(0.08 * RATE), []
    for i in range(0, len(x), n):
        at = 100.0 + i / RATE
        m = json.loads(voice.hear(piece(x[i:i + n], at), at + 0.1 if 1.0 < i / RATE < 1.2 else at - 0.3))
        late.append(m["at"] - at)
    assert max(late) > 0.1 and max(late[:10]) < 0 and max(late[-10:]) < 0


def test_a_piece_that_is_a_mistake_is_refused():
    for wrong in (piece(np.zeros(11 * RATE), 100.0), piece(np.zeros(2400), 100000.0),
                  {"type": "loudness", "at": 100.0, "every": 0.01, "loudness": [0] * 2000}):
        with pytest.raises(ValueError):
            Voice().hear(wrong, 100.0)


def test_loudness_alone_moves_the_mouth_too():
    m = json.loads(Voice().hear({"type": "loudness", "at": 5.0, "every": 0.02, "loudness": [0.0] * 5 + [0.1] * 10 + [0.0] * 10}, 4.0))
    opened = np.sum(m["shapes"], 1)
    assert m["every"] == 0.02 and opened[:5].max() == 0 and opened[14] > 0.6 and opened[-1] < 0.05


def test_pages_hear_the_mouth_and_a_sender_that_goes_or_hushes_shuts_it(tmp_path):
    async def body():
        avatar = tmp_path / "a.vrm"
        avatar.write_bytes(b"glTF-fake")
        async with TestClient(TestServer(server.make_app(avatar, Fake, tick=False))) as client:
            async def mouth(ws):
                while (m := json.loads((await ws.receive(2)).data))["type"] != "mouth":
                    pass
                return m

            page, voice = await client.ws_connect("/live"), await client.ws_connect("/voice")
            await voice.send_str("not json")
            await voice.send_str("[1]")
            await voice.send_json({"type": "sound"})
            await voice.send_json(piece(vowel(800, 1300, 0.4), float("nan")))
            await voice.send_json({"type": "sound", "rate": float("inf"), "pcm": ""})
            soon = time.time() + 5
            await voice.send_json(piece(vowel(800, 1300, 0.4), soon))
            m = await mouth(page)
            assert abs(m["at"] - (soon - LEAD)) < 0.001 and len(m["shapes"][0]) == 5
            late = await client.ws_connect("/live")
            assert await mouth(late) == m  # it joins before the sound is heard
            await voice.send_json({"type": "hush"})
            assert await mouth(page) == await mouth(late) == {"type": "mouth", "shapes": []}
            await voice.send_json(piece(vowel(800, 1300, 0.4), soon))
            assert (await mouth(page))["shapes"]
            old, voice = voice, await client.ws_connect("/voice")
            await voice.send_json(piece(vowel(800, 1300, 0.4), soon + 0.4))
            assert (await mouth(page))["shapes"]
            await old.close()  # an older socket that goes says nothing for the one that speaks
            await voice.send_json(piece(vowel(800, 1300, 0.4), soon + 0.8))
            assert (await mouth(page))["shapes"]
            await voice.close()
            assert await mouth(page) == {"type": "mouth", "shapes": []}
            assert (await client.get("/voice", headers={"Origin": "https://site.example"})).status == 403
            assert client.app[server.SOURCE].commands == []
            silent = await client.ws_connect("/voice")  # it never reads: the server stops all the same
            await silent.send_json(piece(vowel(800, 1300, 0.4), time.time()))
            since = time.monotonic()
        assert time.monotonic() - since < 4

    asyncio.run(body())
