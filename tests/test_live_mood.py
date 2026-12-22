"""What she feels (starforge/live/mood.py) and how the server hands it on to her body and to the pages."""
import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from starforge.live import server
from starforge.live.mood import AWAY, EASE, Mood
from test_live_server import Fake


def feel(label, **more):
    return {"type": "feeling", "label": label, **more}


def after(mood, start, seconds):
    for k in range(int(seconds * 30) + 1):
        told = mood.at(start + k / 30)
    return told


def test_the_latest_feeling_wins_and_holds_whoever_sent_it():
    mood = Mood(1)
    mood.hear(feel("happy", source="iris"), 0.0)
    label, strength, state = after(mood, 0.0, 10)
    assert label == "happy" and 0.4 < strength < 0.7 and state == "idle"
    mood.hear(feel("sassy", intensity=0.62, source="turn"), 10.0)
    assert mood.at(10.0)[:2] == ("sassy", 0.0)  # it starts from nothing
    label, strength, _ = after(mood, 10.0, 600)
    assert label == "sassy" and 0.62 * 0.87 < strength < 0.62 * 1.13
    mood.hear(feel("neutral"), 610.0)
    assert after(mood, 610.0, 5) == ("neutral", 0.0, "idle")


def test_every_feeling_eases_in_at_its_own_pace_and_never_twice_as_strongly():
    came = {}
    for label in EASE:
        mood, seen = Mood(3), []
        mood.hear(feel(label, intensity=0.6), 0.0)
        for k in range(300):
            seen.append(mood.at(k / 60)[1])
        assert max(abs(b - a) for a, b in zip(seen, seen[1:])) < 0.12
        came[label] = next((k for k, s in enumerate(seen) if s > 0.3), None)
    assert came["surprised"] < came["excited"] < came["happy"] < came["sad"] < came["tired"] and came["neutral"] is None
    shown = set()
    for _ in range(5):
        mood.hear(feel("angry", intensity=0.6), 0.0)
        shown.add(round(mood.goal, 4))
    assert len(shown) == 5


def test_she_goes_back_to_neutral_when_her_sender_stays_away():
    mood = Mood(1)
    mood.hear(feel("sad", intensity=1), 0.0)
    mood.hear({"type": "context", "state": "speaking"}, 0.0)
    after(mood, 0.0, 10)
    mood.left(10.0)
    assert after(mood, 10.0, AWAY - 1)[0] == "sad"
    mood.back()  # it was the wire, not the sender
    assert after(mood, 10.0, AWAY + 5)[0::2] == ("sad", "speaking")
    mood.left(40.0)
    assert after(mood, 40.0, AWAY + 1) == ("neutral", 0.0, "idle")


def test_what_is_no_feeling_is_refused_and_changes_nothing():
    mood = Mood(1)
    mood.hear(feel("happy", intensity=1), 0.0)
    for wrong in (feel("bored"), feel(None), feel(["sad"]), feel("sad", intensity=float("nan")), feel("sad", intensity="much"),
                  {"type": "context", "state": "dancing"}, {"type": "context"}, {"type": "mood"}):
        with pytest.raises((ValueError, TypeError)):
            mood.hear(wrong, 1.0)
    assert after(mood, 0.0, 5)[0] == "happy"


def test_her_body_and_every_page_hear_it_from_the_voice_socket_and_from_a_mind_on_live(tmp_path):
    async def body():
        avatar = tmp_path / "a.vrm"
        avatar.write_bytes(b"glTF-fake")
        async with TestClient(TestServer(server.make_app(avatar, Fake))) as client:
            async def mood(ws, label, most=0.0):
                while (m := json.loads(d) if isinstance(d := (await ws.receive(3)).data, str) else {}).get("label") != label or m["strength"] < most:
                    pass
                return m

            page, voice = await client.ws_connect("/live"), await client.ws_connect("/voice")
            assert (await mood(page, "neutral"))["state"] == "idle"
            for wrong in (feel("bored"), feel({}), {"type": "context", "state": 3}):
                await voice.send_json(wrong)
                await page.send_json(wrong)
            await voice.send_json({"type": "context", "state": "speaking"})
            await voice.send_json(feel("excited", intensity=0.9, source="turn"))
            m = await mood(page, "excited", 0.5)
            assert m["type"] == "mood" and m["state"] == "speaking"
            late = await client.ws_connect("/live")
            assert (await mood(late, "excited"))["strength"] >= 0.5
            await late.send_json(feel("angry", intensity=0.5, source="iris"))
            await mood(page, "angry", 0.2)
            commands = client.app[server.SOURCE].commands
            assert {c["type"] for c in commands} == {"mood"} and {"excited", "angry"} <= {c["label"] for c in commands}
            assert client.app[server.MOOD].until == float("inf")
            await voice.close()  # it did not send the last one
            await asyncio.sleep(0.05)
            assert client.app[server.MOOD].until == float("inf")
            again = await client.ws_connect("/voice")  # who speaks for her comes back before its old socket is gone
            await late.close()
            await asyncio.sleep(0.05)
            assert client.app[server.MOOD].until == float("inf")
            await again.close()
            await asyncio.sleep(0.05)
            assert client.app[server.MOOD].until < float("inf")

    asyncio.run(body())
