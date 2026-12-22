"""The stage server's two WebSocket modes and files, with a tiny fake source. No private assets."""
import asyncio
import json
import random
import re
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from yarl import URL

from starforge.live import contract, server


class Fake:
    bones = ("hips", "head")

    def __init__(self):
        self.time, self.commands = 0.0, []

    def step(self, dt):
        self.time += dt
        q = np.tile(np.array([0, 0, 0, 1], np.float32), (2, 1))
        return contract.LiveFrame(self.time, np.array([self.time, 0, 0.9], np.float32), q)

    def command(self, cmd):
        self.commands.append(cmd)


def _run(tmp_path, body, tick=False, **files):
    avatar = tmp_path / "a.vrm"
    avatar.write_bytes(b"glTF-fake")
    made = []

    def factory():
        made.append(Fake())
        return made[-1]

    async def main():
        app = server.make_app(avatar, factory, tick=tick, **files)
        async with TestClient(TestServer(app)) as client:
            await body(client, made)

    asyncio.run(main())
    return made


def test_files_are_served(tmp_path):
    async def body(client, made):
        assert await (await client.get("/avatar.vrm")).read() == b"glTF-fake"
        room = await (await client.get("/room.json")).json(content_type=None)
        assert "walkable" in room
        assert "three" in await (await client.get("/vendor/VERSIONS.txt")).text()

    _run(tmp_path, body)


def test_her_look_is_served_and_is_empty_without_its_file(tmp_path):
    async def body(client, made):
        assert await (await client.get("/look.json")).json(content_type=None) == wanted[0]

    wanted = [{}]
    _run(tmp_path, body)
    _run(tmp_path, body, look=tmp_path / "look.json")  # named, not there
    wanted[0] = {"scale": 2, "materials": {"Hair": {"shade": [0.8, 0.8, 0.9]}}}
    (tmp_path / "look.json").write_text(json.dumps(wanted[0]), encoding="utf-8")
    _run(tmp_path, body, look=tmp_path / "look.json")


def test_the_look_still_fits_the_toon_shader_in_the_tree():
    """look.js lights her as one light by adding lines to three-vrm's MToon shader: the lines it holds on to must
    be there as often as it expects, or a new three-vrm would leave her drawn wrongly (the page throws)."""
    web = Path(server.__file__).parent / "web"
    look = (web / "look.js").read_text(encoding="utf-8")
    shader = (web / "vendor" / "three-vrm" / "three-vrm.module.min.js").read_text(encoding="utf-8")
    anchors = dict(re.findall(r"^const (SUM|UNIFORM|EACH) = '([^']+)';", look, re.M))
    assert {name: shader.count(anchor) for name, anchor in anchors.items()} == {"SUM": 1, "UNIFORM": 1, "EACH": 2}


def page_modules(web: Path, live: bool = True) -> tuple[set[Path], set[Path]]:
    """The modules the page loads, followed from main.js through the import map: (found, missing). live: with those
    only the live page asks for (import("./...") as it runs)."""
    html = (web / "index.html").read_text(encoding="utf-8")
    mapped = json.loads(html.split('<script type="importmap">')[1].split("</script>")[0])["imports"]
    statement = re.compile(r"""^\s*(?:import|export)\b(?:[^;'"]*?\bfrom)?\s*['"]([^'"]+)['"]""", re.M)
    found, missing, todo = set(), set(), [web / "main.js"]
    while todo:
        path = todo.pop().resolve()
        if path in found or path in missing:
            continue
        if not path.is_file():
            missing.add(path)
            continue
        found.add(path)
        text = path.read_text(encoding="utf-8")
        for name in statement.findall(text) + (re.findall(r"""\bimport\('(\./[^']+)'\)""", text) if live else []):
            if name.startswith("."):
                todo.append(path.parent / name)
            else:
                key = max((k for k in mapped if name == k or (k.endswith("/") and name.startswith(k))), key=len)
                todo.append(web / (mapped[key] + name[len(key):]))
    return found, missing


def test_every_module_the_page_imports_is_in_the_tree():
    """A fresh checkout must hold the whole page (three's build folder was once lost to a "build/" ignore rule)."""
    found, missing = page_modules(Path(server.__file__).parent / "web")
    assert not missing, sorted(p.name for p in missing)
    assert {"three.module.js", "three.core.js", "GLTFLoader.js", "room.js"} <= {p.name for p in found}
    ours = {"atelier.js", "feeling.js", "host.js", "mouth.js", "panel.js", "still.js"}  # the recorder's lockstep page never loads the controls
    assert ours <= {p.name for p in found}
    assert not ours & {p.name for p in page_modules(Path(server.__file__).parent / "web", live=False)[0]}


def test_step_is_lockstep_with_a_fresh_source_per_connection(tmp_path):
    async def body(client, made):
        for _ in range(2):
            ws = await client.ws_connect("/step")
            assert json.loads((await ws.receive()).data)["bones"] == ["hips", "head"]
            for k in range(3):
                await ws.send_str(json.dumps({"type": "step", "dt": 0.5}))
                frame = contract.unpack((await ws.receive()).data, 2)
                assert frame.time == 0.5 * (k + 1)  # each step advances exactly dt, from zero on every connection
            await ws.send_str(json.dumps({"type": "walk_to", "x": 1.0, "y": 0.5}))
            await ws.send_str("not json")
            await ws.send_str(json.dumps({"type": "walk_to", "x": float("nan"), "y": 0.5}))  # no place to go to
            await ws.send_str(json.dumps({"type": "step", "dt": 0.25}))
            assert contract.unpack((await ws.receive()).data, 2).time == 1.75
            await ws.close()
        assert made[-1].commands == [{"type": "walk_to", "x": 1.0, "y": 0.5}]

    made = _run(tmp_path, body)
    assert len(made) == 3  # the shared /live source plus one per /step connection


def test_what_she_looks_at_is_told_once_when_it_changes(tmp_path):
    """A source with a gaze (the point she looks at, or None): the page hears of it before the frame that shows it,
    once per change, and a page joining /live while she looks hears it after the hello."""
    async def body(client, made):
        ws = await client.ws_connect("/step")
        await ws.receive()
        step = json.dumps({"type": "step", "dt": 0.5})
        await ws.send_str(step)
        assert (await ws.receive()).type == WSMsgType.BINARY  # she looks at nothing: frames only
        made[-1].gaze = np.array([0.5, -2.0, 1.25])
        await ws.send_str(step)
        assert json.loads((await ws.receive()).data) == {"type": "gaze", "point": [-0.5, 1.25, -2.0]}
        assert (await ws.receive()).type == WSMsgType.BINARY
        await ws.send_str(step)
        assert (await ws.receive()).type == WSMsgType.BINARY  # unchanged: not told again
        made[-1].gaze = None
        await ws.send_str(step)
        assert json.loads((await ws.receive()).data) == {"type": "gaze", "point": None}
        assert (await ws.receive()).type == WSMsgType.BINARY
        made[0].gaze = np.array([1.0, 0.0, 1.5])
        live = await client.ws_connect("/live")
        assert json.loads((await live.receive()).data)["type"] == "hello"
        assert json.loads((await live.receive()).data) == {"type": "gaze", "point": [-1.0, 1.5, 0.0]}

    _run(tmp_path, body)


def test_live_streams_the_shared_source_at_60_hz(tmp_path):
    async def body(client, made):
        ws = await client.ws_connect("/live")
        assert json.loads((await ws.receive()).data) == json.loads(contract.hello(("hips", "head"), 60))
        assert json.loads((await ws.receive()).data) == {"type": "stage", "paused": False, "roam": False}
        assert json.loads((await ws.receive()).data) == {"type": "mood", "label": "neutral", "strength": 0.0, "state": "idle"}
        await ws.send_str(json.dumps({"type": "walk_to", "x": -1.0, "y": 0.0}))
        times = []
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        while len(times) < 30:
            msg = await ws.receive()
            assert msg.type == WSMsgType.BINARY
            times.append(contract.unpack(msg.data, 2).time)
        wall = loop.time() - t0
        assert np.allclose(np.diff(times), 1 / 60, atol=1e-5)
        assert 0.3 < wall < 1.0  # 30 frames take about half a second
        assert made[0].commands == [{"type": "walk_to", "x": -1.0, "y": 0.0}]
        await ws.close()

    _run(tmp_path, body, tick=True)


def test_a_plug_in_is_served_from_its_folder_and_nothing_beside_it(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "hers.js").write_text("export const direct = true;", encoding="utf-8")
    (folder / "helper.js").write_text("export {};", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")

    async def body(client, made):
        about = await (await client.get("/stage.json")).json()
        assert about == {"plugin": "/plugin/hers.js", "mind": False, "acts": []}
        page = await client.get(about["plugin"])
        assert page.status == 200 and "javascript" in page.content_type
        assert (await client.get("/plugin/helper.js")).status == 200
        for path in ("/plugin/../secret.txt", "/plugin/%2e%2e/secret.txt", "/plugin/..%2fsecret.txt", "/plugin/..%5csecret.txt",
                     "/plugin/" + (tmp_path / "secret.txt").as_posix(), "/plugin/"):
            assert (await client.get(URL(path, encoded=True))).status in (403, 404), path

    _run(tmp_path, body, plugin=folder / "hers.js")


def test_without_a_plug_in_or_with_one_that_is_missing_the_stage_stands(tmp_path):
    async def body(client, made):
        assert (await (await client.get("/stage.json")).json())["plugin"] is None
        assert (await client.get("/plugin/hers.js")).status == 404
        assert (await client.get("/")).status == 200

    _run(tmp_path, body)
    _run(tmp_path, body, plugin=tmp_path / "gone" / "hers.js")


def test_the_settings_may_name_her_plug_in_her_room_and_her_look():
    plain = server.files({"data": "d"})
    assert plain == {"look": Path("d/look.json"), "room": Path(server.__file__).parent / "room.json", "plugin": None}
    assert server.files({"data": "d", "look": "l.json", "room": "r.json", "plugin": "p.js"}) == {
        "look": Path("l.json"), "room": Path("r.json"), "plugin": Path("p.js")}


def test_the_shared_source_rests_while_nobody_watches_and_while_paused(tmp_path):
    async def told(ws):
        while (msg := await ws.receive(2)).type != WSMsgType.TEXT or json.loads(msg.data)["type"] != "stage":
            pass
        return json.loads(msg.data)

    async def body(client, made):
        await asyncio.sleep(0.3)
        assert made[0].time == 0
        ws, other = await client.ws_connect("/live"), await client.ws_connect("/live")
        await told(ws), await told(other)
        await asyncio.sleep(0.4)
        assert made[0].time > 0.1
        await ws.send_str(json.dumps({"type": "pause", "on": True}))
        assert await told(ws) == await told(other) == {"type": "stage", "paused": True, "roam": False}
        await asyncio.sleep(0.1)
        held = made[0].time
        await asyncio.sleep(0.3)
        assert made[0].time == held
        await ws.send_str(json.dumps({"type": "pause", "on": False}))
        await asyncio.sleep(0.4)
        assert held < made[0].time < held + 0.6  # she goes on from there: the pause is not caught up
        assert made[0].commands == []  # the stage's own switches never reach her
        await ws.close(), await other.close()
        await asyncio.sleep(0.2)
        held = made[0].time
        await asyncio.sleep(0.3)
        assert made[0].time == held

    _run(tmp_path, body, tick=True)


ROOM = {"walkable": {"min": [-1.0, -1.0], "max": [1.0, 1.0]}, "obstacles": [],
        "spots": {"a": {"pos": [0.5, 0.5]}, "b": {"pos": [-0.5, 0.5], "look": [-0.5, 3.0, 1.4]}}}


def _roamed(monkeypatch, seconds, seed=1, sways=0.0):
    """Every command a roaming body is given, with its time: a body that walks at half a metre a second."""
    monkeypatch.setattr(server, "random", random.Random(seed))
    stroll, at, goal, out = server.Stroll(ROOM), np.zeros(2), np.zeros(2), []
    assert not any(stroll.next(at, 0.1) for _ in range(200))  # it is off until switched on
    assert not stroll.switch({"type": "go", "spot": "a"}) and stroll.switch({"type": "roam", "on": True})
    for k in range(int(seconds * 20)):
        gap = goal - at
        at = at + gap * min(0.025 / max(np.linalg.norm(gap), 1e-9), 1.0)
        for cmd in stroll.next(at + [sways * np.sin(k / 5.0), 0.0], 0.05, 0.0):
            out.append((k / 20, cmd, float(np.linalg.norm(goal - at))))
            goal = {"go": lambda: np.array(ROOM["spots"][cmd["spot"]]["pos"]), "walk_to": lambda: np.array([cmd["x"], cmd["y"]]),
                    "stop": at.copy}.get(cmd["type"], lambda: goal)()
    return out


def test_roaming_she_goes_and_looks_about_as_a_person_does(monkeypatch):
    told = _roamed(monkeypatch, 1200)
    went = [(t, c, left) for t, c, left in told if c["type"] in ("go", "walk_to")]
    assert went[0][0] < 1.5  # she sets off at once
    assert {c["type"] for _, c, _ in told} == {"go", "walk_to", "look", "stop"}
    assert all(abs(c["x"]) <= 1.0 and abs(c["y"]) <= 1.0 for _, c, _ in went if c["type"] == "walk_to")
    waits = np.diff([t for t, _, _ in went])
    assert waits.min() < 3.0 and waits.max() > 12.0 and len(set(waits.round(1))) > len(waits) / 3  # no beat to it
    assert 0.03 < np.mean([left > 0.05 for _, _, left in went]) < 0.4  # now and then she changes her mind on the way
    looks = [c for _, c, _ in told if c["type"] == "look"]
    assert all(len(b) == 1 for a, b in zip(looks, looks[1:]) if len(a) > 1)  # every look is let go of again
    assert [c for _, c, _ in _roamed(monkeypatch, 60, seed=2)] != [c for t, c, _ in told if t < 60]


def test_a_swaying_stand_is_a_stand(monkeypatch):
    """Her weight shifts carry her hips a few centimetres, faster at times than a slow step: she is sent on all the same."""
    assert max(np.diff([t for t, c, _ in _roamed(monkeypatch, 600, sways=0.04) if c["type"] != "look"])) < 80.0


def test_a_page_that_sends_her_somewhere_is_not_overruled(monkeypatch):
    monkeypatch.setattr(server, "random", random.Random(3))
    stroll = server.Stroll(ROOM)
    stroll.switch({"type": "roam", "on": True})
    stroll.next((0, 0), 0.1)
    stroll.steered({"type": "walk_to"})
    told = [c for k in range(80) for c in stroll.next((0.02 * k, 0), 0.05)]  # four seconds on the way there
    assert all(c == {"type": "look"} for c in told)
    stroll.switch({"type": "roam", "on": False})
    stroll.next((2, 0), 0.05)
    assert not any(stroll.next((2, 0), 0.1) for _ in range(600)) and not stroll.looking


def test_a_page_that_joins_a_paused_stage_is_given_her_last_frame(tmp_path):
    async def body(client, made):
        ws = await client.ws_connect("/live")
        while (await ws.receive(2)).type != WSMsgType.BINARY:
            pass
        await ws.send_str(json.dumps({"type": "pause", "on": True}))
        await asyncio.sleep(0.3)
        late = await client.ws_connect("/live")
        heard = [await late.receive(2) for _ in range(4)]
        assert [m.type for m in heard] == [*[WSMsgType.TEXT] * 3, WSMsgType.BINARY]
        assert abs(contract.unpack(heard[3].data, 2).time - made[0].time) < 1e-5

    _run(tmp_path, body, tick=True)


def test_health_tells_a_program_beside_the_browser_how_the_stage_is_doing(tmp_path):
    async def body(client, made):
        async def health():
            return await (await client.get("/health")).json()

        assert await health() == {"frame_age": None, "viewers": 0, "paused": False, "roam": False, "mind": False}
        ws = await client.ws_connect("/live")
        while (await ws.receive(2)).type != WSMsgType.BINARY:
            pass
        now = await health()
        assert now["viewers"] == 1 and now["frame_age"] < 0.2
        await ws.send_str(json.dumps({"type": "roam", "on": True}))
        await ws.send_str(json.dumps({"type": "pause", "on": True}))
        await asyncio.sleep(0.4)
        now = await health()
        assert now["paused"] and now["roam"] and now["frame_age"] > 0.2

    _run(tmp_path, body, tick=True)


def test_a_page_of_another_site_is_refused(tmp_path):
    async def body(client, made):
        own = f"http://{client.host}:{client.port}"
        for headers in ({}, {"Origin": own}, {"Host": f"localhost:{client.port}"}):
            assert (await client.get("/stage.json", headers=headers)).status == 200, headers
        await (await client.ws_connect("/live", headers={"Origin": own})).close()
        for headers in ({"Origin": "https://site.example"}, {"Origin": "null"}, {"Host": "site.example"},
                        {"Origin": "http://site.example", "Host": "site.example"}):
            for path in ("/stage.json", "/avatar.vrm", "/health", "/live", "/step"):
                assert (await client.get(path, headers=headers)).status == 403, (path, headers)
        assert len(made) == 1  # nobody else's /step built a source

    _run(tmp_path, body)


def test_factory_is_a_dotted_name():
    assert server.load_factory("starforge.live.posecheck.PoseCheck")().bones[0] == "hips"
    assert server.load_factory() is not None


def test_a_mind_is_joined_to_the_room_and_a_body_that_strays_is_put_back(tmp_path):
    """With a mind named in the settings, the room introduces itself to it, the mind's choice reaches the shared
    source, and a source that runs out of the room is reset and the mind told."""
    seen = []

    class Runaway(Fake):
        def step(self, dt):
            frame = super().step(dt)
            frame.root_position[0] *= 20.0  # out of the room within a quarter of a second
            return frame

        def command(self, cmd):
            super().command(cmd)
            if cmd == {"type": "reset"}:
                self.time = 0.0

    async def mind(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            seen.append(json.loads(msg.data))
            if len(seen) == 3:
                await ws.send_str(json.dumps({"command": "action", "data": {"id": "1", "name": "stand_still"}}))
        return ws

    async def main():
        stand_in = web.Application()
        stand_in.router.add_get("/", mind)
        runner = web.AppRunner(stand_in)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        avatar = tmp_path / "a.vrm"
        avatar.write_bytes(b"glTF-fake")
        url = f"ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/"
        app = server.make_app(avatar, Runaway, mind={"url": url, "name": "Mira"})
        async with TestClient(TestServer(app)) as client:
            for _ in range(100):
                if any("back in her room" in m.get("data", {}).get("message", "") for m in seen):
                    break
                await asyncio.sleep(0.05)
            assert (await (await client.get("/health")).json())["mind"] is True
        await runner.cleanup()
        return app[server.SOURCE].commands

    commands = asyncio.run(main())
    assert [m["command"] for m in seen[:3]] == ["startup", "actions/register", "context"]
    assert seen[0]["game"] == "Mira's room"
    assert {"id": "1", "success": True, "message": "Mira is stopping."} in [m.get("data") for m in seen]
    assert any(m.get("data", {}).get("message", "").startswith("Mira is back in her room") for m in seen)
    assert {"type": "stop"} in commands and {"type": "reset"} in commands
