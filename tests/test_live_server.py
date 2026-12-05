"""The stage server's two WebSocket modes and files, with a tiny fake source. No private assets."""
import asyncio
import json
import re
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from starforge_live import contract, server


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


def _run(tmp_path, body, tick=False):
    avatar = tmp_path / "a.vrm"
    avatar.write_bytes(b"glTF-fake")
    made = []

    def factory():
        made.append(Fake())
        return made[-1]

    async def main():
        app = server.make_app(avatar, factory, tick=tick)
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


def page_modules(web: Path) -> tuple[set[Path], set[Path]]:
    """The modules the page loads, followed from main.js through the import map: (found, missing)."""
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
        for name in statement.findall(path.read_text(encoding="utf-8")):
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
            await ws.send_str(json.dumps({"type": "step", "dt": 0.25}))
            assert contract.unpack((await ws.receive()).data, 2).time == 1.75
            await ws.close()
        assert made[-1].commands == [{"type": "walk_to", "x": 1.0, "y": 0.5}]

    made = _run(tmp_path, body)
    assert len(made) == 3  # the shared /live source plus one per /step connection


def test_live_streams_the_shared_source_at_60_hz(tmp_path):
    async def body(client, made):
        ws = await client.ws_connect("/live")
        assert json.loads((await ws.receive()).data) == json.loads(contract.hello(("hips", "head"), 60))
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


def test_factory_is_a_dotted_name():
    assert server.load_factory("starforge_live.posecheck.PoseCheck")().bones[0] == "hips"
    assert server.load_factory() is not None
