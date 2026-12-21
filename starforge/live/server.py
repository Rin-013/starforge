# SPDX-License-Identifier: Apache-2.0

"""The stage server: serves the page, the avatar and the room, and streams poses over two WebSockets.

/live  one shared MotionSource ticking at 60 Hz; every client gets hello, then every frame.
/step  lockstep for the recorder: a fresh MotionSource per connection, one frame per {"type": "step", "dt": s}.
Any other text message from a client goes to the source's command().

With a mind in the settings the shared source is also joined to it (world.py): the mind chooses what she does.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from aiohttp import WSMsgType, web

from starforge.live import contract
from starforge.live.contract import MotionSource
from starforge.live.layers import Layered
from starforge.project import ROOT
from starforge.live.world import Outbox, World, connect

SOURCE_FACTORY = "starforge.live.clipwalk.walker"  # what drives her: she idles, turns and walks about her room
FPS = 60.0
HERE = Path(__file__).resolve().parent
log = logging.getLogger(__name__)
FACTORY = web.AppKey("factory", object)
SOURCE = web.AppKey("source", object)
CLIENTS = web.AppKey("clients", set)
WORLD = web.AppKey("world", object)  # (World, what it has to tell the mind) or None


def load_factory(dotted: str = SOURCE_FACTORY) -> Callable[[], MotionSource]:
    """The callable named by a dotted path, e.g. "package.module.Class"."""
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _file(path: Path) -> Callable:
    async def handler(_: web.Request) -> web.FileResponse:
        return web.FileResponse(path)

    return handler


def _look(path: Path | None) -> Callable:
    async def handler(_: web.Request) -> web.StreamResponse:
        return web.FileResponse(path) if path and path.is_file() else web.json_response({})

    return handler


def _parse(text: str) -> dict | None:
    """A client's text message as a command dict, or None (logged) if it is not one."""
    try:
        cmd = json.loads(text)
    except ValueError:
        cmd = None
    if not isinstance(cmd, dict):
        log.warning("not a JSON object, ignored: %.80s", text)
        return None
    return cmd


def _gaze(source: MotionSource, told) -> tuple[str | None, tuple | None]:
    """(the gaze message if what the source looks at is not what was told last, what is told now)."""
    point = getattr(source, "gaze", None)
    now = None if point is None else tuple(round(float(v), 2) for v in point)
    return (None if now == told else contract.gaze(now)), now


async def _ticker(app: web.Application) -> None:
    """Steps the shared source at FPS on a deadline clock and sends each frame to every /live client."""
    source, clients, dt = app[SOURCE], app[CLIENTS], 1.0 / FPS
    world, outbox = app[WORLD] or (None, None)
    take, state = getattr(source, "take_events", None), getattr(source, "state", None)  # a body with layers
    deadline, told = time.perf_counter(), None
    while True:
        now = time.perf_counter()
        if now - deadline > 0.25:  # stalled (debugger, sleep): drop the backlog instead of fast-forwarding
            deadline = now
        while deadline <= now:
            frame = source.step(dt)
            events = take() if take else []
            if world is not None:
                send, commands = world.observe(frame.root_position, dt, frame.rotations[0], state() if state else None, events)
                for cmd in commands:
                    source.command(cmd)
                for message in send:
                    outbox.put_nowait(message)
            look, told = _gaze(source, told)
            data = contract.pack(frame)
            for ws in list(clients):
                try:
                    if look:
                        await ws.send_str(look)
                    await ws.send_bytes(data)
                except (ConnectionError, RuntimeError):
                    clients.discard(ws)
            deadline += dt
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


async def _live(request: web.Request) -> web.WebSocketResponse:
    app = request.app
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    await ws.send_str(contract.hello(app[SOURCE].bones, FPS))
    if look := _gaze(app[SOURCE], None)[0]:  # she is looking at something as this page joins
        await ws.send_str(look)
    app[CLIENTS].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and (cmd := _parse(msg.data)) is not None:
                if app[WORLD] and cmd.get("type") in ("walk_to", "go", "stop", "reset"):  # the page takes her walk over
                    for message in app[WORLD][0].steered():
                        app[WORLD][1].put_nowait(message)
                app[SOURCE].command(cmd)
    finally:
        app[CLIENTS].discard(ws)
    return ws


async def _step(request: web.Request) -> web.WebSocketResponse:
    source = request.app[FACTORY]()
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_str(contract.hello(source.bones, FPS))
    told = None
    async for msg in ws:
        if msg.type != WSMsgType.TEXT or (cmd := _parse(msg.data)) is None:
            continue
        if cmd.get("type") == "step":
            frame = source.step(float(cmd["dt"]))
            look, told = _gaze(source, told)
            if look:
                await ws.send_str(look)
            await ws.send_bytes(contract.pack(frame))
        else:
            source.command(cmd)
    return ws


def make_app(avatar: Path, factory: Callable[[], MotionSource] | None = None, room: Path = HERE / "room.json",
             tick: bool = True, mind: dict | None = None, look: Path | None = None) -> web.Application:
    """The stage application. tick=False leaves the /live clock off (tests). mind: {"url": the WebSocket of a mind
    that speaks the Neuro API, "name": what she is called}; without it nobody chooses for her but the page.
    look: the avatar's look settings (web/look.js reads them); without the file she is drawn as her model says."""
    factory = factory or load_factory()
    app = web.Application()
    app[FACTORY], app[SOURCE], app[CLIENTS] = factory, factory(), set()
    table = getattr(app[SOURCE], "table", None)  # the acts the body can play become actions for the mind
    app[WORLD] = mind and (World(json.loads(room.read_text(encoding="utf-8")), mind["name"], f"{mind['name']}'s room",
                                 table() if table else [], isinstance(app[SOURCE], Layered)), Outbox())

    async def ticking(app: web.Application):
        tasks = [asyncio.create_task(_ticker(app))]
        if mind:
            tasks.append(asyncio.create_task(connect(app[WORLD][0], mind["url"], app[SOURCE].command, app[WORLD][1])))
        yield
        for task in tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    if tick:
        app.cleanup_ctx.append(ticking)

    async def shutdown(app: web.Application) -> None:
        for ws in list(app[CLIENTS]):
            await ws.close()

    app.on_shutdown.append(shutdown)
    web_dir = HERE / "web"
    app.router.add_get("/", _file(web_dir / "index.html"))
    app.router.add_get("/avatar.vrm", _file(avatar))
    app.router.add_get("/room.json", _file(room))
    app.router.add_get("/look.json", _look(look))
    app.router.add_get("/live", _live)
    app.router.add_get("/step", _step)
    app.router.add_static("/", web_dir)
    return app


def load_config(path: Path = ROOT / "live.local.json") -> dict:
    """The local settings: avatar (path of the .vrm), data (private folder), port, and mind if one chooses for her."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    web.run_app(make_app(Path(cfg["avatar"]), mind=cfg.get("mind"), look=Path(cfg["data"]) / "look.json"),
                host="127.0.0.1", port=int(cfg["port"]))
