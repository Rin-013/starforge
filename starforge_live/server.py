# SPDX-License-Identifier: Apache-2.0

"""The stage server: serves the page, the avatar and the room, and streams poses over two WebSockets.

/live  one shared MotionSource ticking at 60 Hz; every client gets hello, then every frame.
/step  lockstep for the recorder: a fresh MotionSource per connection, one frame per {"type": "step", "dt": s}.
Any other text message from a client goes to the source's command().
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

from starforge_live import contract
from starforge_live.contract import MotionSource

SOURCE_FACTORY = "starforge_live.posecheck.PoseCheck"  # what drives her; the walking controller after the merge
FPS = 60.0
HERE = Path(__file__).resolve().parent
log = logging.getLogger(__name__)
FACTORY = web.AppKey("factory", object)
SOURCE = web.AppKey("source", object)
CLIENTS = web.AppKey("clients", set)


def load_factory(dotted: str = SOURCE_FACTORY) -> Callable[[], MotionSource]:
    """The callable named by a dotted path, e.g. "package.module.Class"."""
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _file(path: Path) -> Callable:
    async def handler(_: web.Request) -> web.FileResponse:
        return web.FileResponse(path)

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


async def _ticker(app: web.Application) -> None:
    """Steps the shared source at FPS on a deadline clock and sends each frame to every /live client."""
    source, clients, dt = app[SOURCE], app[CLIENTS], 1.0 / FPS
    deadline = time.perf_counter()
    while True:
        now = time.perf_counter()
        if now - deadline > 0.25:  # stalled (debugger, sleep): drop the backlog instead of fast-forwarding
            deadline = now
        while deadline <= now:
            data = contract.pack(source.step(dt))
            for ws in list(clients):
                try:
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
    app[CLIENTS].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and (cmd := _parse(msg.data)) is not None:
                app[SOURCE].command(cmd)
    finally:
        app[CLIENTS].discard(ws)
    return ws


async def _step(request: web.Request) -> web.WebSocketResponse:
    source = request.app[FACTORY]()
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_str(contract.hello(source.bones, FPS))
    async for msg in ws:
        if msg.type != WSMsgType.TEXT or (cmd := _parse(msg.data)) is None:
            continue
        if cmd.get("type") == "step":
            await ws.send_bytes(contract.pack(source.step(float(cmd["dt"]))))
        else:
            source.command(cmd)
    return ws


def make_app(avatar: Path, factory: Callable[[], MotionSource] | None = None, room: Path = HERE / "room.json",
             tick: bool = True) -> web.Application:
    """The stage application. tick=False leaves the /live clock off (tests)."""
    factory = factory or load_factory()
    app = web.Application()
    app[FACTORY], app[SOURCE], app[CLIENTS] = factory, factory(), set()

    async def ticking(app: web.Application):
        task = asyncio.create_task(_ticker(app))
        yield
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
    app.router.add_get("/live", _live)
    app.router.add_get("/step", _step)
    app.router.add_static("/", web_dir)
    return app


def load_config(path: Path = HERE.parent / "live.local.json") -> dict:
    """The local settings: avatar (path of the .vrm), data (private folder), port."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    web.run_app(make_app(Path(cfg["avatar"])), host="127.0.0.1", port=int(cfg["port"]))
