# SPDX-License-Identifier: Apache-2.0

"""The stage server: serves the page, the avatar and the room, and streams poses over two WebSockets.

/live  one shared MotionSource ticking at 60 Hz; every client gets hello, then every frame.
/step  lockstep for the recorder: a fresh MotionSource per connection, one frame per {"type": "step", "dt": s}.
Any other text message from a client goes to the source's command(), but for the stage's own two on /live:
{"type": "pause", "on": bool} holds the shared source and {"type": "roam", "on": bool} lets her wander the room's spots
(Stroll). Both are for a stage nobody else steers: with a mind they are ignored. Every page hears them in a
{"type": "stage"} message. With no page open and no mind the shared source rests.

With a mind in the settings the shared source is also joined to it (world.py): the mind chooses what she does.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import math
import random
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
STROLL = web.AppKey("stroll", object)
STEER = ("walk_to", "go", "stop", "reset")  # the commands that take her walk over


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


class Stroll:
    """What the page's stay-or-roam and pause switches set. Roaming, she stands a while where she arrived (STAND
    seconds) and is then sent to another of the room's spots, by the same command a page sends."""

    STAND = (4.0, 9.0)

    def __init__(self, room: dict) -> None:
        self.spots, self.roam, self.paused = list(room.get("spots", {})), False, False
        self.stood, self.wait, self.at, self.last = 0.0, 0.0, None, None

    def told(self) -> str:
        return json.dumps({"type": "stage", "paused": self.paused, "roam": self.roam})

    def switch(self, cmd: dict) -> bool:
        """Takes one of the two commands; False for any other."""
        if cmd.get("type") not in ("pause", "roam"):
            return False
        setattr(self, "paused" if cmd["type"] == "pause" else "roam", bool(cmd.get("on")))
        self.stood = self.wait = 0.0  # switched on, she sets off at once
        return True

    def next(self, pos, dt: float) -> dict | None:
        """The command that sends her on, once she has stood still long enough."""
        here = (float(pos[0]), float(pos[1]))
        moved = self.last is not None and math.dist(here, self.last) > 0.05 * dt  # 5 cm a second is standing
        self.last, self.stood = here, 0.0 if moved else self.stood + dt
        if not self.roam or self.stood <= self.wait or len(self.spots) < 2:
            return None
        self.at = random.choice([s for s in self.spots if s != self.at])
        self.stood, self.wait = 0.0, random.uniform(*self.STAND)
        return {"type": "go", "spot": self.at}


def _gaze(source: MotionSource, told) -> tuple[str | None, tuple | None]:
    """(the gaze message if what the source looks at is not what was told last, what is told now)."""
    point = getattr(source, "gaze", None)
    now = None if point is None else tuple(round(float(v), 2) for v in point)
    return (None if now == told else contract.gaze(now)), now


async def _tell(clients: set, message: str | bytes) -> None:
    for ws in list(clients):
        try:
            await (ws.send_str(message) if isinstance(message, str) else ws.send_bytes(message))
        except (ConnectionError, RuntimeError):
            clients.discard(ws)


async def _ticker(app: web.Application) -> None:
    """Steps the shared source at FPS on a deadline clock and sends each frame to every /live client."""
    source, clients, dt = app[SOURCE], app[CLIENTS], 1.0 / FPS
    world, outbox = app[WORLD] or (None, None)
    stroll = app[STROLL]
    take, state = getattr(source, "take_events", None), getattr(source, "state", None)  # a body with layers
    deadline, told = time.perf_counter(), None
    while True:
        if world is None and (stroll.paused or not clients):  # nobody watches her and nobody acts through her
            await asyncio.sleep(0.1)
            continue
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
            elif on := stroll.next(frame.root_position, dt):
                source.command(on)
            look, told = _gaze(source, told)
            data = contract.pack(frame)
            if look:
                await _tell(clients, look)
            await _tell(clients, data)
            deadline += dt
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


async def _live(request: web.Request) -> web.WebSocketResponse:
    app = request.app
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    await ws.send_str(contract.hello(app[SOURCE].bones, FPS))
    if look := _gaze(app[SOURCE], None)[0]:  # she is looking at something as this page joins
        await ws.send_str(look)
    await ws.send_str(app[STROLL].told())
    app[CLIENTS].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and (cmd := _parse(msg.data)) is not None:
                if cmd.get("type") in ("pause", "roam"):
                    if app[WORLD] is None and app[STROLL].switch(cmd):
                        await _tell(app[CLIENTS], app[STROLL].told())
                    continue
                if app[WORLD] and cmd.get("type") in STEER:  # the page takes her walk over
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
             tick: bool = True, mind: dict | None = None, look: Path | None = None,
             plugin: Path | None = None) -> web.Application:
    """The stage application. tick=False leaves the /live clock off (tests). mind: {"url": the WebSocket of a mind
    that speaks the Neuro API, "name": what she is called}; without it nobody chooses for her but the page.
    look: the avatar's look settings (web/look.js reads them); without the file she is drawn as her model says.
    plugin: the avatar's own page module (docs/live.md, "A plug-in"); its folder is served under /plugin/."""
    factory = factory or load_factory()
    app = web.Application()
    app[FACTORY], app[SOURCE], app[CLIENTS] = factory, factory(), set()
    table = getattr(app[SOURCE], "table", None)  # the acts the body can play become actions for the mind
    described = json.loads(room.read_text(encoding="utf-8"))
    app[STROLL] = Stroll(described)
    app[WORLD] = mind and (World(described, mind["name"], f"{mind['name']}'s room",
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
    if plugin and not plugin.is_file():
        log.warning("no plug-in at %s: she is shown without it", plugin)
        plugin = None
    about = {"plugin": plugin and f"/plugin/{plugin.name}", "mind": bool(mind),
             "acts": [{"name": a["name"], "description": a["description"]} for a in table()] if table else []}

    async def stage(_: web.Request) -> web.Response:
        return web.json_response(about)

    app.router.add_get("/stage.json", stage)
    if plugin:
        app.router.add_static("/plugin", plugin.parent)  # aiohttp refuses a path that leads out of the folder
    app.router.add_get("/live", _live)
    app.router.add_get("/step", _step)
    app.router.add_static("/", web_dir)
    return app


def load_config(path: Path = ROOT / "live.local.json") -> dict:
    """The local settings: avatar (path of the .vrm), data (private folder), port; if wanted mind (one chooses for her),
    plugin (her own page module), room and look (files used in place of room.json and the data folder's look.json)."""
    return json.loads(path.read_text(encoding="utf-8"))


def files(cfg: dict) -> dict:
    """The files the settings name, as make_app takes them."""
    return {"look": Path(cfg.get("look") or Path(cfg["data"]) / "look.json"), "room": Path(cfg.get("room") or HERE / "room.json"),
            "plugin": Path(cfg["plugin"]) if "plugin" in cfg else None}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    web.run_app(make_app(Path(cfg["avatar"]), mind=cfg.get("mind"), **files(cfg)),
                host="127.0.0.1", port=int(cfg["port"]))
