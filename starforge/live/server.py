# SPDX-License-Identifier: Apache-2.0

"""The stage server: serves the page, the avatar and the room, and streams poses over two WebSockets.

/live  one shared MotionSource ticking at 60 Hz; every client gets hello, then every frame.
/voice who plays her voice hands it over here as it plays it, and every page moves her mouth to it (voice.py). It may
       say here too what she feels and does (mood.py): her body and her face are told as it changes.
/step  lockstep for the recorder: a fresh MotionSource per connection, one frame per {"type": "step", "dt": s}.
Any other text message from a client goes to the source's command(), but on /live for a feeling or context, taken as on
/voice, and for the stage's own two:
{"type": "pause", "on": bool} holds the shared source and {"type": "roam", "on": bool} lets her go about the room
as she likes (Stroll). Both are for a stage nobody else steers: with a mind they are ignored. Every page hears them in a
{"type": "stage"} message. With no page open and no mind the shared source rests.

It answers this machine's own pages only: another website open in the same browser can reach 127.0.0.1 too (_ours).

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
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from starforge.live import contract
from starforge.live.contract import MotionSource
from starforge.live.gait import wrap
from starforge.live.layers import Layered
from starforge.live.locomotion import Planner
from starforge.live.mood import Mood
from starforge.live.statetell import heading
from starforge.project import ROOT
from starforge.live.voice import Voice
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
VOICE = web.AppKey("voice", Voice)
SENDERS = web.AppKey("senders", set)  # who may hand over her voice
MOOD = web.AppKey("mood", Mood)
FELT = web.AppKey("felt", dict)  # feeling, context: whose socket said the last one; told: what was told of it last
BEAT = web.AppKey("beat", dict)  # when the last frame went out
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


@web.middleware
async def _ours(request: web.Request, handler: Callable) -> web.StreamResponse:
    """Refuses a page of another site: one that calls her by its own name (a name made to point here), or that a
    browser says came from elsewhere (a WebSocket is not kept to its own site by the browser)."""
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost") \
            or request.headers.get("Origin", f"http://{request.host}") != f"http://{request.host}":
        raise web.HTTPForbidden()
    return await handler(request)


def _parse(text: str) -> dict | None:
    """A client's text message as a command dict, or None (logged) if it is not one."""
    try:
        cmd = json.loads(text, parse_constant=int)  # which refuses NaN and Infinity: no place to go to
    except ValueError:
        cmd = None
    if not isinstance(cmd, dict):
        log.warning("not a JSON object, ignored: %.80s", text)
        return None
    return cmd


class Stroll:
    """What the page's stay-or-roam and pause switches set. Roaming, she is a person alone in a room, by the same commands
    a page sends: she stands for a while, never the same while, looks at something, or goes: a few steps, to one of the
    room's spots or right across, often looking there first; now and then she changes her mind on the way. All of it is
    drawn anew each time."""

    SWAY = 0.1  # m: standing, her hips stay this near one place, though they sway faster than a slow step
    WAITS = (1.2, 0.8, 20.0)  # she stands so long: log-normal (3 s as often under as over), at most
    LOOKS, FIRST, MIND, HALTS, THERE = 0.25, 0.55, 0.2, 0.35, 0.7  # how often she only looks at something, looks where she
    # is going first, thinks of something else on the way (and of those, stands a moment first), looks at what a spot is for
    TO = (0.45, 0.35)  # how often she goes to a spot, how often only a few steps; else anywhere
    STEPS = (0.3, 0.8)  # m: a few steps
    VIEW = 70.0  # degrees to either side: what she looks at in passing lies within this

    def __init__(self, room: dict) -> None:
        self.spots, self.planner = room.get("spots", {}), Planner({"obstacles": [], **room})
        self.roam, self.paused = False, False
        self.at, self.place, self.facing, self.looking = None, (math.inf, 0.0), 0.0, False
        self.clock, self.wait, self.plan = 0.0, (False, 0.0), self._roaming()
        self.frame = None  # the last one sent: what a page that joins a paused stage shows

    def told(self) -> str:
        return json.dumps({"type": "stage", "paused": self.paused, "roam": self.roam})

    def switch(self, cmd: dict) -> bool:
        """Takes one of the two commands; False for any other."""
        if cmd.get("type") not in ("pause", "roam"):
            return False
        setattr(self, "paused" if cmd["type"] == "pause" else "roam", bool(cmd.get("on")))
        if cmd["type"] == "roam":  # switched on, she sets off at once
            self.clock, self.wait, self.plan = 0.0, (False, 0.0), self._roaming()
        return True

    def steered(self, cmd: dict) -> None:
        """A page has sent her somewhere itself: what she was about to do is dropped, and she roams on from there."""
        self.looking = self.looking and cmd.get("type") != "look"
        self.clock, self.wait, self.plan = 0.0, (False, 1.5), self._roaming(False)

    def next(self, pos, dt: float, facing: float | None = None) -> list[dict]:
        """The commands for her now: mostly none. `facing` in degrees (statetell.heading)."""
        here = (float(pos[0]), float(pos[1]))
        self.facing = self.facing if facing is None else math.radians(facing)
        self.clock += dt
        if math.dist(here, self.place) > self.SWAY:
            self.place = here
            if self.wait[0]:
                self.clock = 0.0
        if not self.roam:
            return [self._look(None)] if self.looking else []
        out = []
        while self.clock > self.wait[1]:
            what = next(self.plan)
            if isinstance(what, dict):
                out.append(what)
            else:
                self.wait, self.clock = what, 0.0
        return out

    def _roaming(self, go: bool = True) -> Iterator[dict | tuple[bool, float]]:
        """Command after command, and between them (whether she has to stand, for how many seconds)."""
        if self.looking and not go:
            yield self._look(None)
        while True:
            if not go:
                yield True, min(random.lognormvariate(*self.WAITS[:2]), self.WAITS[2])
            if not go and random.random() < self.LOOKS:
                yield self._look(self._sight())
                yield False, random.uniform(1.2, 5.0)
                yield self._look(None)
                go = random.random() < 0.5
                continue
            go = False
            to, ahead = self._where()
            if random.random() < self.FIRST:
                yield self._look(ahead)
                yield False, random.uniform(0.3, 1.3)
            yield to
            if self.looking:
                yield False, random.uniform(0.4, 1.4)
                yield self._look(None)
            if random.random() < self.MIND:
                yield False, random.uniform(0.4, 2.0)
                if random.random() < self.HALTS:
                    yield {"type": "stop"}
                    yield False, random.uniform(0.8, 3.0)
                to, _ = self._where()
                yield to
            yield False, 1.5  # she is under way by then ...
            yield True, random.uniform(0.4, 1.2)  # ... and there
            if to.get("spot") and "look" in self.spots[to["spot"]] and random.random() < self.THERE:
                yield self._look({"spot": to["spot"]})
                yield False, random.uniform(2.0, 9.0)
                yield self._look(None)

    def _look(self, at: dict | None) -> dict:
        self.looking = at is not None
        return {"type": "look", **(at or {})}

    def _where(self) -> tuple[dict, dict]:
        """Somewhere to go: the command, and what she looks at to look there."""
        r, (x, y) = random.random(), self.place
        spots = [s for s, v in self.spots.items() if s != self.at and math.dist(v["pos"], (x, y)) > self.STEPS[0]]
        if r < self.TO[0] and spots:
            self.at = random.choice(spots)
            to, cmd = self.spots[self.at]["pos"], {"type": "go", "spot": self.at}
            if "look" in self.spots[self.at]:
                return cmd, {"spot": self.at}
        else:
            for _ in range(20):
                far, way = random.uniform(*self.STEPS), random.uniform(-math.pi, math.pi)
                to = (x + far * math.sin(way), y + far * math.cos(way)) if r < sum(self.TO) else \
                    [random.uniform(a, b) for a, b in zip(self.planner.lo, self.planner.hi)]
                if self.planner.free_point(np.array(to)) and math.dist(to, (x, y)) > self.STEPS[0] - 0.01:
                    break
            self.at, cmd = None, {"type": "walk_to", "x": float(to[0]), "y": float(to[1])}
        far = max(math.dist(to, (x, y)), 1e-6)  # beyond it, that way: people look along their way, not at the floor
        return cmd, {"at": [x + 2.5 * (to[0] - x) / far, y + 2.5 * (to[1] - y) / far, random.uniform(0.9, 1.4)]}

    def _sight(self) -> dict:
        """Something before her to look at: what one of the spots is for, or any place in the room."""
        x, y = self.place
        seen = [n for n, s in self.spots.items() if "look" in s and abs(math.degrees(wrap(
            math.atan2(x - s["look"][0], s["look"][1] - y) - self.facing))) < self.VIEW]
        if seen and random.random() < 0.6:
            return {"spot": random.choice(seen)}
        way, far = self.facing + math.radians(random.uniform(-self.VIEW, self.VIEW)), random.uniform(1.5, 3.5)
        return {"at": [x - far * math.sin(way), y + far * math.cos(way), random.uniform(0.6, 1.9)]}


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


def _hear_mood(app: web.Application, message: dict, ws) -> None:
    try:
        app[MOOD].hear(message, time.monotonic())
    except (ValueError, TypeError, OverflowError):
        log.warning("not a feeling or context she knows, ignored")  # never what it held
    else:
        app[FELT][message["type"]] = ws


def _gone(app: web.Application, ws) -> None:
    for kind in ("feeling", "context"):
        if app[FELT].get(kind) is ws:
            del app[FELT][kind]
            app[MOOD].left(kind, time.monotonic())


def _mood(app: web.Application) -> dict:
    label, strength, state = app[MOOD].at(time.monotonic())
    return {"type": "mood", "label": label, "strength": round(strength, 2), "state": state}


async def _tell_mood(app: web.Application) -> None:
    """Her body and every page hear what she feels when it is no longer what they were told last."""
    now, told = _mood(app), app[FELT].get("told")
    if now != told:
        app[FELT]["told"] = now
        if told or now["label"] != "neutral" or now["state"] != "idle":  # as she begins she is neutral, and nobody need be told
            app[SOURCE].command(now)
            await _tell(app[CLIENTS], json.dumps(now))


async def _ticker(app: web.Application) -> None:
    """Steps the shared source at FPS on a deadline clock and sends each frame to every /live client."""
    source, clients, dt = app[SOURCE], app[CLIENTS], 1.0 / FPS
    world, outbox = app[WORLD] or (None, None)
    stroll = app[STROLL]
    take, state = getattr(source, "take_events", None), getattr(source, "state", None)  # a body with layers
    deadline, told = time.perf_counter(), None
    while True:
        await _tell_mood(app)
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
            else:
                for cmd in stroll.next(frame.root_position, dt, heading(frame.rotations[0])):
                    source.command(cmd)
            look, told = _gaze(source, told)
            data = stroll.frame = contract.pack(frame)
            app[BEAT]["at"] = time.monotonic()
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
    await ws.send_str(json.dumps(_mood(app)))
    if app[STROLL].paused and app[STROLL].frame:
        await ws.send_bytes(app[STROLL].frame)
    for message in app[VOICE].ahead(time.time()):  # she is speaking as this page joins
        await ws.send_str(message)
    app[CLIENTS].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and (cmd := _parse(msg.data)) is not None:
                if cmd.get("type") in ("pause", "roam"):
                    if app[WORLD] is None and app[STROLL].switch(cmd):
                        await _tell(app[CLIENTS], app[STROLL].told())
                    continue
                if cmd.get("type") in ("feeling", "context"):
                    _hear_mood(app, cmd, ws)
                    continue
                if cmd.get("type") == "mood":  # the stage's own word to her body
                    continue
                if app[WORLD] and cmd.get("type") in STEER:  # the page takes her walk over
                    for message in app[WORLD][0].steered():
                        app[WORLD][1].put_nowait(message)
                if cmd.get("type") in (*STEER, "look"):
                    app[STROLL].steered(cmd)
                try:
                    app[SOURCE].command(cmd)
                except (KeyError, ValueError, TypeError, OverflowError) as e:
                    log.warning("not a whole command, ignored: %s", type(e).__name__)
    finally:
        app[CLIENTS].discard(ws)
        _gone(app, ws)
    return ws


async def _voice(request: web.Request) -> web.WebSocketResponse:
    """Her voice from whoever plays it. Nothing is answered; when the sender goes, her mouth closes."""
    voice, clients, senders = request.app[VOICE], request.app[CLIENTS], request.app[SENDERS]
    # No heartbeat: a sender that never reads would not answer it. One that is gone closes its socket, on this machine.
    ws = web.WebSocketResponse(timeout=1)
    await ws.prepare(request)
    senders.add(ws)
    wrong = False
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                piece = json.loads(msg.data)
                if piece["type"] in ("feeling", "context"):
                    _hear_mood(request.app, piece, ws)
                    continue
                shapes = voice.hush(ws) if piece["type"] == "hush" else voice.hear(piece, time.time(), ws)
            except (ValueError, TypeError, KeyError, OverflowError) as e:
                if not wrong:  # said once for a sender
                    log.warning("not a piece of her voice, ignored: %s", type(e).__name__)  # never what it held
                wrong = True
                continue
            if shapes:
                await _tell(clients, shapes)
    finally:
        senders.discard(ws)
        _gone(request.app, ws)
        if shapes := voice.hush(ws):  # not from an old socket that goes while a new one speaks
            await _tell(clients, shapes)
    return ws


async def _health(request: web.Request) -> web.Response:
    """How the stage is doing, for a program that watches over it."""
    app = request.app
    at, stroll = app[BEAT].get("at"), app[STROLL]
    return web.json_response({"frame_age": None if at is None else round(time.monotonic() - at, 3), "viewers": len(app[CLIENTS]),
                              "paused": stroll.paused, "roam": stroll.roam, "mind": bool(app[WORLD] and app[WORLD][0].teller)})


async def _step(request: web.Request) -> web.WebSocketResponse:
    source = await asyncio.to_thread(request.app[FACTORY])  # the shared source keeps ticking meanwhile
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
    app = web.Application(middlewares=[_ours])
    app[FACTORY], app[SOURCE], app[CLIENTS], app[BEAT], app[VOICE], app[SENDERS] = factory, factory(), set(), {}, Voice(), set()
    app[MOOD], app[FELT] = Mood(random.getrandbits(32)), {}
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
        for ws in [*app[CLIENTS], *app[SENDERS]]:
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
    app.router.add_get("/health", _health)
    app.router.add_get("/live", _live)
    app.router.add_get("/voice", _voice)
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
