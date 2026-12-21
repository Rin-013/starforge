# SPDX-License-Identifier: Apache-2.0

"""The room as a world a mind can act in, over the Neuro API (the game side of https://github.com/VedalAI/neuro-sdk).

Nobody steers her: the room tells the mind what exists and what happened, and the mind picks from a closed list of
actions whenever it wants, as often as it wants. World holds the rules and is plain data in, plain data out; connect()
carries its messages to the mind's WebSocket and back.

  go_to {place}    walk to one of the room's named places (a new one replaces the walk under way)
  stand_still      stop where she is
  NAME             one per act her body can play (the source's table()), no parameters
  look_at {spot}   turn her head toward a place (a body with layers)
  look_away        look where her body looks (a body with layers)
  stop_act {name}  end an act before its time (when there are acts)

Every action is answered at once with action/result. Beside the Neuro messages, a joined mind is told what becomes of
each accepted action, by its id: {"command": "starforge/event", "data": {"id", "name", "status"}}, status started, then
exactly one of done (it ended by itself), failed (with a "code"), cut (something newer or a reset replaced it; "code"
"reset" for the latter) or refused (the body would not start it). Her body is told as {"command": "starforge/state"}
(statetell.py): plain values, on joining and then whenever it changed, at most ten times a second.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable

import aiohttp
import numpy as np

from starforge.live.statetell import StateTeller, heading

STEP = 0.15  # m: moving less than this from where she stood counts as standing
SETTLED = 1.0  # s of standing before she has arrived
NEAR = 0.5  # m from a place to be at it
GAVE_UP = 5.0  # s of standing away from the place she chose before the walk has failed
OUT = 0.5  # m outside the floor before the body is put back
RETRY = 5.0  # s between tries to reach the mind
log = logging.getLogger(__name__)


class World:
    """What the room offers and reports. receive() and observe() return (messages for the mind, commands for the
    body). acts: the body's table() ([{"name", "description", "channels"}]); looks: the body can turn her head."""

    def __init__(self, room: dict, name: str, game: str, acts: list[dict] = (), looks: bool = False):
        self.name, self.game = name, game
        self.spots = {k: np.array(v["pos"], float) for k, v in room["spots"].items()}
        self.lo, self.hi = (np.array(room["walkable"][k], float) for k in ("min", "max"))
        self.places = ", ".join(sorted(self.spots))
        self.acts = {a["name"]: a["description"] for a in acts}
        self.actions = self._table(looks)
        self.goal: str | None = None  # the place she chose and has not reached yet
        self.goal_id = None  # the id of the go_to that chose it, while a joined mind waits to hear of it
        self.stop_id = None  # stand_still completes only after the observed body settles
        self.acting: dict = {}  # id -> name of the acts accepted and not yet closed
        self.anchor, self.still = None, 0.0  # where she last stood, and for how long (s)
        self.lost = False  # out of the room, and told to come back
        self.xy = None  # where she was last seen in the room
        self.hips_rot, self.body = None, None  # the last frame's hips rotation and the body's state(), if given
        self.teller: StateTeller | None = None  # tells her state, once a mind has joined

    def _table(self, looks: bool) -> list[dict]:
        """The actions a mind may take: the room's own, one per act, and the body's looks and stop_act. Each of the
        room's own is described as what she can do: a verb phrase that can follow "I", its parameter in braces."""
        def one_of(key: str, names: list[str]) -> dict:
            return {"type": "object", "properties": {key: {"type": "string", "enum": names}}, "required": [key]}

        room = [{"name": "go_to", "description": "walk over to the {place}", "schema": one_of("place", sorted(self.spots))},
                {"name": "stand_still", "description": "stop walking and stand still"}]
        body = []
        if looks:
            body += [{"name": "look_at", "description": "look at the {spot}", "schema": one_of("spot", sorted(self.spots))},
                     {"name": "look_away", "description": "look ahead again"}]
        if self.acts:
            body.append({"name": "stop_act", "description": "stop the {name} early",
                         "schema": one_of("name", sorted(self.acts))})
        clash = sorted(set(self.acts) & {a["name"] for a in room + body})
        if clash:
            raise ValueError(f"acts named like the room's own actions: {', '.join(clash)}")
        return room + [{"name": n, "description": d} for n, d in self.acts.items()] + body

    def _tell(self, line: str) -> dict:
        return {"command": "context", "game": self.game, "data": {"message": line, "silent": True}}

    def _result(self, id: object, ok: bool, line: str) -> dict:
        return {"command": "action/result", "game": self.game, "data": {"id": id, "success": ok, "message": line}}

    def _event(self, id: object, name: str, status: str, code: str | None = None) -> list[dict]:
        """What became of an action, for a joined mind."""
        if self.teller is None:
            return []
        data = {"id": id, "name": name, "status": status} | ({} if code is None else {"code": code})
        return [{"command": "starforge/event", "game": self.game, "data": data}]

    def _end_walk(self, status: str, code: str | None = None) -> list[dict]:
        if self.stop_id is not None:
            id, self.stop_id = self.stop_id, None
            return self._event(id, "stand_still", status, code)
        id, self.goal, self.goal_id = self.goal_id, None, None
        return [] if id is None else self._event(id, "go_to", status, code)

    def _place(self, xy: np.ndarray) -> str | None:
        place = min(self.spots, key=lambda k: float(np.linalg.norm(self.spots[k] - xy)))
        return place if np.linalg.norm(self.spots[place] - xy) < NEAR else None

    def _at(self, xy: np.ndarray) -> str:
        place = self._place(xy)
        return "" if place is None else f", at the {place}"

    def opening(self) -> list[dict]:
        """What a mind is sent on joining: the game, the actions that exist, where she is, and her state. A new mind
        hears nothing of the actions an earlier one took: they are forgotten here."""
        self.leave()
        self.teller = StateTeller()
        return [{"command": "startup", "game": self.game},
                {"command": "actions/register", "game": self.game, "data": {"actions": self.actions}},
                self._tell(f"{self.name} is in her room{'' if self.xy is None else self._at(self.xy)}. "
                           f"Places in the room: {self.places}."),
                self._state(self.teller.opening(self._now()))]

    def leave(self) -> None:
        """The mind has gone: its actions are forgotten and nothing more is told until a mind joins."""
        self.goal_id, self.stop_id, self.acting, self.teller = None, None, {}, None

    def steered(self) -> list[dict]:
        """The stage page has moved or stopped her itself: the walk the mind chose is over, cut by the page."""
        return self._end_walk("cut", "page")

    def _open(self) -> set:
        """The ids still open: the walk's, the acts', and those her body still plays (an earlier mind's among them)."""
        held = {v["id"] for ch, v in (self.body or {}).items() if ch != "look"}
        return {self.goal_id, self.stop_id, *self.acting} | held

    def _pick(self, id: object, message: dict, action: str, key: str) -> tuple[str | None, dict | None]:
        """The place (or, for stop_act, the act) an action's data names under `key`, or the refusal in plain words."""
        names, kind, listing = ((self.acts, "act", f"Acts: {', '.join(sorted(self.acts))}.") if key == "name"
                                else (self.spots, "place", f"Places in the room: {self.places}."))
        try:
            value = json.loads(message["data"].get("data") or "")[key]
        except (ValueError, TypeError, KeyError):
            value = None
        if not isinstance(value, str):
            return None, self._result(id, False, f"{action} needs a {key}. {listing}")
        if value not in names:
            return None, self._result(id, False, f"The room has no {kind} called {value[:40]}. {listing}")
        return value, None

    def receive(self, message: dict) -> tuple[list[dict], list[dict]]:
        """A message from the mind. An action is answered at once and becomes a command for the body at once; anything
        else needs no answer."""
        if message.get("command") != "action" or not isinstance(message.get("data"), dict):
            return [], []
        id, name = message["data"].get("id"), message["data"].get("name")
        plain = isinstance(id, (str, int)) and not isinstance(id, bool)  # what can stand for one action until it closes
        if not isinstance(name, str) or name not in {a["name"] for a in self.actions}:
            return [self._result(id if plain else None, False, f"The room has no action called {str(name)[:40]}.")], []
        if not plain:
            return [self._result(None, False, f"{name} needs an id.")], []
        if id in self._open():
            return [self._result(id, False, f"{name} needs a new id.")], []
        if name == "stand_still":
            send = [self._result(id, True, f"{self.name} is stopping."), *self._end_walk("cut")]
            self.stop_id, self.anchor, self.still = id, None, 0.0
            return send + self._event(id, name, "started"), [{"type": "stop"}]
        if name == "look_away":
            return [self._result(id, True, f"{self.name} looks where her body faces."), *self._event(id, name, "done")], [{"type": "look"}]
        if name in self.acts:
            self.acting[id] = name
            return [self._result(id, True, f"{self.name} starts {name}.")], [{"type": "act", "name": name, "id": id}]
        value, refused = self._pick(id, message, name, {"go_to": "place", "look_at": "spot", "stop_act": "name"}[name])
        if refused:
            return [refused], []
        if name == "look_at":
            return [self._result(id, True, f"{self.name} looks at the {value}."), *self._event(id, name, "done")], \
                [{"type": "look", "spot": value}]
        if name == "stop_act":
            return [self._result(id, True, f"{self.name} stops {value}."), *self._event(id, name, "done")], \
                [{"type": "stop_act", "name": value}]
        send = [self._result(id, True, f"{self.name} is walking to the {value}."), *self._end_walk("cut")]
        self.goal, self.goal_id, self.anchor = value, id, None
        return send + self._event(id, name, "started"), [{"type": "go", "spot": value}]

    def observe(self, hips: np.ndarray, dt: float, hips_rot: np.ndarray | None = None, body: dict | None = None,
                events: list[dict] = ()) -> tuple[list[dict], list[dict]]:
        """One frame of her body: the hips' position (and their rotation, xyzw, if known), the body's state() and the
        act events it has told since the last frame (or None and none for a body without layers). Tells the mind what
        became of its actions, once when she has arrived or could not get there, and her state; puts a body that left
        the room back in it."""
        send, commands = [], []
        for e in events:  # the body's own word on the acts this mind started
            id = e.get("id")
            if isinstance(id, (str, int)) and id in self.acting and self.acting[id] == e.get("name"):
                if e.get("status") != "started":
                    del self.acting[id]
                send += self._event(id, e["name"], e["status"])
        xy = np.asarray(hips, float)[:2]
        if not (np.isfinite(xy).all() and (xy > self.lo - OUT).all() and (xy < self.hi + OUT).all()):
            if not self.lost:  # every open action ends with the reset
                self.lost, self.still = True, 0.0
                send += self._end_walk("cut", "reset")
                send += [m for id, name in self.acting.items() for m in self._event(id, name, "cut", "reset")]
                self.acting = {}
                commands.append({"type": "reset"})
        elif self.lost:
            self.xy, self.lost, self.anchor, self.still = xy, False, None, 0.0
            send.append(self._tell(f"{self.name} is back in her room{self._at(xy)}."))
        else:
            self.xy = xy
            send += self._walk(xy, dt)
        self.hips_rot, self.body = hips_rot, body
        if self.teller is not None and (data := self.teller.observe(self._now(), dt)) is not None:
            send.append(self._state(data))
        return send, commands

    def _walk(self, xy: np.ndarray, dt: float) -> list[dict]:
        """Tells once when she has arrived at the place she chose, or could not get there."""
        if self.anchor is None or np.linalg.norm(xy - self.anchor) > STEP:
            self.anchor, self.still = xy, 0.0
        else:
            self.still += dt
        if self.stop_id is not None:
            return self._end_walk("done") if self.still >= SETTLED else []
        if self.goal is None:
            return []
        if self.still >= SETTLED and np.linalg.norm(xy - self.spots[self.goal]) < NEAR:
            return [self._tell(f"{self.name} is at the {self.goal} now."), *self._end_walk("done")]
        if self.still >= GAVE_UP:
            return [self._tell(f"{self.name} could not get to the {self.goal}."), *self._end_walk("failed", "blocked")]
        return []

    def _state(self, data: dict) -> dict:
        return {"command": "starforge/state", "game": self.game, "data": data}

    def _now(self) -> dict:
        """Her state as it is, unrounded (statetell.StateTeller makes it plain)."""
        return {"pos": self.xy, "facing": None if self.hips_rot is None else heading(self.hips_rot),
                "moving": self.xy is not None and self.still < SETTLED, "at": None if self.xy is None or self.lost else self._place(self.xy),
                "goal": self.goal, "goal_id": self.goal_id, "lost": self.lost, "body": self.body}


class Outbox(asyncio.Queue):
    """What the room has to tell a joined mind, oldest first. Of her state only the newest waits: an older one still
    waiting is dropped for it, so a mind that reads slowly is told her state less often and never from a backlog.
    Nothing else is dropped or moved: every result, event and context line waits as it came."""

    def _put(self, message: dict) -> None:
        if message.get("command") == "starforge/state":
            for waiting in self._queue:
                if waiting.get("command") == "starforge/state":
                    self._queue.remove(waiting)
                    break
        super()._put(message)


async def connect(world: World, url: str, command: Callable[[dict], None], outbox: asyncio.Queue,
                  once: bool = False) -> None:
    """Joins the world to the mind listening at url and keeps it joined (once: a single connection). The mind's
    choices reach the body through command(); what observe() has to tell arrives through outbox. Text frames only."""
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.ws_connect(url, heartbeat=20) as ws:
                    while not outbox.empty():  # what happened while nobody listened: the opening says where she is
                        outbox.get_nowait()
                    for message in world.opening():
                        await ws.send_str(json.dumps(message))

                    async def telling():
                        while True:
                            await ws.send_str(json.dumps(await outbox.get()))

                    teller = asyncio.create_task(telling())
                    try:
                        async for msg in ws:
                            try:
                                message = json.loads(msg.data) if msg.type == aiohttp.WSMsgType.TEXT else None
                            except ValueError:
                                message = None
                            if isinstance(message, dict):
                                send, commands = world.receive(message)
                                for cmd in commands:
                                    command(cmd)
                                for reply in send:
                                    await ws.send_str(json.dumps(reply))
                    finally:
                        teller.cancel()
            except (aiohttp.ClientError, OSError) as e:
                log.info("no mind at %s: %s", url, e)
            world.leave()  # nobody listens: nothing more piles up in the outbox
            if once:
                return
            await asyncio.sleep(RETRY)
