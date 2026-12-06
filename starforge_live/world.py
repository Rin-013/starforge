# SPDX-License-Identifier: Apache-2.0

"""The room as a world a mind can act in, over the Neuro API (the game side of https://github.com/VedalAI/neuro-sdk).

Nobody steers her: the room tells the mind what exists and what happened, and the mind picks from a closed list of
actions whenever it wants. World holds the rules and is plain data in, plain data out; connect() carries its
messages to the mind's WebSocket and back.

  go_to {place}   walk to one of the room's named places
  stand_still     stop where she is
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable

import aiohttp
import numpy as np

STEP = 0.15  # m: moving less than this from where she stood counts as standing
SETTLED = 1.0  # s of standing before she has arrived
NEAR = 0.5  # m from a place to be at it
GAVE_UP = 5.0  # s of standing away from the place she chose before the walk has failed
OUT = 0.5  # m outside the floor before the body is put back
RETRY = 5.0  # s between tries to reach the mind
log = logging.getLogger(__name__)


class World:
    """What the room offers and reports. receive() and observe() return (messages for the mind, commands for the
    body)."""

    def __init__(self, room: dict, name: str, game: str):
        self.name, self.game = name, game
        self.spots = {k: np.array(v["pos"], float) for k, v in room["spots"].items()}
        self.lo, self.hi = (np.array(room["walkable"][k], float) for k in ("min", "max"))
        self.places = ", ".join(sorted(self.spots))
        self.goal: str | None = None  # the place she chose and has not reached yet
        self.anchor, self.still = None, 0.0  # where she last stood, and for how long (s)
        self.lost = False  # out of the room, and told to come back
        self.xy = None  # where she was last seen in the room

    def _tell(self, line: str) -> dict:
        return {"command": "context", "game": self.game, "data": {"message": line, "silent": True}}

    def _result(self, id: object, ok: bool, line: str) -> dict:
        return {"command": "action/result", "game": self.game, "data": {"id": id, "success": ok, "message": line}}

    def _at(self, xy: np.ndarray) -> str:
        place = min(self.spots, key=lambda k: float(np.linalg.norm(self.spots[k] - xy)))
        return f", at the {place}" if np.linalg.norm(self.spots[place] - xy) < NEAR else ""

    def opening(self) -> list[dict]:
        """What a mind is sent on joining: the game, the actions that exist, and where she is."""
        go = {"name": "go_to", "description": f"{self.name} walks to a place in her room.",
              "schema": {"type": "object", "properties": {"place": {"type": "string", "enum": sorted(self.spots)}},
                         "required": ["place"]}}
        still = {"name": "stand_still", "description": f"{self.name} stops walking and stands where she is."}
        return [{"command": "startup", "game": self.game},
                {"command": "actions/register", "game": self.game, "data": {"actions": [go, still]}},
                self._tell(f"{self.name} is in her room{'' if self.xy is None else self._at(self.xy)}. "
                           f"Places in the room: {self.places}.")]

    def receive(self, message: dict) -> tuple[list[dict], list[dict]]:
        """A message from the mind. An action is answered at once; anything else needs no answer."""
        if message.get("command") != "action" or not isinstance(message.get("data"), dict):
            return [], []
        id, name = message["data"].get("id"), message["data"].get("name")
        if name == "stand_still":
            self.goal = None
            return [self._result(id, True, f"{self.name} stands still.")], [{"type": "stop"}]
        if name != "go_to":
            return [self._result(id, False, f"The room has no action called {str(name)[:40]}.")], []
        try:
            place = json.loads(message["data"].get("data") or "")["place"]
        except (ValueError, TypeError, KeyError):
            place = None
        if not isinstance(place, str):
            return [self._result(id, False, f"go_to needs a place. Places in the room: {self.places}.")], []
        if place not in self.spots:
            return [self._result(id, False, f"The room has no place called {place[:40]}. "
                                            f"Places in the room: {self.places}.")], []
        self.goal, self.anchor = place, None
        return [self._result(id, True, f"{self.name} is walking to the {place}.")], [{"type": "go", "spot": place}]

    def observe(self, hips: np.ndarray, dt: float) -> tuple[list[dict], list[dict]]:
        """One frame of her body: tells the mind once when she has arrived or could not get there, and puts a body
        that left the room back in it."""
        xy = np.asarray(hips, float)[:2]
        if not (np.isfinite(xy).all() and (xy > self.lo - OUT).all() and (xy < self.hi + OUT).all()):
            if self.lost:
                return [], []
            self.lost, self.goal = True, None
            return [], [{"type": "reset"}]
        self.xy = xy
        if self.lost:
            self.lost, self.anchor = False, None
            return [self._tell(f"{self.name} is back in her room{self._at(xy)}.")], []
        if self.anchor is None or np.linalg.norm(xy - self.anchor) > STEP:
            self.anchor, self.still = xy, 0.0
        else:
            self.still += dt
        if self.goal is None:
            return [], []
        if self.still >= SETTLED and np.linalg.norm(xy - self.spots[self.goal]) < NEAR:
            line = f"{self.name} is at the {self.goal} now."
        elif self.still >= GAVE_UP:
            line = f"{self.name} could not get to the {self.goal}."
        else:
            return [], []
        self.goal = None
        return [self._tell(line)], []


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
            if once:
                return
            await asyncio.sleep(RETRY)
