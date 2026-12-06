# SPDX-License-Identifier: Apache-2.0
import asyncio
import json

import numpy as np
from aiohttp import WSMsgType, web

from starforge_live.world import World, connect

ROOM = {"walkable": {"min": [-3.0, -2.2], "max": [3.0, 2.2]},
        "spots": {"centre": {"pos": [0.0, 0.4], "facing_deg": 0}, "desk": {"pos": [-2.25, -0.95], "facing_deg": 180},
                  "bed": {"pos": [0.85, -1.2], "facing_deg": -90}}}


def world():
    return World(ROOM, name="Mira", game="A room")


def action(name, data=None, id="a1"):
    return {"command": "action", "data": {"id": id, "name": name} | ({} if data is None else {"data": data})}


def stand(w, xy, seconds):
    """She stands at xy for a while; every message the world wants sent."""
    return [m for _ in range(int(seconds * 60)) for m in w.observe(np.array([*xy, 0.9]), 1 / 60)[0]]


def test_the_world_opens_with_what_exists():
    w = world()
    assert w.opening()[2]["data"]["message"] == "Mira is in her room. Places in the room: bed, centre, desk."  # not seen yet
    w.observe(np.array([0.05, 0.38, 0.9]), 1 / 60)
    first, register, where, state = w.opening()
    assert first == {"command": "startup", "game": "A room"}
    assert register["command"] == "actions/register" and register["game"] == "A room"
    go, still = register["data"]["actions"]
    assert go["name"] == "go_to" and go["schema"] == {
        "type": "object", "properties": {"place": {"type": "string", "enum": ["bed", "centre", "desk"]}}, "required": ["place"]}
    assert still["name"] == "stand_still" and "schema" not in still
    assert where["command"] == "context" and where["data"]["silent"] is True
    assert where["data"]["message"] == "Mira is in her room, at the centre. Places in the room: bed, centre, desk."
    assert state["command"] == "starforge/state" and state["data"]["at"] == "centre"


def test_her_choice_walks_her_and_arriving_is_told_once():
    w = world()
    send, commands = w.receive(action("go_to", json.dumps({"place": "desk"})))
    assert commands == [{"type": "go", "spot": "desk"}]
    assert send == [{"command": "action/result", "game": "A room",
                     "data": {"id": "a1", "success": True, "message": "Mira is walking to the desk."}}]
    told = []
    for x in np.linspace(0.0, -2.2, 300):  # five seconds on the way
        told += w.observe(np.array([x, -0.9, 0.9]), 1 / 60)[0]
    assert told == []
    told = stand(w, (-2.2, -0.9), 2.0)
    assert told == [{"command": "context", "game": "A room", "data": {"message": "Mira is at the desk now.", "silent": True}}]
    assert stand(w, (-2.2, -0.9), 5.0) == []


def test_a_choice_the_room_cannot_carry_out_fails_in_plain_words():
    w = world()
    for bad in (action("go_to", json.dumps({"place": "kitchen"})), action("go_to", "{not json"), action("go_to"),
                action("go_to", json.dumps(["desk"])), action("fly")):
        send, commands = w.receive(bad)
        assert commands == []
        (result,) = send
        assert result["command"] == "action/result" and result["data"]["id"] == "a1" and result["data"]["success"] is False
    assert send[0]["data"]["message"] == "The room has no action called fly."
    send, _ = w.receive(action("go_to", json.dumps({"place": "kitchen"})))
    assert send[0]["data"]["message"] == "The room has no place called kitchen. Places in the room: bed, centre, desk."
    assert w.receive({"command": "startup", "data": {"session": {"characterId": "x"}}}) == ([], [])  # nothing to answer
    assert w.receive({"command": "something/new"}) == ([], [])


def test_standing_still_stops_her_and_a_walk_that_never_arrives_is_told():
    w = world()
    w.receive(action("go_to", json.dumps({"place": "bed"})))
    send, commands = w.receive(action("stand_still", id="a2"))
    assert commands == [{"type": "stop"}] and send[0]["data"] == {"id": "a2", "success": True, "message": "Mira stands still."}
    assert stand(w, (0.3, 0.0), 6.0) == []  # she chose to stop: nothing failed
    w.receive(action("go_to", json.dumps({"place": "bed"}), id="a3"))
    told = stand(w, (0.3, 0.0), 6.0)  # she never gets under way
    assert [m["data"]["message"] for m in told] == ["Mira could not get to the bed."]


def test_a_body_that_leaves_the_floor_is_put_back():
    w = world()
    w.receive(action("go_to", json.dumps({"place": "bed"})))
    assert w.observe(np.array([0.0, 0.0, 0.9]), 1 / 60) == ([], [])
    assert w.observe(np.array([3.2, 0.0, 0.9]), 1 / 60) == ([], [])  # a step over the edge is the walker's own slack
    assert w.observe(np.array([4.2, 0.0, 0.9]), 1 / 60) == ([], [{"type": "reset"}])
    assert w.observe(np.array([4.3, 0.0, 0.9]), 1 / 60) == ([], [])  # asked once
    send, commands = w.observe(np.array([0.0, 0.05, 0.9]), 1 / 60)
    assert commands == [] and [m["data"]["message"] for m in send] == ["Mira is back in her room, at the centre."]
    assert stand(w, (0.0, 0.05), 6.0) == []  # the walk she was on is over
    assert w.observe(np.array([np.nan, 0.0, 0.9]), 1 / 60) == ([], [{"type": "reset"}])


def test_the_link_speaks_plain_text_to_a_mind_and_carries_her_choice():
    """Against a stand-in for the mind's side of the API: the room introduces itself, the mind picks an action, the
    body is commanded, the result comes back and what the room has to tell later follows, all as text frames."""
    seen, commands = [], []

    async def mind(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            assert msg.type == WSMsgType.TEXT
            seen.append(json.loads(msg.data))
            if len(seen) == 4:
                await ws.send_str("not json")
                await ws.send_str(json.dumps(action("go_to", json.dumps({"place": "bed"}), id="b7")))
            if len(seen) == 7:
                await ws.close()
        return ws

    async def main():
        app = web.Application()
        app.router.add_get("/", mind)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        w, outbox = world(), asyncio.Queue()
        outbox.put_nowait({"stale": True})  # from before anyone listened: never sent

        def command(cmd):
            commands.append(cmd)
            outbox.put_nowait(w._tell("Mira is at the bed now."))

        await asyncio.wait_for(connect(w, f"ws://127.0.0.1:{port}/", command, outbox, once=True), 5)
        await runner.cleanup()

    asyncio.run(main())
    assert [m["command"] for m in seen[:4]] == ["startup", "actions/register", "context", "starforge/state"]
    result, told, started = sorted(seen[4:], key=lambda m: m["command"])
    assert result["data"] == {"id": "b7", "success": True, "message": "Mira is walking to the bed."}
    assert started["data"] == {"id": "b7", "name": "go_to", "status": "started"}
    assert told["data"]["message"] == "Mira is at the bed now."
    assert commands == [{"type": "go", "spot": "bed"}]


def test_nobody_listening_is_not_an_error():
    async def main():
        await asyncio.wait_for(connect(world(), "ws://127.0.0.1:9/", None, asyncio.Queue(), once=True), 10)

    asyncio.run(main())
