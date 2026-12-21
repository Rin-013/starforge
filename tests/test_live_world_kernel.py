# SPDX-License-Identifier: Apache-2.0
"""The second slice of the action kernel (starforge_live/world.py): the list of actions is built from what her body can
play, every action becomes a command at once, what becomes of each is told by its id (starforge/event), and her body is
told as plain values (starforge/state). Synthetic rigs and clips only."""
import asyncio
import json

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from test_live_layers import ACTS, Recorder, about, clip_of
from test_live_world import ROOM, action, stand

from starforge_live import server
from starforge_live.contract import LiveFrame
from starforge_live.layers import Act, Layered
from starforge_live.world import Outbox, World, connect

DT = 1.0 / 60.0
TABLE = [{"name": "wave", "description": "She waves with her left hand.", "channels": ["arm_left"]},
         {"name": "nod", "description": "She nods.", "channels": ["head"]}]


def kernel(acts=TABLE, looks=True):
    """A world with acts and looks that a mind has joined."""
    w = World(ROOM, name="Mira", game="A room", acts=acts, looks=looks)
    w.opening()
    return w


def go(place, id):
    return action("go_to", json.dumps({"place": place}), id=id)


def events(messages):
    """(id, name, status[, code]) of every starforge/event among messages."""
    return [(m["data"]["id"], m["data"]["name"], m["data"]["status"]) + ((m["data"]["code"],) if "code" in m["data"] else ())
            for m in messages if m["command"] == "starforge/event"]


def states(messages):
    return [m["data"] for m in messages if m["command"] == "starforge/state"]


def closings(messages):
    return [e for e in events(messages) if e[2] != "started"]


def test_the_actions_are_the_room_s_and_every_act_her_body_can_play():
    register = kernel().opening()[1]
    assert register["command"] == "actions/register"
    actions = register["data"]["actions"]
    assert [a["name"] for a in actions] == ["go_to", "stand_still", "wave", "nod", "look_at", "look_away", "stop_act"]
    by = {a["name"]: a for a in actions}
    assert by["wave"] == {"name": "wave", "description": "She waves with her left hand."}
    assert by["nod"] == {"name": "nod", "description": "She nods."}
    assert by["look_at"]["schema"] == {"type": "object", "properties": {"spot": {"type": "string", "enum": ["bed", "centre", "desk"]}},
                                       "required": ["spot"]}
    assert "schema" not in by["look_away"]
    for a in (by[n] for n in ("go_to", "stand_still", "look_at", "look_away", "stop_act")):
        # the room words its own actions as what she can do (a verb phrase that can follow "I"), a parameter in braces
        assert "Mira" not in a["description"] and not a["description"].endswith(".")
        keys = list(a.get("schema", {}).get("properties", {}))
        assert [k for k in keys if "{" + k + "}" in a["description"]] == keys and ("{" in a["description"]) == bool(keys)
    assert by["stop_act"]["schema"] == {"type": "object", "properties": {"name": {"type": "string", "enum": ["nod", "wave"]}},
                                        "required": ["name"]}
    # a body without a table offers only the room's own; a body with layers and no acts can still look
    assert [a["name"] for a in World(ROOM, "Mira", "A room").opening()[1]["data"]["actions"]] == ["go_to", "stand_still"]
    assert [a["name"] for a in kernel(acts=[]).opening()[1]["data"]["actions"]] == ["go_to", "stand_still", "look_at", "look_away"]


def test_layered_gives_its_table_and_a_source_without_one_offers_no_acts(her_rig, tmp_path):
    src = Layered(Recorder(), her_rig, ROOM, ACTS)
    assert src.table() == [{"name": "wave", "description": "She waves with her left hand.", "channels": ["arm_left"]},
                           {"name": "clap", "description": "She claps.", "channels": ["arm_left", "arm_right"]},
                           {"name": "nod", "description": "She nods.", "channels": ["head"]},
                           {"name": "lean", "description": "She leans to her right.", "channels": ["torso"]}]
    avatar, room = tmp_path / "a.vrm", tmp_path / "room.json"
    avatar.write_bytes(b"glTF-fake")
    room.write_text(json.dumps(ROOM), encoding="utf-8")
    mind = {"url": "ws://127.0.0.1:9/", "name": "Mira"}
    for factory, names in ((Recorder, ["go_to", "stand_still"]),
                           (lambda: Layered(Recorder(), her_rig, ROOM, ACTS), ["go_to", "stand_still", *ACTS, "look_at", "look_away", "stop_act"])):
        app = server.make_app(avatar, factory, room=room, tick=False, mind=mind)
        assert [a["name"] for a in app[server.WORLD][0].opening()[1]["data"]["actions"]] == names


def test_an_act_named_like_a_room_action_is_refused_at_start():
    for name in ("go_to", "stand_still", "look_at", "look_away", "stop_act"):
        with pytest.raises(ValueError, match=name):
            World(ROOM, "Mira", "A room", acts=[{"name": name, "description": "x", "channels": ["head"]}], looks=True)


def test_acts_and_looks_reach_her_body_and_what_became_of_each_comes_back_by_its_id(her_rig):
    """Against real body layers over a base that stands: started and done for an act that plays out, cut when another
    takes its channel or stop_act ends it, refused when the body has no such act; look_at, look_away and stop_act are
    done in the answer itself. Every id is closed once."""
    src = Layered(Recorder(), her_rig, ROOM, ACTS)
    w = World(ROOM, "Mira", "A room", src.table() + [{"name": "dance", "description": "x", "channels": ["torso"]}], looks=True)
    w.opening()
    told = []

    def send(message):
        out, commands = w.receive(message)
        for cmd in commands:
            src.command(cmd)
        told.extend(out)
        return out, commands

    def tick(seconds):
        for _ in range(int(round(seconds * 60))):
            frame = src.step(DT)
            out, commands = w.observe(frame.root_position, DT, frame.rotations[0], src.state(), src.take_events())
            for cmd in commands:
                src.command(cmd)
            told.extend(out)

    out, commands = send(action("nod", id="n1"))
    assert commands == [{"type": "act", "name": "nod", "id": "n1"}]
    assert out == [{"command": "action/result", "game": "A room", "data": {"id": "n1", "success": True, "message": "Mira starts nod."}}]
    tick(1.2)
    assert events(told) == [("n1", "nod", "started"), ("n1", "nod", "done")]
    send(action("wave", id="w1"))
    tick(0.2)
    send(action("clap", id="c1"))
    tick(0.2)
    out, commands = send(action("stop_act", json.dumps({"name": "clap"}), id="s1"))
    assert commands == [{"type": "stop_act", "name": "clap"}] and events(out) == [("s1", "stop_act", "done")]
    tick(0.1)
    out, commands = send(action("look_at", json.dumps({"spot": "desk"}), id="l1"))
    assert commands == [{"type": "look", "spot": "desk"}] and events(out) == [("l1", "look_at", "done")]
    tick(0.2)
    assert states(told)[-1]["look"] == "desk"
    out, commands = send(action("look_away", id="l2"))
    assert commands == [{"type": "look"}] and events(out) == [("l2", "look_away", "done")]
    send(action("dance", id="d1"))
    tick(0.2)
    assert states(told)[-1]["look"] is None
    assert events(told)[2:] == [("w1", "wave", "started"), ("w1", "wave", "cut"), ("c1", "clap", "started"), ("s1", "stop_act", "done"),
                                ("c1", "clap", "cut"), ("l1", "look_at", "done"), ("l2", "look_away", "done"), ("d1", "dance", "refused")]
    ids = [e[0] for e in closings(told)]
    assert len(ids) == len(set(ids)) == 7
    for bad in (action("stop_act", json.dumps({"name": "sing"})), action("stop_act"), action("look_at", json.dumps({"spot": "roof"})),
                action(["wave"]), action("wave", id=["w9"])):
        (result,), commands = w.receive(bad)
        assert commands == [] and result["data"]["success"] is False
    assert w.receive(action("stop_act", json.dumps({"name": "sing"})))[0][0]["data"]["message"] == \
        "The room has no act called sing. Acts: clap, dance, lean, nod, wave."
    # an event for an id the room never accepted, or one already closed, is not told
    assert events(w.observe(np.array([0.0, 0.0, 0.95]), DT, events=[{"id": "zz", "name": "wave", "status": "done"},
                                                                    {"id": "n1", "name": "nod", "status": "done"}])[0]) == []


def test_a_walk_is_started_then_done_failed_or_cut_by_its_id():
    w = kernel()
    send, commands = w.receive(go("desk", "g1"))
    assert commands == [{"type": "go", "spot": "desk"}]
    assert send[0]["data"] == {"id": "g1", "success": True, "message": "Mira is walking to the desk."}
    assert send[1] == {"command": "starforge/event", "game": "A room", "data": {"id": "g1", "name": "go_to", "status": "started"}}
    told = []
    for x in np.linspace(0.0, -2.2, 300):
        told += w.observe(np.array([x, -0.9, 0.9]), DT)[0]
    assert events(told) == []
    told = stand(w, (-2.2, -0.9), 2.0)
    assert events(told) == [("g1", "go_to", "done")]
    assert [m["data"]["message"] for m in told if m["command"] == "context"] == ["Mira is at the desk now."]  # as before
    w.receive(go("bed", "g2"))
    assert events(stand(w, (0.3, 0.0), 6.0)) == [("g2", "go_to", "failed", "blocked")]
    send, _ = w.receive(go("bed", "g3"))
    send, _ = w.receive(go("desk", "g4"))
    assert events(send) == [("g3", "go_to", "cut"), ("g4", "go_to", "started")]
    send, commands = w.receive(action("stand_still", id="s1"))
    assert commands == [{"type": "stop"}] and events(send) == [("g4", "go_to", "cut"), ("s1", "stand_still", "started")]
    assert events(stand(w, (0.3, 0.0), 6.0)) == [("s1", "stand_still", "done")]
    w.receive(go("bed", "g5"))
    w.receive(action("wave", id="w1"))
    w.observe(np.array([0.3, 0.0, 0.9]), DT, events=[{"id": "w1", "name": "wave", "status": "started"}])
    send, commands = w.observe(np.array([4.2, 0.0, 0.9]), DT)
    assert commands == [{"type": "reset"}]
    assert events(send) == [("g5", "go_to", "cut", "reset"), ("w1", "wave", "cut", "reset")]
    send, _ = w.observe(np.array([0.0, 0.05, 0.9]), DT, events=[{"id": "w1", "name": "wave", "status": "cut"}])  # the body's own
    assert events(send) == []
    assert events(stand(w, (0.0, 0.05), 6.0)) == []


def test_a_stream_of_go_to_cuts_each_walk_for_the_next_and_the_last_one_arrives():
    """Ten go_to at 20 ms spacing while she walks: nine are cut, the last is open, then done once she has arrived."""
    w, told, xy = kernel(), [], np.array([0.0, 0.4])
    for k in range(10):
        told += w.receive(go("bed" if k % 2 else "desk", f"g{k}"))[0]
        xy = xy + [-0.02, -0.01]
        told += w.observe(np.array([*xy, 0.9]), 0.02)[0]
    assert sorted(e[0] for e in closings(told)) == [f"g{k}" for k in range(9)]
    assert {e[2] for e in closings(told)} == {"cut"} and len(events(told)) == 19
    for x in np.linspace(xy[0], 0.85, 60):
        told += w.observe(np.array([x, -1.2, 0.9]), DT)[0]
    told += stand(w, (0.85, -1.2), 2.0)
    assert closings(told)[9:] == [("g9", "go_to", "done")]
    ids = [e[0] for e in closings(told)]
    assert len(ids) == len(set(ids)) == 10


def test_her_state_is_plain_values_sent_on_joining_and_when_it_changes_at_most_ten_a_second():
    w = World(ROOM, "Mira", "A room", TABLE, looks=True)
    turned = about([0, 0, 1], 90.0)
    assert w.observe(np.array([0.05, 0.38, 0.9]), DT, turned) == ([], [])  # nobody has joined: nothing is told
    body = {"torso": {"act": None, "id": None, "progress": 0.0}, "arm_left": {"act": "wave", "id": "w1", "progress": 0.123456},
            "look": [1.0, 2.0049, 1.5]}
    w.observe(np.array([0.05, 0.38, 0.9]), DT, turned, body)
    *_, state = w.opening()
    assert state == {"command": "starforge/state", "game": "A room", "data": {
        "pos": [0.05, 0.38], "facing": 90, "moving": True, "at": "centre", "goal": None, "goal_id": None, "lost": False,
        "channels": {"torso": {"act": None, "id": None, "progress": 0.0}, "arm_left": {"act": "wave", "id": "w1", "progress": 0.12}},
        "look": [1.0, 2.0, 1.5]}}

    def hold(seconds):
        return [m for _ in range(int(seconds * 60)) for m in w.observe(np.array([0.05, 0.38, 0.9]), DT, turned, body)[0]]

    assert hold(0.9) == []  # nothing changed
    assert states(hold(0.3)) == [state["data"] | {"moving": False}]  # a second of standing: she is not moving
    w2 = kernel(acts=[], looks=False)
    for _ in range(90):
        w2.observe(np.array([0.0, 0.4, 0.9]), DT)
    w2.opening()
    assert stand(w2, (0.0, 0.4), 1.0) == []  # standing: nothing to tell
    assert stand(w2, (0.004, 0.4), 1.0) == []  # less than a centimetre
    (moved,) = states(stand(w2, (0.0, 0.41), 1.0))
    assert moved["pos"] == [0.0, 0.41] and "facing" not in moved and "channels" not in moved
    told = []
    for k in range(600):  # ten seconds of walking, observed once a frame
        told += w2.observe(np.array([0.003 * k, 0.4, 0.9]), DT)[0]
    assert 90 <= len(states(told)) <= 100
    told = []
    for k in range(1000):  # a second observed a thousand times
        told += w2.observe(np.array([2.0 - 0.001 * k, 0.4, 0.9]), 0.001)[0]
    assert 1 <= len(states(told)) <= 10

    def strings(v):
        return [v] if isinstance(v, str) else [s for x in (v.values() if isinstance(v, dict) else v) for s in strings(x)] \
            if isinstance(v, (dict, list)) else []

    w.receive(go("desk", "g1"))
    walking = states(stand(w, (0.3, 0.0), 1.0))
    assert walking[0]["goal"] == "desk" and walking[0]["goal_id"] == "g1"
    for data in [state["data"], *walking]:
        assert all(" " not in s for s in strings(data)), data


def test_a_mind_that_reads_slowly_finds_her_newest_state_and_every_event_never_a_backlog(tmp_path):
    """What waits for the mind holds one state, the newest; nothing else is ever dropped or put out of order."""
    w, outbox = kernel(), Outbox()
    w.receive(go("bed", "g1"))
    w.receive(action("wave", id="w1"))
    told = []
    for k in range(600):  # ten seconds of walking and nobody reads
        body_events = [{"id": "w1", "name": "wave", "status": "started"}] if k == 100 else \
            [{"id": "w1", "name": "wave", "status": "done"}] if k == 400 else []
        told += w.observe(np.array([0.003 * k, 0.4, 0.9]), DT, events=body_events)[0]
    for message in told:
        outbox.put_nowait(message)
    assert len(states(told)) > 90
    waiting = [outbox.get_nowait() for _ in range(outbox.qsize())]
    assert [m["command"] for m in waiting] == ["starforge/event", "starforge/event", "starforge/state"]
    assert events(waiting) == [("w1", "wave", "started"), ("w1", "wave", "done")]
    assert states(waiting) == states(told)[-1:]
    outbox.put_nowait({"command": "context"})  # anything that is not her state waits as it came
    outbox.put_nowait({"command": "context"})
    assert outbox.qsize() == 2
    avatar, room = tmp_path / "a.vrm", tmp_path / "room.json"
    avatar.write_bytes(b"glTF-fake")
    room.write_text(json.dumps(ROOM), encoding="utf-8")
    app = server.make_app(avatar, Glider, room=room, tick=False, mind={"url": "ws://127.0.0.1:9/", "name": "Mira"})
    assert isinstance(app[server.WORLD][1], Outbox)  # the stage's own outbox is one


def test_reset_and_a_new_mind_close_or_forget_every_open_action():
    w = kernel()
    w.receive(go("bed", "g1"))
    w.receive(action("nod", id="n1"))
    w.observe(np.array([0.3, 0.0, 0.9]), DT, events=[{"id": "n1", "name": "nod", "status": "started"}])
    opening = w.opening()  # a new mind joins: nothing of the old one's is told again, and nothing stays open
    assert [m["command"] for m in opening] == ["startup", "actions/register", "context", "starforge/state"]
    assert opening[3]["data"]["goal"] == "bed" and opening[3]["data"]["goal_id"] is None
    told = w.observe(np.array([0.3, 0.0, 0.9]), DT, events=[{"id": "n1", "name": "nod", "status": "done"}])[0]
    told += stand(w, (0.85, -1.2), 2.0)
    assert events(told) == [] and "Mira is at the bed now." in [m["data"].get("message") for m in told]


def test_stop_waits_for_observed_settling_and_closes_once():
    w = kernel()
    w.receive(action("stand_still", id=0))
    assert w.receive(go("desk", 0))[1] == []
    for x in np.linspace(0, 1.5, 100):
        assert not events(w.observe(np.array([x, 0.0, 0.9]), DT)[0])
    assert not events(stand(w, (1.5, 0.0), 0.35))
    assert events(stand(w, (1.5, 0.0), 2)) == [(0, "stand_still", "done")]
    w.receive(action("stand_still", id="s"))
    assert events(w.receive(go("desk", "g"))[0]) == [("s", "stand_still", "cut"), ("g", "go_to", "started")]
    w.receive(action("stand_still", id="s2"))
    assert events(w.steered()) == [("s2", "stand_still", "cut", "page")]
    w.receive(action("stand_still", id="s3"))
    assert events(w.observe(np.array([4.2, 0.0, 0.9]), DT)[0]) == [("s3", "stand_still", "cut", "reset")]
    w.receive(action("stand_still", id="s4"))
    w.opening()
    assert not events(stand(w, (0., 0.), 2))


def test_an_action_needs_an_id_that_is_not_still_open():
    """An id that is missing, not a plain value, or still held by an open walk or act (or by an act an earlier mind
    started that her body still plays) is refused: otherwise an action would never be closed, or closed twice."""
    w = kernel()
    for id in (None, float("nan"), True, [1]):
        for name, data in (("go_to", json.dumps({"place": "bed"})), ("wave", None), ("stand_still", None)):
            (result,), commands = w.receive(action(name, data, id=id))
            assert commands == [] and result["data"]["success"] is False and result["data"]["message"] == f"{name} needs an id."
            json.dumps(result, allow_nan=False)
    assert w.receive(go("bed", "g1"))[1] and w.receive(action("wave", id="w1"))[1]
    for name, data in (("go_to", json.dumps({"place": "desk"})), ("wave", None), ("nod", None), ("stand_still", None),
                       ("look_at", json.dumps({"spot": "desk"}))):
        for id in ("g1", "w1"):
            send, commands = w.receive(action(name, data, id=id))
            assert commands == [] and events(send) == [] and send[0]["data"]["message"] == f"{name} needs a new id."
    assert (w.goal, w.goal_id, w.acting) == ("bed", "g1", {"w1": "wave"})
    # a new mind: the body still plays the earlier mind's w1
    w.observe(np.array([0.3, 0.0, 0.9]), DT, body={"arm_left": {"act": "wave", "id": "w1", "progress": 0.1}, "look": None})
    w.opening()
    assert w.receive(action("wave", id="w1"))[0][0]["data"]["success"] is False
    assert w.receive(action("wave", id="w2"))[0][0]["data"]["success"] is True


def test_a_body_event_for_an_id_never_accepted_is_ignored():
    w = kernel()
    send, _ = w.observe(np.array([0.0, 0.4, 0.9]), DT, events=[{"id": "x", "name": None, "status": "refused"}])
    assert events(send) == []


def test_a_mind_that_has_left_is_told_nothing_more(her_rig):
    """Once the mind's connection ends, nothing more is made for it: no state, no events, until a mind joins again."""
    async def mind(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if json.loads(msg.data)["command"] == "starforge/state":
                await ws.send_str(json.dumps(go("bed", "g1")))
                await ws.send_str(json.dumps(action("wave", id="w1")))
                await ws.close()
        return ws

    w, outbox = World(ROOM, "Mira", "A room", TABLE, looks=True), asyncio.Queue()

    async def main():
        app = web.Application()
        app.router.add_get("/", mind)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/"
        await asyncio.wait_for(connect(w, url, lambda cmd: None, outbox, once=True), 5)
        await runner.cleanup()

    asyncio.run(main())
    told = []
    for k in range(120):
        told += w.observe(np.array([0.01 * k, 0.4, 0.9]), DT, events=[{"id": "w1", "name": "wave", "status": "started"}] if k == 0 else [])[0]
    told += w.observe(np.array([4.2, 0.4, 0.9]), DT)[0]
    assert told == []


def test_her_state_around_a_reset_is_true():
    """While she is out of the room she is at no place; from then until she has stood a second she is moving."""
    w = kernel()
    stand(w, (0.0, 0.4), 2.0)
    told = w.observe(np.array([4.2, 0.4, 0.9]), DT)[0]
    for _ in range(10):
        told += w.observe(np.array([4.2, 0.4, 0.9]), DT)[0]
    told += stand(w, (0.0, 0.4), 2.0)
    seen = states(told)
    assert seen[0]["lost"] is True and seen[0]["at"] is None and seen[0]["moving"] is True
    moving = [s["moving"] for s in seen]
    assert moving == sorted(moving, reverse=True) and moving[-1] is False


class Glider(Recorder):
    """A base that glides at 1.5 m/s to the spot it is sent to."""

    def __init__(self):
        super().__init__()
        self.pos, self.to = np.array([0.0, 0.4]), None

    def step(self, dt):
        if self.to is not None:
            d = self.to - self.pos
            n = float(np.linalg.norm(d))
            self.pos = self.to.copy() if n <= 1.5 * dt else self.pos + d / n * 1.5 * dt
        return LiveFrame(0.0, np.array([*self.pos, 0.952], np.float32), np.tile(np.float32([0, 0, 0, 1]), (len(self.bones), 1)))

    def command(self, cmd):
        super().command(cmd)
        if cmd.get("type") == "go":
            self.to = np.array(ROOM["spots"][cmd["spot"]]["pos"], float)
        elif cmd.get("type") in ("stop", "reset"):
            self.to = None


def test_a_mind_over_a_real_socket_walks_her_and_waves_and_is_told_what_became_of_both(her_rig, tmp_path):
    """The stage at 60 Hz with a mind on 127.0.0.1: the mind sends go_to and an act as soon as the actions are
    registered, and hears the results, started, her state and done for each, in an order that makes sense."""
    seen = []
    acts = {"wave": Act(clip_of({"leftUpperArm": lambda t: about([0, 1, 0], 70.0 + 0 * t)}, 0.5), ("arm_left",), "She waves.")}

    async def mind(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            seen.append(json.loads(msg.data))
            if seen[-1]["command"] == "actions/register":
                await ws.send_str(json.dumps(go("bed", "g1")))
                await ws.send_str(json.dumps(action("wave", id="w1")))
            done = {("g1", "go_to", "done"), ("w1", "wave", "done")} <= set(events(seen))
            if done and seen[-1]["command"] == "starforge/state" and seen[-1]["data"]["goal"] is None:
                await ws.close()
        return ws

    async def main():
        stand_in = web.Application()
        stand_in.router.add_get("/", mind)
        runner = web.AppRunner(stand_in)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        avatar, room = tmp_path / "a.vrm", tmp_path / "room.json"
        avatar.write_bytes(b"glTF-fake")
        room.write_text(json.dumps(ROOM), encoding="utf-8")
        url = f"ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/"
        app = server.make_app(avatar, lambda: Layered(Glider(), her_rig, ROOM, acts), room=room, mind={"url": url, "name": "Mira"})
        async with TestClient(TestServer(app)):
            for _ in range(200):
                if ("g1", "go_to", "done") in events(seen) and states(seen)[-1]["goal"] is None:
                    break
                await asyncio.sleep(0.05)
        await runner.cleanup()

    asyncio.run(main())
    kinds = [m["command"] for m in seen]
    assert kinds[:4] == ["startup", "actions/register", "context", "starforge/state"]
    assert [a["name"] for a in seen[1]["data"]["actions"]] == ["go_to", "stand_still", "wave", "look_at", "look_away", "stop_act"]
    at = {e: k for k, e in enumerate((m["data"]["id"], m["data"].get("status", "result")) for m in seen if "id" in m.get("data", {}))}
    assert at[("g1", "result")] < at[("g1", "started")] < at[("g1", "done")]
    assert at[("w1", "result")] < at[("w1", "started")] < at[("w1", "done")] < at[("g1", "done")]
    assert [e for e in events(seen)] == [("g1", "go_to", "started"), ("w1", "wave", "started"), ("w1", "wave", "done"), ("g1", "go_to", "done")]
    walked = states(seen)
    assert len(walked) > 5 and walked[-1]["at"] == "bed" and walked[-1]["goal"] is None
    assert any(s["channels"]["arm_left"]["act"] == "wave" for s in walked) and walked[-1]["channels"]["arm_left"]["act"] is None


def test_the_page_stopping_her_cuts_the_walk_the_mind_chose():
    w = kernel()
    w.receive(go("desk", "g1"))
    assert events(w.steered()) == [("g1", "go_to", "cut", "page")]  # the page's stop, go, walk_to or reset
    assert events(stand(w, (0.3, 0.0), 6.0)) == []  # not "failed": nothing blocked her
    assert w.steered() == []
