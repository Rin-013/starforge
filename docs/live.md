# Live stage

A Python motion source drives the avatar at 60 Hz; a browser page draws her in her room
(three.js + three-vrm, all libraries vendored in `starforge/live/web/vendor/`, no network needed).

That page is the Atelier: her stage with a small panel of controls (see "The Atelier"). The recorder draws the same
stage without them.

## Configure

One git-ignored file in the project folder (where you start it), `live.local.json`:

```json
{"avatar": "<path of the .vrm>", "data": "<private data folder>", "port": 8791, "gpu": "<card name>"}
```

- `avatar`: the VRM to load (served at `/avatar.vrm`, never copied).
- `data`: a private folder for local data (never committed). A `look.json` in it sets how she is drawn (her shade
  colours, ink lines, rim light, the limit on the room's light, the drawing scale; the keys are listed at the top of
  `starforge/live/web/look.js`). Without it she is drawn as her model file says.
- `port`: the HTTP port; the server binds to 127.0.0.1 only, and refuses a page of any other website that asks it for
  her files or her stream.
- `gpu`: part of the name of the graphics card the recorder draws on (only the recorder reads it).
- `room` (optional): a floor plan of your own in place of `starforge/live/room.json`: where she may walk, and the spots.
- `look` (optional): a look file kept outside the data folder.
- `plugin` (optional): a JavaScript module of the avatar's own, see "A plug-in".
- `mind` (optional): who chooses what she does, see "A mind chooses".

## Start

```
python -m starforge.live
```

Then open `http://127.0.0.1:<port>/`.

## The Atelier

Click the floor and she walks there. Drag to turn round her, drag with the right button (or Shift) to go up and down,
turn the wheel (or spread two fingers) to come nearer. The panel at the foot of the page fades when the mouse rests; Tab reaches every control.

| Key | What it does |
|---|---|
| K | pause, resume |
| H | roam (she goes about her room on her own) or stay |
| 1 to 9 | her acts |
| Space | stop: she ends her act and comes to a stand |
| M | the first of her acts, a wave |
| Shift + 1 to 9 | her expressions (those of her model); the same again takes it off |
| C, Home | next camera; the camera level again |
| arrows, + and - | turn and zoom without a mouse |
| L | next light |
| I, U | frame stats; hide every control |

Cameras are `wide`, `follow` (keeps her framed, full body), `close` (waist up) and `portrait`. The background is the
room, plain, or clear (see-through, for OBS). Quality `lite` draws fewer pixels with no glow, no cast shadows and smaller
textures. The browser remembers these choices, the light, roam, a plug-in's switches, the frame stats and a hidden panel;
her expression and your own turn and zoom start fresh. The address may set `cam`, `background`, `quality`, `light` and
`panel` (`hidden`) instead.

The page draws a picture only when she has moved, and for four seconds after, while hair and cloth come to rest. Paused,
it draws nothing. A hidden page also leaves the stream, and the server's motion rests when nobody watches and no mind
runs her. With a mind, pause and roam are the mind's business and are ignored.

Roaming (`server.Stroll`) she stands for a while, never the same while (3 s as often under as over, at most 20), then
looks at something for a moment or goes: to one of the room's spots, a few steps, or anywhere. More often than not she
looks there first; one time in five she thinks of something else on the way, sometimes after standing a moment; at a spot
with a `look` she mostly looks at it for a few seconds. All of it is drawn anew each time. What the page asks of her
meanwhile goes first, and she roams on from there.

### In another program's window

A program of this machine may show the page in a frame and talk with it by `postMessage`. The page's address names it:
`http://127.0.0.1:<port>/?host=http://127.0.0.1:<its port>&cam=follow`. The channel is on only in a frame and only for
an `http` address at `127.0.0.1` or `localhost`; messages from any other window or address are not read, and what the
page says goes to that address only. The `follow` camera shows her whole with floor under her feet, from 1370 x 780
down to 320 x 420; there her mouth is a dot, so a small frame does better with `portrait` or `close` while she talks.

- Ask `GET /health` before the frame is opened: with no server there, the frame shows the browser's own error page, says
  nothing, and stays so when the server starts. No `ready` within about 30 s means the same: open the frame again.
- The address must be the host page's own origin to the letter (`127.0.0.1` and `localhost` are two), so a page opened from
  a file cannot be a host. A `sandbox` on the frame needs `allow-scripts allow-same-origin`.
- `ready` comes again whenever the page has loaded again. Camera, light, background and panel are kept then; `rest` and
  `expression` are not: send those again on every `ready`.

The page says:

```
{"type": "ready"}                                          her first pose is on the screen: from here on the page listens
{"type": "view", "camera": "follow", "light": "Moonlight", "background": "room", "panel": true, "expression": null,
 "resting": false, "has": {"camera": [...], "light": [...], "background": [...], "expression": [...]}}
                                                           what is chosen and what there is to choose: after ready, and on every change
{"type": "frames", "fps": 60.0, "ms": 4.2}                 once a second while it draws; ms: the page's own work on a frame
{"type": "error", "what": "load", "message": "..."}        load: she could not be shown; stream: the server is gone (the page
                                                           keeps trying); graphics: the card let go of the picture (the page loads
                                                           again, a new ready follows); view: no such choice
{"type": "mended", "what": "stream"}                       the server is back
```

The host says (every key of `view` may be left out; the names are those of `has`, `panel` is true or false, `expression` null for none):

```
{"type": "view", "camera": "close", "light": "Neutral", "background": "clear", "panel": false, "expression": "happy"}
{"type": "rest", "on": true}                               this page leaves the stream and draws nothing; others go on
```

The host's choices hold for this page only: the browser does not remember them. In a frame the page always draws straight
to the canvas (no glow), so that a change of background needs no reload.

A program outside the browser asks `GET /health`:

```json
{"frame_age": 0.012, "viewers": 1, "paused": false, "roam": false, "mind": true}
```

`frame_age` is the seconds since her last frame (it grows while she is paused, or nobody watches; `null` before the first),
`mind` whether one is joined now.

### Her mouth

Whoever plays her voice hands the stage the same sound over one WebSocket, `ws://127.0.0.1:<port>/voice`, and her mouth
moves with it on every open page. Nothing is answered. Every message is JSON:

```
{"type": "sound", "at": 1790000000.250, "rate": 24000, "pcm": "<base64 of 16-bit little-endian mono samples>"}
{"type": "loudness", "at": 1790000000.250, "every": 0.02, "loudness": [0.0, 0.04, 0.11]}
{"type": "hush"}
```

- `at` is the moment the piece's first sample is heard, in seconds since 1970 (Python's `time.time()`, with the sound
  card's delay in it); left out, the piece follows the one before. An error of 0.03 s either way and a slow drift do no harm.
- Hand a piece over at least 0.05 s before it sounds: the mouth is then with the sound. The first piece of a line may come as
  its sound begins: her mouth opens on the next picture and is on time from there. With pieces handed over only as
  they are played she follows, about 0.1 s late. After a late piece she is back on time within about a second; one that comes
  more than 0.4 s late is not shown.
- A piece may last ten seconds at most (a tenth is best) and be dated a minute from now at most. What is wrong is left out,
  with a line in the server's log that says nothing of what it held.
- `loudness` is the simple way: each value the RMS of `every` seconds, 1 at full scale. The mouth then opens and shuts, but
  has no vowels.
- `hush` when she is cut off: what was not heard yet is forgotten and her mouth closes. Send no piece of the old speech after
  it: that would open her mouth again. At a normal end send nothing; a `hush` with the last piece would cut it off.
- When the sender that spoke last goes, her mouth closes too, so keep the socket open while she speaks; it may stay open
  for hours and be silent. Of several senders who speak at once the one whose line began last is heard (a line begins after
  0.3 s of nothing); the others are left out until it is over. When the server stops, the next send fails: connect again.

```python
async with aiohttp.ClientSession() as http, http.ws_connect("ws://127.0.0.1:8791/voice") as stage:
    await stage.send_json({"type": "sound", "at": heard_at, "rate": 24000, "pcm": base64.b64encode(piece).decode()})
```

The shapes come from the sound (`starforge/live/voice.py`): how loud it is, how open and how far forward the vowel is, the
hiss of an s, and the short falls of m, b and p that shut the lips. No model, no words, no language. They are the five every
VRM has (`aa ih ou ee oh`). While she talks, what an expression holds of those five is taken off the mouth, so an open smile
keeps its eyes, cheeks and corners and her lips still meet; a quarter of a second after her last sound it is whole again. Her
head goes a little with the syllables she stresses (`web/mouth.js`). A sound is let go of as soon as its shapes are made: it is not kept, logged or passed on.
The recorder's picture has no voice in it.

### Her feelings

Whoever speaks for her may say what she feels and what she does, on `/voice` beside the sound, or on `/live` as any other
command:

```
{"type": "feeling", "label": "sassy", "intensity": 0.62, "source": "turn"}
{"type": "context", "state": "speaking"}
```

- `label` is one of `neutral happy excited sassy sad angry surprised thinking tired`, `state` one of
  `idle listening thinking speaking`. `intensity` is 0 to 1; left out, a middle strength is drawn. `source` changes nothing.
- The latest feeling wins and holds until the next one: say `neutral` when it should fade. When the socket that said it
  closes, she goes back to neutral after 12 s, unless a feeling is said again by then, on any socket. The same goes for
  what she does (`context`), which goes back to `idle`.
- Say it once, on change, and once more after a new connection: the same feeling said again goes on without a break. A
  label nobody knows is left out, with a line in the log.

`mood.Mood` eases the strength (a start is there at once, sadness sinks in) and shows it a little weaker or stronger each
time. Her body gets `{"type": "mood", "label", "strength", "state"}` through `command()`, every page the same on `/live`.
In her face (`web/feeling.js`) a feeling is never a fixed picture: each part of it wanders, now and then it wells up, her
lids hang, she blinks more or less often and more or less quickly, and her eyes have the habits of it (thinking looks away
and comes back; a surprise widens and settles within two seconds; tired lids sink and are caught). While she talks, a
syllable she stresses now and then lifts her brows, and she blinks where a phrase ends. No feeling is ever guessed from
words or sound.

Who has which part of her face, from the bottom up:

1. her resting face, and the smile that comes with a raised hand: they give way to a feeling;
2. what she feels: drawn by the plug-in, or as a plain mix of the presets `happy angry sad relaxed surprised`;
3. an expression picked in the panel or by the host: while it is picked, it wins over both;
4. her lids: as low as she feels, and a blink on top. What an expression shuts by itself is not shut twice;
5. her mouth while she talks: the five mouth shapes are her voice's alone.

### A plug-in

`plugin` names one JavaScript module; its folder is served to the page at `/plugin/`, on this machine only. The page
imports it before it draws anything and uses what it exports. Everything is optional, and without a plug-in the page
is complete for any VRM. The recorder uses the same module.

| Export | Called | For |
|---|---|---|
| `direct` | (a constant) | `true`: draw straight to the page, without glow and darkened corners, and no finer than the screen |
| `cams` | (a constant) | more cameras, or others under the same names (`camera.js` shows the shape) |
| `loader(loader)` | before her file is read | plug-ins of the GLTF loader |
| `room({scene, renderer, how})` | once | a room in place of the drawn one: `{group, update(dt, camera)}` |
| `look(stage)` | once she is loaded | her materials, before the light is applied |
| `dress(stage)` | once, after the light | what else she wears; may be async. `stage.how.lite` and `stage.lockstep` say how she is drawn |
| `pose(stage, hips)` | each frame | a last word on her pose |
| `face(dt, blink, eyesAt, front, aim, feeling)` | each frame | her face in place of the stage's: resting, and what she feels. `feeling` (not in the recorder) has `amounts` (0 to 1 for each label), `life(key, low, high)`, `beat`, `swell`, `side`, `talking`, `opened`, `picked`, `caught` (tired lids sank and are caught), `state` (what she does) |
| `before()`, `after(dt)` | each frame, round the springs | cloth |
| `draw(camera)` | before each picture | passes of its own |
| `lights` | (a constant) | `[{label, run()}]` in place of the panel's lights |
| `options` | (a constant) | `[{label, key, on(), run()}]`, more switches on the panel |
| `faces(names)` | once | which expressions the panel offers |

A room with other walls needs its own `room` file too, or she walks through the furniture.

What drives her is `SOURCE_FACTORY` in `starforge/live/server.py`: `clipwalk.walker`. She idles, and walks
to a clicked floor point or a named spot of `room.json` (`{"type": "go", "spot": "desk"}`, `walk_to`, `stop`, `reset`).
If the `data` folder holds motion clips (`clips/walk.npz`, `turn_left*.npz`, `turn_right*.npz`, `idle*.npz`, each a
`retarget.Clip`) she moves by playing them along her planned path (`clipwalk.ClipController`); without them the
coded gait walks her (`locomotion.LocomotionController`). `posecheck.PoseCheck` is the left/right pose tour.

A spot of `room.json` may say which way she faces there (`facing_deg`). Where a curve she can walk allows it, her
way comes onto the line of that facing 0.5 to 1.1 m before the spot, so she stands as she arrives; where none does
(the spot faces back at her, furniture is in the way, the way round is over a metre longer) she walks straight
there and turns on the spot. A spot may also say what is looked at there (`look`: a point `[x, y, height]`, the desk
top at the desk); a look at a spot without one aims at the place itself at her eye height. While she looks at
something her eyes go there too (the stage tells the page the point in a `gaze` message when it changes). Looking at
nothing, while she walks her eyes go 3 m ahead along her way, a little low, moving on in small jumps (also a `gaze`
message); standing, they go to the camera while it is within about 30 degrees of her face's front, else straight
ahead. A gaze shift wider than 35 degrees blinks (the page does it). A look is shared out by its size (`layers.split`): a small one is mostly her
eyes, past about 25 degrees her head takes most of it, and a wide or low one turns or bends her chest by a share
(35 % of a look round past 70 degrees, 25 % of one down past 45). How far she looks up or down is measured against
the level, not against her chest, so a chest bent forward in a start or a stop does not bow her head. Her eyes go first, her head follows, her chest last;
the look is aimed from between her eyes.

With a `matched` folder beside `clips` she walks by motion matching instead (`match.MatchController`): the folder
holds `turn_left*.npz`, `turn_right*.npz`, `idle*.npz` and, under any other names, any number of takes to walk with
(starts, walks, walking turns, stops; add each take's `retarget.mirrored` image). Several times a second the frame
in play is compared with every frame of every take: by where its body goes over the next second, where its feet
are, and how they and the hips move. Where another frame continues her pose better along the way she wants to go,
she goes on from that one, so a set of takes needs no cutting by hand. Her pace is the set's own (how fast its
takes walk, gain speed from a stand and shed it into one), and near the goal she goes onto a take that comes to a
stand, its strides shortened so that its last step lands there.

A recorded person turns as she starts and as she stops: her takes begin and end with her hips facing well away from
the way she goes. Every frame therefore also knows how her hips face against its way. A start that turns her is
played where her way begins that far off her facing, so she sets off without a turn on the spot (what no start of
the set covers, past 25 degrees, she still turns on the spot first); frames follow one another with her hips facing
alike; a stop that leaves her facing as the spot asks is preferred; and she stands as her last step left her, her
feet under her hips. Where she has come to stand, a facing within 15 degrees of the one asked is left alone.

Standing, she plays an idle take whole, each time at a pace of its own, and then another (never the same one twice
running where the set holds more than one). What is put on top of it is the larger motion and never repeats: she
breathes (12 to 16 breaths a minute, no two alike, now and then a sigh; her shoulders and chest show it), every 3 to 7 s
her weight goes to one leg, which stands straight while the other bends and sometimes lifts its heel, her chest and
shoulders answering; her head turns, nods and tilts to a new place every few seconds. About one
shift in three she lifts the foot she has left and puts it down a few centimetres on. Otherwise a foot on the floor
stays where it stands.

Her arms are `holds.Carriage` (`starforge/live/holds.py`): thirteen ways to hold herself, from hanging loose to a hand on
her hip, clasped before or behind her, folded, or at her chin, cheeks or hair. Each is given as places on her body and measured on the
rig's own skin, so it fits any humanoid. She changes at uneven moments; a hand goes round her, not through her; an act
frees the arm it needs, a walk both. A `mood` command (`label`, `strength`, `state`) weighs which hold she takes and
sets her bearing, breath, restlessness and pace; speaking moves her hands now and then, listening brings a rare nod.
All of it is seeded.

Both feet must step in a turn clip. A foot that stands through a change of clip, or lands as it comes, is kept
exactly as it stood (its rotation held as a turn of the new clip's own, so it does not turn on the floor as it rolls
onto its toe) until it lifts, so a recorded pivot in which one foot swivels on the floor without lifting leaves that foot pointing
where it pointed before the turn.

### A library of whole trips

With `trips/*.npz` in the data folder she walks on whole trips made beforehand (`trips.TripController`, before the
`matched` set and `clips`, neither of which is then loaded or needed). No model runs beside her. `tools/make_trips.py`
makes the folder in one warm process of the walk model (NVIDIA's MotionBricks, `starforge/live/walker.py`), from a
stand to a stand each, and can be run again with a larger count to add to it (it goes on where it was stopped):

```
external/MotionBricks/venv/Scripts/python tools/make_trips.py <avatar.vrm> <data>/trips 400
```

Every second frame of every trip, and of its mirror image, is a place she can come in at. A new goal is answered from
the pose she is in: in mid-step where a place carries that step on, else when the foot in the air is down. The rest of
that trip is bent and turned to end on the goal, the change shared out over the distance her feet travel, and planted
feet stay where they are. Among the places that fit about equally well she takes one by chance, the ones used lately
last. At a landing she may also go over to another trip unasked where one follows smoothly. A goal no trip reaches is
walked towards, and looked for again at every landing. No trip is walked faster than `trips.HASTE`, however far it is
stretched. She stands as the last trip left her, with the standing life above on it, and now and then takes a small
step that keeps to where she came to stand. A trip is chosen in one step of the clock and laid out in the
next, so neither is too much for one step. `trips.CHANCE` says how much luck weighs against fit. `tests/test_live_trips.py` checks this on trips of the coded gait.

### A learned walker

With `learned/walk.npz` in the data folder she walks by a small learned model instead (`learned.LearnedWalker`; the
matched walker, the clips and the coded gait follow it in that order where it is absent). Each 30 fps frame the model
is given her pose and how she moved into it, and 15 goal numbers, and gives her next pose, how she moves into it and
which feet stand. The goal numbers come from the way the planner lays (`locomotion.Planner`, `clipwalk.path_curve`):
the points 0.5, 1 and 2 m further along it, in her frame, the way's heading there, the metres left (at most 3) and
how she is to face where it ends. A stationary stop cancels the route in place. In stride she gets half a
second of forward travel at her current speed, up to 0.8 m of clear floor. Repeated stops keep that target.
The room acknowledges stand_still immediately and reports completion after a second of observed stillness.

The model is two networks in plain numpy, one for her hips, back, legs and root motion, one for her neck, head and
arms that reads the first one's next pose; the file's layout is written at the top of `starforge/live/learned.py`.
Where she goes is the model's root motion; the floor the planner keeps her hips off stops her. A foot the model says
stands keeps the floor point it landed on, and one that lifts sheds the difference over a quarter second; the legs
are then solved to the feet as the clip controller solves them (`footlayer.FootLayer`: the leg IK, the hips' sink and
the toe bend), and the fingers are the coded gait's. The 60 Hz ticks between two model frames blend them.

### A steering policy

With `learned/steer.npz` beside `learned/walk.npz` a small policy network sets the model's inputs each frame instead
of the planner's goal numbers going in as they are. It sees her state (the model's own 85 numbers), the way's 15 goal
numbers, where the way ends in her frame and its own last action, and gives the changes to the 15 goal numbers (held
within the ranges the file stores) and how much of each style she walks in, a blend. A policy that gives no change
leaves the planner's numbers as they are. The file's layout is written at the top of `starforge/live/learned.py`;
without the file the walker uses its own style.
The steering policy changes only the lower body's style. The neck, head and arms use its base style and ease
toward the captured standing pose every 30 Hz update, from 1.5% in stride to 9.5% at rest. That correction feeds
the next prediction. The gesture and gaze layers still control the final pose.

The policy is trained by reinforcement learning in a practice world built on the learned model itself (many copies
of her stepped at once, private code, not in this repository). What the policy sees and how its action becomes the
model's inputs must be computed there exactly as here: the goal numbers from a way (`LearnedWalker.goal`), the
observation (`LearnedWalker.observe`) and the action's use (`LearnedWalker.steering`, `learned.Policy`). Keep the
two in step; `tests/test_live_learned.py` writes the practice world's arithmetic out again
(`practice_world_observation`, `practice_world_controls`) and checks the walker against it on one made-up state and
way, so a change on either side changes that copy too. The practice world's ways are straight lines in an empty
room; on the stage the way is the planner's curve round the furniture.

## A mind chooses

Nobody has to steer her. With `"mind": {"url": "ws://127.0.0.1:<port>", "name": "<what she is called>"}` in
`live.local.json`, the stage joins that WebSocket as a game speaking the
[Neuro API](https://github.com/VedalAI/neuro-sdk/blob/main/API/SPECIFICATION.md) and keeps trying while nobody
listens there (`starforge/live/world.py`):

- on joining it sends `startup`, registers the actions that exist, one silent `context` line saying where she is
  and which places the room has, and one `starforge/state`;
- the list of actions is built from data: `go_to {"place": ...}` (the `enum` is the room's named spots) and
  `stand_still`; one action per act her body can play (the private `acts/acts.json`, each under its own name with
  its description, no parameters; an entry may also say `"hand"`, a number from 0 to 1: how curled the hand of an
  arm the act holds stays, 0 open with the fingers straight, 1 her own relaxed curl, the default. An act never moves
  her fingers by its clip: her own curl, which breathes slowly and closes a little as her arm swings forward, stays,
  opened as far as `hand` says while the act holds the arm and eased in and out with it; and `"enter"` and
  `"leave"`, seconds: a clip captured on another body starts and ends in that body's rest, so over its first `enter`
  seconds it is faded in from the pose she shows and over its last `leave` seconds faded out into her own, each bone
  along the shortest arc, and the same act sent again while it plays goes on from its hold); `look_at {"spot": ...}`, `look_away` and `stop_act {"name": ...}` when the body
  has layers (`starforge/live/layers.py`). A description says what she can do as a plain verb phrase that can
  follow "I", with the action's parameter in braces (`walk over to the {place}`), so a mind can read each action
  and each of its values as one sentence of hers; an act's description in `acts.json` is best written the same way;
- the mind may send an `action` whenever it wants and as often as it wants, and gets its `action/result` at once (a
  place or action the room does not have fails in plain words). A new action never waits for an old one: a new
  `go_to` replaces the walk under way, an act takes only its own body channels. Every action needs an `id` (a string
  or a whole number) that is not still open;
- what becomes of each action is told by its id: `{"command": "starforge/event", "data": {"id", "name", "status"}}`
  with status `started`, `done` (it ran to its own end), `failed` (with a `code`, such as `blocked`), `cut` (a newer
  action, a stop, the page or a reset replaced it; a `code` says which of the last two) or `refused` (the body would
  not start it). Every accepted action gets exactly one closing event; nothing is told done that did not end by
  itself;
- her body is told as plain values, never as a sentence: `{"command": "starforge/state", "data": {"pos", "facing",
  "moving", "at", "goal", "goal_id", "lost", "channels", "look"}}`, when something in it changed, at most ten times
  a second. For a mind that reads more slowly than that only her newest state waits (an older one still waiting to
  be sent is dropped for it); while a mind is joined, results, events and context lines are never dropped;
- the silent `context` lines stay (she has arrived, she could not get there), so a mind that speaks only the plain
  Neuro API still follows along;
- a body that ends up outside the room is put back where it began (`{"type": "reset"}` to the source), every open
  action is closed as `cut`, and the mind is told.

The page's clicks and the recorder's scripts still work; they are for testing.

## Recorded motion

Motion capture in BVH files is a source for the same retargeter as everything else (`starforge/live/bvh.py`):

```python
motion = bvh.read("take.bvh")
clip = retarget(*bvh.source(motion, bvh.BANDAI_NAMCO), rig, motion.fps)
```

Capture skeletons differ in which joints they have and in how each joint is turned at rest, so a `bvh.Profile`
says, for one family of files, which joint stands for each of the retargeter's 22, how its joints are turned when
the body stands in a T, its unit, and how high the ball joint of a standing foot is. `BANDAI_NAMCO` is the profile
of the Bandai Namco Research Motion Dataset, `ACCAD` that of ACCAD's open "Female 1" takes (one woman standing,
starting, walking, turning and stopping), `INTERACT` that of the InterAct set (two people at a time talking and
moving about one room, hours of each performer) and `STYLE100` that of 100STYLE (one performer walking in 100
styles). A skeleton with more joints up the spine or neck than the retargeter reads leaves some out: their bones add
up, and what they turn is carried by the next joint read. The files themselves are private data (the `data` folder),
never in this repository.

A take whose arms are held stiffly out from the body, as generated ones often are, is loosened by `arms.loosen(clip, rig)`
(`starforge/live/arms.py`): the swing is completed against the legs, forearm and hand follow as damped springs and settle
after a stop, and an arm that is doing something is left as it came. Frame by frame from the past only, so `arms.Arms`
does the same to a live stream. The hand hangs from its wrist, and rests at what she wears about the hips.

A walk that has stopped is not left standing in its last pose: `standing.Settle` (`starforge/live/standing.py`) takes any
motion frame by frame and, while it is held still on both feet, lets her rise out of the bent knees and gives her the
breath, weight shifts, looks and small steps of her own idles (a foot she has moved stays until the motion lifts it); it hands her back as the motion
moves on. `playback.Playback` does both to every clip it plays, so give it clips as they come, not loosened ones.
`playback.finished(clip, rig, hold)` writes what Playback shows into a clip, for players that show frames as they are;
such a clip is marked (`finished`) and Playback leaves it alone until its end. `make_walk` writes these.

Recorded takes hold capture glitches: single frames in which a joint jumps away and back. `retarget.despiked(clip)`
puts such a frame back between its neighbours (a joint more than 8 degrees from halfway between the frame before
and the frame after, further from there than either of those is from its own, and more than 8 degrees from where
its turn over the two frames before leads and from where its turn over the two frames after leads). A joint that
starts or stops turning fast, such as a knee as its foot lifts or lands, is not a glitch and is left as it is.

### Turning starts

The ACCAD walk set holds no start from a stand that turns her by more than about 20 degrees, so she would turn on
the spot first. `tools/build_starts.py` adds real ones to a data folder (every path is an argument; it writes a new
folder and never changes the one it reads):

```
python tools/build_starts.py <ACCAD Female 1 BVH folder> <LAFAN1 BVH folder> <avatar.vrm> <data folder> <new data folder>
```

The new folder is a copy of the old one's `matched/`, `clips/`, `acts/` and `look.json` (without any `start_*` takes
it held), and its `matched/` gains four stretches, each with its mirror image: ACCAD's B16 (a start turning her about
70 degrees) and three LAFAN1 ones (about 90, 135 and 167 degrees, the last an about-turn from a stand). The LAFAN1
performers walk with their elbows bent and their arms held out; on those starts her arms are taken from the data
folder's own walk takes, at every frame from the one whose legs move most alike, while her legs, hips and back stay
the start's own. Run it again after the walk set is rebuilt.

### Turns on the spot

`tools/build_turns.py` puts recorded turns on the spot in place of a data folder's turn clips (every path is an
argument; it writes a new folder):

```
python tools/build_turns.py <avatar.vrm> <data folder> <new data folder> accad=<folder> lafan1=<folder> interact=<file> ...
```

It finds every turn between two stands in the takes' raw joints, puts each on her rig and measures it over the frames
the walker plays. It refuses the ones that act: each part that can act (her head's pitch, tilt and turn away from the
way she turns, a gaze held down for a stride, her trunk's bend, her hands away from her or above her waist, a foot
kicked up, a first turn the other way) is measured against the performer's own standing pose in the same take and may
do no more than the walk set's own takes do against theirs (the most that two of them show; `set_turns.json` keeps
these limits). It also refuses turns that hop or leave her standing splayed or twisted, borrows calm arms from the
walk set where only the arms act, and keeps the cleanest three of every 30 degrees (the least turning of a standing
foot, the least turning on both feet, the least time for every degree), each with its mirror image.
`set_turns.json` in the new folder lists every turn found, its numbers and why it was refused.

The walker plays the turn clip whose own turn is nearest, within 25 % of it (`STRETCH`), preferring one whose first
step is the foot her weight is off (`ClipController._free`); a turn no one clip fits is made of two whose turns
together fit, the second following at the first one's last foot plant; every turn played is logged, and one no clip
fits is logged as a warning. A recorded foot that pivots on the floor while it stands is played standing in one
direction and turns in the air (`Reel.bake`), over its whole flight as the recorded foot turns there and never faster
than the clip's feet ever turn in the air: what a short flight cannot make is made on the foot's next one, and where
its flights in all are too short, at the least speed that makes it, so no foot stands on turned off her. The recorded
foot's own swing out and back within a flight is kept on top.

A walk recorded as separate takes (a start, a walk, a stop) becomes the one clip the room walker plays with
`clipwalk.spliced()`: stretches of the takes, cut at the same moment of the stride (`Track.landings()`), each moved
so that it continues the one before.

## Building the data folder

Two tools under `tools/` turn a data folder's takes into the calmer set the stage plays. Each takes every path as an
argument, writes only into an output folder that must not exist yet, and leaves its input as it was; run them one
after another and copy the rest of the folder (`clips`, `look.json`) unchanged:

```
python -B tools/level_heads.py <data>/matched <new>/matched <avatar.vrm>
python -B tools/soften_acts.py <data>/acts <new>/acts <new>/matched/idle_3.npz <avatar.vrm>
```

- `level_heads.py`: first, a performer stands bent her own way (the LAFAN1 starts stand with the chest 9 to 13 and
  the neck 13 to 18 degrees further forward than her idle), and a start played from her upright idle bent her into
  that within the blend between them: a bow as she set off or turned. Every take that stands at its start or end is
  stood in her posture: each bone from her spine to her head keeps the take's pitch in the room moved by one angle
  (the one that makes it her idle's over the take's stand), frame by frame about the level line square to where the
  bone faces, so the take's own bending as it moves, where each bone faces and how it tilts sideways stay the take's;
  a take that never stands is left as it is. Then, a recorded walker looks at the floor ahead of her (her head
  pitched 7 to 14 degrees down on average): per take, the slow part of her head's pitch (a one-second mean) is lifted
  to 3 degrees below level where it is lower, by her neck alone; the quicker nod of her stride stays. Her hips, legs
  and arms are never changed.
- `soften_acts.py`: acted capture gestures are big and quick. The wave and the held-out hand keep their take but
  reach less far, bend the elbow at least 70 to 75 degrees, drift a little while held and are slowed where the hand
  would move faster than about 0.9 m/s. The raised hand keeps its take's reach and elbow and is slowed where the hand
  would move faster than 0.9 m/s; its apex (where the wrist is highest, up 85 % of its way) keeps only the motion of
  its take slower than a second (so a waving hand holds still, with the take's own slow drift) and is played slower
  until it is held 1.6 s. Every act is then kept only from where its hand starts to move to where it stops (the
  performer's own still rest before and after is left out), and its way up and way down are written as `enter` and
  `leave`, over which the stage brings it from her pose and into hers, keeping the take's own route and pace. The
  idle named is the standing body the acts are measured on. Give it the acts as captured: run on acts it already
  softened, it softens them twice.

An act can be a real take cut into the acts as captured before they are softened (`tools/cut_act.py`: every path
an argument, the output folder new; the take's arm is mirrored onto the act's channel when they differ; a span list
such as `0.4-2.2,6.0-7.25` leaves out the middle of a long hold, cross-faded over 0.3 s):

```
python -B tools/cut_act.py <acts as captured> <new captured acts> <name> <take.bvh> BANDAI_NAMCO <arm> <channel> <span> <avatar.vrm>
python -B tools/soften_acts.py <new captured acts> <new>/acts <new>/matched/idle_3.npz <avatar.vrm>
```

The raised hand is the captured wave (the Bandai Namco "proud" bye, `wave.npz` of the acts as captured) mirrored
onto her left arm (`retarget.mirrored` of its body bones; her fingers are never a clip's): the forearm comes up in
front of her with the elbow bent, the hand comes up out beside her head, palm forward, and goes back down in front
of her, the elbow bent. Its apex, where that take waves, is held still by `soften_acts.py` as above.

## OBS

Add a Browser source with the URL
`http://127.0.0.1:<port>/?background=clear&panel=hidden&cam=follow&quality=lite`, width 1920, height 1080, and
"Control audio via OBS" off (the page plays nothing). She stands on a see-through background; `background=room`
keeps the room. Steer her from the same page in a browser: both show the same stream.

## Record

```
python -m starforge.live.record <seconds> <out.mp4> [script.json]
```

Starts its own server and headless Chrome on the card named by `gpu` (it refuses any other card), steps
the motion in lockstep at 30 fps, writes the 1920x1080 video and `<out>_sheet.png` (8 frames); ffmpeg
must be on PATH, and Chrome keeps its profile in the `data` folder. A script picks the camera and
sends timed commands:

```json
{"cam": "follow", "commands": [{"t": 0.5, "type": "walk_to", "x": 1.5, "y": 0.5}]}
```
