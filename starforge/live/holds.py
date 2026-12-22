# SPDX-License-Identifier: Apache-2.0

"""How she holds herself: her arms and hands while she stands, and what a feeling does to her posture.

A person who stands takes up a way of standing, stays in it a while and changes to another. HOLDS is hers: hands together
before her, one on her hip, behind her back, a hand to her chin. Each says where a hand lies (on the outline of her trunk
and clothes, on her other arm, or by her head), how the hand and the elbow are turned and which leg carries her; so it fits
any rig. Carriage puts them on a body one frame at a time, after everything else has moved it: the hands keep to the place
they lie on while she breathes and sways. On its way a hand goes round her trunk, never through it. Between two holds, and
between a hold and what the walk does with her arms, everything goes over softly from wherever it is, so any moment is a
good one to let go: walking, or an act on her arms, never waits.

Which hold comes next, when and for how long is drawn by lot, weighed by what she feels and is doing. Speaking, her hands
move now and then; listening she leans in a little and seldom nods. No word is read for any of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from starforge.live.footik import quats_from_matrices, rot_x, rot_y, rot_z
from starforge.live.gait import spring, wrap
from starforge.live.retarget import matrices
from starforge.live.rig import Rig
from starforge.live.standing import Way

SIDES = (("left", -1.0), ("right", 1.0))
SKIN = 0.012  # m: her palm's skin stands this far off its bones
CLEAR = 0.045  # m: on its way a hand's middle keeps this far off her outline
STRETCH = 0.985  # of her arm's length: no hold straightens it further
ROLLS = 0.55  # share of a hand's roll against its forearm that the forearm takes: a wrist alone does not turn so far (less
# toward half a turn, where the roll changes sign, so that nothing jumps)
OVER, BY_WAY = (0.8, 1.15), 1.2  # s: a hand takes this long to another place, and so much more for every metre
LET_GO = 0.45  # s: her arms are the walk's, or an act's, again after this, and half a second more for every metre
ARRIVED = (0.8, 3.0)  # s: she stands so long with her arms down before she takes up a hold
AGAIN = 0.25  # how often a hold comes back on the side it had the last time
DRIFT = 0.45  # between that, hands and elbows stray by this share of what one time differs from the next
SETTLES = (4.0, 11.0)  # s: about as often a hold is shifted a little
BEATS, REACT, START = (0.4, 1.0), (0.3, 1.8), (0.05, 0.25)  # s between two movements of a speaking hand; until she answers a
# new feeling; until a surprise has her hands
NODS = (3.0, 11.0)  # s between two nods as she listens


@dataclass(frozen=True)
class Hand:
    """Where the middle of a palm lies, and how. Directions are (out to the arm's own side, ahead, up)."""

    on: str  # hips, chest or head: the bone that carries the place; other: her other arm; down: it hangs
    at: tuple[float, float, float]  # degrees round her from her front to the arm's own side, height (0 her hips joint, 1 her
    # shoulders), m off her outline; other: how far along that forearm from the elbow, 0, m off it; head: m from the head joint;
    # down: degrees round her, share of the arm's length below the shoulder, m off her outline
    fingers: tuple[float, float, float]
    palm: tuple[float, float, float]
    elbow: tuple[float, float, float]  # which way it points
    curl: float = 1.0  # of her resting curl
    shoulder: tuple[float, float] = (0.0, 0.0)  # degrees forward, up

    @property
    def behind(self) -> bool:
        """It comes to its place behind her."""
        return self.on == "hips" and self.at[0] > 120.0


@dataclass(frozen=True)
class Hold:
    main: Hand  # her right hand, or in a mirror her left
    other: Hand
    often: float
    likes: dict[str, float]  # so much more, or less, often in a feeling or a state
    stays: tuple[float, float] = (5.0, 13.0)
    lean: float = 0.0  # 1: her weight is on the main hand's leg, -1: on the other
    tilt: float = 0.0  # degrees her head tilts to that side
    joined: bool = False  # the hands touch: neither stays when the other is called away


DOWN = Hand("down", (58.0, 0.965, -0.02), (-0.08, 0.16, -1.0), (-1.0, 0.0, 0.0), (-0.1, -1.0, 0.0), 1.0)
HIP = Hand("hips", (80.0, 0.07, 0.0), (-0.3, 0.6, -0.75), (-1.0, -0.2, 0.0), (1.0, -0.9, -0.25), 0.7)
HOLDS = {
    "down": Hold(DOWN, replace(DOWN, at=(40.0, 0.95, -0.01)), 0.9, {"sad": 1.5, "tired": 1.8, "angry": 1.4, "excited": 0.3}, (4.0, 10.0)),
    "clasp": Hold(Hand("hips", (-2.0, -0.20, 0.004), (-0.7, 0.05, -0.7), (0.0, -1.0, 0.0), (0.6, -1.0, 0.0), 0.8),
                  Hand("hips", (-2.0, -0.17, 0.03), (-0.6, 0.05, -0.8), (0.0, -1.0, 0.0), (0.6, -1.0, 0.0), 0.9),
                  1.2, {"happy": 1.2, "listening": 1.5, "sad": 1.4, "sassy": 0.15, "angry": 0.15, "excited": 0.6}, joined=True),
    "arm": Hold(Hand("other", (0.64, 0.0, 0.008), (-0.95, 0.0, -0.1), (-0.1, -1.0, 0.0), (0.8, 0.15, -0.5), 1.4),
                Hand("hips", (12.0, -0.2, 0.036), (-0.25, 0.05, -1.0), (-0.1, -1.0, 0.0), (0.9, -0.6, 0.0), 1.0),
                0.8, {"sad": 1.6, "tired": 1.6, "thinking": 1.2, "excited": 0.2, "angry": 0.3}, (4.0, 9.0),
                lean=-1.0, tilt=2.0, joined=True),
    "folded": Hold(Hand("other", (0.35, 0.0, 0.03), (-0.95, 0.0, 0.25), (0.0, -1.0, 0.0), (0.9, 0.0, -0.8), 1.1),
                   Hand("chest", (-26.0, 0.42, 0.03), (-0.95, 0.25, 0.1), (0.0, -1.0, 0.1), (1.0, 0.0, -0.8), 0.9),
                   0.3, {"angry": 9.0, "sassy": 4.0, "thinking": 3.0, "sad": 0.3, "tired": 0.4, "happy": 0.4,
                         "excited": 0.0}, (5.0, 12.0), lean=1.0, joined=True),
    "hip": Hold(HIP, replace(DOWN, at=(46.0, 0.95, -0.02)), 1.0,
                {"sassy": 3.0, "happy": 0.9, "excited": 0.5, "angry": 1.5, "sad": 0.1, "tired": 0.3, "thinking": 0.5}, lean=1.0, tilt=-2.0),
    "hips": Hold(HIP, replace(HIP, at=(74.0, 0.10, 0.0)), 0.1, {"sassy": 6.0, "angry": 12.0, "sad": 0.0, "tired": 0.0, "thinking": 0.0,
                                                                "surprised": 0.0}, (4.0, 8.0), lean=0.6),
    "back": Hold(Hand("hips", (184.0, -0.24, 0.0), (-0.5, 0.0, -0.85), (0.0, -1.0, 0.0), (0.5, -0.7, -0.4), 1.1, (-6.0, 0.0)),
                 Hand("hips", (182.0, -0.21, 0.022), (-0.5, 0.0, -0.85), (0.0, 1.0, 0.0), (0.5, -0.7, -0.4), 1.2, (-6.0, 0.0)),
                 0.7, {"happy": 1.7, "listening": 1.5, "angry": 0.4, "tired": 0.5, "speaking": 0.5}, (4.0, 9.0), lean=0.6, joined=True),
    "chin": Hold(Hand("head", (0.028, 0.092, -0.052), (-0.5, -0.1, 0.85), (-0.4, -0.75, 0.3), (0.4, 0.7, -1.0), 1.9),
                 Hand("chest", (-28.0, 0.42, 0.012), (-0.95, 0.25, 0.1), (0.0, -1.0, 0.1), (1.0, 0.0, -0.8), 0.9),
                 0.25, {"thinking": 20.0, "sassy": 1.5, "listening": 2.0, "excited": 0.2, "speaking": 0.2}, (4.0, 12.0),
                 lean=-1.0, tilt=3.0, joined=True),
    "chest": Hold(Hand("chest", (-4.0, 0.78, 0.004), (-0.8, 0.1, 0.45), (0.0, -1.0, 0.0), (0.8, 0.1, -0.9), 0.5),
                  replace(DOWN, at=(48.0, 0.95, -0.02)), 0.15, {"surprised": 60.0, "happy": 2.0, "sad": 3.0, "excited": 2.0},
                  (1.8, 4.5)),
    "glad": Hold(Hand("chest", (0.0, 0.64, 0.015), (-0.8, 0.1, 0.55), (0.0, -1.0, 0.0), (0.7, 0.0, -1.0), 1.2),
                 Hand("chest", (0.0, 0.66, 0.045), (-0.7, 0.05, 0.7), (0.0, -1.0, 0.0), (0.7, 0.0, -1.0), 1.4),
                 0.02, {"happy": 150.0, "excited": 500.0}, (2.0, 5.0), joined=True),
    "fists": Hold(Hand("chest", (24.0, 0.66, 0.07), (-0.15, 0.1, 1.0), (-0.75, -0.65, 0.0), (0.6, -0.3, -1.0), 2.2),
                  Hand("chest", (26.0, 0.60, 0.08), (-0.1, 0.15, 1.0), (-0.7, -0.7, 0.0), (0.6, -0.3, -1.0), 2.2),
                  0.02, {"excited": 500.0, "surprised": 80.0}, (1.8, 4.0)),
    "cheeks": Hold(Hand("head", (0.062, 0.05, -0.045), (-0.1, -0.05, 1.0), (-0.8, -0.6, 0.0), (0.5, 0.5, -1.0), 0.6),
                   Hand("head", (0.062, 0.05, -0.050), (-0.1, -0.05, 1.0), (-0.8, -0.6, 0.0), (0.5, 0.5, -1.0), 0.6),
                   0.01, {"excited": 300.0, "happy": 60.0}, (1.8, 4.0)),
    "hair": Hold(Hand("head", (0.105, 0.03, 0.03), (-0.45, -0.35, 0.85), (-0.9, -0.1, -0.4), (0.8, 0.5, -0.6), 0.7),
                 replace(DOWN, at=(48.0, 0.95, -0.02)), 0.35, {"sassy": 1.6, "thinking": 1.4, "angry": 0.2}, (1.0, 2.2), tilt=4.0),
}
# What a speaking hand does: opens to her side, says it before her waist, weighs it higher up, lays it down. Her forearm is
# seen in all of them, never only her palm.
SAYS = (Hand("chest", (58.0, 0.16, 0.13), (0.75, 0.55, 0.1), (-0.1, 0.35, 0.9), (0.2, -1.0, -0.5), 0.45),
        Hand("chest", (4.0, 0.24, 0.10), (-0.8, 0.5, 0.15), (-0.1, -0.5, 0.85), (0.6, -0.8, -0.6), 0.5),
        Hand("chest", (26.0, 0.50, 0.10), (-0.45, 0.25, 0.85), (-0.55, -0.75, 0.1), (0.5, -0.6, -1.0), 0.75),
        Hand("chest", (22.0, 0.14, 0.11), (-0.55, 0.6, -0.2), (-0.1, -0.1, -1.0), (0.6, -0.9, -0.4), 0.5))

# What a feeling at its full strength, or what she is doing, makes of her posture (degrees; tempo and the four after it
# are shares of her own).
KEYS = ("spine", "chest", "nod", "tilt", "raise", "round", "tempo", "breath", "deep", "shifts", "looks", "sway", "bounce")
POSTURE = {  # her spine and chest bend forward, head bows, tilts, shoulders rise, come forward; pace of her hands and steps,
    # breaths, their depth, how often her weight goes over, how far her head goes about; she sways from side to side, bounces
    "happy": (-1.0, -4.0, -3.0, 6.0, 1.5, -4.0, 1.15, 1.08, 1.1, 1.25, 1.2, 2.6, 1.0),
    "excited": (-1.5, -5.0, -4.5, 5.0, 4.0, -5.0, 1.4, 1.35, 1.25, 1.9, 1.5, 2.2, 3.5),
    "sassy": (-2.0, -3.0, -2.5, 8.0, 0.0, -4.0, 0.95, 0.95, 1.1, 1.0, 1.0, 1.4, 0.0),
    "sad": (3.5, 7.0, 16.0, 4.0, -2.5, 9.0, 0.65, 0.85, 1.2, 0.6, 0.6, 0.5, 0.0),
    "angry": (1.0, -2.5, 6.0, 0.0, 3.0, -2.0, 1.25, 1.35, 1.35, 0.6, 0.5, 0.0, 0.0),
    "surprised": (-3.0, -6.0, -5.0, 1.0, 9.0, -3.0, 1.4, 1.4, 1.3, 0.7, 0.5, 0.0, 0.0),
    "thinking": (0.5, 1.0, 2.0, 5.0, 0.0, 0.0, 0.85, 0.95, 1.0, 0.8, 1.6, 0.8, 0.0),
    "tired": (3.5, 7.0, 13.0, 4.0, -3.0, 7.0, 0.6, 0.78, 1.5, 0.8, 0.6, 1.2, 0.0)}
DOING = {"listening": (1.5, 0.5, -0.5, 2.5, 0.0, 0.0, 1.0, 1.0, 1.0, 0.8, 0.45),
         "thinking": (0.0, 0.5, -1.0, 2.5, 0.0, 0.0, 0.9, 1.0, 1.0, 0.9, 1.4),
         "speaking": (0.5, -1.0, -0.5, 0.0, 0.0, -1.0, 1.05, 1.1, 1.0, 1.2, 1.2)}
PLAIN = np.array([0.0] * 6 + [1.0] * 5 + [0.0] * 2)
LOW = 0.6  # a feeling told weakly is still seen: its strength to this power
COMES = 2.2  # 1/s: how fast her posture follows (nine tenths in 1.8 s)
SWAYS, BOUNCES = 0.42, 2.3  # 1/s
STARTLED = 1.5  # s: a start lets go of her again


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(math.sqrt(float(v @ v)), 1e-9)


def _facing(fingers, palm) -> np.ndarray:
    """A right hand's rotation from rest (fingers to her right, palm down) with its fingers and its palm so."""
    f = _unit(fingers)
    n = _unit(np.asarray(palm, float) - f * float(f @ np.asarray(palm, float)))
    return np.stack([f, np.cross(f, n), -n], axis=1)


FLIP = np.diag([-1.0, 1.0, 1.0])


class Carriage:
    """step() takes each frame of her body and gives it back as she holds herself. `way` is what standing.Life asks: her
    pace of breath, weight and looks."""

    def __init__(self, rig: Rig, bones: tuple[str, ...], fingers: tuple[str, ...], seed: int, way: Way):
        self.rng, self.way = np.random.default_rng([seed, 11]), way
        ix, live = {n: k for k, n in enumerate(bones)}, rig.subset(bones)
        self.ix, off, rest = ix, live.offsets.astype(float), live.rest_world.astype(float)
        self.spine = [ix[n] for n in ("hips", "spine", "chest", "neck", "head")]
        self.reach = [off[k] for k in self.spine]
        self.rows = [tuple(ix[s + b] for b in ("Shoulder", "UpperArm", "LowerArm", "Hand")) for s, _ in SIDES]
        self.arm = [tuple(off[k] for k in rows) for rows in self.rows]
        self.long = float(np.linalg.norm(self.arm[0][2])), float(np.linalg.norm(self.arm[0][3]))
        self.palm = [np.append((rig.offsets[rig.index(s + "MiddleProximal")].astype(float) if s + "MiddleProximal" in rig.names
                                else 0.25 * self.arm[k][3])[:2], -SKIN) for k, (s, _) in enumerate(SIDES)]
        self.finger = [np.array([n.startswith(s) for n in fingers], bool) for s, _ in SIDES]
        self.rest, self.high = {n: rest[ix[n]] for n in ("hips", "chest", "head")}, float(rest[self.rows[1][1], 2])
        self.girth = max(rig.arm_radius, 0.02)
        self.pace = 1.0  # of her steps
        self._outline(rig, float(rest[self.rows[1][1], 0]))
        apart = 0.02 * np.abs(np.subtract.outer(np.arange(len(self.table)), np.arange(len(self.table))))
        self.wide = np.max(self.table - apart[:, :, None], axis=1)  # for a hand on its way: without the steps of her skirt's edge
        self.label, self.strength, self.state = "neutral", 0.0, "idle"
        self.felt, self.own = -1e9, np.ones(6)  # when this feeling came, and this showing's own share of each part of it
        self.bear, self.bear_v = PLAIN.copy(), np.zeros(len(PLAIN))
        self.tilt, self.swung = 0.0, 0.0
        self.time, self.nod = 0.0, (1e9, 1.0, 0.0)  # nod: when, how long, how deep (radians)
        self.phase = self.rng.uniform(0.0, 2.0 * math.pi, 3)
        self.drift = self.rng.uniform(5.0, 17.0, 8), self.rng.uniform(0.0, 2.0 * math.pi, 8)
        self.begin()

    def begin(self) -> None:
        """Her arms are the motion's own, and nothing is planned."""
        # Of each arm, what it went over to: Hand, how its hand was turned, how far round her it was and its elbow round it a
        # frame ago, when, how long that takes, this time's own differences; before the last those still on their way.
        self.stack = [[[None, None, None, 0.0, 1.0, None]] for _ in SIDES]
        self.name, self.side, self.stood, self.called = None, 1, False, (False, False)
        self.sides, self.says = {}, 0  # on which side each hold was last; what her hand said last (SAYS)
        self.until, self.next, self.settle = math.inf, math.inf, math.inf  # end of this hold, of a rest while speaking, of a pause
        self.beats, self.back = 0, None
        self.was = None  # of each arm, elbow and wrist a frame ago, as her hips see them

    # --- her outline ------------------------------------------------------------------------------------------

    @property
    def hidden(self) -> tuple[bool, bool]:
        """Whether each hand is behind her back."""
        return (False, False) if self.was is None else tuple(bool(sgn * wrist[0] < 0.12 and wrist[1] < 0.0)
                                                             for (_, sgn), (_, wrist) in zip(SIDES, self.was))

    def _outline(self, rig: Rig, wide: float) -> None:
        """How far her trunk, clothed, reaches from its own axis, by height (every 2 cm) and direction (every 15 degrees
        from her front to her right). A rig without a mesh gets a plain oval."""
        hips, way = self.rest["hips"], np.arange(24) * math.pi / 12.0
        self.low, rows = float(hips[2]) - 0.36, int((self.high - hips[2] + 0.36) / 0.02) + 1
        self.table = np.repeat((1.0 / np.hypot(np.sin(way) / (1.05 * wide), np.cos(way) / (0.85 * wide)))[None], rows, 0)
        skin = getattr(rig, "trunk_skin", None)
        self.axis = float(hips[1]) if skin is None else 0.5 * float(np.sum(np.percentile(skin[:, 1], (2, 98))))
        if skin is None:
            return
        x, y = skin[:, 0], skin[:, 1] - self.axis
        level, turn, far = np.rint((skin[:, 2] - self.low) / 0.02), np.rint(np.arctan2(x, y) / (math.pi / 12.0)) % 24, np.hypot(x, y)
        for i in range(rows):
            near = np.abs(level - i) <= 1
            most = np.array([np.max(far[near & (turn == k)], initial=0.0) for k in range(24)])
            if (most > 0.0).sum() > 3:
                has = np.flatnonzero(most)
                self.table[i] = np.interp(np.arange(24), np.concatenate([has - 24, has, has + 24]), np.tile(most[has], 3))

    def _far(self, turn: float, z: float, table: np.ndarray | None = None) -> float:
        """Her outline toward `turn` (radians from her front to her right) at the height z."""
        i, k = min(max((z - self.low) / 0.02, 0.0), len(self.table) - 1.001), (turn / (math.pi / 12.0)) % 24.0
        a, b, u, w = int(i), int(k), i - int(i), k - int(k)
        t = self.table if table is None else table
        return float((1 - u) * ((1 - w) * t[a, b % 24] + w * t[a, (b + 1) % 24]) + u * ((1 - w) * t[a + 1, b % 24] + w * t[a + 1, (b + 1) % 24]))

    # --- what she feels and does ------------------------------------------------------------------------------

    def feel(self, label: str, strength: float, state: str) -> None:
        if label != self.label:
            self.felt, self.own = self.time, self.rng.uniform(0.7, 1.25, 6)
            self.own[3] *= self.rng.choice((-1.0, 1.0))  # her head tilts to either side
            if label != "neutral" and self.rng.random() < (1.0 if label == "surprised" else 0.85):
                self.until = min(self.until, self.time + self.rng.uniform(*(START if label == "surprised" else REACT)))
        if state != self.state:
            self.nod = self.time + self.rng.uniform(1.0, NODS[1]) if state == "listening" else 1e9, 1.0, 0.0
            if state == "speaking":
                self.next = self.time + self.rng.uniform(*REACT)
            elif state == "thinking":
                self.until = min(self.until, self.time + self.rng.uniform(*REACT))
        self.label, self.strength, self.state = label, float(strength), state

    def _bearing(self, dt: float) -> np.ndarray:
        """Her posture now (KEYS), eased."""
        goal = PLAIN.copy()
        if self.label in POSTURE:
            much = min(max(self.strength, 0.0), 1.0) ** LOW
            if self.label == "surprised":
                much *= 0.35 + 0.65 * math.exp(-max(self.time - self.felt - 0.5, 0.0) / STARTLED)
            goal += much * (np.array(POSTURE[self.label]) - PLAIN) * np.append(self.own, np.ones(7))
        if self.state in DOING:
            goal[:6] += DOING[self.state][:6]
            goal[6:11] *= DOING[self.state][6:]
        self.bear, self.bear_v = spring(self.bear, self.bear_v, goal, 3.0 * COMES if self.label == "surprised" else COMES, dt)
        b, w = self.bear, self.way
        self.pace = float(b[6]) ** 0.35
        w.breath, w.deep, w.shifts, w.looks = (float(v) for v in b[7:11])
        return b

    # --- choosing ---------------------------------------------------------------------------------------------

    def _take(self, hand: Hand | None, k: int, over: float, wait: float = 0.0, own=None) -> None:
        """Arm k goes over to a place. From behind her to before her, or back there, it goes by her side: straight there it
        would pass close by her shoulder, or her elbow swing out wide."""
        if hand is not None and hand.on != "down":
            was, last = self.was[k][1], self.stack[k][-1][0] or DOWN  # where that hand is, and where it was going
            ahead = was[1] > -0.05
            if last.on != "down" and hand.behind != last.behind or not hand.behind and not ahead or \
                    hand.behind and ahead and (was[2] > 0.15 or SIDES[k][1] * was[0] < 0.12):
                self._take(DOWN, k, 0.8, 0.0, np.zeros(8))
                wait = max(wait, 0.35)
        self.stack[k].append([hand, None, None, self.time + wait, over, own])

    def take(self, name: str, side: int, over: float | None = None) -> None:
        """She takes up a hold, `side` (0 left, 1 right) its main hand, a little otherwise each time."""
        hold, rng = HOLDS[name], self.rng
        self.name, self.side, self.sides[name], self.settle = name, side, side, self.time + rng.uniform(*SETTLES)
        self.way.side = hold.lean * (1.0 if side else -1.0)
        both = rng.normal(0.0, 1.0, 8)
        first, held = rng.uniform(0.08, 0.4), self.was[1 - side][1]
        late = self._over(hold.other, 1 - side)
        across = hold.main.on == "other" and SIDES[1 - side][1] * held[0] < 0.12 and held[1] < 0.0
        # an arm on the far side of her comes round first: a hand that ran after it would go round her the wrong way
        for k, hand, wait in ((side, hold.main, first + 0.7 * late if across else 0.0), (1 - side, hold.other, first)):
            own = both if hold.joined else rng.normal(0.0, 1.0, 8)  # hands that touch differ together
            self._take(hand, k, over or (late if k != side else self._over(hand, k)), 0.0 if over else wait, own.clip(-1.8, 1.8))

    def _way(self, hand: Hand, k: int) -> float:
        """How far arm k's hand is from there (m)."""
        return float(np.linalg.norm(self.was[k][1] - self._place(hand, k, np.zeros(8))[0]))

    def _over(self, hand: Hand, k: int) -> float:
        return (self.rng.uniform(*OVER) + BY_WAY * self._way(hand, k)) / min(max(self.bear[6], 0.6), 1.5) ** 0.7

    def _choose(self) -> None:
        names = [n for n in HOLDS if n != self.name]
        much = min(max(self.strength, 0.0), 1.0) ** LOW
        odds = np.array([HOLDS[n].often * HOLDS[n].likes.get(self.label, 1.0) ** much * HOLDS[n].likes.get(self.state, 1.0) for n in names])
        name = names[int(self.rng.choice(len(names), p=odds / odds.sum()))]
        hold = HOLDS[name]
        last = self.sides.get(name, int(self.rng.integers(2)))
        self.take(name, last if self.rng.random() < AGAIN else 1 - last)
        self.until = self.time + 1.0 + self.rng.uniform(*hold.stays) * self.rng.uniform(0.7, 1.4) / min(max(self.bear[6], 0.6), 1.5)
        self.next = max(self.next, self.time + 1.2)  # her hands are on their way: what they say waits till they are there

    def _plan(self, going: bool, called: tuple[bool, bool]) -> None:
        """What her hands do next. `called`: an act has that arm."""
        t, rng = self.time, self.rng
        if going or called != self.called or not self.stood:
            hold = HOLDS.get(self.name)
            if going:
                if self.stood:
                    for k in (0, 1):
                        self._take(None, k, self._way(DOWN, k) * 0.5 + LET_GO)
                self.stood, self.name, self.way.side = False, None, 0.0
            else:
                for k in (0, 1):  # the arm that is called, and one that held on to it
                    if not self.stood or called[k] or any(called) and (hold is None or hold.joined or self.beats):
                        self._take(DOWN, k, LET_GO + 0.5 * self._way(DOWN, k) if any(called) else rng.uniform(*OVER), 0.0, rng.normal(0.0, 1.0, 8).clip(-1.8, 1.8))
                        self.name = None if any(called) and (hold is None or hold.joined) else self.name or "down"
                self.stood = True
            self.called, self.beats, self.back = called, 0, None
            self.until = self.next = self.settle = math.inf
            if not going and not any(called):
                self.until = t + rng.uniform(*ARRIVED)
                self.next = t + rng.uniform(*REACT) if self.state == "speaking" else math.inf
            return
        if not self.stood or any(called):
            return
        if self.beats or self.state == "speaking" and t >= self.next and self.back is None:
            if t < self.next:
                return
            begins = not self.beats
            if begins:  # she begins: with one hand mostly, the one that lies free
                self.beats, self.back = int(rng.integers(1, 5)) + 1, (self.name or "down", self.side)
                joined = HOLDS[self.back[0]].joined
                leads = 1 - self.side if self.name in ("hip", "hair") else int(rng.integers(2))
                self.hands = (leads, 1 - leads) if rng.random() < (0.35 if joined else 0.15) else (leads,)
                if joined and len(self.hands) == 1:  # the one that held on to it goes down
                    self._take(DOWN, 1 - self.hands[0], self._over(DOWN, 1 - self.hands[0]), 0.0, np.zeros(8))
            self.beats -= 1
            if self.beats:
                if begins or len(self.hands) == 1 and rng.random() < 0.3:
                    self.says = int(rng.choice([i for i in range(len(SAYS)) if i != self.says]))
                for k in self.hands:  # one hand leads; the other says less, later and lower
                    leads = k == self.hands[0]
                    if not leads and not begins and rng.random() < 0.6:
                        continue
                    says = SAYS[self.says if leads else 0 if self.says else 3]
                    at = np.array(says.at) + rng.uniform(-1.0, 1.0, 3) * (9.0, 0.08, 0.03) - (0.0, 0.0 if leads else 0.06, 0.0)
                    self._take(replace(says, at=tuple(at)), k, rng.uniform(0.45, 0.7) / min(max(self.bear[6], 0.7), 1.5) ** 0.5
                               + (0.2 if begins else 0.0), 0.0 if leads else rng.uniform(0.12, 0.4), rng.normal(0.0, 1.0, 8).clip(-1.8, 1.8))
                self.next = t + rng.uniform(*BEATS) + 0.1
            else:
                if t >= self.until or HOLDS[self.back[0]].likes.get("speaking", 1.0) < 1.0:  # nor behind her again at once
                    self._choose()
                else:
                    self.take(*self.back)
                self.back, self.next = None, t + 1.0 + rng.exponential(2.8) / self.bear[6]
        elif t >= self.until:
            self._choose()
        elif t >= self.settle and self.name:  # the same hold, shifted a little
            self.take(self.name, self.side, rng.uniform(0.7, 1.3))

    # --- the arms ---------------------------------------------------------------------------------------------

    def _place(self, hand: Hand, k: int, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of arm k in a place: its wrist, its hand's rotation and where its elbow points, as her hips see them (from
        the hips joint)."""
        sgn = SIDES[k][1]
        flip = np.array([sgn, 1.0, 1.0])
        own = own + DRIFT * np.sin(2.0 * math.pi * self.time / self.drift[0] + self.drift[1])
        turned = _facing(np.array(hand.fingers) + 0.07 * own[:3], np.array(hand.palm) + 0.07 * own[3:6])
        pole = np.array(hand.elbow) + [0.1 * own[6], 0.1 * own[7], 0.0]
        turned = turned if sgn > 0.0 else FLIP @ turned @ FLIP
        pole = pole * flip
        a, b, c = hand.at
        if hand.on == "other":
            elbow, wrist = self.was[1 - k]
            on = elbow + (a + 0.08 * own[0]) * (wrist - elbow) + (self.girth + c) * turned[:, 2]
            return on - turned @ self.palm[k], turned, pole
        if hand.on == "head":
            at, r = self.frames["head"]
            on = at + r @ (np.array([a, b, c]) * flip + 0.004 * own[:3])
        else:
            bone = "chest" if hand.on == "chest" else "hips"
            z = self.high - b * (sum(self.long) + abs(float(self.palm[k][0]))) if hand.on == "down" else \
                self.rest["hips"][2] + (b + 0.02 * own[1]) * (self.high - self.rest["hips"][2])
            way = math.radians(a + (7.0 if hand.on == "down" else 3.0) * own[0])
            far = self._far(sgn * way, z) + c
            at, r = self.frames[bone]
            on = at + r @ (np.array([sgn * far * math.sin(way), self.axis + far * math.cos(way), z]) - self.rest[bone])
        turned = r @ turned
        return on - turned @ self.palm[k], turned, r @ pole

    def _round(self, p: np.ndarray, sgn: float, hand: Hand | None) -> np.ndarray:
        """Where a hand is as her hips see it: how far round her (radians, from her front to the arm's side and on past her
        back), how far off her axis, and how high. A hand on her other arm came there before her."""
        x, y = sgn * p[0], p[1] + self.rest["hips"][1] - self.axis
        turn = math.atan2(x, y)
        least = -0.75 * math.pi if hand is None or hand.on != "other" else -1.25 * math.pi
        return np.array([least + (turn - least) % (2.0 * math.pi), math.hypot(x, y), p[2]])

    def _arm(self, k: int, base: tuple, joint: np.ndarray, turned: np.ndarray) -> tuple | None:
        """Where arm k is on its way through its stack: wrist, elbow, its hand against its forearm (which so turns with
        the arm on the way), and (curl, shoulder forward, up, how much of it is still the motion's own). `joint` and
        `turned`: her shoulder. None: all of it is the motion's own."""
        sgn, stack, t = SIDES[k][1], self.stack[k], self.time
        done = [i for i, (*_, when, over, _) in enumerate(stack) if t >= when + over]
        if done:
            del stack[:done[-1]]
        if len(stack) == 1 and stack[0][0] is None:
            return None
        at = None
        for step in stack:
            hand, before, was, when, over, own = step
            u = min(max((t - when) / over, 0.0), 1.0) if at is not None else 1.0
            if u == 0.0:
                continue
            u = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
            wrist, shown, pole = base if hand is None else self._place(hand, k, own)
            top = joint + (turned if hand is None else self._shrug(k, turned, hand.shoulder)) @ self.arm[k][1]
            out, up = self._about(k, wrist - top)
            new = np.array([*self._round(wrist, sgn, hand), math.atan2(float(pole @ up), float(pole @ out)),
                            *((1.0, 0.0, 0.0, 1.0) if hand is None else (hand.curl, *hand.shoulder, 0.0))])
            if was is None:
                was = new[0], new[3] if at is None else at[3]
            for i, turn in zip((0, 3), was):  # neither jumps a whole turn
                new[i] += 2.0 * math.pi * round((turn - new[i]) / (2.0 * math.pi))
            step[2] = new[0], new[3]
            q = quats_from_matrices((self._bent(k, top, wrist, pole, float(hand is None))[1].T @ shown)[None])[0]
            before = before if before is not None else q if at is None else rot
            step[1] = q = -q if q @ before < 0.0 else q  # the way round it set out on, to the end
            if at is None:
                at, rot = new, q
                continue
            far = min(abs(new[0] - at[0]) / 0.6 + abs(new[2] - at[2]) / 0.3, 1.0)  # a small move needs no way round
            at = at + u * (new - at)
            z = at[2] + self.rest["hips"][2]
            bump = far * min(6.0 * u * (1.0 - u), 1.0) * min((self.high + 0.03 - z) / 0.06, 1.0)
            if bump > 0.0:  # round her, not through her
                short = (self._far(sgn * at[0], z, self.wide) + CLEAR - at[1]) / 0.02
                at[1] += bump * 0.02 * (math.log1p(math.exp(short)) if short < 30.0 else short)
            angle = math.acos(min(max(float(q @ rot), -1.0), 1.0))
            rot = rot if angle < 1e-6 else (math.sin((1.0 - u) * angle) * rot + math.sin(u * angle) * q) / max(math.sin(angle), 1e-6)
        wrist = np.array([sgn * at[1] * math.sin(at[0]), at[1] * math.cos(at[0]) + self.axis - self.rest["hips"][1], at[2]])
        out, up = self._about(k, wrist - joint - self._shrug(k, turned, at[5:7]) @ self.arm[k][1])
        return wrist, math.cos(at[3]) * out + math.sin(at[3]) * up, matrices(rot[None])[0], at[4:]

    @staticmethod
    def _about(k: int, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Across an arm that reaches along d: toward its own side, down and back, where elbows are, and at right angles to
        that. An elbow goes round its arm by the angle between, so it neither swings about as the hand passes before
        her nor goes through her."""
        sgn, d = SIDES[k][1], _unit(d)
        v = np.array([0.8 * sgn, -0.4, -0.45])
        out = _unit(v - d * float(v @ d))
        return out, sgn * np.cross(d, out)

    @staticmethod
    def _shrug(k: int, turned: np.ndarray, by) -> np.ndarray:
        """Her shoulder brought forward and up by so many degrees."""
        sgn = SIDES[k][1]
        return turned @ rot_z(sgn * math.radians(by[0])) @ rot_y(-sgn * math.radians(by[1]))

    def _bent(self, k: int, shoulder: np.ndarray, wrist: np.ndarray, pole: np.ndarray, still: float = 0.0) -> tuple:
        """Upper arm and forearm from the shoulder to a wrist, the elbow toward `pole`: (upper, fore, elbow, wrist). As
        far as the arm is `still` the motion's own it may be straighter than a hold's."""
        (upper, lower), sgn = self.long, SIDES[k][1]
        d = wrist - shoulder
        far = float(np.linalg.norm(d))
        most, soft = (STRETCH + still * (0.9999 - STRETCH)) * (upper + lower), 0.01 * (1.0 - still) + 1e-6
        d, far = d / far, most - soft * math.log1p(math.exp(min((most - far) / soft, 30.0))) if far > most - 30.0 * soft else far
        far = max(far, 0.35 * upper)
        side = _unit(pole - d * float(pole @ d))
        along = (upper * upper - lower * lower + far * far) / (2.0 * far)
        elbow = shoulder + along * d + math.sqrt(max(upper * upper - along * along, 0.0)) * side
        wrist, axle = shoulder + far * d, np.cross(d, -side) * sgn
        parts = []
        for a in (_unit(elbow - shoulder), _unit(wrist - elbow)):  # from rest: along her side's x, bending about the upright
            parts.append(np.stack([sgn * a, sgn * np.cross(axle, a), axle], axis=1))
        return parts[0], parts[1], elbow, wrist

    @staticmethod
    def _rolled(hand: np.ndarray) -> np.ndarray:
        """The share a forearm takes of the roll of the hand turned so against it."""
        q = quats_from_matrices(hand[None])[0]
        roll = wrap(2.0 * math.atan2(q[0], q[3]))
        return rot_x(math.copysign(min(ROLLS * abs(roll), math.pi - abs(roll)), roll))

    # --- the tick ---------------------------------------------------------------------------------------------

    def step(self, dt: float, quats: np.ndarray, fingers: np.ndarray, going: bool, called: tuple[bool, bool] = (False, False)) -> None:
        """Changes her body's local rotations (the hips row world) and her fingers' in place."""
        self.time += dt
        b = self._bearing(dt)
        rows = [*self.spine, *(j for arm in self.rows for j in arm)]
        m = dict(zip(rows, matrices(quats[rows])))
        ways = [np.sin(2.0 * math.pi * self.time / p + a) for p, a in zip((13.0, 19.0, 29.0), self.phase)]
        slow = 1.0 + 0.25 * ways[0]  # nothing she feels is held quite still
        hold = HOLDS.get(self.name)
        tilt = b[3] * (1.0 + 0.4 * ways[1]) + (hold.tilt * (1.0 if self.side else -1.0) if hold else 0.0)
        self.tilt += (tilt - self.tilt) * (1.0 - math.exp(-1.5 * dt))
        half = 0.5 * math.radians(1.0)
        _, chain, chest, neck, head = self.spine
        nod = b[2] * slow - 0.6 * (b[0] + b[1])  # her head stays up over a bent back but for what it bows itself
        if self.time >= self.nod[0]:
            u = (self.time - self.nod[0]) / self.nod[1]
            nod += self.nod[2] * math.sin(math.pi * u) ** 2 if u < 1.0 else 0.0
            if u >= 1.0:
                again = self.nod[2] and self.rng.random() < 0.4  # and now and then two in a row
                self.nod = self.time + (0.05 if again else self.rng.uniform(*NODS)), self.rng.uniform(0.45, 0.8), self.rng.uniform(3.0, 8.0)
        self.swung += 2.0 * math.pi * dt * b[6]
        sway = b[11] * (1.0 + 0.5 * ways[2]) * math.sin(SWAYS * self.swung)
        bounce = b[12] * max(math.sin(1.7 * self.time + self.phase[0]), 0.0) * math.sin(BOUNCES * self.swung)  # by fits and starts
        m[chain], m[chest] = m[chain] @ rot_x(-math.radians(b[0] * slow)), \
            m[chest] @ rot_y(math.radians(sway)) @ rot_x(-math.radians(b[1] * slow - 0.6 * bounce))
        look = rot_y(half * (self.tilt - 0.6 * sway)) @ rot_x(-half * (nod + bounce))
        m[neck], m[head] = m[neck] @ look, m[head] @ look
        for k, (_, sgn) in enumerate(SIDES):
            r = rot_z(sgn * math.radians(b[5])) @ rot_y(-sgn * math.radians(b[4] + bounce))
            shoulder, up = self.rows[k][:2]
            m[shoulder], m[up] = m[shoulder] @ r, r.T @ m[up]

        if any(len(s) > 1 or s[0][0] is not None for s in self.stack) or not going:
            self._arms(m, going, called, fingers)
        quats[rows[1:]] = quats_from_matrices(np.stack([m[k] for k in rows[1:]]))

    def _arms(self, m: dict, going: bool, called: tuple[bool, bool], fingers: np.ndarray) -> None:
        at, r = np.zeros(3), np.eye(3)  # as her hips see it
        self.frames = {"hips": (at, r)}
        for k, off, name in zip(self.spine[1:], self.reach[1:], ("spine", "chest", "neck", "head")):
            at, r = at + r @ off, r @ m[k]
            self.frames[name] = at, r
        at, r = self.frames["chest"]
        bases = []
        for (shoulder, up, lo, hand), offs in zip(self.rows, self.arm):
            joint, turned = at + r @ offs[0], r @ m[shoulder]
            top, upper = joint + turned @ offs[1], turned @ m[up]
            elbow, fore = top + upper @ offs[2], upper @ m[lo]
            wrist = elbow + fore @ offs[3]
            bases.append((joint, turned, top, upper, fore, elbow, wrist, fore @ m[hand]))
        if self.was is None:
            self.was = [(base[5], base[6]) for base in bases]
        self._plan(going, called)
        now = []
        for k, (joint, turned, top, upper, fore, elbow, wrist, hand) in enumerate(bases):
            pole = elbow - top - (wrist - top) * float((elbow - top) @ (wrist - top)) / float((wrist - top) @ (wrist - top))
            held = self._arm(k, (wrist, hand, pole), joint, turned)
            if held is None:
                now.append((elbow, wrist))
                continue
            to, points, shown, (curl, ahead, rise, still) = held
            shoulder, up, lo, wrist_row = self.rows[k]
            turned = self._shrug(k, turned, (ahead, rise))
            m[shoulder] = r.T @ turned
            a, b, elbow_to, wrist_to = self._bent(k, joint + turned @ self.arm[k][1], to, points, still)
            shown, b = b @ shown, b @ self._rolled(shown)
            if still > 1e-6:  # the motion's own twist of either part, as far as the arm is still the motion's
                c, d = self._bent(k, top, wrist, pole, 1.0)[:2]
                d = d @ self._rolled(d.T @ hand)
                a, b = (x @ rot_x(still * math.atan2(own[2, 1], own[1, 1])) for x, own in ((a, c.T @ upper), (b, d.T @ fore)))
            m[up], m[lo], m[wrist_row] = turned.T @ a, a.T @ b, b.T @ shown
            now.append((elbow_to, wrist_to))
            rows = self.finger[k]
            if rows.any():
                q = fingers[rows] * np.where(fingers[rows, 3:] < 0.0, -1.0, 1.0)
                angle = np.arccos(np.clip(q[:, 3:], -1.0, 1.0))
                scale = np.sin(curl * angle) / np.maximum(np.sin(angle), 1e-9)
                fingers[rows] = np.concatenate([q[:, :3] * scale, np.cos(curl * angle)], axis=1)
        self.was = now
