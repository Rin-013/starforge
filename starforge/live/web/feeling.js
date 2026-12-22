// SPDX-License-Identifier: Apache-2.0
// What she feels, in her face: how much of each feeling shows now, how her eyes and lids go with it, and a plain mix of
// the expressions every VRM has. The server says the feeling and its strength (mood.py); a plug-in may draw it finer:
// its face() is handed what openFeeling returns.
import * as THREE from 'three';
import { makeRng } from './paint.js';
import { held, SHAPES } from './mouth.js';

const { damp, clamp, lerp, DEG2RAD: RAD } = THREE.MathUtils;
// For each feeling: how fast it goes once another has come (per second), how far her lids hang, how much more often she
// blinks and how much slower; her eyes: how much they wander, how long she looks away and how long she looks back first
// (s, from .. to), and where away is: to either side and up, from .. to, 1 being as far as her eyes turn.
const WAYS = {
  neutral: { goes: 2 },
  happy: { goes: 1.3, lids: 0.02, often: 1.1, away: [0.5, 1.2], back: [4, 10], side: [0.2, 0.6], up: [-0.3, 0.2] },
  excited: { goes: 1.6, often: 1.5, slow: 0.85, wander: 1.8, away: [0.25, 0.7], back: [1, 3], side: [0.2, 0.6], up: [-0.1, 0.3] },
  sassy: { goes: 2, lids: 0.3, often: 0.8, slow: 1.3, wander: 0.7, away: [0.5, 1.4], back: [1.6, 4.5], side: [0.6, 1], up: [-0.1, 0.2] },
  sad: { goes: 0.9, lids: 0.36, often: 0.8, slow: 1.5, wander: 0.6, away: [1.8, 5], back: [0.8, 2.4], side: [0, 0.6], up: [-1, -0.7] },
  angry: { goes: 1.1, lids: 0.16, often: 0.45, wander: 0.25, away: [0.4, 0.9], back: [5, 12], side: [0.5, 0.9], up: [-0.3, 0.1] },
  surprised: { goes: 3, often: 0.8, wander: 1.3, away: [0.2, 0.5], back: [1.6, 3], side: [0.2, 0.5], up: [-0.2, 0.2] },
  thinking: { goes: 2.5, lids: 0.08, often: 0.9, wander: 1.2, away: [1.2, 3.4], back: [0.6, 1.6], side: [0.6, 1], up: [0.4, 1] },
  tired: { goes: 1.2, lids: 0.5, often: 0.9, slow: 2.2, wander: 0.4, away: [1.5, 4], back: [1.5, 4], side: [0, 0.4], up: [-0.8, -0.3] },
};
// What she does shows in her eyes too, when no feeling has them: speaking, people look away now and then to find a word.
const DOES = { speaking: { ...WAYS.neutral, away: [0.4, 1.2], back: [2, 6], side: [0.3, 0.8], up: [-0.4, 0.4] }, thinking: WAYS.thinking };
const SHOWS = 0.12;  // a feeling weaker than this leaves her eyes alone
// The plain mix. Models differ in what they made of an expression, so none is ever worn whole.
const PLAIN = {
  happy: { relaxed: 0.65, happy: 0.25, ee: 0.3 }, excited: { happy: 0.6, relaxed: 0.2, surprised: 0.15, aa: 0.3 }, sassy: { relaxed: 0.45, angry: 0.25 },
  sad: { sad: 0.85 }, angry: { angry: 0.85 }, surprised: { surprised: 0.8, oh: 0.25 }, thinking: { sad: 0.15, angry: 0.12, ou: 0.12 },
  tired: { sad: 0.25, relaxed: 0.12 },
};
const GLOOM = ['sad', 'angry', 'surprised', 'tired'];  // no smile comes by itself over these

export function openFeeling(vrm, wake) {
  const manager = vrm.expressionManager, rand = makeRng((Math.random() * 2 ** 31) | 0);  // no two visits alike
  const between = ([a, b]) => lerp(a, b, rand());
  const lid = manager?.getExpression('blink'), closes = manager && held(manager, ['blink']);
  const plain = [...new Set(Object.values(PLAIN).flatMap(Object.keys))].map((name) => manager?.getExpression(name)).filter(Boolean)
    .map((e) => [e, lid ? closes(e)[0] : 0]);
  const holds = new Map((manager?.expressions ?? []).map((e) => [e.expressionName, lid && e !== lid ? closes(e)[0] : 0]));
  const { rangeMapHorizontalInner: aside, rangeMapVerticalUp: high } = vrm.lookAt?.applier ?? {};
  const reach = new THREE.Vector2(aside?.inputMaxValue ?? 30, high?.inputMaxValue ?? 30).clampScalar(0, 85);  // degrees her eyes can follow
  const levels = Object.fromEntries(Object.keys(WAYS).map((label) => [label, 0])), amounts = { ...levels };
  const lives = new Map();
  let told = { label: 'neutral', strength: 0, state: 'idle' }, since = 0, clock = 0;
  let swell = 0, swelling = 0, nextSwell = 3;
  let beat = 0, beating = 0, rested = 0, quiet = 0, loud = false, due = false;
  let sunk = 0.3, caught = 0, taken = 0, settled = 1;
  let way = WAYS.neutral, looks = false, until = 0;
  const turn = new THREE.Vector2(), goal = new THREE.Vector2(), across = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0), ahead = new THREE.Vector3();

  const self = {
    amounts,  // how much of each feeling shows in her face now, 0..1: together at most 1
    side: 1,  // the side a lopsided look leans to: 1 her left, -1 her right. Drawn anew for each feeling
    picked: 0,  // how much of her face an expression chosen in the panel has taken over: it wins (atelier.js)
    talking: 0,  // 1 while she talks
    opened: 0,  // how far her voice opens her mouth now, 0..1
    often: 1, slow: 1, wander: 1,
    get state() { return told.state; },
    get beat() { return beat; },  // 0..1: a syllable she stresses, as brows go with it
    get swell() { return swell; },  // 0..1: now and then a feeling wells up for a moment
    get gloom() { return Math.min(1, GLOOM.reduce((sum, label) => sum + amounts[label], 0)); },
    hear(message) {
      if (!WAYS[message.label]) return;
      if (message.label !== told.label) {
        since = clock;
        if (levels[message.label] < 0.05) self.side = rand() < 0.5 ? 1 : -1;
        for (const [key, life] of lives) if (key.startsWith(message.label)) life.next = 0;
        nextSwell = 0.6 + rand() * 2;
        until = 0;
        due ||= message.label !== 'neutral' && message.label !== 'surprised' && rand() < 0.7;  // people blink as their face changes
      }
      told = message;
      wake();
    },
    // A number that never stands still: it wanders between low and high, to a new place every few seconds.
    life(key, low = 0.7, high = 1.2) {
      let life = lives.get(key);
      if (!life) lives.set(key, life = { now: rand(), goal: rand(), next: 0 });
      return lerp(low, high, life.now);
    },
    // Turns where her eyes go (aim) by what she feels: she looks away and comes back. point: something of the room holds her eyes.
    look(dt, aim, eyesAt, point) {
      const strongest = Object.keys(amounts).reduce((a, b) => (amounts[b] > amounts[a] ? b : a));
      const next = amounts[strongest] > SHOWS ? WAYS[strongest] : DOES[told.state] ?? WAYS.neutral;
      if (next !== way) {
        way = next;
        looks = false;
        until = clock + (way.back ? between(way.back) * rand() : 0);
      }
      if (clock > until && way.away) {
        looks = !looks;
        until = clock + between(looks ? way.away : way.back);
        due ||= looks && rand() < 0.35;
        if (looks) goal.set((rand() < 0.65 ? self.side : -self.side) * between(way.side), (rand() < 0.85 ? 1 : -0.6) * between(way.up));
      }
      const far = (looks ? 1 : 0) * (point ? 0.4 : 1) * (amounts[strongest] > SHOWS ? lerp(0.6, 1, amounts[strongest]) : 0.7);
      turn.x = damp(turn.x, goal.x * far, 22, dt);
      turn.y = damp(turn.y, goal.y * far, 22, dt);
      if (Math.abs(turn.x) + Math.abs(turn.y) < 0.001) return;
      ahead.subVectors(aim, eyesAt);
      across.crossVectors(UP, ahead).normalize();
      aim.copy(eyesAt).add(ahead.applyAxisAngle(across, -turn.y * reach.y * RAD).applyAxisAngle(UP, turn.x * reach.x * RAD));
    },
    // True once when she should blink now: as her face changes, as a surprise lets go, where a phrase ends.
    blinks() {
      const now = due;
      due = false;
      return now;
    },
    update(dt, mouth) {
      clock += dt;
      for (const name of SHAPES) manager?.setValue(name, 0);  // whoever wants one sets it anew for each picture
      // -- how much of each feeling. A strength is told by the server; half of it already shows two thirds of the way
      let all = 0;
      for (const label of Object.keys(levels)) {
        const wanted = label === told.label && label !== 'neutral' ? told.strength : 0;
        levels[label] = damp(levels[label], wanted, wanted > levels[label] ? 14 : WAYS[label].goes * (1 + 4 * told.strength), dt);
        amounts[label] = levels[label] < 0.004 ? 0 : levels[label] ** 0.65 * (1 - self.picked);
        all += amounts[label];
      }
      if (told.label === 'surprised') {  // nobody stays surprised: it settles into wide awake
        const age = clock - since;
        settled = 0.4 + 0.6 * Math.exp(-Math.max(0, age - 0.7) / 1.6);
        if (age > 1.3 && age - dt <= 1.3) due = true;
      }
      amounts.surprised *= settled;
      if (all > 1) for (const label of Object.keys(levels)) amounts[label] /= all;
      for (const life of lives.values()) {
        if ((life.next -= dt) < 0) {
          life.goal = rand();
          life.next = 1.2 + rand() * 4;
        }
        life.now = damp(life.now, life.goal, 1.8, dt);
      }
      if ((nextSwell -= dt) < 0) {
        swelling = swelling ? 0 : 0.5 + 0.5 * rand();
        nextSwell = swelling ? 0.5 + rand() : 2.5 + rand() * 6;
      }
      swell = damp(swell, swelling, swelling ? 5 : 2, dt);
      // -- her voice: a stressed syllable now and then lifts her brows; the end of a phrase is where people blink
      self.talking = mouth?.talking ?? 0;
      self.opened = Math.min(mouth?.opened ?? 0, 1);
      const stress = mouth?.stress ?? 0;
      if (stress > 0.16 && !loud && clock > rested) {
        beating = clamp(2.2 * stress, 0.4, 1) * (0.6 + 0.4 * rand());
        rested = clock + 0.4 + rand() * 1.4;
      } else if (stress < 0.06) beating = 0;
      loud = stress > 0.16;
      beat = damp(beat, beating, beating > beat ? 16 : 5, dt);
      const still = self.talking > 0.5 && (mouth?.quiet ?? 0) > 0.12;
      if (still && !quiet && rand() < 0.4) due = true;
      quiet = still;
      // -- her lids and her blinks. Tired lids sink, and she catches them
      const tired = amounts.tired;
      if (tired) {
        sunk += dt * (0.05 + 0.09 * self.life('sinks', 0, 1)) * tired;
        if (sunk > lerp(0.65, 1, self.life('caught', 0, 1))) {
          sunk = rand() * 0.25;
          caught = 1;
        }
      } else sunk = 0.2;
      caught = damp(caught, 0, 1.6, dt);
      self.caught = caught * tired;
      let hang = 0;
      self.often = self.slow = self.wander = 1;
      for (const [label, amount] of Object.entries(amounts)) {
        const { lids = 0, often = 1, slow = 1, wander = 1 } = WAYS[label];
        hang += amount * lids * self.life(label + 'lids', 0.6, 1.3);
        self.often += amount * (often - 1);
        self.slow += amount * (slow - 1);
        self.wander += amount * (wander - 1);
      }
      if (told.label === 'surprised' && clock - since < 1.3) self.often = 0;
      self.lids = damp(self.lids ?? 0, clamp(hang + tired * 0.42 * sunk ** 2 - 0.1 * beat * hang - 0.22 * Math.min(turn.y, 0), 0, 0.75), 9, dt);
    },
    // Every VRM's own way, where no plug-in draws her face.
    show() {
      taken = 0;
      for (const [e, closing] of plain) {
        let w = 0;
        for (const [label, mix] of Object.entries(PLAIN)) {
          if (mix[e.expressionName]) w += amounts[label] * mix[e.expressionName] * self.life(label + e.expressionName, 0.75, 1.1) * (1 + 0.2 * swell);
        }
        if (e.expressionName === 'surprised') w += 0.12 * beat * (1 - self.picked);
        manager.setValue(e.expressionName, w);
        taken += 0.6 * e.weight * closing;
      }
    },
    // The last word on her lids: they hang as she feels, a blink closes what is still open, and a chosen expression that
    // shuts her eyes itself is not shut twice. Eyes half shut by the plain mix are
    // opened again by most of it.
    close(blink, chosen) {
      if (!lid) return;
      let shut = 0;
      for (const [name, w] of chosen) shut += w * (holds.get(name) ?? 0);
      lid.weight = (self.lids + (1 - self.lids) * blink) * clamp(1 - shut, 0, 1) - taken;
    },
  };
  return self;
}
