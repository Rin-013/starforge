// SPDX-License-Identifier: Apache-2.0
// Her mouth while she talks: the weights voice.py made from the sound, each shown at the moment its sound is heard.
import * as THREE from 'three';

const SHAPES = ['aa', 'ih', 'ou', 'ee', 'oh'];  // the order in a row (voice.py)
const SHUT = 45;  // per second: how fast the lips meet where the sound ends or is cut off
const HOLE = 0.03;  // s: a hole this short between two messages is not a pause, the last row stays
const PAUSE = 0.25;  // s of shut lips after which an open smile comes back
const NOD = 0.07;  // rad: how far her head goes down with a stressed syllable
const { damp, clamp, lerp } = THREE.MathUtils;

// How much of each mouth shape an expression holds: the weights of the five whose points come nearest to its own. The
// rest of it, eyes and cheeks and the corners of a smile, is what they cannot say.
function held(manager) {
  const moves = (e) => {  // [the points of a part of the face, how far each number of them goes]
    const parts = new Map();
    for (const { primitives, index, weight } of e?.binds ?? []) for (const { geometry } of primitives ?? []) {
      const to = geometry.morphAttributes.position?.[index]?.array;
      if (to) parts.set(geometry, [...parts.get(geometry) ?? [], [to, weight]]);
    }
    return parts;
  };
  const shapes = SHAPES.map((name) => moves(manager.getExpression(name)));
  const along = (a, b) => {
    let sum = 0;
    for (const [geometry, ours] of a) for (const [to, w] of ours) for (const [from, v] of b.get(geometry) ?? []) {
      for (let i = 0; i < to.length; i++) sum += to[i] * from[i] * w * v;
    }
    return sum;
  };
  const between = shapes.map((a) => shapes.map((b) => along(a, b)));
  return (e) => {
    const mine = moves(e), goal = shapes.map((a) => along(a, mine)), w = [0, 0, 0, 0, 0];
    for (let turn = 0; turn < 60; turn++) SHAPES.forEach((_, j) => {  // nearest weights, none under nothing
      const rest = goal[j] - between[j].reduce((sum, b, k) => sum + (k === j ? 0 : b * w[k]), 0);
      w[j] = between[j][j] ? Math.max(0, rest / between[j][j]) : 0;
    });
    return w;
  };
}

// Reads the shapes' points, so it is opened before they are let go of (still.js, dropCopies).
export function openMouth(vrm, wake) {
  const manager = vrm.expressionManager;
  if (!manager?.getExpression('aa')) return null;
  // Smile and speech share the lips: while she talks, what an expression holds of the mouth shapes is taken off them again, so
  // an open smile keeps its eyes, cheeks and corners and her lips can still meet. That is all an expression that wants no
  // speech over it (overrideMouth) needs too.
  const holds = held(manager), worn = [];
  for (const e of manager.expressions) {
    if (SHAPES.includes(e.expressionName)) continue;
    e.overrideMouth = 'none';
    const share = holds(e);
    if (Math.max(...share) > 0.05) worn.push([e, share]);
  }
  const shapes = SHAPES.map((name) => manager.getExpression(name)), weights = [0, 0, 0, 0, 0];
  let tracks = [], talk = 0, shut = PAUSE, stress = 0, usual = 0;
  const down = new THREE.Quaternion(), side = new THREE.Vector3(1, 0, 0);
  return {
    worn,
    hear({ at, every, shapes }) {
      if (shapes.length) tracks.push({ at, every, shapes });
      else tracks = [];
      wake();
    },
    update(dt) {  // after everything else that moves her face
      const now = Date.now() / 1000;
      tracks = tracks.filter((t) => t.at + t.every * t.shapes.length + HOLE > now);
      if (!tracks.length && !talk && usual < 0.002) return;
      wake();
      const track = tracks.findLast((t) => t.at <= now), k = track && (now - track.at) / track.every, i = Math.floor(k);
      const row = track && (track.shapes[i] ?? track.shapes.at(-1)), next = track?.shapes[i + 1] ?? row;
      SHAPES.forEach((_, j) => { weights[j] = row ? lerp(row[j], next[j], k - i) : damp(weights[j], 0, SHUT, dt); });
      const open = weights.reduce((sum, w) => sum + w, 0);
      shut = open > 0.05 ? 0 : shut + dt;
      talk = damp(talk, shut < PAUSE ? 1 : 0, shut < PAUSE ? 30 : 5, dt);
      if (talk < 0.002) talk = 0;
      stress = damp(stress, open, 9, dt);
      usual = damp(usual, open, 1.5, dt);
      shapes.forEach((shape, j) => {
        if (!shape) return;
        const has = worn.reduce((sum, [e, share]) => sum + e.weight * share[j], 0);
        // not setValue: what is taken off lies under nothing. Both together never open her mouth further than one does.
        shape.weight = talk ? Math.min(weights[j] - talk * has, Math.max(1 - has, 0)) : 0;
      });
    },
    nod(head, sign) {  // on her pose of this frame: her head goes with what she stresses
      if (head) head.quaternion.multiply(down.setFromAxisAngle(side, sign * NOD * clamp(stress - usual, -0.5, 0.5)));
    },
  };
}
