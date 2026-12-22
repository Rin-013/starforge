// SPDX-License-Identifier: Apache-2.0
// Her mouth while she talks: the weights voice.py made from the sound, each shown at the moment its sound is heard.
import * as THREE from 'three';

const SHAPES = ['aa', 'ih', 'ou', 'ee', 'oh'];  // the order in a row (voice.py)
const SHUT = 45;  // per second: how fast the lips meet where the sound ends or is cut off
const KEPT = 0.25;
const { damp, clamp, lerp } = THREE.MathUtils;

// How much of the "a" shape an expression already is, from the way both move the face's points: 1 as open, 0 not at all.
function opening(expression, a) {
  const open = new Map(a.binds.map((b) => [b.primitives?.[0]?.geometry, b]));
  let along = 0, whole = 0;
  for (const [geometry, b] of open) {
    const to = geometry?.morphAttributes.position?.[b.index]?.array;
    if (!to) continue;
    for (let i = 0; i < to.length; i++) whole += (to[i] * b.weight) ** 2;
    for (const e of expression.binds) {
      const from = e.primitives?.[0]?.geometry === geometry && geometry.morphAttributes.position[e.index]?.array;
      if (from) for (let i = 0; i < to.length; i++) along += from[i] * e.weight * to[i] * b.weight;
    }
  }
  return whole ? along / whole : 0;
}

// Reads the shapes' points, so it is opened before they are let go of (still.js, dropCopies).
export function openMouth(vrm, wake) {
  const manager = vrm.expressionManager, a = manager?.getExpression('aa');
  if (!a) return null;
  // Smile and speech share the lips: while she talks, an expression gives way by as much as it opens the mouth itself. A
  // closed smile stays whole and her mouth moves in it; of an open one KEPT stays, so she still smiles but can shut her lips
  // nearly.
  const giving = [];
  for (const e of manager.expressions) {
    if (SHAPES.includes(e.expressionName)) continue;
    let share = opening(e, a);
    if (e.overrideMouth !== 'none') {  // its maker wants no speech over it: it goes, and lets the mouth free as it does
      e.overrideMouth = 'blend';
      share = 1 / (1 - KEPT);
    }
    if (share > 0.05) giving.push([e.expressionName, (1 - KEPT) * Math.min(1, 1.5 * share)]);
  }
  const weights = [0, 0, 0, 0, 0];
  let tracks = [], talk = 0, moved = false;
  return {
    giving,
    hear({ at, every, shapes }) {
      if (shapes.length) tracks.push({ at, every, shapes });
      else tracks = [];
      wake();
    },
    update(dt) {  // after everything else that moves her face
      const now = Date.now() / 1000;
      tracks = tracks.filter((t) => t.at + t.every * t.shapes.length > now);
      if (!tracks.length && !moved) return;
      wake();
      const track = tracks.findLast((t) => t.at <= now), k = track && (now - track.at) / track.every, i = Math.floor(k);
      const row = track?.shapes[i], next = track?.shapes[i + 1] ?? row;
      SHAPES.forEach((name, j) => {
        weights[j] = row ? lerp(row[j], next[j], k - i) : damp(weights[j], 0, SHUT, dt);
        manager.setValue(name, weights[j]);
      });
      talk = damp(talk, row ? 1 : 0, row ? 16 : 5, dt);
      for (const [name, share] of giving) manager.setValue(name, manager.getValue(name) * (1 - clamp(talk * share, 0, 1)));
      moved = talk > 0.002;
      if (!moved) for (const name of SHAPES) manager.setValue(name, 0);
    },
  };
}
