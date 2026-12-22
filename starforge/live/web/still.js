// SPDX-License-Identifier: Apache-2.0
// For the live page: what lowers the cost of a picture without changing it.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const PLAIN = THREE.Material.prototype;
const MAPS = ['map', 'gradientMap', 'emissiveMap', 'alphaMap', 'normalMap'];
const paint = (m) => [m.type, ...MAPS.map((k) => m[k]?.uuid), m.color?.toArray(), m.emissive?.toArray(), m.emissiveIntensity,
  m.side, m.vertexColors, m.toneMapped, m.opacity, m.alphaTest, m.depthWrite, m.flatShading].join('|');

// The parts of a room that stand still, joined into one mesh for each kind of paint: a draw for every knob and book
// costs more time than the triangles in it. What moves is found by letting the room run for a moment. Returns
// [parts joined, meshes made of them].
export function joinStill(room, run) {
  const parts = [], kinds = new Map();
  room.updateMatrixWorld(true);
  room.traverse((o) => {
    const m = o.material;
    if (!o.isMesh || o.isInstancedMesh || o.isSkinnedMesh || Array.isArray(m) || m.transparent || m.isShaderMaterial) return;
    if (m.onBeforeCompile !== PLAIN.onBeforeCompile || o.renderOrder || o.morphTargetInfluences) return;
    if (o.matrixWorld.determinant() < 0) return;  // mirrored: its faces would turn inside out
    for (let p = o; p; p = p.parent) if (!p.visible) return;
    parts.push(o);
  });
  const state = (o) => [paint(o.material), ...o.matrixWorld.elements, ...Object.values(o.geometry.attributes).map((a) => a.version)].join();
  const before = parts.map(state);
  for (let i = 0; i < 40; i++) run(0.17);
  room.updateMatrixWorld(true);
  parts.forEach((o, i) => {
    if (state(o) !== before[i]) return;
    const { attributes, index } = o.geometry;
    const kind = [paint(o.material), o.castShadow, o.receiveShadow, Object.keys(attributes).sort(), !!index].join();
    kinds.has(kind) ? kinds.get(kind).push(o) : kinds.set(kind, [o]);
  });
  const home = room.matrixWorld.clone().invert(), made = [0, 0];
  for (const group of kinds.values()) {
    if (group.length < 2) continue;
    const whole = new THREE.Mesh(mergeGeometries(group.map((o) => o.geometry.clone().applyMatrix4(o.matrixWorld).applyMatrix4(home))), group[0].material);
    whole.castShadow = group[0].castShadow;
    whole.receiveShadow = group[0].receiveShadow;
    whole.name = 'still';
    for (const o of group) {
      o.removeFromParent();
      o.geometry.dispose();
    }
    room.add(whole);
    made[0] += group.length;
    made[1]++;
  }
  return made;
}

// The decoded pictures her materials draw with: Map of source -> its textures.
function pictures(objects) {
  const found = new Map();
  for (const o of objects) {
    for (const m of [o.material ?? []].flat()) {
      for (const t of [...Object.values(m), ...Object.values(m.uniforms ?? {}).map((u) => u?.value)]) {
        if (!t?.isTexture || !(t.source.data instanceof ImageBitmap)) continue;
        found.has(t.source) ? found.get(t.source).add(t) : found.set(t.source, new Set([t]));
      }
    }
  }
  return found;
}

function all(root) {
  const found = [];
  root.traverse((o) => found.push(o));
  return found;
}

// Light quality: no picture wider or higher than most, made smaller before the card ever sees it.
export async function limitPictures(root, most) {
  for (const [source, textures] of pictures(all(root))) {
    const whole = source.data, scale = most / Math.max(whole.width, whole.height);
    if (scale >= 1) continue;
    source.data = await createImageBitmap(whole, { resizeWidth: Math.round(whole.width * scale), resizeHeight: Math.round(whole.height * scale),
      resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    whole.close();
    for (const t of textures) t.needsUpdate = true;
  }
}

// Once she is on the card, the decoded pictures and the shapes her expressions blend are only second copies in memory;
// so are her corners, if nothing moves them here (corners). A lost card then needs a new page. What is hidden now has not
// gone to the card: it keeps its own until it is shown.
export function dropCopies(root, corners) {
  const shown = new Set();
  root.traverseVisible((o) => shown.add(o));
  const hidden = all(root).filter((o) => !shown.has(o));
  const kept = pictures(hidden);
  for (const source of pictures(shown).keys()) if (!kept.has(source)) source.data.close();
  const parts = (o) => !o.geometry ? [] : [...Object.values(o.geometry.morphAttributes).flat(),
    ...(corners ? [...Object.values(o.geometry.attributes), o.geometry.index ?? []].flat() : [])];
  const needed = new Set(hidden.flatMap(parts));
  for (const a of [...shown].flatMap(parts)) if (!needed.has(a)) a.array = new a.array.constructor(0);
}
