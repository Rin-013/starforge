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

// Once a texture is on the card its decoded picture is only a second copy in memory. A lost card then needs a new page.
export function dropPictures(root) {
  root.traverse((o) => {
    for (const m of [o.material ?? []].flat()) {
      for (const t of [...Object.values(m), ...Object.values(m.uniforms ?? {}).map((u) => u?.value)]) {
        if (t?.isTexture && t.source.data instanceof ImageBitmap) t.source.data.close();
      }
    }
  });
}
