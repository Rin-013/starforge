// SPDX-License-Identifier: Apache-2.0
// The stage: draws the avatar in her room from pose frames streamed by the Python side (see contract.py).
//   /            live, the Atelier (atelier.js): frames from /live at 60 Hz, buffered a tick and their measured lateness
//   /?mode=step  lockstep for the recorder: window.stage.step(dt) asks /step for one frame and renders it
//   ?cam=wide|follow|close|portrait
// An avatar's own plug-in (docs/live.md, "A plug-in") may bring her room, her materials and what moves on her: `extra`.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { VignetteShader } from 'three/addons/shaders/VignetteShader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { makeRng } from './paint.js';
import { buildRoom, contactShadow } from './room.js';
import { applyLook } from './look.js';
import { CAMS, stageCamera } from './camera.js';

const params = new URLSearchParams(location.search);
const LOCKSTEP = params.get('mode') === 'step';
const TICK = 1 / 60;
window.stage = {};

const json = async (path) => (await fetch(path)).json();
const [about, roomDesc, look] = await Promise.all(['/stage.json', '/room.json', '/look.json'].map(json));
const extra = about.plugin ? await import(about.plugin) : {};
const atelier = LOCKSTEP ? null : await import('./atelier.js');
const how = atelier?.plan(extra) ?? { direct: !!extra.direct, shadows: !extra.direct };

const renderer = new THREE.WebGLRenderer({ antialias: how.direct, alpha: !LOCKSTEP, powerPreference: 'high-performance', preserveDrawingBuffer: LOCKSTEP });
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.shadowMap.enabled = how.shadows;
renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.05, 60);
let composer = null, bloom = null;
if (!how.direct) {
  composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
  composer.addPass(new RenderPass(scene, camera));
  // threshold 1.4: only the HDR emissives of the room bloom, never her lit colours
  bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.7, 0.55, 1.4);
  composer.addPass(bloom);
  const vignette = new ShaderPass(VignetteShader);  // a gentle darkening of the corners keeps the eye on her
  vignette.uniforms.offset.value = 0.75;  // corners darken by about a quarter
  vignette.uniforms.darkness.value = 1.0;  // toward black: below 1 the shader mixes toward grey and lifts the blacks
  composer.addPass(vignette);
  composer.addPass(new OutputPass());
  if (!LOCKSTEP) Object.assign(composer.renderTarget1, { samples: 0, depthBuffer: false });  // only flat passes write to it
}
function draw() {
  extra.draw?.(camera);
  if (composer) composer.render();
  else renderer.render(scene, camera);
}

function resize() {  // the recorder's; the live page sizes itself (atelier.js)
  renderer.setSize(innerWidth, innerHeight);
  composer?.setSize(innerWidth, innerHeight);
  bloom?.setSize(innerWidth, innerHeight);  // the glow keeps its width on screen whatever the drawing scale
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
if (LOCKSTEP) {
  addEventListener('resize', resize);
  resize();
}

Object.assign(CAMS, extra.cams);
const view = stageCamera(camera, LOCKSTEP ? params.get('cam') : atelier.choice.get('cam'));
const herPos = new THREE.Vector3(), footPos = new THREE.Vector3(), toesPos = new THREE.Vector3();

// ---- the avatar, fetched while the room is built. The file and its parser are let go of with the function ----
async function avatar() {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  extra.loader?.(loader);
  const gltf = await loader.loadAsync('/avatar.vrm');
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  return gltf.userData.vrm;
}
const coming = avatar();

// ---- the room ----
const room = extra.room ? await extra.room({ scene, renderer, how }) : buildRoom(scene, roomDesc, renderer);

const vrm = await coming;
const V0 = vrm.meta.metaVersion === '0';
if (V0) VRMUtils.rotateVRM0(vrm);
vrm.scene.traverse((o) => {
  if (o.isMesh) {
    o.frustumCulled = false;
    o.castShadow = true;
  }
});
const stage = { renderer, scene, camera, vrm, room, look, how, lockstep: LOCKSTEP };  // what a plug-in and the Atelier work with
extra.look?.(stage);
applyLook(vrm, look);
if (LOCKSTEP && look.scale) {  // drawn this many times finer than the window and scaled down: smoother lines and hair
  renderer.setPixelRatio(look.scale);
  composer?.setPixelRatio(look.scale);
  resize();
}
scene.add(vrm.scene);
await extra.dress?.(stage);
if (!LOCKSTEP) {  // the two near cameras are set for a head at 1.31 m: they rise to hers
  const taller = vrm.humanoid.getNormalizedBoneNode('head').getWorldPosition(new THREE.Vector3()).y - 1.31;
  for (const near of ['close', 'portrait'].filter((name) => !extra.cams?.[name])) {
    CAMS[near].height += taller;
    CAMS[near].lookY += taller;
  }
}
const hipsNode = vrm.humanoid.getNormalizedBoneNode('hips'), headNode = vrm.humanoid.getNormalizedBoneNode('head');
const feetShadow = contactShadow();
scene.add(feetShadow);
// a small shadow under each foot that fades as the foot lifts: it shows which foot bears her weight
const footShadows = ['left', 'right'].map((side) => {
  const node = vrm.humanoid.getNormalizedBoneNode(`${side}Foot`), mesh = contactShadow(0.2, 0.2);
  scene.add(mesh);
  const toes = vrm.humanoid.getNormalizedBoneNode(`${side}Toes`) ?? node;  // the sole lies between ankle and toes
  return { node, toes, mesh, rest: node.getWorldPosition(new THREE.Vector3()).y };
});

// Springs (hair, coat tails) are usually tuned for an avatar that stands: carried across the room they would
// stream out behind her as in a gale. They get a centre that travels with her, so they feel TRAVEL_FELT of her
// travel and all of her turning, swaying and bobbing.
const TRAVEL_FELT = 0.2;
const carrier = new THREE.Object3D();
scene.add(carrier);
for (const joint of vrm.springBoneManager?.joints ?? []) joint.center = carrier;
function carry() {
  hipsNode.getWorldPosition(herPos);
  carrier.position.set(herPos.x * (1 - TRAVEL_FELT), 0, herPos.z * (1 - TRAVEL_FELT));
  carrier.updateMatrixWorld();
}

// ---- frames ----
let nodes = [], hipsIndex = 0;
function onHello(msg) {
  nodes = msg.bones.map((name) => vrm.humanoid.getNormalizedBoneNode(name));
  hipsIndex = msg.bones.indexOf('hips');
}
function decode(buffer) {
  const a = new Float32Array(buffer);
  return { t: a[0], p: a.subarray(1, 4), q: a.subarray(4) };
}
const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
const JUMP = 0.5;  // m: her hips moved further than this in one frame (a reset puts her elsewhere): springs start again
const lastHips = new THREE.Vector3();
let posed = false;
function applyFrame(f0, f1, u) {
  // the wire is VRM 1.0 style; VRM 0.x normalized bones see the world turned half a turn: negate x and z
  const s = V0 ? -1 : 1;
  for (let i = 0; i < nodes.length; i++) {
    if (!nodes[i]) continue;
    qa.fromArray(f0.q, 4 * i).slerp(qb.fromArray(f1.q, 4 * i), u);
    nodes[i].quaternion.set(s * qa.x, qa.y, s * qa.z, qa.w);
  }
  const lerp = (k) => f0.p[k] + (f1.p[k] - f0.p[k]) * u;
  if (hipsIndex >= 0) hipsNode.position.set(s * lerp(0), lerp(1), s * lerp(2));
  if (!posed || hipsNode.position.distanceTo(lastHips) > JUMP) {  // springs start from the first pose, not from the
    vrm.humanoid.update();                                          // T-pose, and from where a jump put her
    vrm.scene.updateMatrixWorld(true);
    carry();
    vrm.springBoneManager?.reset();
    posed = true;
  }
  lastHips.copy(hipsNode.position);
  stage.mouth?.nod(headNode, s);
  extra.pose?.(stage, hipsNode);
}

// ---- alive without commands: blinks, and eyes on what she looks at with small saccades. The server's gaze message
// names the point (what she looks at, or her way ahead as she walks); with none she stands at nothing: her eyes go
// to the camera while it is within her eyes' easy reach of her face's front (in at CAM_IN, out past CAM_OUT), else
// straight ahead. A shift of her gaze wider than BLINK_SHIFT blinks, as people blink with a big eye-and-head turn ----
const rand = makeRng(11);
const lookTarget = new THREE.Object3D();
scene.add(lookTarget);
vrm.lookAt.target = lookTarget;
let gaze = null;  // the point her eyes go to (the server's gaze message), or null
let nextBlink = 1.5, blinkAge = -1, nextSaccade = 0.5;
const saccade = new THREE.Vector2();
const right = new THREE.Vector3(), up = new THREE.Vector3();
const CAM_IN = Math.cos(THREE.MathUtils.degToRad(25)), CAM_OUT = Math.cos(THREE.MathUtils.degToRad(35));
const BLINK_SHIFT = Math.cos(THREE.MathUtils.degToRad(35));
const eyesAt = new THREE.Vector3(), face = new THREE.Vector3(), toCam = new THREE.Vector3(), aim = new THREE.Vector3();
const aimDir = new THREE.Vector3(), lastDir = new THREE.Vector3(), qHead = new THREE.Quaternion(), qFace = new THREE.Quaternion();
let onCamera = true, aimed = false;
// Use the performed pose, including interrupted and multi-client gestures.
// Ease into a smile as a hand approaches eye height. Only rigs with both
// artist-authored shapes participate. Leave the lids to the blink when closed.
const expressions = vrm.expressionManager;
const socialHands = expressions?.getExpression('smile2') && expressions.getExpression('smile')
  ? ['leftHand', 'rightHand'].map(n => vrm.humanoid.getNormalizedBoneNode(n)).filter(Boolean) : [];
const wrist = new THREE.Vector3();
let warmth = 0, lift = 0;
function updateSmile(dt, blink, glad) {
  if (!socialHands.length) return;
  const top = Math.max(...socialHands.map(hand => hand.getWorldPosition(wrist).y));
  const raised = THREE.MathUtils.smoothstep(top - eyesAt.y, -.27, -.065);
  // The corners lift first. Her mouth opens slightly on the accent and
  // relaxes while the smile lingers after the hand comes back down.
  warmth = THREE.MathUtils.damp(warmth, raised, raised > warmth ? 8 : 3.4, dt);
  lift = THREE.MathUtils.damp(lift, warmth, 4, dt);
  const opening = .20 * warmth + .58 * Math.max(warmth - lift, 0);
  expressions.setValue('smile2', (.055 + .49 * warmth) * (1 - blink) * glad);
  expressions.setValue('smile', opening * (1 - blink) * glad);
}
function updateFace(dt) {
  vrm.lookAt.getLookAtWorldPosition(eyesAt);
  // her face's front: where the look-at turns her eyes by nothing (three-vrm's VRMLookAt.lookAt solved for zero)
  qFace.copy(vrm.lookAt._restHeadWorldQuaternion).invert().premultiply(vrm.lookAt.getLookAtWorldQuaternion(qHead));
  face.copy(vrm.lookAt.faceFront).applyQuaternion(qFace);
  const cam = toCam.subVectors(camera.position, eyesAt).normalize().dot(face);
  onCamera = cam > (onCamera ? CAM_OUT : CAM_IN);
  if (gaze) aim.copy(gaze);
  else if (onCamera) aim.copy(camera.position);
  else aim.copy(eyesAt).addScaledVector(face, 3);
  const feeling = stage.feeling;  // the live page's (feeling.js)
  aimDir.subVectors(aim, eyesAt).normalize();
  if (aimed && aimDir.dot(lastDir) < BLINK_SHIFT && blinkAge < 0) {
    blinkAge = 0;
    nextBlink = Math.max(nextBlink, 1);
  }
  lastDir.copy(aimDir);
  aimed = true;
  nextBlink -= dt * (feeling?.often ?? 1);
  if (nextBlink <= 0 || (feeling?.blinks() && blinkAge < 0)) {
    blinkAge = 0;
    nextBlink = rand() < 0.15 ? 0.3 : 2 + rand() * 4;
  }
  let blink = 0;
  if (blinkAge >= 0) {
    blinkAge += dt;
    const slow = feeling?.slow ?? 1, close = 0.065 * slow, open = 0.15 * slow;
    blink = blinkAge < close ? THREE.MathUtils.smoothstep(blinkAge, 0, close)
      : 1 - THREE.MathUtils.smoothstep(blinkAge, close + .018, close + open);
    if (blinkAge > close + open) blinkAge = -1;
  }
  vrm.expressionManager?.setValue('blink', blink);
  feeling?.look(dt, aim, eyesAt, gaze);
  feeling?.update(dt, stage.mouth);
  if (extra.face) extra.face(dt, blink, eyesAt, face, aimDir, feeling);
  else {
    updateSmile(dt, blink, feeling ? (1 - feeling.gloom) * (1 - feeling.picked) : 1);
    feeling?.show();
  }
  stage.wear?.(dt, blink);
  stage.mouth?.update(dt);
  nextSaccade -= dt;
  if (nextSaccade <= 0) {
    nextSaccade = 0.4 + rand() * 2.2;
    saccade.set((rand() - 0.5) * 0.09, (rand() - 0.5) * 0.05).multiplyScalar(feeling?.wander ?? 1);
  }
  const d = aim.distanceTo(herPos);
  right.setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(saccade.x * d);
  up.setFromMatrixColumn(camera.matrixWorld, 1).multiplyScalar(saccade.y * d);
  lookTarget.position.copy(aim).add(right).add(up);
}

function simulate(dt) {
  carry();
  feetShadow.position.set(herPos.x, 0.016, herPos.z);  // just above the rug
  for (const f of footShadows) {
    f.toes.getWorldPosition(toesPos);
    f.node.getWorldPosition(footPos);
    f.mesh.position.set((footPos.x + toesPos.x) / 2, 0.017, (footPos.z + toesPos.z) / 2);
    f.mesh.material.opacity = 0.55 * THREE.MathUtils.clamp(1 - (footPos.y - f.rest) / 0.12, 0, 1);
  }
  view.update(dt, herPos);
  updateFace(dt);
  extra.before?.();
  vrm.update(dt);
  extra.after?.(dt);
  room.update(dt, camera);
}

let socket = null;
const send = (cmd) => socket?.readyState === WebSocket.OPEN && socket.send(JSON.stringify(cmd));
function connect(path, onFrame, onOther) {
  return new Promise((resolve) => {
    const ws = new WebSocket(`ws://${location.host}${path}`);
    ws.binaryType = 'arraybuffer';
    ws.onmessage = (e) => {
      if (typeof e.data !== 'string') return onFrame(decode(e.data));
      const msg = JSON.parse(e.data);
      if (msg.type === 'hello') {
        onHello(msg);
        resolve(ws);
      } else if (msg.type === 'gaze') {
        gaze = msg.point && new THREE.Vector3().fromArray(msg.point);
      } else onOther?.(msg);
    };
    ws.onclose = () => resolve(ws);  // nobody answered: the caller hears the close
    socket = ws;
  });
}

const gl = renderer.getContext();
const info = gl.getExtension('WEBGL_debug_renderer_info');
Object.assign(window.stage, {
  renderer: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
  send,
  // mean milliseconds per simulated and rendered frame at the drawing scale, GPU included (readPixels waits for it)
  bench(n = 120) {
    const px = new Uint8Array(4);
    const t0 = performance.now();
    for (let i = 0; i < n; i++) {
      simulate(TICK);
      draw();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    }
    return (performance.now() - t0) / n;
  },
});

if (LOCKSTEP) {
  let pending = null;
  const ws = await connect('/step', (f) => pending(f));
  window.stage.finish = () => new Promise((resolve) => {
    if (ws.readyState === WebSocket.CLOSED) return resolve(true);
    ws.addEventListener('close', () => resolve(true), { once: true });
    ws.close(1000);
    setTimeout(() => resolve(false), 1500);
  });
  window.stage.step = (dt) => new Promise((resolve) => {
    pending = (f) => {
      applyFrame(f, f, 0);
      simulate(dt);
      draw();
      resolve(f.t);
    };
    send({ type: 'step', dt });
  });
} else {
  // Played behind the newest frame by a tick and by how late frames came in the last two seconds (each frame's
  // arrival less its time, against the soonest of them; at most three ticks more): the server's clock sends some
  // frames up to a tick late, and a frame not yet here would hold her pose.
  const frames = [], late = [];
  let playT = null;
  Object.assign(stage, {
    simulate, draw, connect, send, view, extra, about, composer, bloom, roomDesc, her: vrm.scene,
    posed: () => posed,
    take(f) {
      if (frames.length && f.t < frames.at(-1).t) frames.length = late.length = 0;  // the source restarted
      frames.push(f);
      if (frames.length > 30) frames.shift();
      late.push(performance.now() / 1000 - f.t);
      if (late.length > 120) late.shift();
    },
    play(dt) {
      if (!frames.length) return;
      const goal = frames.at(-1).t - TICK - Math.min(Math.max(...late) - Math.min(...late), 3 * TICK);
      playT = playT === null || Math.abs(goal - playT) > 0.25 ? goal : playT + dt + (goal - playT - dt) * Math.min(1, 3 * dt);
      let i = frames.length - 1;
      while (i > 0 && frames[i - 1].t > playT) i--;
      const f0 = frames[Math.max(0, i - 1)], f1 = frames[i];
      const u = f1.t > f0.t ? THREE.MathUtils.clamp((playT - f0.t) / (f1.t - f0.t), 0, 1) : 0;
      if (!posed && extra.after) {  // her clothes settle on her first pose before anyone sees it
        applyFrame(f0, f1, u);
        for (let k = 0; k < 40; k++) simulate(TICK);
      }
      applyFrame(f0, f1, u);
      simulate(dt);
    },
  });
  window.stage.atelier = await atelier.openAtelier(stage);
}
window.stage.ready = true;
