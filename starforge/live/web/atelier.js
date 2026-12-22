// SPDX-License-Identifier: Apache-2.0
// The Atelier: the live page around the stage. It keeps what the viewer chose, draws only when there is something new
// to see, and gives the panel (panel.js) and the mouse their controls. The recorder's lockstep mode never loads it.
//
// Every choice below is remembered in the browser; the page's address may set any of them instead, for a page that
// has no panel to click (OBS): ?background=clear&panel=hidden&cam=follow&quality=lite
import * as THREE from 'three';
import { CAMS } from './camera.js';
import { host, openHost, say } from './host.js';
import { openFeeling } from './feeling.js';
import { openMouth } from './mouth.js';
import { dropCopies, joinStill, limitPictures } from './still.js';

const KEY = 'atelier';
const address = () => new URLSearchParams(location.search);  // read each time: a plug-in may write there too
const read = () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { return {}; } };
const given = address(), kept = read();
let holding = false;  // a choice of the page's host: the address keeps it, the browser's memory does not
export const choice = {
  get: (name, fallback) => ({ true: true, false: false })[given.get(name)] ?? given.get(name) ?? kept[name] ?? fallback,
  set(name, value) {
    kept[name] = value;
    const now = address();
    if (holding || now.has(name)) {  // the address would win over it at the next load
      now.set(name, value);
      given.set(name, value);
      history.replaceState(null, '', `?${now}`);
    }
    if (holding) return;
    try { localStorage.setItem(KEY, JSON.stringify({ ...read(), [name]: value })); } catch { /* a browser that keeps nothing */ }
  },
};

const BUDGET = { auto: 8.3e6, lite: 1.6e6, direct: 3.7e6 };  // pixels drawn at most: 1920x1080 twice as fine, or for a plug-in's direct picture 2560x1440 as it is
const AWAKE = 4200;  // ms drawn on after the last news, while hair and cloth come to rest
const GAP = 9.5;  // ms: two pictures are never closer (she moves 60 times a second)
const BACKGROUNDS = ['room', 'plain', 'clear'];
const LIGHTS = [['Night', 1], ['Bright', 1.6], ['Low', 0.55]];

// How the page draws, settled before the renderer is made. Straight to the canvas (no glow, no darkened corners) costs
// less, and is the only way to a clean see-through background; a plug-in may ask for it too. In another program's window
// it is always so, or a change of background would load the page again.
export function plan(extra) {
  const lite = choice.get('quality', 'auto') === 'lite', background = choice.get('background', 'room');
  const always = !!extra.direct || lite || !!host;
  return { lite, background, always, direct: always || background !== 'room', shadows: !extra.direct && !lite };
}

export async function openAtelier(stage) {
  const { renderer, scene, camera, view, vrm, room, how, look, extra, about, composer, bloom, her, roomDesc } = stage;
  const canvas = renderer.domElement;
  let awake = 0, last = 0, socket = null, state = { paused: false, roam: false };
  const wake = () => { awake = performance.now() + AWAKE; };

  // ---- size ----
  let pixels = 0;
  function fit() {
    const w = Math.max(innerWidth, 1), h = Math.max(innerHeight, 1);
    const budget = how.lite ? BUDGET.lite : extra.direct ? BUDGET.direct : BUDGET.auto;
    const fine = how.lite || extra.direct ? devicePixelRatio : Math.max(devicePixelRatio, look.scale ?? 1);
    const ratio = Math.min(fine, Math.sqrt(budget / (w * h)));
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h);
    composer?.setPixelRatio(ratio);
    composer?.setSize(w, h);
    bloom?.setSize(w, h);  // the glow keeps its width on screen whatever the drawing scale
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    pixels = canvas.width * canvas.height;
    wake();
  }

  // ---- what is behind her ----
  const home = scene.background;
  function backdrop(name) {
    how.background = name;
    room.group.visible = name === 'room';
    scene.background = name === 'room' ? home : null;
    document.body.dataset.background = name;
  }

  // ---- light: the room's lamps together, or what the plug-in offers ----
  const lamps = [];
  scene.traverse((o) => { if (o.isLight) lamps.push([o, o.intensity]); });
  const lights = extra.lights ?? LIGHTS.map(([label, gain]) => ({ label, run: () => lamps.forEach(([l, own]) => { l.intensity = own * gain; }) }));
  function light(i) {
    lights[i].run();
    wake();
  }

  // ---- her expressions: those of her model that are not a blink, a look or a mouth shape ----
  const manager = vrm.expressionManager;
  const taken = new Set(['neutral', ...['blink', 'lookAt', 'mouth'].flatMap((k) => manager?.[`${k}ExpressionNames`] ?? [])]);
  const names = manager?.expressions.map((e) => e.expressionName).filter((n) => !taken.has(n)) ?? [];
  const faces = extra.faces?.(names) ?? names;
  const weights = new Map();
  let faceNow = null;
  stage.wear = (dt, blink) => {  // called after her own face each frame
    for (const [name, w] of weights) {
      const next = THREE.MathUtils.damp(w, name === faceNow ? 1 : 0, 9, dt);
      if (next < 0.002 && name !== faceNow) {
        weights.delete(name);
        manager.setValue(name, 0);
      } else {
        weights.set(name, next);
        manager.setValue(name, Math.max(next, manager.getValue(name) ?? 0));
      }
    }
    stage.feeling.picked = Math.max(0, ...weights.values());  // an expression chosen here wins over what she feels
    stage.feeling.close(blink, weights);
  };

  stage.mouth = openMouth(vrm, wake);
  stage.feeling = openFeeling(vrm, wake);

  // ---- the one drawing loop ----
  const seen = { fps: 0, ms: 0, draws: 0, triangles: 0, width: 0, height: 0 };
  let count = 0, spent = 0, since = performance.now();
  const told = new Set();  // the panel's listeners
  const tell = () => told.forEach((f) => f());
  let shown = false;
  function frame(now) {
    if (now > awake) {
      last = 0;
      return;
    }
    if (last && now - last < GAP) return;
    const dt = last ? Math.min((now - last) / 1000, 0.1) : 1 / 60, start = performance.now();
    if (!last) {  // drawing begins again: what was not drawn before is no slow frame
      since = now;
      count = spent = 0;
    }
    last = now;
    stage.play(dt);
    if (!stage.posed()) return;  // no pose yet
    canvas.style.visibility = '';
    renderer.info.reset();
    stage.draw();
    spent += performance.now() - start;
    count++;
    if (!shown) {
      shown = true;
      say('ready');
      openHost(api, (choose) => {
        holding = true;
        choose();
        holding = false;
      });
    }
    if (now - since > 1000) {
      const { calls, triangles } = renderer.info.render;
      Object.assign(seen, { fps: (1000 * count) / (now - since), ms: spent / count, draws: calls, triangles, width: canvas.width, height: canvas.height });
      count = spent = 0;
      since = now;
      say('frames', { fps: seen.fps, ms: seen.ms });
      tell();
    }
  }

  // ---- what the plug-in lets her change, as it was left ----
  const options = extra.options ?? [], worn = choice.get('options', {});
  for (const o of options) if (o.on() !== (worn[o.label] ?? o.on())) o.run();

  // ---- the frames: a page nobody can see, or one its host has laid to rest, hears and draws nothing ----
  const note = document.getElementById('note');
  let wanted = false, met = false, resting = false, lost = false, left = null;
  const away = () => document.hidden || resting;
  async function join() {
    if (wanted || away()) return;
    wanted = true;
    stage.mouth?.hear({ shapes: [] });  // she may have been cut off meanwhile; the server sends what is still to be heard
    socket = await stage.connect('/live', (f) => {
      stage.take(f);
      wake();
    }, (msg) => {
      if (msg.type === 'mouth') return stage.mouth?.hear(msg);
      if (msg.type === 'mood') return stage.feeling.hear(msg);
      if (msg.type !== 'stage') return;
      state = msg;
      tell();
    });
    const again = () => {
      wanted = false;
      if (left === socket || away()) return join();  // the page went itself, and may be wanted again by now
      note.textContent = 'The stage server does not answer. Trying again.';
      if (!lost) say('error', { what: 'stream', message: note.textContent });
      lost = true;
      setTimeout(join, 1000);
    };
    if (socket.readyState === WebSocket.CLOSED) return again();  // the server is not there yet
    note.textContent = '';
    if (lost) say('mended', { what: 'stream' });
    lost = false;
    socket.addEventListener('close', again);
    if (away()) leave();
    // Once only: a page that comes back takes the stage as it finds it, someone else may have chosen since.
    if (!met && choice.get('roam', false) && !about.mind) stage.send({ type: 'roam', on: true });
    met = true;
  }
  function leave() {
    left = socket;
    socket?.close();
  }
  function attend() {
    last = 0;
    if (away()) leave();
    else join();
  }
  document.addEventListener('visibilitychange', attend);

  const api = {
    about, view, cams: Object.keys(CAMS), backgrounds: BACKGROUNDS, lights: lights.map((l) => l.label), faces, options, seen, wake,
    spots: Object.keys(roomDesc.spots ?? {}),
    get state() { return state; },
    get face() { return faceNow; },
    get background() { return how.background; },
    get quality() { return how.lite ? 'lite' : 'auto'; },
    get light() { return Number(choice.get('light', 0)) % lights.length || 0; },
    get panel() { return document.body.dataset.panel; },
    get resting() { return resting; },
    onChange: (f) => told.add(f),
    pause(on) { stage.send({ type: 'pause', on }); },
    roam(on) {
      choice.set('roam', on);
      stage.send({ type: 'roam', on });
    },
    command(cmd) {  // asking something of her ends a pause
      if (state.paused) api.pause(false);
      stage.send(cmd);
    },
    camera(name) {
      view.use(name);
      choice.set('cam', name);
      wake();
      tell();
    },
    wearFace(name) {
      faceNow = faceNow === name ? null : name;
      if (faceNow) weights.set(name, weights.get(name) ?? 0);
      wake();
      tell();
    },
    option(o) {
      o.run();
      choice.set('options', Object.fromEntries(options.map((each) => [each.label, each.on()])));
      wake();
      tell();
    },
    setLight(i) {
      choice.set('light', i);
      light(i);
      tell();
    },
    setBackground(name) {
      choice.set('background', name);
      if (!how.always && (name === 'room') === how.direct) return location.reload();  // drawn another way: plan()
      backdrop(name);
      wake();
      tell();
    },
    setPanel(name) {
      document.body.dataset.panel = name;
      choice.set('panel', name);
      tell();
    },
    rest(on) {
      resting = on;
      renderer.setAnimationLoop(on ? null : frame);
      attend();
      tell();
    },
    setQuality(name) {
      choice.set('quality', name);
      location.reload();
    },
  };

  // ---- the mouse: drag turns, wheel or two fingers zoom, a click on the floor walks her there ----
  const floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), ray = new THREE.Raycaster(), hit = new THREE.Vector3();
  const [wide, deep] = roomDesc.size ?? [Infinity, Infinity], fingers = new Map();
  const span = () => { const [a, b] = fingers.values(); return Math.hypot(a.x - b.x, a.y - b.y); };
  let drag = null;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (drag || e.button === 1) return;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, far: 0, lift: e.button === 2 || e.shiftKey };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (fingers.size === 2 && fingers.has(e.pointerId)) {
      const before = span();
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      view.zoom(before / Math.max(span(), 1));
      drag = null;
      return wake();
    }
    if (drag?.id !== e.pointerId) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.far += Math.abs(dx) + Math.abs(dy);
    if (drag.far < 5) return;
    Object.assign(drag, { x: e.clientX, y: e.clientY });
    if (drag.lift) view.rise((dy / innerHeight) * 1.6 * view.turned.zoom);
    else view.turn(-dx * 0.007, dy * 0.005);
    wake();
  });
  canvas.addEventListener('pointerup', (e) => {
    fingers.delete(e.pointerId);
    if (drag?.id !== e.pointerId) return;
    const click = drag.far < 5 && !drag.lift;
    drag = null;
    if (!click) return;
    ray.setFromCamera(new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1), camera);
    if (!ray.ray.intersectPlane(floor, hit)) return;
    if (room.group.visible && (Math.abs(hit.x) > wide / 2 || Math.abs(hit.z) > deep / 2)) return;  // a wall: the floor there is behind it
    api.command({ type: 'walk_to', x: -hit.x, y: hit.z });
  });
  canvas.addEventListener('pointercancel', (e) => {
    fingers.delete(e.pointerId);
    drag = null;
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    view.zoom(Math.exp(e.deltaY * 0.001));
    wake();
  }, { passive: false });

  // ---- ready the picture before it is shown ----
  if (how.lite && !extra.look) await limitPictures(her, 1024);
  if (!extra.room) joinStill(room.group, (dt) => room.update(dt, camera));
  backdrop(how.background);
  light(api.light);
  fit();
  addEventListener('resize', fit);
  canvas.addEventListener('webglcontextlost', () => {  // the pictures are gone (dropCopies)
    say('error', { what: 'graphics', message: 'The graphics card let go of the picture. The page loads again.' });
    setTimeout(() => location.reload(), 1000);
  });
  // Left for another page, Chrome keeps this one for its Back button with all it holds on the card: let go of that now.
  addEventListener('pagehide', () => renderer.forceContextLoss());
  renderer.info.autoReset = false;
  const target = composer?.renderTarget2 ?? null;
  renderer.setRenderTarget(target);  // a shader is built for where it draws
  await renderer.compileAsync(scene, camera);
  renderer.setRenderTarget(null);
  canvas.style.visibility = 'hidden';  // until she has her first pose
  stage.simulate(1 / 60);
  stage.draw();  // everything goes to the card now, not at the first step she takes
  dropCopies(her, !extra.after);

  const { openPanel } = await import('./panel.js');
  openPanel(api, choice);
  renderer.setAnimationLoop(frame);
  await join();
  return api;
}
