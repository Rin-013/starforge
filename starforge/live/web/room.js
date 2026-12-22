// SPDX-License-Identifier: Apache-2.0
// Her room, built in code from /room.json: a cosy bedroom-studio at night (procedural geometry and canvas
// textures only). Stage axes: +Y up, +Z toward the audience, +X the viewer's right. room.json is in engine
// floor coordinates (x her right = stage -X, y front = stage +Z); obstacles place the furniture.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export function makeRng(seed) {  // mulberry32: the same room every load
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rand = makeRng(7);
const pick = (a) => a[Math.floor(rand() * a.length)];
const TAU = Math.PI * 2;

// ---- palette (sRGB) ----
const C = {
  wallTop: '#262d6b', wallMid: '#1d2459', wallLow: '#161b47', wains: '#2b3474', trim: '#5d68b4',
  paint: '#8a85bb', wood: '#97705a', woodDark: '#7a5238', cream: '#cfc7bf', peri: '#8494e2', ice: '#b8d4f6',
  lilac: '#b79ce0', pink: '#eea6c8', moon: '#f6e7a4', leaf: '#3f8a73', leafDark: '#2b6658', ink: '#151935',
};

// ---- materials ----
function gradientMap(steps) {
  const t = new THREE.DataTexture(new Uint8Array(steps.map((v) => Math.round(v * 255))), steps.length, 1, THREE.RedFormat);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}
const TOON = gradientMap([0.42, 0.62, 0.82, 1.0]);
const SOFT = gradientMap([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);  // large flat surfaces: a ramp, no hard rings from point lights
SOFT.minFilter = SOFT.magFilter = THREE.LinearFilter;

function soft(color, opts = {}) {
  return new THREE.MeshToonMaterial({ color, gradientMap: SOFT, ...opts });
}

function toon(color, opts = {}) {
  return new THREE.MeshToonMaterial({ color, gradientMap: TOON, ...opts });
}
function glow(color, strength, opts = {}) {  // unlit, HDR: above 1 it blooms
  return new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(strength), toneMapped: false, ...opts });
}

function canvasTex(w, h, draw, repeat = [1, 1]) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(...repeat);
  t.anisotropy = 8;
  return t;
}

function starPath(g, x, y, r, inner = 0.45, points = 5) {
  g.beginPath();
  for (let i = 0; i < points * 2; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / points, k = i % 2 ? r * inner : r;
    g.lineTo(x + Math.cos(a) * k, y + Math.sin(a) * k);
  }
  g.closePath();
}
function crescentPath(g, x, y, r, cut = 0.42) {
  g.beginPath();
  g.arc(x, y, r, 0, TAU);
  g.moveTo(x + r * cut + r * 0.85, y);
  g.arc(x + r * cut, y - r * 0.12, r * 0.85, 0, TAU, true);
}

function starShape(r, inner = 0.48) {
  const s = new THREE.Shape();
  for (let i = 0; i < 10; i++) {
    const a = Math.PI / 2 + (i * Math.PI) / 5, k = i % 2 ? r * inner : r;
    i ? s.lineTo(Math.cos(a) * k, Math.sin(a) * k) : s.moveTo(Math.cos(a) * k, Math.sin(a) * k);
  }
  return s;
}
function crescentShape(R, d = 0.5 * R, r2 = 0.85 * R, n = 40) {
  // outer circle minus a circle of radius r2 at (d, 0)
  const x = (R * R - r2 * r2 + d * d) / (2 * d), y = Math.sqrt(R * R - x * x);
  const t1 = Math.atan2(y, x), pa = Math.atan2(-y, x - d), pb = Math.atan2(y, x - d) - TAU;
  const s = new THREE.Shape();
  for (let i = 0; i <= n; i++) {
    const a = t1 + ((TAU - 2 * t1) * i) / n;
    i ? s.lineTo(R * Math.cos(a), R * Math.sin(a)) : s.moveTo(R * Math.cos(a), R * Math.sin(a));
  }
  for (let i = 1; i < n; i++) {
    const a = pa + ((pb - pa) * i) / n;
    s.lineTo(d + r2 * Math.cos(a), r2 * Math.sin(a));
  }
  return s;
}
function puffy(shape, depth, bevel) {  // a soft extruded shape, centred on its depth
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel,
    bevelSegments: 4, curveSegments: 24 });
  g.translate(0, 0, -depth / 2);
  return g;
}

// ---- meshes ----
function rbox(w, h, d, r, mat, segments = 3) {
  return mesh(new RoundedBoxGeometry(w, h, d, segments, Math.min(r, w / 2, h / 2, d / 2) * 0.999), mat);
}
function mesh(geo, mat, cast = true, receive = true) {
  const m = new THREE.Mesh(geo, mat);
  m.castShadow = cast;
  m.receiveShadow = receive;
  return m;
}
function at(obj, x, y, z, ry = 0) {
  obj.position.set(x, y, z);
  obj.rotation.y = ry;
  return obj;
}

// soft contact shadow: a dark rounded patch on the floor under furniture
const blobTex = canvasTex(256, 256, (g, w, h) => {
  const grd = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
  grd.addColorStop(0, 'rgba(0,0,0,1)');
  grd.addColorStop(0.55, 'rgba(0,0,0,0.75)');
  grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, w, h);
});
export function contactShadow(w = 0.75, d = 0.6) {  // under her feet, moved by the page
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d),
    new THREE.MeshBasicMaterial({ map: blobTex, color: '#05040f', transparent: true, opacity: 0.55, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.renderOrder = 2;
  return m;
}

function blob(group, x, z, w, d, opacity = 0.5) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d),
    new THREE.MeshBasicMaterial({ map: blobTex, color: '#05040f', transparent: true, opacity, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0.004, z);
  m.renderOrder = 1;
  group.add(m);
}

// ---- textures ----
function woodFloorTex() {
  return canvasTex(1024, 1024, (g, w, h) => {
    const rows = 8, rh = h / rows;
    for (let r = 0; r < rows; r++) {
      let x = -rand() * 400;
      while (x < w) {
        const len = 380 + rand() * 360;
        const l = 33 + rand() * 7, s = 30 + rand() * 10, hue = 22 + rand() * 8;
        g.fillStyle = `hsl(${hue},${s}%,${l}%)`;
        g.fillRect(x, r * rh, len, rh);
        for (let i = 0; i < 14; i++) {  // grain
          g.strokeStyle = `hsla(${hue},40%,${l - 8 - rand() * 6}%,${0.25 + rand() * 0.3})`;
          g.lineWidth = 0.8 + rand() * 1.5;
          const y0 = r * rh + rand() * rh;
          g.beginPath();
          g.moveTo(x, y0);
          g.bezierCurveTo(x + len * 0.3, y0 + (rand() - 0.5) * 18, x + len * 0.7, y0 + (rand() - 0.5) * 18, x + len, y0);
          g.stroke();
        }
        g.fillStyle = 'rgba(20,10,10,0.75)';
        g.fillRect(x, r * rh, 3, rh);  // butt joint
        x += len;
      }
      g.fillStyle = 'rgba(20,10,12,0.8)';
      g.fillRect(0, r * rh, w, 3);  // seam
      g.fillStyle = 'rgba(255,230,210,0.10)';
      g.fillRect(0, r * rh + 3, w, 2);  // worn edge catching light
    }
  });
}

function wallTex(H) {
  // u: 2 m per tile across, v: floor (0) to ceiling (1); wainscot below 0.9 m, dark contact gradient at the floor
  return canvasTex(512, 1024, (g, w, h) => {
    const y = (m) => h - (m / H) * h;
    const grd = g.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, C.wallTop);
    grd.addColorStop(0.6, C.wallMid);
    grd.addColorStop(1, C.wallLow);
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
    // wallpaper: tiny four-point stars and dots, half-drop repeat
    for (let iy = 0; iy < 14; iy++) {
      for (let ix = 0; ix < 4; ix++) {
        const px = (ix + (iy % 2) * 0.5) * (w / 4) + 20, py = iy * (y(0.9) / 14) + 18;
        if (py > y(0.95)) continue;
        g.fillStyle = 'rgba(140,155,235,0.22)';
        starPath(g, px, py, 9, 0.3, 4);
        g.fill();
        g.fillStyle = 'rgba(140,155,235,0.16)';
        g.beginPath();
        g.arc(px + w / 8, py + 20, 2.5, 0, TAU);
        g.fill();
      }
    }
    // wainscot panels
    g.fillStyle = C.wains;
    g.fillRect(0, y(0.9), w, h - y(0.9));
    const p0 = y(0.78), p1 = y(0.2);
    for (const [a, b] of [[24, w / 2 - 12], [w / 2 + 12, w - 24]]) {
      g.fillStyle = 'rgba(255,255,255,0.05)';
      g.fillRect(a, p0, b - a, p1 - p0);
      g.fillStyle = 'rgba(190,200,255,0.18)';
      g.fillRect(a, p1 - 4, b - a, 4);
      g.fillRect(b - 4, p0, 4, p1 - p0);
      g.fillStyle = 'rgba(5,5,25,0.35)';
      g.fillRect(a, p0, b - a, 4);
      g.fillRect(a, p0, 4, p1 - p0);
    }
    const ao = g.createLinearGradient(0, y(0.45), 0, h);
    ao.addColorStop(0, 'rgba(5,6,25,0)');
    ao.addColorStop(1, 'rgba(5,6,25,0.65)');
    g.fillStyle = ao;
    g.fillRect(0, y(0.45), w, h - y(0.45));
    const top = g.createLinearGradient(0, 0, 0, y(2.3));
    top.addColorStop(0, 'rgba(5,6,25,0.45)');
    top.addColorStop(1, 'rgba(5,6,25,0)');
    g.fillStyle = top;
    g.fillRect(0, 0, w, y(2.3));
  }, [0.5, 1 / H]);
}

function skyTex() {
  return canvasTex(1024, 768, (g, w, h) => {
    const grd = g.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, '#070b2a');
    grd.addColorStop(0.55, '#18205e');
    grd.addColorStop(0.85, '#3c3f8e');
    grd.addColorStop(1, '#6a5aa0');
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 420; i++) {
      const x = rand() * w, y = rand() * h * 0.8, r = rand() < 0.93 ? 0.6 + rand() * 0.9 : 1.6 + rand();
      g.fillStyle = `rgba(${215 + rand() * 40},${225 + rand() * 30},255,${0.35 + rand() * 0.65})`;
      g.beginPath();
      g.arc(x, y, r, 0, TAU);
      g.fill();
      if (r > 1.6) {
        g.fillRect(x - r * 3, y - 0.5, r * 6, 1);
        g.fillRect(x - 0.5, y - r * 3, 1, r * 6);
      }
    }
    // far hills and a sleeping town
    g.fillStyle = '#121540';
    g.beginPath();
    g.moveTo(0, h);
    for (let x = 0; x <= w; x += 8) g.lineTo(x, h * 0.86 - Math.sin(x * 0.006) * 30 - Math.sin(x * 0.017 + 1) * 12);
    g.lineTo(w, h);
    g.fill();
    g.fillStyle = '#0b0d2c';
    for (let x = 0; x < w;) {
      const bw = 18 + rand() * 40, bh = 20 + rand() * 60;
      g.fillRect(x, h * 0.92 - bh, bw, bh + h);
      for (let k = 0; k < 3; k++) {
        if (rand() < 0.5) continue;
        g.fillStyle = `rgba(255,${200 + rand() * 40},140,0.8)`;
        g.fillRect(x + 4 + rand() * (bw - 10), h * 0.92 - bh + 6 + rand() * (bh - 10), 3, 4);
        g.fillStyle = '#0b0d2c';
      }
      x += bw + rand() * 6;
    }
  });
}

function cloudTex(seed) {
  const r = makeRng(seed);
  const t = canvasTex(1024, 256, (g, w, h) => {
    for (let c = 0; c < 6; c++) {
      const cx = r() * w, cy = h * (0.35 + r() * 0.3), len = 140 + r() * 200;
      for (let i = 0; i < 26; i++) {
        const x = cx + (r() - 0.5) * len, y = cy + (r() - 0.5) * 34, rad = 20 + r() * 34;
        for (const dx of [-w, 0, w]) {  // wraps around
          const grd = g.createRadialGradient(x + dx, y, 0, x + dx, y, rad);
          grd.addColorStop(0, 'rgba(150,160,220,0.32)');
          grd.addColorStop(1, 'rgba(150,160,220,0)');
          g.fillStyle = grd;
          g.fillRect(x + dx - rad, y - rad, rad * 2, rad * 2);
        }
      }
    }
  });
  t.wrapT = THREE.ClampToEdgeWrapping;
  return t;
}

function blanketTex() {
  return canvasTex(512, 512, (g, w, h) => {
    g.fillStyle = C.peri;
    g.fillRect(0, 0, w, h);
    g.fillStyle = 'rgba(255,255,255,0.06)';
    for (let i = 0; i < w; i += 32) g.fillRect(i, 0, 16, h);  // quilting
    for (let i = 0; i < 18; i++) {
      const x = (i % 6) * 86 + 30 + ((Math.floor(i / 6) % 2) * 43), y = Math.floor(i / 6) * 170 + 50;
      g.fillStyle = i % 3 ? '#f4e9b0' : '#eef4ff';
      if (i % 3) starPath(g, x, y, 16);
      else crescentPath(g, x, y, 17);
      g.fill('evenodd');
      g.fillStyle = 'rgba(255,255,255,0.7)';
      g.beginPath();
      g.arc(x + 40, y + 70, 3, 0, TAU);
      g.fill();
    }
  }, [2, 2]);
}

function rugTex() {
  return canvasTex(1024, 1024, (g, w, h) => {
    const c = w / 2, ring = (r, col) => {
      g.fillStyle = col;
      g.beginPath();
      g.arc(c, c, r, 0, TAU);
      g.fill();
    };
    ring(512, '#5a67bd');
    for (let i = 0; i < 48; i++) {  // scalloped border
      const a = (i / 48) * TAU;
      g.fillStyle = '#7d8ad6';
      g.beginPath();
      g.arc(c + Math.cos(a) * 470, c + Math.sin(a) * 470, 30, 0, TAU);
      g.fill();
    }
    ring(452, '#a9b8f0');
    ring(430, '#8e9de6');
    ring(340, '#b3bfec');
    ring(318, '#cdd1ee');
    g.fillStyle = '#f2df8f';
    crescentPath(g, c - 30, c, 120, 0.45);
    g.fill('evenodd');
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * TAU;
      g.fillStyle = i % 2 ? '#f2df8f' : '#ffffff';
      starPath(g, c + Math.cos(a) * 385, c + Math.sin(a) * 385, i % 2 ? 22 : 14);
      g.fill();
    }
    for (let i = 0; i < 9000; i++) {  // tufts
      const a = rand() * TAU, r = Math.sqrt(rand()) * 505;
      g.fillStyle = rand() < 0.5 ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,40,0.08)';
      g.fillRect(c + Math.cos(a) * r, c + Math.sin(a) * r, 3, 3);
    }
  });
}

function screenTex() {
  return canvasTex(512, 320, (g, w, h) => {
    const grd = g.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, '#1b2a6e');
    grd.addColorStop(1, '#4b4f9e');
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#f3e7a8';
    crescentPath(g, 380, 90, 40);
    g.fill('evenodd');
    for (let i = 0; i < 60; i++) {
      g.fillStyle = 'rgba(255,255,255,0.7)';
      g.fillRect(rand() * w, rand() * h * 0.6, 1.5, 1.5);
    }
    g.fillStyle = 'rgba(230,235,255,0.92)';  // a chat window and a stream window
    g.fillRect(30, 40, 200, 180);
    g.fillStyle = '#c9b7f0';
    g.fillRect(30, 40, 200, 18);
    for (let i = 0; i < 7; i++) {
      g.fillStyle = pick(['#8fa0e8', '#e7a7c4', '#a7d4e8']);
      g.fillRect(42, 72 + i * 20, 40 + rand() * 140, 8);
    }
    g.fillStyle = 'rgba(20,24,60,0.9)';
    g.fillRect(250, 170, 220, 120);
    g.fillStyle = '#6fd8f0';
    g.fillRect(260, 270, 120, 6);
    g.fillStyle = 'rgba(240,240,255,0.9)';
    g.fillRect(0, h - 18, w, 18);
  });
}

function leafTex() {
  return canvasTex(128, 256, (g, w, h) => {
    const grd = g.createLinearGradient(0, h, 0, 0);
    grd.addColorStop(0, C.leafDark);
    grd.addColorStop(1, C.leaf);
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
    g.strokeStyle = 'rgba(190,240,210,0.45)';
    g.lineWidth = 3;
    g.beginPath();
    g.moveTo(w / 2, h);
    g.lineTo(w / 2, 0);
    g.stroke();
    g.lineWidth = 1.5;
    for (let i = 1; i < 8; i++) {
      g.beginPath();
      g.moveTo(w / 2, h - i * 30);
      g.lineTo(0, h - i * 30 - 26);
      g.moveTo(w / 2, h - i * 30);
      g.lineTo(w, h - i * 30 - 26);
      g.stroke();
    }
  });
}

function posterTex(kind) {
  return canvasTex(384, 512, (g, w, h) => {
    g.fillStyle = kind === 'moon' ? '#1a2052' : '#123a5c';
    g.fillRect(0, 0, w, h);
    if (kind === 'moon') {  // moon phases
      for (let i = 0; i < 5; i++) {
        const y = 70 + i * 90;
        g.fillStyle = '#f3e4a2';
        g.beginPath();
        g.arc(w / 2, y, 30, 0, TAU);
        g.fill();
        g.fillStyle = '#1a2052';
        g.beginPath();
        g.arc(w / 2 + (i - 2) * 22, y, 30, 0, TAU);
        if (i !== 2) g.fill();
      }
    } else {  // a jellyfish print
      for (let k = 0; k < 3; k++) {
        const x = 110 + k * 90, y = 140 + (k % 2) * 120, col = k % 2 ? '#f1a9d0' : '#8fe6f5';
        g.fillStyle = col;
        g.beginPath();
        g.ellipse(x, y, 44, 36, 0, Math.PI, TAU);
        g.fill();
        g.strokeStyle = col;
        g.lineWidth = 3;
        for (let t = -2; t <= 2; t++) {
          g.beginPath();
          g.moveTo(x + t * 14, y);
          for (let s = 1; s < 10; s++) g.lineTo(x + t * 14 + Math.sin(s * 0.9 + t) * 7, y + s * 16);
          g.stroke();
        }
      }
    }
    for (let i = 0; i < 40; i++) {
      g.fillStyle = 'rgba(255,255,255,0.6)';
      g.fillRect(rand() * w, rand() * h, 2, 2);
    }
  });
}

// ---- furniture, each placed by its obstacle rectangle (stage x0..x1, z0..z1) ----
function bed(r) {
  const g = new THREE.Group(), w = r.x1 - r.x0, l = r.z1 - r.z0, cx = (r.x0 + r.x1) / 2, cz = (r.z0 + r.z1) / 2;
  const paint = toon(C.paint);
  g.add(at(rbox(w - 0.05, 0.26, l - 0.1, 0.04, paint), cx, 0.2, cz + 0.03));
  for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    g.add(at(mesh(new THREE.CylinderGeometry(0.03, 0.025, 0.08, 12), toon(C.woodDark)), cx + sx * (w / 2 - 0.1), 0.04, cz + sz * (l / 2 - 0.12)));
  }
  g.add(at(rbox(w - 0.15, 0.22, l - 0.2, 0.07, toon(C.cream)), cx, 0.43, cz + 0.02));
  // headboard: an arch against the wall, with a quilted cushion panel
  const hb = new THREE.Shape();
  hb.moveTo(-w / 2, 0);
  hb.lineTo(-w / 2, 0.75);
  hb.absarc(0, 0.75, w / 2, Math.PI, 0, true);
  hb.lineTo(w / 2, 0);
  g.add(at(mesh(puffy(hb, 0.05, 0.025), paint), cx, 0.06, r.z0 + 0.05));
  const pad = new THREE.Shape();
  pad.moveTo(-w / 2 + 0.14, 0.5);
  pad.lineTo(-w / 2 + 0.14, 0.75);
  pad.absarc(0, 0.75, w / 2 - 0.14, Math.PI, 0, true);
  pad.lineTo(w / 2 - 0.14, 0.5);
  g.add(at(mesh(puffy(pad, 0.04, 0.03), toon('#7584d4')), cx, 0.06, r.z0 + 0.11));
  // blanket over the front two thirds, folded back at the top, draped over the sides
  const blanket = toon('#ffffff', { map: blanketTex() });
  const bl = (l - 0.2) * 0.68, bz = r.z1 - 0.1 - bl / 2;
  g.add(at(rbox(w - 0.08, 0.07, bl, 0.035, blanket), cx, 0.565, bz));
  for (const s of [-1, 1]) g.add(at(rbox(0.04, 0.3, bl, 0.02, blanket), cx + s * (w / 2 - 0.05), 0.43, bz));
  g.add(at(rbox(w - 0.06, 0.09, 0.05, 0.03, blanket), cx, 0.43, r.z1 - 0.07));
  g.add(at(rbox(w - 0.1, 0.09, 0.2, 0.045, toon(C.ice)), cx, 0.6, bz - bl / 2 + 0.08));
  // pillows and cushions
  const pz = r.z0 + 0.35;
  g.add(at(rbox(0.62, 0.15, 0.4, 0.07, toon(C.cream), 4), cx - 0.36, 0.62, pz)).children.at(-1).rotation.set(-0.35, 0.08, 0);
  g.add(at(rbox(0.62, 0.15, 0.4, 0.07, toon(C.ice), 4), cx + 0.36, 0.62, pz)).children.at(-1).rotation.set(-0.35, -0.1, 0);
  const moonCushion = at(mesh(puffy(crescentShape(0.2), 0.06, 0.04), toon(C.moon)), cx + 0.2, 0.72, pz + 0.24, 0.0);
  moonCushion.rotation.set(-0.2, 0.25, 0.5);
  g.add(moonCushion);
  const starCushion = at(mesh(puffy(starShape(0.17), 0.05, 0.035), toon(C.lilac)), cx - 0.3, 0.71, pz + 0.26);
  starCushion.rotation.set(-0.25, -0.2, -0.15);
  g.add(starCushion);
  g.add(jellyPlush(cx + 0.45, 0.6, r.z1 - 0.55));
  blob(g, cx, cz, w + 0.3, l + 0.25, 0.55);
  return g;
}

function jellyPlush(x, y, z) {
  const g = new THREE.Group();
  const pink = toon(C.pink);
  const bell = mesh(new THREE.SphereGeometry(0.11, 24, 12, 0, TAU, 0, Math.PI / 2), pink);
  bell.scale.y = 0.85;
  g.add(bell);
  g.add(at(mesh(new THREE.CylinderGeometry(0.11, 0.1, 0.03, 24), pink), 0, -0.01, 0));
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * TAU;
    const t = mesh(new THREE.CapsuleGeometry(0.014, 0.08, 4, 8), toon('#f6c4dc'));
    t.position.set(Math.cos(a) * 0.065, -0.05, Math.sin(a) * 0.065);
    t.rotation.set(Math.sin(a) * 0.6, 0, -Math.cos(a) * 0.6);
    g.add(t);
  }
  for (const s of [-1, 1]) g.add(at(mesh(new THREE.SphereGeometry(0.009, 8, 6), toon(C.ink)), s * 0.035, 0.035, 0.095));
  g.position.set(x, y + 0.06, z);
  g.rotation.set(-0.1, -0.5, 0.15);
  return g;
}

function sideTable(r, lights) {
  const g = new THREE.Group(), cx = (r.x0 + r.x1) / 2, cz = (r.z0 + r.z1) / 2, w = r.x1 - r.x0, d = r.z1 - r.z0;
  g.add(at(rbox(w, 0.5, d, 0.03, toon(C.paint)), cx, 0.25, cz));
  g.add(at(rbox(w - 0.06, 0.16, 0.02, 0.01, toon('#b7b2dc')), cx, 0.32, r.z1));
  g.add(at(mesh(new THREE.SphereGeometry(0.018, 10, 8), toon(C.wood)), cx, 0.32, r.z1 + 0.02));
  // the moon lamp
  g.add(at(mesh(new THREE.CylinderGeometry(0.05, 0.06, 0.03, 20), toon(C.wood)), cx, 0.515, cz));
  const moon = mesh(new THREE.SphereGeometry(0.095, 32, 20), glow(C.moon, 1.1, {
    map: canvasTex(256, 128, (gg, w2, h2) => {
      gg.fillStyle = '#ffffff';
      gg.fillRect(0, 0, w2, h2);
      for (let i = 0; i < 30; i++) {
        gg.fillStyle = `rgba(200,170,110,${0.15 + rand() * 0.25})`;
        gg.beginPath();
        gg.arc(rand() * w2, rand() * h2, 3 + rand() * 10, 0, TAU);
        gg.fill();
      }
    }),
  }), false, false);
  g.add(at(moon, cx, 0.625, cz));
  const light = new THREE.PointLight('#ffd89a', 0.35, 3.0, 2);  // she stands half a metre from it: more washes her face out
  light.position.set(cx + 0.2, 1.15, cz + 0.6);
  lights.push(light);
  blob(g, cx, cz, w + 0.2, d + 0.2, 0.5);
  return g;
}

function desk(r, lights) {
  const g = new THREE.Group(), x0 = r.x0 + 0.05, x1 = r.x1 - 0.02, dz0 = r.z0 + 0.02, dz1 = r.z0 + 0.72;
  const w = x1 - x0, cx = (x0 + x1) / 2, cz = (dz0 + dz1) / 2, d = dz1 - dz0;
  const wood = toon(C.wood), paint = toon(C.paint);
  g.add(at(rbox(w, 0.045, d, 0.018, wood), cx, 0.735, cz));
  g.add(at(rbox(0.42, 0.7, d - 0.04, 0.025, paint), x1 - 0.23, 0.36, cz));  // drawers
  for (let i = 0; i < 3; i++) {
    g.add(at(rbox(0.38, 0.19, 0.02, 0.01, toon('#bdb8e0')), x1 - 0.23, 0.14 + i * 0.22, dz1 - 0.01));
    g.add(at(rbox(0.12, 0.018, 0.02, 0.008, toon(C.wood)), x1 - 0.23, 0.2 + i * 0.22, dz1 + 0.005));
  }
  g.add(at(rbox(0.04, 0.7, d - 0.06, 0.015, paint), x0 + 0.04, 0.36, cz));
  // monitor
  const mx = cx - 0.1, mz = dz0 + 0.22;
  g.add(at(mesh(new THREE.CylinderGeometry(0.09, 0.1, 0.015, 24), toon('#2a2e4f')), mx, 0.765, mz));
  g.add(at(rbox(0.04, 0.22, 0.03, 0.01, toon('#2a2e4f')), mx, 0.87, mz - 0.02));
  g.add(at(rbox(0.68, 0.41, 0.035, 0.015, toon('#22263f')), mx, 1.15, mz));
  const screen = mesh(new THREE.PlaneGeometry(0.64, 0.37), glow('#ffffff', 0.7, { map: screenTex() }), false, false);
  g.add(at(screen, mx, 1.15, mz + 0.019));
  const glowLight = new THREE.PointLight('#8fb0ff', 0.25, 1.8, 2);
  glowLight.position.set(mx, 1.1, mz + 0.35);
  lights.push(glowLight);
  // keyboard, mouse, mug, a little cactus
  g.add(at(rbox(0.44, 0.022, 0.14, 0.008, toon(C.cream)), mx, 0.768, dz1 - 0.2));
  g.add(at(rbox(0.06, 0.025, 0.1, 0.02, toon(C.cream)), mx + 0.33, 0.768, dz1 - 0.2));
  const mug = new THREE.Group();
  mug.add(mesh(new THREE.CylinderGeometry(0.04, 0.036, 0.1, 20), toon(C.pink)));
  mug.add(at(mesh(new THREE.TorusGeometry(0.025, 0.008, 8, 16), toon(C.pink)), 0.045, 0, 0));
  g.add(at(mug, x0 + 0.18, 0.81, dz1 - 0.15, 0.6));
  g.add(at(mesh(new THREE.CylinderGeometry(0.045, 0.035, 0.07, 16), toon('#e7e2f5')), x1 - 0.12, 0.79, dz0 + 0.12));
  g.add(at(mesh(new THREE.CapsuleGeometry(0.03, 0.05, 6, 12), toon(C.leaf)), x1 - 0.12, 0.86, dz0 + 0.12));
  // desk lamp: warm accent
  const lx = x0 + 0.16, lz = dz0 + 0.14, brass = toon('#d9c08a');
  g.add(at(mesh(new THREE.CylinderGeometry(0.07, 0.08, 0.02, 24), brass), lx, 0.768, lz));
  const arm = mesh(new THREE.CylinderGeometry(0.01, 0.01, 0.42, 8), brass);
  arm.position.set(lx + 0.06, 0.96, lz + 0.03);
  arm.rotation.z = -0.3;
  g.add(arm);
  const shade = mesh(new THREE.ConeGeometry(0.09, 0.12, 24, 1, true), toon(C.moon, { side: THREE.DoubleSide }));
  shade.position.set(lx + 0.15, 1.15, lz + 0.05);
  shade.rotation.z = -0.5;
  g.add(shade);
  g.add(at(mesh(new THREE.SphereGeometry(0.03, 12, 8), glow('#ffd08a', 2.8), false, false), lx + 0.16, 1.12, lz + 0.05));
  const lamp = new THREE.PointLight('#ffb470', 1.3, 4.5, 2);
  lamp.position.set(lx + 0.3, 1.3, lz + 0.45);
  lights.push(lamp);
  // chair, turned a little toward the room
  g.add(chair(cx + 0.05, (r.z1 + dz1) / 2 + 0.02, -0.35));
  blob(g, cx, cz, w + 0.3, d + 0.3, 0.5);
  return g;
}

function chair(x, z, ry) {
  const g = new THREE.Group(), fabric = toon('#6f7fd0'), dark = toon('#2a2e4f');
  g.add(at(rbox(0.5, 0.09, 0.48, 0.04, fabric), 0, 0.48, 0));
  const back = at(rbox(0.46, 0.58, 0.08, 0.04, fabric), 0, 0.82, -0.24);
  back.rotation.x = -0.1;
  g.add(back);
  g.add(at(rbox(0.3, 0.12, 0.04, 0.03, toon(C.ice)), 0, 0.98, -0.19));
  g.add(at(mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.3, 12), dark), 0, 0.3, 0));
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * TAU, leg = rbox(0.28, 0.03, 0.05, 0.012, dark);
    leg.position.set(Math.cos(a) * 0.14, 0.07, Math.sin(a) * 0.14);
    leg.rotation.y = -a;
    g.add(leg);
    g.add(at(mesh(new THREE.SphereGeometry(0.028, 10, 8), dark), Math.cos(a) * 0.27, 0.03, Math.sin(a) * 0.27));
  }
  for (const s of [-1, 1]) g.add(at(rbox(0.05, 0.04, 0.3, 0.018, dark), s * 0.25, 0.66, -0.02));
  g.position.set(x, 0, z);
  g.rotation.y = ry;
  blob(g, 0, 0, 0.75, 0.75, 0.5);
  return g;
}

const leafGeo = (() => {
  const s = new THREE.Shape();
  s.moveTo(0, 0);
  s.bezierCurveTo(0.22, 0.2, 0.2, 0.7, 0, 1);
  s.bezierCurveTo(-0.2, 0.7, -0.22, 0.2, 0, 0);
  const geo = new THREE.ShapeGeometry(s, 12);
  const p = geo.attributes.position;
  for (let i = 0; i < p.count; i++) {  // curl the leaf: cupped across, arched along
    const x = p.getX(i), y = p.getY(i);
    p.setZ(i, 0.35 * y * y - 1.2 * x * x);
  }
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, p.getX(i) * 2 + 0.5, p.getY(i));
  geo.computeVertexNormals();
  return geo;
})();

function plant(x, z, size, potColor) {
  const g = new THREE.Group(), potH = 0.22 * size + 0.12;
  g.add(at(mesh(new THREE.CylinderGeometry(0.16 * size + 0.04, 0.12 * size + 0.03, potH, 28), toon(potColor)), 0, potH / 2, 0));
  g.add(at(mesh(new THREE.TorusGeometry(0.16 * size + 0.04, 0.018, 8, 28), toon(potColor)), 0, potH, 0)).children.at(-1).rotation.x = Math.PI / 2;
  g.add(at(mesh(new THREE.CircleGeometry(0.16 * size + 0.03, 24), toon('#3b2a26')), 0, potH - 0.02, 0)).children.at(-1).rotation.x = -Math.PI / 2;
  const leafMat = toon('#ffffff', { map: leafTex(), side: THREE.DoubleSide });
  const n = Math.round(9 + 6 * size);
  for (let i = 0; i < n; i++) {
    const a = i * 2.4 + rand() * 0.3, tilt = 0.25 + rand() * 0.75, len = (0.28 + rand() * 0.22) * size, hgt = potH + 0.02 + rand() * 0.45 * size;
    const stem = mesh(new THREE.CylinderGeometry(0.006, 0.008, hgt - potH + 0.1, 6), toon(C.leafDark), false);
    stem.position.set(0, (hgt + potH) / 2 - 0.05, 0);
    g.add(stem);
    const leaf = mesh(leafGeo, leafMat);
    leaf.scale.setScalar(len);
    leaf.position.set(Math.cos(a) * 0.02, hgt, Math.sin(a) * 0.02);
    leaf.rotation.set(0, -a + Math.PI / 2, 0, 'YXZ');
    leaf.rotateX(-(Math.PI / 2 - tilt));
    g.add(leaf);
  }
  g.position.set(x, 0, z);
  blob(g, 0, 0, 0.5 * size + 0.4, 0.5 * size + 0.4, 0.5);
  return g;
}

function bookshelf(r) {
  // stands against the stage -X wall, opening toward +X
  const g = new THREE.Group(), d = r.x1 - r.x0 - 0.03, l = r.z1 - r.z0 - 0.04, cx = r.x0 + d / 2 + 0.01, cz = (r.z0 + r.z1) / 2;
  const H = 1.78, wood = toon(C.wood), shelves = [0.06, 0.46, 0.86, 1.26];
  for (const s of [-1, 1]) g.add(at(rbox(d, H, 0.035, 0.012, wood), cx, H / 2, cz + s * (l / 2 - 0.018)));
  g.add(at(rbox(d + 0.02, 0.04, l + 0.03, 0.015, wood), cx, H, cz));
  g.add(at(mesh(new THREE.PlaneGeometry(l, H), toon('#5b3f31')), r.x0 + 0.012, H / 2, cz, Math.PI / 2));
  for (const y of shelves) g.add(at(rbox(d, 0.03, l - 0.05, 0.01, wood), cx, y, cz));
  const spines = ['#7f8fd6', '#a7c4f2', '#f1e3a0', '#c49bd8', '#e7a7c4', '#5c6bc0', '#e9e4f5', '#8fd3e0', '#4c5aa8'];
  const band = canvasTex(32, 128, (gg, w, h) => {
    gg.fillStyle = '#fff';
    gg.fillRect(0, 0, w, h);
    gg.fillStyle = 'rgba(255,255,255,0.0)';
    gg.fillStyle = 'rgba(40,30,60,0.25)';
    gg.fillRect(0, 14, w, 6);
    gg.fillRect(0, h - 22, w, 6);
  });
  shelves.slice(0, 3).forEach((y, si) => {
    let z = cz - l / 2 + 0.06;
    const end = cz + l / 2 - (si === 1 ? 0.45 : 0.15);
    while (z < end) {
      const t = 0.025 + rand() * 0.035, h = 0.22 + rand() * 0.11, dd = 0.17 + rand() * 0.06;
      const b = rbox(dd, h, t, 0.006, toon(pick(spines), { map: band }), 2);
      b.position.set(r.x0 + 0.04 + dd / 2, y + 0.015 + h / 2, z + t / 2);
      if (rand() < 0.08) b.rotation.x = 0.18;
      g.add(b);
      z += t + 0.004;
    }
  });
  // small things: a star jar, a crescent figure, a plush, a candle on the top shelf
  const jar = mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.16, 20), new THREE.MeshBasicMaterial({ color: '#cfe3ff', transparent: true, opacity: 0.25, depthWrite: false }), false, false);
  g.add(at(jar, cx, 0.95, cz + l / 2 - 0.25));
  for (let i = 0; i < 9; i++) {
    const s = mesh(new THREE.ShapeGeometry(starShape(0.016)), glow(C.moon, 2.2, { side: THREE.DoubleSide }), false, false);
    s.position.set(cx + (rand() - 0.5) * 0.07, 0.89 + rand() * 0.1, cz + l / 2 - 0.25 + (rand() - 0.5) * 0.07);
    s.rotation.set(rand() * 3, rand() * 3, 0);
    g.add(s);
  }
  g.add(at(mesh(puffy(crescentShape(0.08), 0.02, 0.012), toon(C.moon)), cx, 1.4, cz - 0.25, Math.PI / 2));
  g.add(at(mesh(new THREE.SphereGeometry(0.07, 20, 14), toon(C.ice)), cx, 1.35, cz + 0.2));
  g.add(jellyPlush(cx, 0.48, cz + l / 2 - 0.22));
  g.add(at(mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.12, 16), toon(C.cream)), cx, 1.34, cz + 0.45));
  blob(g, cx, cz, d + 0.4, l + 0.2, 0.5);
  return g;
}

function tank(r, lights, anim) {
  const g = new THREE.Group(), cx = (r.x0 + r.x1) / 2 + 0.02, cz = (r.z0 + r.z1) / 2, w = r.x1 - r.x0, d = r.z1 - r.z0;
  const base = 0.62, R = Math.min(w, d) / 2 - 0.04, TH = 0.85;
  const cabinet = at(rbox(w - 0.04, base, d - 0.04, 0.03, toon(C.paint)), cx, base / 2, cz);
  cabinet.receiveShadow = false;  // the fill grazes it: a stray line of shadow, and her shadow never reaches it
  g.add(cabinet);
  g.add(at(rbox(0.02, base - 0.14, d - 0.16, 0.008, toon('#b7b2dc')), r.x0 + 0.01, base / 2, cz));
  const metal = toon('#8f9bd8');
  g.add(at(mesh(new THREE.CylinderGeometry(R + 0.02, R + 0.03, 0.06, 40), metal), cx, base + 0.03, cz));
  g.add(at(mesh(new THREE.CylinderGeometry(R + 0.02, R + 0.02, 0.05, 40), metal), cx, base + TH + 0.025, cz));
  g.add(at(mesh(new THREE.TorusGeometry(R + 0.005, 0.012, 8, 40), glow('#6fe8ff', 1.9)), cx, base + 0.065, cz)).children.at(-1).rotation.x = Math.PI / 2;
  const water = canvasTex(4, 256, (gg, w2, h2) => {
    const grd = gg.createLinearGradient(0, 0, 0, h2);
    grd.addColorStop(0, '#7fe9ff');
    grd.addColorStop(1, '#0d3c6e');
    gg.fillStyle = grd;
    gg.fillRect(0, 0, w2, h2);
  });
  const waterMat = new THREE.MeshBasicMaterial({ map: water, color: new THREE.Color(0.75, 0.85, 1.0), transparent: true, opacity: 0.62, depthWrite: false });
  const inside = mesh(new THREE.CylinderGeometry(R, R, TH, 40, 1, true), waterMat.clone(), false, false);
  inside.material.side = THREE.BackSide;
  g.add(at(inside, cx, base + 0.06 + TH / 2 - 0.03, cz));
  g.add(at(mesh(new THREE.CircleGeometry(R, 40), toon('#c9c3e6')), cx, base + 0.065, cz)).children.at(-1).rotation.x = -Math.PI / 2;
  const front = mesh(new THREE.CylinderGeometry(R, R, TH, 40, 1, true), waterMat, false, false);
  front.renderOrder = 3;
  g.add(at(front, cx, base + 0.06 + TH / 2 - 0.03, cz));
  // jellyfish: bell, inner glow, trailing tentacles
  const jellies = [];
  for (let i = 0; i < 5; i++) {
    const col = i % 2 ? '#ff8fd0' : '#7ff0ff', j = new THREE.Group();
    const bell = new THREE.Mesh(new THREE.SphereGeometry(0.06, 24, 12, 0, TAU, 0, Math.PI / 2),
      glow(col, 1.5, { transparent: true, opacity: 0.75, blending: THREE.AdditiveBlending, depthWrite: false }));
    const core = new THREE.Mesh(new THREE.SphereGeometry(0.03, 16, 8, 0, TAU, 0, Math.PI / 2), glow(col, 2.2, { transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    j.add(bell, core);
    const pts = new Float32Array(6 * 10 * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    const idx = [];
    for (let t = 0; t < 6; t++) for (let s = 0; s < 9; s++) idx.push(t * 10 + s, t * 10 + s + 1);
    geo.setIndex(idx);
    const tent = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: new THREE.Color(col).multiplyScalar(1.6), transparent: true, opacity: 0.4, blending: THREE.AdditiveBlending, depthWrite: false }));
    tent.frustumCulled = false;
    j.add(tent);
    j.renderOrder = 4;
    j.scale.setScalar(0.75 + rand() * 0.5);
    const home = new THREE.Vector3(cx + (rand() - 0.5) * R * 0.9, base + 0.3 + rand() * 0.4, cz + (rand() - 0.5) * R * 0.9);
    jellies.push({ j, bell, pts, geo, home, phase: rand() * TAU, speed: 0.4 + rand() * 0.3 });
    g.add(j);
  }
  const light = new THREE.PointLight('#5fd8ff', 1.2, 3.6, 2);
  const tint = light.color.clone();
  light.position.set(cx - 0.6, base + 0.7, cz);
  lights.push(light);
  blob(g, cx, cz, w + 0.3, d + 0.3, 0.5);
  anim.push((t) => {
    light.color.copy(tint).multiplyScalar(1 + 0.125 * Math.sin(t * 0.8));  // its strength is the light choice's to set
    for (const q of jellies) {
      const ph = t * q.speed + q.phase, pulse = 0.5 + 0.5 * Math.sin(ph * 3);
      q.j.position.set(q.home.x + Math.sin(ph * 0.7) * 0.03, q.home.y + Math.sin(ph) * 0.1, q.home.z + Math.cos(ph * 0.6) * 0.03);
      q.bell.scale.set(1 + 0.12 * pulse, 0.85 - 0.15 * pulse, 1 + 0.12 * pulse);
      for (let k = 0; k < 6; k++) {
        const a = (k / 6) * TAU;
        for (let s = 0; s < 10; s++) {
          const o = (k * 10 + s) * 3, sway = Math.sin(ph * 2 - s * 0.5 + k * 1.7) * 0.006 * s;
          q.pts[o] = Math.cos(a) * 0.04 + sway * Math.cos(a + 1);
          q.pts[o + 1] = -s * (0.016 + 0.004 * (k % 3));
          q.pts[o + 2] = Math.sin(a) * 0.04 + sway * Math.sin(a + 1);
        }
      }
      q.geo.attributes.position.needsUpdate = true;
    }
  });
  return g;
}

// ---- the room ----
export function buildRoom(scene, desc, renderer) {
  const [W, D, H] = desc.size, room = new THREE.Group(), lights = [], anim = [];
  scene.add(room);
  const rect = (name) => {
    const o = desc.obstacles.find((b) => b.name === name);
    return o && { x0: -o.max[0], x1: -o.min[0], z0: o.min[1], z1: o.max[1] };
  };
  const back = -D / 2;

  // floor, reaching a little past the open fourth wall
  const floorTex = woodFloorTex();
  floorTex.repeat.set(W / 1.6, (D + 3) / 1.6);
  const floor = mesh(new THREE.PlaneGeometry(W, D + 3), soft('#ffffff', { map: floorTex }), false);
  floor.rotation.x = -Math.PI / 2;
  floor.position.z = 1.5;
  room.add(floor);
  // floor darkening along the walls
  const edge = canvasTex(4, 128, (g, w, h) => {
    const grd = g.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, 'rgba(0,0,0,0.6)');
    grd.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
  });
  for (const [len, x, z, ry] of [[W, 0, back, 0], [D, -W / 2, 0, Math.PI / 2], [D, W / 2, 0, -Math.PI / 2]]) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(len, 0.6), new THREE.MeshBasicMaterial({ map: edge, color: '#05040f', transparent: true, depthWrite: false }));
    m.rotation.set(-Math.PI / 2, ry, 0, 'YXZ');  // lie flat, then face the wall
    m.position.set(x + Math.sin(ry) * 0.3, 0.003, z + Math.cos(ry) * 0.3);
    m.renderOrder = 1;
    room.add(m);
  }

  // walls: the back one has a window
  const win = { x0: -0.75, x1: 0.95, y0: 0.85, y1: 2.3 };
  const wallMat = soft('#ffffff', { map: wallTex(H) });
  const wallGeo = (w, hole) => {
    const s = new THREE.Shape();
    s.moveTo(-w / 2, 0);
    s.lineTo(w / 2, 0);
    s.lineTo(w / 2, H);
    s.lineTo(-w / 2, H);
    if (hole) {
      const p = new THREE.Path();
      p.moveTo(hole.x0, hole.y0);
      p.lineTo(hole.x0, hole.y1);
      p.lineTo(hole.x1, hole.y1);
      p.lineTo(hole.x1, hole.y0);
      s.holes.push(p);
    }
    return new THREE.ShapeGeometry(s);
  };
  // walls take no shadow map: the fill grazes the side walls and would draw the frustum edge on them
  room.add(at(mesh(wallGeo(W, win), wallMat, false, false), 0, 0, back));
  room.add(at(mesh(wallGeo(D), wallMat, false, false), -W / 2, 0, 0, Math.PI / 2));
  room.add(at(mesh(wallGeo(D), wallMat, false, false), W / 2, 0, 0, -Math.PI / 2));
  const ceil = mesh(new THREE.PlaneGeometry(W, D), soft('#141840'), false);
  ceil.rotation.x = Math.PI / 2;
  ceil.position.y = H;
  room.add(ceil);
  // trim: baseboards, chair rail, crown
  const trim = toon(C.trim);
  for (const [y, hgt, dep] of [[0.06, 0.12, 0.025], [0.9, 0.04, 0.03], [H - 0.04, 0.08, 0.05]]) {
    room.add(at(rbox(W, hgt, dep, 0.01, trim), 0, y, back + dep / 2));
    for (const s of [-1, 1]) room.add(at(rbox(D, hgt, dep, 0.01, trim), s * (W / 2 - dep / 2), y, 0, Math.PI / 2));
  }

  // the window: deep reveal, painted frame, mullions, sill, the night outside, curtains
  const wx = (win.x0 + win.x1) / 2, wy = (win.y0 + win.y1) / 2, ww = win.x1 - win.x0, wh = win.y1 - win.y0, depth = 0.18;
  const reveal = soft('#3a4488');
  room.add(at(mesh(new THREE.PlaneGeometry(ww, depth), reveal, false), wx, win.y1, back - depth / 2)).children.at(-1).rotation.x = Math.PI / 2;
  room.add(at(mesh(new THREE.PlaneGeometry(ww, depth), reveal, false), wx, win.y0, back - depth / 2)).children.at(-1).rotation.x = -Math.PI / 2;
  room.add(at(mesh(new THREE.PlaneGeometry(depth, wh), reveal, false), win.x0, wy, back - depth / 2, Math.PI / 2));
  room.add(at(mesh(new THREE.PlaneGeometry(depth, wh), reveal, false), win.x1, wy, back - depth / 2, -Math.PI / 2));
  const frame = toon(C.paint), fz = back - depth + 0.03;
  room.add(at(rbox(ww, 0.05, 0.05, 0.015, frame), wx, win.y1 - 0.025, fz));
  room.add(at(rbox(ww, 0.05, 0.05, 0.015, frame), wx, win.y0 + 0.025, fz));
  room.add(at(rbox(0.05, wh, 0.05, 0.015, frame), win.x0 + 0.025, wy, fz));
  room.add(at(rbox(0.05, wh, 0.05, 0.015, frame), win.x1 - 0.025, wy, fz));
  room.add(at(rbox(0.035, wh, 0.04, 0.012, frame), wx, wy, fz));
  room.add(at(rbox(ww, 0.035, 0.04, 0.012, frame), wx, win.y0 + wh * 0.66, fz));
  room.add(at(rbox(ww + 0.2, 0.05, 0.26, 0.018, frame), wx, win.y0 - 0.02, back - depth + 0.13));
  room.add(at(mesh(new THREE.CylinderGeometry(0.04, 0.032, 0.07, 16), toon(C.pink)), win.x1 - 0.2, win.y0 + 0.04, back + 0.0));
  room.add(at(mesh(new THREE.CapsuleGeometry(0.025, 0.05, 6, 10), toon(C.leaf)), win.x1 - 0.2, win.y0 + 0.11, back + 0.0));
  room.add(at(mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.06, 16), glow('#ffcf8a', 2.0)), win.x0 + 0.22, win.y0 + 0.035, back - 0.02));
  const skyZ = back - 1.2;
  room.add(at(new THREE.Mesh(new THREE.PlaneGeometry(5.5, 3.2), new THREE.MeshBasicMaterial({ map: skyTex() })), wx, 1.45, skyZ));
  const moonTex = canvasTex(256, 256, (g, w, h) => {
    const halo = g.createRadialGradient(w / 2, h / 2, 40, w / 2, h / 2, w / 2);
    halo.addColorStop(0, 'rgba(255,240,190,0.35)');
    halo.addColorStop(1, 'rgba(255,240,190,0)');
    g.fillStyle = halo;
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#fff';
    crescentPath(g, w / 2, h / 2, 56, 0.4);
    g.fill('evenodd');
  });
  room.add(at(new THREE.Mesh(new THREE.PlaneGeometry(0.75, 0.75), glow('#fff1c2', 3.0, { map: moonTex, transparent: true, depthWrite: false })), wx + 0.45, 1.95, skyZ + 0.05));
  const clouds = [cloudTex(3), cloudTex(5)].map((map, i) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(5.5, 1.4), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false, opacity: i ? 0.6 : 0.9 }));
    m.position.set(wx, 1.55 + i * 0.5, skyZ + 0.1 + i * 0.05);
    room.add(m);
    return m;
  });
  anim.push((t) => {
    clouds[0].material.map.offset.x = t * 0.004;
    clouds[1].material.map.offset.x = t * 0.0025 + 0.3;
  });
  const curtainTex = canvasTex(256, 256, (g, w, h) => {
    g.fillStyle = '#ffffff';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 10; i++) {
      g.fillStyle = 'rgba(255,245,200,0.9)';
      starPath(g, (i % 4) * 64 + 32 + (Math.floor(i / 4) % 2) * 32, Math.floor(i / 4) * 90 + 40, 7);
      g.fill();
    }
  }, [3, 4]);
  const curtainMat = toon('#5c68ae', { map: curtainTex, side: THREE.DoubleSide });
  const curtains = [];
  for (const s of [-1, 1]) {
    const cw = 0.5, ch = 2.0, geo = new THREE.PlaneGeometry(cw, ch, 36, 12), p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i), gather = 0.6 + 0.4 * ((y + ch / 2) / ch);  // gathered toward the tie at 1/3 height
      p.setX(i, x * (y < -0.25 ? 1 : gather));
      p.setZ(i, Math.sin((x / cw) * 26) * 0.028);
    }
    geo.computeVertexNormals();
    const c = mesh(geo, curtainMat);
    c.position.set(s < 0 ? win.x0 - 0.12 : win.x1 + 0.12, 2.45 - ch / 2, back + 0.09);
    room.add(c);
    curtains.push(c);
  }
  const rod = mesh(new THREE.CylinderGeometry(0.014, 0.014, ww + 0.9, 12), toon('#d9c08a'));
  rod.rotation.z = Math.PI / 2;
  room.add(at(rod, wx, 2.47, back + 0.1));
  for (const s of [-1, 1]) room.add(at(mesh(new THREE.SphereGeometry(0.03, 12, 10), toon('#d9c08a')), wx + s * (ww / 2 + 0.45), 2.47, back + 0.1));

  // furniture from the obstacles
  const place = { bed, side_table: sideTable, desk, tank, shelf: bookshelf };
  for (const o of desc.obstacles) {
    const r = rect(o.name);
    if (place[o.name]) room.add(place[o.name](r, lights, anim));
    else if (o.name.startsWith('plant')) {
      const big = o.name === 'plant_front';
      room.add(plant((r.x0 + r.x1) / 2, (r.z0 + r.z1) / 2, big ? 1.5 : 1.15, big ? '#7f79ad' : '#7f8fd6'));
    }
  }

  // the round rug in the middle
  const rugR = 1.25, rug = new THREE.Group();
  rug.add(at(mesh(new THREE.CircleGeometry(rugR, 96), soft('#ffffff', { map: rugTex() }), false), 0, 0.012, 0)).children.at(-1).rotation.x = -Math.PI / 2;
  rug.add(at(mesh(new THREE.CylinderGeometry(rugR, rugR + 0.01, 0.012, 96, 1, true), toon('#4a56a8'), false), 0, 0.006, 0));
  rug.position.set(0.0, 0, 0.35);
  room.add(rug);

  // wall decor: a glowing crescent and stars over the bed, two framed prints
  const bedR = rect('bed');
  if (bedR) {
    const bx = (bedR.x0 + bedR.x1) / 2;
    room.add(at(mesh(new THREE.ShapeGeometry(crescentShape(0.2)), glow('#ffe9a8', 2.6), false, false), bx + 0.1, 2.05, back + 0.01)).children.at(-1).rotation.z = 0.4;
    for (const [dx, dy, s] of [[-0.35, 0.15, 0.06], [-0.2, -0.1, 0.04], [0.42, 0.22, 0.05], [0.5, -0.12, 0.035]]) {
      room.add(at(mesh(new THREE.ShapeGeometry(starShape(s)), glow('#d8e4ff', 1.9), false, false), bx + dx, 2.05 + dy, back + 0.01));
    }
  }
  const framed = (kind, x, y, z, ry) => {
    const f = new THREE.Group();
    f.add(rbox(0.46, 0.6, 0.03, 0.01, toon(C.paint)));
    f.add(at(mesh(new THREE.PlaneGeometry(0.4, 0.53), toon('#ffffff', { map: posterTex(kind) }), false), 0, 0, 0.017));
    room.add(at(f, x, y, z, ry));
  };
  framed('moon', -W / 2 + 0.02, 1.6, -1.25, Math.PI / 2);
  framed('jelly', W / 2 - 0.02, 1.62, -1.05, -Math.PI / 2);
  // glow-in-the-dark stars on the ceiling
  for (let i = 0; i < 12; i++) {
    const s = mesh(new THREE.ShapeGeometry(starShape(0.03 + rand() * 0.03)), glow('#c8f0d8', 0.35), false, false);
    s.rotation.x = Math.PI / 2;
    s.rotation.z = rand() * TAU;
    s.position.set((rand() - 0.5) * W * 0.9, H - 0.005, back + rand() * D * 0.8);
    room.add(s);
  }

  // string lights along the top of the back wall, drooping in three swags
  const bulbs = [], wire = [];
  const swags = 3, perSwag = 14, top = H - 0.18;
  for (let k = 0; k < swags; k++) {
    for (let i = 0; i <= perSwag; i++) {
      const u = i / perSwag, x = -W / 2 + 0.15 + ((k + u) / swags) * (W - 0.3), y = top - Math.sin(u * Math.PI) * 0.22;
      wire.push(new THREE.Vector3(x, y, back + 0.05));
      if (i > 0 && i < perSwag) bulbs.push(new THREE.Vector3(x, y - 0.025, back + 0.06));
    }
  }
  room.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(wire), new THREE.LineBasicMaterial({ color: '#0a0c22' })));
  const bulbMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.02, 10, 8), new THREE.MeshBasicMaterial({ toneMapped: false }), bulbs.length);
  const bulbBase = bulbs.map((_, i) => new THREE.Color(i % 4 === 3 ? '#bcd6ff' : '#ffd88c'));
  const m4 = new THREE.Matrix4(), tmpC = new THREE.Color();
  bulbs.forEach((p, i) => {
    bulbMesh.setMatrixAt(i, m4.makeTranslation(p.x, p.y, p.z));
    bulbMesh.setColorAt(i, bulbBase[i]);
  });
  room.add(bulbMesh);
  anim.push((t) => {
    for (let i = 0; i < bulbs.length; i++) {
      bulbMesh.setColorAt(i, tmpC.copy(bulbBase[i]).multiplyScalar(2.3 + 0.6 * Math.sin(t * 1.3 + i * 2.1)));
    }
    bulbMesh.instanceColor.needsUpdate = true;
  });

  // floating motes
  const N = 110, mp = new Float32Array(N * 3), mc = new Float32Array(N * 3), seeds = [];
  for (let i = 0; i < N; i++) {
    seeds.push([(rand() - 0.5) * W * 0.95, 0.2 + rand() * (H - 0.4), back + rand() * D, rand() * TAU, 0.3 + rand() * 0.7]);
    const c = new THREE.Color(rand() < 0.6 ? '#fff0b8' : '#bcdcff');
    mc.set([c.r, c.g, c.b], i * 3);
  }
  const moteGeo = new THREE.BufferGeometry();
  moteGeo.setAttribute('position', new THREE.BufferAttribute(mp, 3));
  moteGeo.setAttribute('color', new THREE.BufferAttribute(mc, 3));
  const moteTex = canvasTex(64, 64, (g, w, h) => {
    const grd = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    grd.addColorStop(0, 'rgba(255,255,255,1)');
    grd.addColorStop(0.25, 'rgba(255,255,255,0.6)');
    grd.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = grd;
    g.fillRect(0, 0, w, h);
  });
  const motes = new THREE.Points(moteGeo, new THREE.PointsMaterial({ size: 0.035, map: moteTex, vertexColors: true, transparent: true,
    opacity: 0.75, blending: THREE.AdditiveBlending, depthWrite: false }));
  motes.frustumCulled = false;
  room.add(motes);
  anim.push((t) => {
    for (let i = 0; i < N; i++) {
      const [x, y, z, ph, sp] = seeds[i];
      mp[i * 3] = x + Math.sin(t * 0.13 * sp + ph) * 0.25;
      mp[i * 3 + 1] = y + Math.sin(t * 0.21 * sp + ph * 2) * 0.18;
      mp[i * 3 + 2] = z + Math.cos(t * 0.11 * sp + ph) * 0.25;
    }
    moteGeo.attributes.position.needsUpdate = true;
  });

  // lights: cool moonlight from the window, a soft front fill that keeps her face lit (it casts her shadow),
  // a rim from behind, a dim navy ambient; warm and cyan accents come from the props above
  scene.add(new THREE.HemisphereLight('#7f8cd8', '#2a2140', 0.9));
  const moonKey = new THREE.DirectionalLight('#b4c4ff', 1.6);
  moonKey.position.set(wx + 1.2, 3.4, back - 3.0);
  moonKey.target.position.set(-0.3, 0.6, 0.6);
  const fill = new THREE.DirectionalLight('#fff3ea', 1.9);
  fill.position.set(1.4, 3.6, 6.5);
  fill.target.position.set(0, 0.8, 0);
  fill.castShadow = true;
  fill.shadow.mapSize.set(2048, 2048);
  Object.assign(fill.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6, near: 1, far: 18 });
  fill.shadow.bias = -0.001;
  fill.shadow.normalBias = 0.04;
  fill.shadow.radius = 5;
  const rim = new THREE.DirectionalLight('#a6b8ff', 1.4);
  rim.position.set(-2.5, 2.6, back - 1.0);
  rim.target.position.set(0, 1.0, 0.4);
  for (const l of [moonKey, fill, rim]) scene.add(l, l.target);
  for (const l of lights) scene.add(l);
  scene.background = new THREE.Color('#0b0f24');

  let time = 0;
  return {
    group: room,
    update(dt) {
      time += dt;
      for (const f of anim) f(time);
    },
  };
}
