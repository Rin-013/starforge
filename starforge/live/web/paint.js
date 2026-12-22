// SPDX-License-Identifier: Apache-2.0
// The drawn room's colours, materials, outlines and painted textures (room.js puts them on its furniture).
import * as THREE from 'three';

export function makeRng(seed) {  // mulberry32: the same room every load
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const rand = makeRng(7);
export const pick = (a) => a[Math.floor(rand() * a.length)];
export const TAU = Math.PI * 2;

// ---- palette (sRGB) ----
export const C = {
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

export function soft(color, opts = {}) {
  return new THREE.MeshToonMaterial({ color, gradientMap: SOFT, ...opts });
}

export function toon(color, opts = {}) {
  return new THREE.MeshToonMaterial({ color, gradientMap: TOON, ...opts });
}
export function glow(color, strength, opts = {}) {  // unlit, HDR: above 1 it blooms
  return new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(strength), toneMapped: false, ...opts });
}

export function canvasTex(w, h, draw, repeat = [1, 1]) {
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

export function starPath(g, x, y, r, inner = 0.45, points = 5) {
  g.beginPath();
  for (let i = 0; i < points * 2; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / points, k = i % 2 ? r * inner : r;
    g.lineTo(x + Math.cos(a) * k, y + Math.sin(a) * k);
  }
  g.closePath();
}
export function crescentPath(g, x, y, r, cut = 0.42) {
  g.beginPath();
  g.arc(x, y, r, 0, TAU);
  g.moveTo(x + r * cut + r * 0.85, y);
  g.arc(x + r * cut, y - r * 0.12, r * 0.85, 0, TAU, true);
}

export function starShape(r, inner = 0.48) {
  const s = new THREE.Shape();
  for (let i = 0; i < 10; i++) {
    const a = Math.PI / 2 + (i * Math.PI) / 5, k = i % 2 ? r * inner : r;
    i ? s.lineTo(Math.cos(a) * k, Math.sin(a) * k) : s.moveTo(Math.cos(a) * k, Math.sin(a) * k);
  }
  return s;
}
export function crescentShape(R, d = 0.5 * R, r2 = 0.85 * R, n = 40) {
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
export function puffy(shape, depth, bevel) {  // a soft extruded shape, centred on its depth
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel,
    bevelSegments: 4, curveSegments: 24 });
  g.translate(0, 0, -depth / 2);
  return g;
}

// ---- textures ----
export function woodFloorTex() {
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

export function wallTex(H) {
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

export function skyTex() {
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

export function cloudTex(seed) {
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

export function blanketTex() {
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

export function rugTex() {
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

export function screenTex() {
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

export function leafTex() {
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

export function posterTex(kind) {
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
