// SPDX-License-Identifier: Apache-2.0
// Another program's window that shows the page in a frame: it is told how the stage is doing and may set the view
// (docs/live.md, "In another program's window"). On only in a frame, and only for the page of this machine that the
// address names: ?host=http://127.0.0.1:<port>
const asked = new URLSearchParams(location.search).get('host');
const local = () => { try { const url = new URL(asked); return url.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(url.hostname) && url.origin; } catch { return false; } };
export const host = parent !== window && local() || null;
export const say = (type, more) => { if (host) parent.postMessage({ type, ...more }, host); };
export const hear = (f) => host && addEventListener('message', (e) => {
  if (e.source === parent && e.origin === host && typeof e.data?.type === 'string') f(e.data);
});
// What stops the page before she is ready (index.html puts it on the page).
addEventListener('unloaded', (e) => say('error', { what: 'load', message: e.detail }), { once: true });

// Joins the host to the open Atelier. What it chooses is this page's only: held() keeps it out of what the browser
// remembers for the owner's own.
export function openHost(api, held) {
  if (!host) return;
  const now = () => ({ camera: api.view.name, light: api.lights[api.light], background: api.background, panel: api.panel !== 'hidden',
    expression: api.face, resting: api.resting, has: { camera: api.cams, light: api.lights, background: api.backgrounds, expression: api.faces } });
  let told = '';
  function tell() {
    const view = now(), text = JSON.stringify(view);
    if (text !== told) say('view', view);
    told = text;
  }
  const set = {
    camera: (name) => api.camera(name),
    light: (name) => api.setLight(api.lights.indexOf(name)),
    background: (name) => api.setBackground(name),
    expression: (name) => name !== api.face && api.wearFace(name ?? api.face),
  };
  hear((message) => {
    if (message.type === 'rest') api.rest(!!message.on);
    if (message.type !== 'view') return;
    const { has } = now();
    for (const [what, run] of Object.entries(set)) {
      const name = message[what];
      if (name === undefined) continue;
      if (has[what].includes(name) || (what === 'expression' && name === null)) held(() => run(name));
      else say('error', { what: 'view', message: `There is no ${what} called ${name}.` });
    }
    if (message.panel !== undefined) held(() => api.setPanel(message.panel ? 'shown' : 'hidden'));
  });
  api.onChange(() => queueMicrotask(tell));  // once for all that one message changes
  tell();
}
