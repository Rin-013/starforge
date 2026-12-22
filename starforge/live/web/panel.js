// SPDX-License-Identifier: Apache-2.0
// The Atelier's controls: a small dock at the foot of the picture that fades while the pointer rests. Every control is
// a plain button, so Tab, Enter and a screen reader work; the letters and digits below work with the dock hidden too.
const LINGER = 3000;  // ms the dock stays after the pointer last moved
const STYLE = `
#dock { position: fixed; left: 0; right: 0; bottom: 18px; margin: 0 auto; width: fit-content; display: flex; flex-direction: column-reverse;
  align-items: center; gap: 8px; max-width: calc(100vw - 24px); font: 500 13px/1.3 system-ui, "Segoe UI", sans-serif; color: #e8ebff;
  transition: opacity .35s; }
#dock.away { opacity: 0; pointer-events: none; }
#dock.away:focus-within { opacity: 1; pointer-events: auto; }
body[data-panel=hidden] #dock { display: none; }
#dock .bar, #dock .sheet { background: rgb(17 20 42 / .84); border: 1px solid rgb(174 188 255 / .16); border-radius: 14px;
  box-shadow: 0 6px 28px rgb(4 6 20 / .35); }
#dock .bar { display: flex; flex-wrap: wrap; justify-content: center; gap: 2px; padding: 4px; }
#dock .sheet { display: flex; flex-direction: column; gap: 10px; padding: 12px 14px; max-width: min(620px, calc(100vw - 48px));
  max-height: min(46vh, 420px); overflow: auto; }
#dock .sheet[hidden], #stats[hidden] { display: none; }
#dock h2 { margin: 0 0 5px; font: inherit; font-size: 12px; color: #a4accf; }
#dock .row { display: flex; flex-wrap: wrap; gap: 4px; }
#dock button { font: inherit; color: inherit; background: none; border: 0; border-radius: 10px; padding: 7px 11px; cursor: pointer;
  white-space: nowrap; transition: background .15s; }
#dock .sheet button { background: rgb(174 188 255 / .09); }
#dock button:hover { background: rgb(174 188 255 / .2); }
#dock button:focus-visible { outline: 2px solid #c3ceff; outline-offset: 1px; }
#dock button[aria-pressed=true], #dock button[aria-expanded=true] { background: #c3ceff; color: #14172f; }
#dock kbd { font: inherit; font-size: 11px; opacity: .6; margin-left: 6px; }
#stats { position: fixed; left: 14px; top: 12px; margin: 0; padding: 7px 11px; border-radius: 10px; background: rgb(17 20 42 / .78);
  color: #d5dbfa; font: 12px/1.5 ui-monospace, Consolas, monospace; white-space: pre; pointer-events: none; }
@media (hover: none) { #dock kbd { display: none; } }
@media (prefers-reduced-motion: reduce) { #dock, #dock button { transition: none; } }`;

const words = (name) => {  // hold_out_hand, bigSmile2 -> Hold out hand, Big smile 2
  const s = name.replaceAll('_', ' ').replace(/([a-z])([A-Z0-9])/g, (_, a, b) => `${a} ${b.toLowerCase()}`);
  return s[0].toUpperCase() + s.slice(1);
};
const el = (tag, set = {}, ...inside) => {
  const node = Object.assign(document.createElement(tag), set);
  node.append(...inside);
  return node;
};

export function openPanel(api, choice) {
  document.head.append(el('style', { textContent: STYLE }));
  const keys = new Map(), watchers = [];
  const refresh = () => watchers.forEach((w) => w());

  // key: what KeyboardEvent.code says, with "+" before it for Shift. pressed: whether it is on now, if it can be.
  function button(label, { key, run, pressed, title }) {
    const text = el('span'), b = el('button', { type: 'button' }, text);
    if (title) b.title = title;
    if (key) {
      b.append(el('kbd', { textContent: key.replace('+Digit', 'Shift ').replace(/Key|Digit/, '') }));
      b.setAttribute('aria-keyshortcuts', key.replace('+', 'Shift+').replace(/Key|Digit/, ''));
      keys.set(key, run);
    }
    b.onclick = run;
    watchers.push(() => {
      text.textContent = typeof label === 'function' ? label() : label;
      if (pressed) b.setAttribute('aria-pressed', String(pressed()));
    });
    return b;
  }
  const row = (title, buttons) => buttons.length ? [el('section', {}, el('h2', { textContent: title }), el('div', { className: 'row' }, ...buttons))] : [];
  const digit = (i, shift = '') => i < 9 ? `${shift}Digit${i + 1}` : undefined;

  const acts = [...api.about.acts].sort((a, b) => (b.name === 'wave') - (a.name === 'wave'));
  const act = (a) => () => api.command({ type: 'act', name: a.name });
  if (acts.length) keys.set('KeyM', act(acts[0]));
  const nextCamera = () => api.camera(api.cams[(api.cams.indexOf(api.view.name) + 1) % api.cams.length]);
  keys.set('Space', () => {
    api.command({ type: 'stop' });
    for (const a of acts) api.command({ type: 'stop_act', name: a.name });
  });

  const sheets = {
    Move: row('Acts', acts.map((a, i) => button(words(a.name), { key: digit(i), run: act(a), title: a.description })))
      .concat(row('Go to', api.spots.map((spot) => button(words(spot), { run: () => api.command({ type: 'go', spot }) })))),
    Face: row('Expression', api.faces.map((name, i) => button(words(name), {
      key: digit(i, '+'), run: () => api.wearFace(name), pressed: () => api.face === name }))),
    View: row('Camera', [...api.cams.map((name) => button(words(name), { run: () => api.camera(name), pressed: () => api.view.name === name })),
      button('Next', { key: 'KeyC', run: nextCamera }),
      button('Level', { key: 'Home', run: () => { api.view.level(); api.wake(); }, title: 'Undo your own turn and zoom' })])
      .concat(row('Background', [['room', 'Room'], ['plain', 'Plain'], ['clear', 'Clear']].map(([name, label]) => button(label, {
        run: () => api.setBackground(name), pressed: () => api.background === name, title: name === 'clear' ? 'See-through, for OBS' : '' })))),
    Stage: row('Light', [...api.lights.map((label, i) => button(label, { run: () => api.setLight(i), pressed: () => api.light === i })),
      button('Next', { key: 'KeyL', run: () => api.setLight((api.light + 1) % api.lights.length) })])
      .concat(row('Her', api.options.map((o) => button(o.label, { key: o.key, run: () => api.option(o), pressed: o.on }))))
      .concat(row('Quality', [['auto', 'Auto'], ['lite', 'Light']].map(([name, label]) => button(label, {
        run: () => api.quality !== name && api.setQuality(name), pressed: () => api.quality === name,
        title: name === 'lite' ? 'Fewer pixels, no glow, no cast shadow' : '' }))))
      .concat(row('Page', [button('Frame stats', { key: 'KeyI', run: () => stats(), pressed: () => !meter.hidden }),
        button('Hide controls', { key: 'KeyU', run: () => hide(), title: 'U brings them back' })])),
  };

  const bar = el('div', { className: 'bar' }), dock = el('div', { id: 'dock' }, bar);
  dock.setAttribute('role', 'toolbar');
  dock.setAttribute('aria-label', 'Atelier controls');
  if (!api.about.mind) {  // a mind that steers her is not paused or sent about from here
    bar.append(
      button(() => (api.state.paused ? 'Resume' : 'Pause'), { key: 'KeyK', run: () => api.pause(!api.state.paused) }),
      button(() => (api.state.roam ? 'Stay' : 'Roam'), { key: 'KeyH', run: () => api.roam(!api.state.roam) }));
  }
  let open = null;
  function show(name) {
    open = open === name ? null : name;
    refresh();
    stir();
  }
  for (const [name, inside] of Object.entries(sheets)) {
    if (!inside.length) continue;
    const sheet = el('div', { className: 'sheet', id: `sheet-${name}` }, ...inside);
    const tab = button(name, { run: () => show(name) });
    tab.setAttribute('aria-controls', sheet.id);
    watchers.push(() => {
      sheet.hidden = open !== name;
      tab.setAttribute('aria-expanded', String(open === name));
    });
    bar.append(tab);
    dock.append(sheet);
  }

  const meter = el('pre', { id: 'stats', hidden: choice.get('stats', false) !== true });
  watchers.push(() => {
    const s = api.seen;
    if (!meter.hidden) meter.textContent = `${s.fps.toFixed(0)} fps   ${s.ms.toFixed(1)} ms\n${s.width} x ${s.height}\n${s.draws} draws   ${(s.triangles / 1e6).toFixed(2)} M triangles`;
  });
  function stats() {
    meter.hidden = !meter.hidden;
    choice.set('stats', !meter.hidden);
    refresh();
  }
  function hide() {
    const hidden = document.body.dataset.panel !== 'hidden';
    document.body.dataset.panel = hidden ? 'hidden' : 'shown';
    choice.set('panel', document.body.dataset.panel);
    if (!hidden) stir();
  }
  document.body.dataset.panel = choice.get('panel', 'shown');
  document.body.append(dock, meter);

  let timer = 0;
  function stir() {  // the pointer or a key: the dock is here for a while, and longer under the pointer or with a sheet open
    dock.classList.remove('away');
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (dock.matches(':hover')) return stir();
      open = null;
      refresh();
      dock.classList.add('away');
    }, open ? 3 * LINGER : LINGER);
  }
  for (const news of ['pointermove', 'pointerdown', 'keydown']) addEventListener(news, stir, { passive: true });

  // A clicked button lets go of the keyboard: Space is hers again and the dock may fade. One pressed by key keeps it.
  dock.addEventListener('click', (e) => e.detail && document.activeElement.blur());

  const turns = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.09], ArrowDown: [0, -0.09] };
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey || e.isComposing) return;
    if (e.code === 'Escape' && open) return show(open);
    if (e.code === 'Space' && e.target.closest?.('button')) return;  // it presses the button it is on
    const run = keys.get((e.shiftKey ? '+' : '') + e.code.replace(/^Numpad(?=\d)/, 'Digit'));
    if (run && !e.repeat) run();
    else if (turns[e.code]) api.view.turn(...turns[e.code]);
    else if (e.key === '+' || e.key === '=') api.view.zoom(0.92);
    else if (e.key === '-') api.view.zoom(1.08);
    else return;
    api.wake();
    e.preventDefault();
  });
  api.onChange(refresh);
  refresh();
  stir();
}
