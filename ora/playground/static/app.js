// Agent UI: the live 3D station fills the window; a HUD floats over it. Message bar in the lower middle (fixed),
// box / point / image / video / inference tools under it, the streaming dialogue below; robot (left) and scene
// (right) panels; sessions (top left) and display settings (top right).
import { ModelSession } from './protocol.js';
import { RemoteStation, CAMERAS, GROUNDING, setCameraPixels, toPixels, toWire } from './station.js';
import { attachVideoMeta, videoEstimate, videoFilmstrip, FPS_CHOICES, SIZE_CHOICES } from './video.js';
import { icon } from './icons.js';
import { searchTasks, searchItems, pretty } from './catalog.js';
import { initRecord, syncRecord, toggleDemo, demoActive } from './record.js';
import { StageView } from './view.js';

// Overlays draw in the station's camera pixels; groundings on the wire use GROUNDING.NORM (0..1000, one constant).
const GROUNDING_SPACE = GROUNDING.PIXELS;
const CAM_COLOR = { base_0_rgb: 'var(--cam0)', left_wrist_0_rgb: 'var(--cam1)', right_wrist_0_rgb: 'var(--cam2)' };
const CAM_SHORT = { base_0_rgb: 'top', left_wrist_0_rgb: 'L', right_wrist_0_rgb: 'R' };
const SESSION_COLORS = ['#8db1d4', '#a8bd5e', '#e07f52', '#b8a5d9', '#d3c9b3'];  // modality sheet tokens
// The playground defaults (the SGLang server's --sampling 0.1,10,0.6,25): text T, text top-k, action T, action top-k.
// Sent on every observation unless the operator picks otherwise; the engine's own --sampling is never relied on.
const SAMPLING_DEFAULTS = { textTemperature: 0.1, textTopK: 10, actionTemperature: 0.6, actionTopK: 25 };
const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v; else if (k === 'style') el.style.cssText = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v); else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) add(el, kid instanceof Node ? kid : document.createTextNode(kid));
  return el;
};
const add = (el, ...kids) => el.append(...kids.flat().filter(k => k != null && k !== false));
// replaceChildren, skipping null/false. A focused text field inside is rebuilt in place: focus and caret (selection)
// carry over to its replacement (same data-k / placeholder / title), so typing mid-text never jumps to the end.
const fieldKey = e => e.dataset?.k || e.getAttribute?.('placeholder') || e.title || e.name || null;
const fill = (el, ...kids) => {
  const a = document.activeElement, keep = a && a !== el && el.contains(a) && /^(INPUT|TEXTAREA)$/.test(a.tagName) && fieldKey(a);
  let sel = null; if (keep) try { sel = [a.selectionStart, a.selectionEnd, a.selectionDirection]; } catch { }
  el.replaceChildren(); add(el, ...kids);
  if (!keep) return;
  const n = [...el.querySelectorAll('input, textarea')].find(x => fieldKey(x) === keep); if (!n) return;
  n.focus({ preventScroll: true }); if (sel?.[0] != null) try { n.setSelectionRange(...sel); } catch { }
};
const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const ms = v => (v == null || !isFinite(v) ? '–' : v >= 1000 ? (v / 1000).toFixed(2) + ' s' : Math.round(v) + ' ms');
const p50 = a => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const ib = (name, attrs = {}, ...kids) => h('button', { type: 'button', ...attrs }, icon(name), ...kids);  // icon button

const ui = {
  sessions: [], active: -1, models: [], stations: [], diagnostics: [], tools: {}, health: [], focus: null, pinned: null,
  attachment: null, speaker: false, drafts: [], history: [], tool: null, reasoning: true, stick: true,
  display: { groundings: true, chunks: true, cams: true }, scene: { query: '', suite: null, pick: null, tab: 'task', bgQuery: '' }, robotQuery: '',
};
const S = () => ui.sessions[ui.active];
document.querySelectorAll('[data-icon]').forEach(b => b.prepend(icon(b.dataset.icon)));

// ------------------------------------------------------------------ groundings
// Split model text into {think, public}; inThink: the server hid the opening route token.
function parseTurnText(raw, inThink = false) {
  const text = raw.replace(/<\|[^|]*\|>/g, '');
  const open = text.indexOf('<think>'), close = text.indexOf('</think>');
  if (open < 0 && close < 0) return inThink ? { think: text.replace(/^\s+/, ''), pub: '', closed: false } : { think: null, pub: text, closed: false };
  const start = open >= 0 ? open + 7 : 0;
  if (close < 0) return { think: text.slice(start).replace(/^\s+/, ''), pub: '', closed: false };
  return { think: text.slice(start, close).trim(), pub: text.slice(close + 8).trim(), closed: true };
}
// Supported grounding formats: point_2d / bbox_2d (x1<x2, y1<y2) /
// path_2d, every coordinate in 0..1000, plus label and camera.
function scanGroundings(text) {
  const segs = []; let last = 0, i = 0;
  while (i < text.length) {
    const c = text[i];
    if ((c === '{' || c === '[') && /bbox_2d|point_2d|path_2d/.test(text.slice(i, i + 400))) {
      const end = balanced(text, i);
      if (end > 0) {
        const chunk = text.slice(i, end + 1); let val = null;
        try { val = JSON.parse(chunk); } catch { try { val = JSON.parse(chunk.replace(/'/g, '"')); } catch { } }
        const items = (Array.isArray(val) ? val : [val]).filter(v => v && ((Array.isArray(v.bbox_2d) && v.bbox_2d.length === 4) || (Array.isArray(v.point_2d) && v.point_2d.length === 2) || (Array.isArray(v.path_2d) && v.path_2d.length > 1)))
          .map(v => (v.bbox_2d ? v : v.point_2d ? { ...v, point: true, bbox_2d: [v.point_2d[0], v.point_2d[1], v.point_2d[0], v.point_2d[1]] }
            : { ...v, pathN: v.path_2d, bbox_2d: [Math.min(...v.path_2d.map(p => p[0])), Math.min(...v.path_2d.map(p => p[1])), Math.max(...v.path_2d.map(p => p[0])), Math.max(...v.path_2d.map(p => p[1]))] }));
        if (items.length && (!Array.isArray(val) || items.length === val.length)) {
          const tick = text[i - 1] === '`' && text[end + 1] === '`';  // the trained syntax wraps groundings in `code`
          if (i - tick > last) segs.push(text.slice(last, i - tick));
          for (const g of items) { const cam = GROUNDING_SPACE[g.camera] ? g.camera : 'base_0_rgb'; segs.push({ g: { wire: g.bbox_2d.map(Number), path: g.pathN ? g.pathN.map(p => toPixels([p[0], p[1], p[0], p[1]], cam).slice(0, 2)) : null, bbox: toPixels(g.bbox_2d.map(Number), cam), label: String(g.label ?? ''), point: !!g.point, camera: cam } }); }
          last = i = end + 1 + tick; continue;
        }
      }
    }
    i++;
  }
  if (last < text.length) segs.push(text.slice(last));
  return segs;
}
function balanced(t, i) {
  const open = t[i], shut = open === '{' ? '}' : ']'; let d = 0, str = false;
  for (let k = i; k < t.length && k < i + 2000; k++) {
    const c = t[k];
    if (str) { if (c === '\\') k++; else if (c === '"') str = false; continue; }
    if (c === '"') str = true; else if (c === open) d++; else if (c === shut && --d === 0) return k;
  }
  return -1;
}
function turnGroundings(turn) {
  if (!turn?.text) return [];
  const onAttachment = turn.kind === 'chat' && turn.obsSeq == null && !!turn.attachment;  // sensor-free: grounds in the upload
  return scanGroundings(turn.text).filter(s => typeof s !== 'string').map((s, idx) => ({ ...s.g, key: `${turn.localId}:${idx}`, user: turn.kind === 'user', onAttachment }));
}
const reasons = t => t.kind === 'think' || (t.kind === 'chat' && t.thinking !== false);
// Serialize a user point or box (json.dumps of
// {point_2d|bbox_2d, label, camera}, integers in [0, 1000] on the model input); SGLang re-renders it in the
// trained backticked form (serve.py canonical_groundings).
function gjson(g) {
  const w = toWire(g.bbox, g.camera), tail = `"label": ${JSON.stringify(g.label)}, "camera": ${JSON.stringify(g.camera)}}`;
  if (g.point) return `{"point_2d": [${w[0]}, ${w[1]}], ${tail}`;
  return `{"bbox_2d": [${Math.min(w[0], w[2])}, ${Math.min(w[1], w[3])}, ${Math.max(w[0], w[2])}, ${Math.max(w[1], w[3])}], ${tail}`;
}
// grounding_annotator.parse_submission: label 1-120 printable characters, whitespace collapsed.
const cleanLabel = v => v.split(/\s+/).filter(Boolean).join(' ');
const labelError = v => (!v ? 'Add a label.' : v.length > 120 ? 'Labels are at most 120 characters.' : /[\x00-\x1f\x7f]/.test(v) ? 'Labels must be printable.' : null);

// ------------------------------------------------------------------ sessions
const QUEUED = 'Waiting for the model to answer… If this stays, the model is busy with other sessions or cannot be reached (see the model status, top left).';
function newSession({ robot = 'yam-hardware', model, station: stationUrl }) {  // always a served station: there is no stand-in robot or model
  const station = new RemoteStation(stationUrl);
  const options = { ...SAMPLING_DEFAULTS, minActionTurns: 0, deadlineMs: 2000, jpeg: true, jpegQuality: 85, warmth: 0, proprio: true, proprioNoise: false, playbackSpeed: 1,
    pilot: new URLSearchParams(location.search).get('pilot') !== '0' };  // ?pilot=0: the browser-driven loop (A/B)
  const s = new ModelSession({ modelUrl: model, robotId: robot, station, options });
  s.fallback = async () => { const hs = await (await fetch('/api/health')).json(); return hs.find(x => x.ready && x.url !== s.modelUrl && ui.models.includes(x.url))?.url; };
  s.name = 'unnamed session'; s.color = SESSION_COLORS[ui.sessions.length % SESSION_COLORS.length]; s.icl = []; s.nodes = new Map(); s.groups = new Map();
  s.addEventListener('turn', e => { if (s === S()) { renderTurn(e.detail); throttle('tok', renderTimeline, 150); } throttle('side', renderSide, 300); });
  s.addEventListener('state', () => { renderSide(); renderControls(); renderChip(); if (s === S()) { renderDock(); if (s.state === 'paused') hush(); } });  // any pause (button, fault, a question) stops the voice
  s.addEventListener('hello', () => { renderChip(); renderHint(); });
  s.addEventListener('queued', e => { if (e.detail) hint(QUEUED, true); else if (ui.hintMsg === QUEUED) hint(''); });
  s.addEventListener('debug', () => { if (s === S()) { throttle('telemetry', renderTelemetry, 400); throttle('infer', refreshSettings, 600); throttle('applied', () => $('#applied-sampling')?.replaceWith(appliedSampling(s)), 200); throttle('tl', renderTimeline, 150); } });
  s.addEventListener('reset', () => { if (s.clock) s.clock.stale = true; if (s === S()) { hush(); rebuildTranscript(); offerPrompt(s); } });
  s.addEventListener('homing', e => { renderControls(); if (s !== S()) return; if (e.detail) hint('A new run starts from the home pose: going home first…'); else if (ui.hintMsg?.startsWith('A new run starts')) hint(''); });
  s.addEventListener('reply', e => { if (s === S() && (e.detail.kind !== 'think' || s.running)) speak(e.detail); });  // a step that lands after Pause stays silent
  s.addEventListener('context_limit', e => { if (s === S()) contextLimit(s, e.detail); });
  s.addEventListener('link', e => { if (s === S()) renderLink(e.detail); });
  s.addEventListener('link-held', e => { if (s === S()) { ui.linkHeld = e.detail; renderLinkHeld(); } });
  station.onFault = f => { if (s === S()) renderFault(f); };  // a network blip usually took the view socket too
  station.onAutoHome = m => { if (s === S()) ctxHomed(m); };
  if (station.remote) station.ready = station.connect().then(async () => {
    if (ui.task && station.info?.task && station.info.task !== ui.task) await station.reset({ task: ui.task });  // each new session starts on the default task
    applyPreset(s, station.info?.presets?.[station.info.preset]);
    if (s === S()) { applyStation(s); offerPrompt(s); } renderChip(); renderScene(); renderRobot(); refreshSettings(); },
    err => { document.documentElement.classList.remove('booting'); s.addTurn({ kind: 'error', text: `station: ${err.message}`, done: true, t0: performance.now() }); throw err; });
  ui.sessions.push(s); switchSession(ui.sessions.length - 1);
  return s;
}
// Camera pixel spaces, gripper variant follow the active session's station.
function applyStation(s) {
  const st = s.station, view = st.remote && st.info?.view;
  if (st.info && !ui.helloSeen) { ui.helloSeen = true; renderLoad(); if (view) ui.viewTimer = setTimeout(revealView, 4000); }  // a slow first frame: show the page anyway
  // only the hourglass shows until the 3D view's first frame is drawn (revealView); a station without a view is ready at hello
  if (st.info && !view) revealView();
  const shapes = st.remote && st.info ? st.cameraShapes() : null;
  setCameraPixels(shapes);
  tiles.forEach(t => { const [W, H] = GROUNDING_SPACE[t.key]; if (t.canvas.width !== W || t.canvas.height !== H) { t.canvas.width = W; t.canvas.height = H; } t.tile.style.aspectRatio = `${W} / ${H}`; t.tile.title = `${t.key} · ${W}×${H}`; });
  if (st.info) setView(view ? st : null);  // before the hello: the loading readout
  $('#scene-btn').hidden = !!st.info?.hardware_lease;  // a real station has no task scenes or backgrounds
  syncRecord(st);  // the record button under Robot / Scene: this station's episode MCAPs (record.js)
  renderOverlays(); renderChip();
}
// The main station display: the station draws the 3D view (the live sim model, its viewer camera, the chunk
// prediction lines) with MuJoCo on its own GPU and streams JPEG frames to this canvas (view.js), so any browser shows
// it, with or without a GPU. The page draws no robot of its own.
const stage = new StageView($('#view'), { onFrame: (c, m) => { if (c) { revealView(); glFrame(m); } else viewFailed(m); } });
function setView(st) {
  const c = $('#view'), on = !!st;
  if (on) { if (!ui.viewShown) c.classList.add('loading'); stage.attach(st); st.onScene = () => glScene(st); st.onReattach = () => setTimeout(glAlive, 1500); }
  setGL(on ? st : null);
  c.hidden = !on; $('#stage').classList.toggle('served', on);
}
// A loading readout: what is loading on the first line, the step it is at (n/N, seconds) on the second, left-aligned.
const loadLines = (el, what, step) => el.replaceChildren(h('strong', {}, what), h('small', {}, step));
// Loading readout n/2 while the view is hidden: the station hello, then its first frame.
const LOAD_STEPS = ['Connecting to the station', 'Drawing the 3D view'];
function renderLoad() {
  const k = ui.helloSeen ? 1 : 0, t = $('#vl-text'), f = $('#vl-fill'); if (!t) return;
  loadLines(t, 'Loading the station', `${LOAD_STEPS[k]}… (${k + 1}/2)`); f.style.width = `${Math.max(6, k * 50)}%`;
}
function revealView() {
  clearTimeout(ui.viewTimer); ui.viewShown = true; $('#view').classList.remove('loading'); document.documentElement.classList.remove('booting');
}
function viewFailed(m) {  // the station cannot draw its view (no GL): the page runs without it (the browser's own view shows, if any)
  gl.noFrames = true; glCheck(); revealView(); if (ui.viewError !== m?.error) { ui.viewError = m?.error; hint(`3D view unavailable: ${m?.error || 'no frames'}`, true); }
}
// The same view drawn by the browser: the station's viser scene (WebGL) in an iframe behind the canvas, proxied same-origin under
// /view/<port>/. Native pixels and a camera that moves with no round trip, so it is in front whenever the browser has hardware WebGL
// and its scene is in. The station's frames show first, through a scene change (until the new meshes are loaded) and where there is no
// WebGL (or ?view=frames; ?view=webgl forces it). Both share one camera (the station relays it), so the swap does not move the picture.
const GL = (() => {
  const want = new URLSearchParams(location.search).get('view'); if (want === 'frames') return false;
  try { return !!document.createElement('canvas').getContext('webgl2', want === 'webgl' ? {} : { failIfMajorPerformanceCaveat: true }); } catch { return false; }
})();
// Behind a gateway that signs the page's link (?__sign=, e.g. a private hosted app embedded in another site), the view carries
// the same signature on its page and on its socket: the viewer's socket lives in a worker, which a browser that partitions
// embedded cookies may leave without the gateway's cookie (the view then stays empty).
const SIGN = new URLSearchParams(location.search).get('__sign');
const SIGNED = port => SIGN ? `&__sign=${encodeURIComponent(SIGN)}&websocket=${encodeURIComponent(`${location.origin.replace(/^http/, 'ws')}/view/${port}?__sign=${SIGN}`)}` : '';
const gl = { src: null, on: false, loaded: false, scene: -1, have: -1, since: 0, wait: false, noFrames: false, timer: 0 };  // scene: the reset the station sent to the view; have: the one loaded there
function setGL(st) {  // (re)start the iframe on this station's viser port; none: frames only
  const f = $('#viser'), port = GL && st?.info?.view_port, src = port ? `/view/${port}/?hideViserLogo${SIGNED(port)}` : null;
  if (src === gl.src) return; glFront(false);
  Object.assign(gl, { src, loaded: false, scene: -1, have: -1, noFrames: false });
  if (src) { f.hidden = false; f.src = src; } else { f.hidden = true; f.removeAttribute('src'); }
}
function glFront(on) {  // the browser's view in front (the station stops sending frames), or the station's frames
  if (gl.on === on) return; gl.on = on; const st = S()?.station;
  if (on) { $('#stage').classList.add('webgl'); st?.steer?.({ pause: true }); }
  else { gl.wait = true; st?.steer?.({ pause: false }); setTimeout(() => { if (gl.wait && !gl.on) glFrame(); }, 1500); }  // the canvas returns with its next frame
}
function glFrame(m) {  // a station frame (its viser state: the reset whose scene the station sent to the browser's view)
  if (gl.wait && !gl.on) { gl.wait = false; $('#stage').classList.remove('webgl'); }
  const v = m?.viser; if (!v || !gl.src) return;
  if (v.scene !== gl.scene) Object.assign(gl, { scene: v.scene, since: performance.now() });
  glCheck();
}
function glNodes() {  // scene nodes the browser's view holds (its own world axes aside)
  try { return Object.keys($('#viser').contentWindow.__viserMutable?.nodeRefFromName || {}).filter(k => k.length > 1 && !/WorldAxes/i.test(k)).length; } catch { return 0; }
}
function glScene(st) { if (st === S()?.station && gl.on && st.info?.view?.scene > gl.scene) glFront(false); }  // a new scene: frames until its meshes are in
function glCheck() {  // in front once the browser's view has loaded the scene of the last reset (its hook reports each scene, server.py VIEW_HOOK)
  const want = S()?.station.info?.view?.scene, now = performance.now(); clearTimeout(gl.timer);
  if (gl.on || !gl.src || !gl.loaded || want == null) return;
  if (gl.have < want) {  // no report: 2.5 s after the station sent that scene (or with no frames to tell)
    if (!(gl.noFrames || gl.scene >= want)) return;
    if (now - gl.since <= 2500) { gl.timer = setTimeout(glCheck, 2550 - (now - gl.since)); return; }
    if (!glNodes()) { gl.timer = setTimeout(glCheck, 2000); return; }  // the view has nothing to draw (its socket is not in): the station's frames stay
  }
  const w = $('#viser').contentWindow, raf = cb => (w?.requestAnimationFrame ? w.requestAnimationFrame(cb) : cb());
  raf(() => raf(() => { if (S()?.station.info?.view?.scene === want && gl.src) glFront(true); }));  // two frames: the loaded meshes are drawn
}
addEventListener('message', e => { if (e.data?.viser === 'scene' && e.source === $('#viser').contentWindow) { gl.have = Math.max(gl.have, e.data.scene ?? -1); glCheck(); } });
$('#viser').addEventListener('load', () => { if (!gl.src) return; gl.loaded = true; hideViserPanel(); stage.adopt($('#viser').contentWindow); glCheck(); });
function hideViserPanel() {  // viser's own control panel (floating, so its canvas keeps the full frame)
  let n = 0; const t = setInterval(() => {
    const d = $('#viser').contentDocument, w = d?.defaultView; let e = d?.querySelector('[aria-label="Collapse panel area"], [aria-label="Expand column"], [aria-label="Minimize panel"]');
    if (e) { while (e.parentElement && !e.parentElement.querySelector('canvas') && e.parentElement.getBoundingClientRect().width < w.innerWidth * 0.6) e = e.parentElement;  /* never the canvas' ancestors */ e.style.display = 'none'; clearInterval(t); }
    else if (++n > 400) clearInterval(t);
  }, 10);
}
// viser's client never reconnects: after a reconnect of the station link, if the host reports this page's view socket gone, the
// station's frames come back and a fresh iframe loads behind them.
async function glAlive() {
  const port = /\/view\/(\d+)\//.exec(gl.src || '')?.[1]; if (!port || document.hidden) return;
  try { if ((await (await fetch(`/api/view-alive?port=${port}`)).json()).alive) return; } catch { return; }
  const st = S()?.station; gl.src = null; glFront(false); gl.wait = false; $('#stage').classList.remove('webgl'); setGL(st);
}
function switchSession(i) {
  ui.active = i; ui.focus = ui.pinned = null; const s = S(); applyStation(s);
  document.documentElement.style.setProperty('--sc', s.color);
  renderSide(); renderControls(); renderChip(); rebuildTranscript(); refreshSettings(); renderScene(); renderRobot(); updatePlaceholder(); renderHint(); renderFault();
}
const stateLabel = s => ({ idle: 'ready', ready: 'ready', running: 'acting', paused: 'paused', connecting: 'connecting', closed: 'ended', error: 'error' }[s.state] || s.state);
function renderChip() {
  const s = S(), el = $('#sess-chip'); if (!s) return;
  const task = s.station.info?.task;
  fill(el, h('span', { class: 'sw' }), h('b', {}, s.robotId), h('span', { class: 'st' }, stateLabel(s)), task ? h('span', { class: 'task', title: s.station.info?.prompt || '' }, '· ' + pretty(task)) : null,
    h('span', { class: 'tag live', title: s.station.url }, s.station.info ? 'ABC SIM' : 'STATION…'));
  el.title = `${s.robotId} · session ${s.sessionId}\n${s.modelUrl}`;
}
function renderControls() {
  const s = S(), st = s.state, running = st === 'running', homing = !!s.homing;
  $('#start-btn').disabled = running || homing || st === 'connecting';
  $('#pause-btn').disabled = !running;
  $('#home-btn').disabled = homing || !s.station.home || st === 'connecting';
  $('#home-btn').classList.toggle('busy', homing); $('#home-btn').dataset.tip = s.station.zero ? 'Home · double-click: Zero Joint' : 'Home';
  $('#send-btn').disabled = homing;
}
function updatePlaceholder() {
  const s = S(), a = ui.attachment;
  const ph = !a ? (s.handshook ? 'New instruction or a question' : 'Tell the robot agent what to do')
    : a.kind === 'image' ? (a.robot ? 'Ask about this image and the robot scene' : 'Ask about this image')
      : a.robot ? ICL_PROMPT : 'Ask about this video';
  $('#input').dataset.placeholder = ph;
}

// ------------------------------------------------------------------ sessions sidebar (top left)
$('#side-btn').addEventListener('click', () => { const o = !$('#side').classList.contains('open'); $('#side').classList.toggle('open', o); $('#side-btn').classList.toggle('on', o); renderSide(); });
function renderSide() {
  const body = $('#side-body'); if (!$('#side').classList.contains('open')) return;
  const row = (s, i) => h('div', { class: 'sess-row' + (i === ui.active ? ' on' : ''), style: `--sc:${s.color}`, onclick: () => switchSession(i), title: `${s.modelUrl}\nsession ${s.sessionId}` },
    h('span', { class: 'sw' }), h('b', { class: 'sess-name', 'data-k': 'sess-' + i, title: 'Click to rename', onclick: e => { if (i === ui.active) { e.stopPropagation(); renameSession(e.currentTarget, s); } } }, s.name), h('span', { class: 'st' }, stateLabel(s)),
    h('small', {}, `${s.station.info?.task ? pretty(s.station.info.task) : 'no task'} · ${s.turns.filter(t => t.kind === 'act').length} act · ${s.turns.filter(t => t.kind === 'think' || t.kind === 'chat').length} reasoning`));
  fill(body, h('div', { class: 'group' }, 'Live', h('small', {}, String(ui.sessions.length))), ...ui.sessions.map(row),
    h('div', { class: 'group' }, 'History', h('small', {}, String(ui.history.length))),
    ui.history.length ? ui.history.slice().reverse().map(x => h('div', { class: 'sess-row', style: `--sc:${x.color}`, title: x.prompt },
      h('span', { class: 'sw' }), h('b', {}, x.name || 'unnamed session'), h('span', { class: 'st' }, x.ended), h('small', {}, `${pretty(x.task || '—')} · ${x.acts} act · ${x.reasoning} reasoning`)))
      : h('p', { class: 'empty-note' }, 'Ended episodes of this tab appear here.'),
    h('p', { class: 'note' }, 'Saved runs (MCAP with MP4 video) are not stored yet; where they live is still open.'));
}
function renameSession(el, s) {  // click the name, type, Enter / blur keeps it
  el.contentEditable = 'plaintext-only'; el.focus(); getSelection().selectAllChildren(el);
  const done = () => { el.contentEditable = 'false'; s.name = el.textContent.trim() || 'unnamed session'; renderSide(); };
  el.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); el.blur(); } if (e.key === 'Escape') { el.textContent = s.name; el.blur(); } };
  el.onblur = done; el.onclick = e => e.stopPropagation();
}
function archive(s) {
  if (!s.turns.some(t => t.kind !== 'system')) return;
  ui.history.push({ name: s.name, robot: s.robotId, color: s.color, task: s.station.info?.task, prompt: s.prompt, acts: s.turns.filter(t => t.kind === 'act').length, reasoning: s.turns.filter(t => t.kind === 'think' || t.kind === 'chat').length, ended: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });
}
$('#new-session').addEventListener('click', () => {
  fill($('#new-model'), ...ui.models.map(m => h('option', { value: m }, m)));
  fill($('#new-station'), ...ui.stations.map(u => h('option', { value: u }, u)));
  $('#new-dialog').showModal();
});
$('#new-dialog').addEventListener('close', () => {
  if ($('#new-dialog').returnValue !== 'ok') return;
  const f = $('#new-dialog form'); newSession({ robot: f.robot.value.trim() || 'robot', model: f.model.value, station: f.station.value });
});

// ------------------------------------------------------------------ cameras (strip, top centre)
const tiles = [];
function buildCams() {
  const root = $('#cams');
  CAMERAS.forEach((c, i) => {
    const [W, H] = GROUNDING_SPACE[c.key];
    const canvas = h('canvas', { width: W, height: H }), img = h('img', { alt: '' });
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('class', 'ov'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    const tag = h('div', { class: 'cam-tag' }, h('span', { class: 'k', style: `--cc:${CAM_COLOR[c.key]}` }, c.label), h('span', { hidden: true }));  // + what a still tile shows (a past frame, a crop size)
    const tile = h('div', { class: `cam c${i}`, 'data-key': c.key, style: `aspect-ratio:${W} / ${H}` }, canvas, img, svg, tag);
    tile.addEventListener('dragover', e => { e.preventDefault(); tile.classList.add('drop'); });
    tile.addEventListener('dragleave', () => tile.classList.remove('drop'));
    tile.addEventListener('drop', e => { e.preventDefault(); tile.classList.remove('drop'); const f = e.dataTransfer.files[0]; if (f) { const im = new Image(); im.onload = () => S().station.setOverride(i, im); im.src = URL.createObjectURL(f); } });
    bindDraw(tile, svg, c.key, i);
    root.append(tile); tiles.push({ tile, canvas, img, svg, tag, key: c.key, cam: c, i });
  });
}
// rAF: advance stations, pose the 3D view, repaint live feeds at most every 120 ms.
let lastFeed = 0;
function liveLoop(now) {
  const s = S();
  if (s && now - lastFeed > 120 && ui.display.cams) {
    lastFeed = now;
    tiles.forEach((t, i) => { if (!t.tile.classList.contains('still')) s.station.draw(i, t.canvas.getContext('2d'), t.canvas.width, t.canvas.height); });
  }
  requestAnimationFrame(liveLoop);
}
// Which frame + groundings the cameras show: the hovered / pinned turn, else live with the latest grounded turn.
function overlayState() {
  const s = S(), key = ui.focus || ui.pinned;
  let turn = key && s.turns.find(t => t.localId === key.turn);
  const frozen = !!(turn && turn.frame?.urls);
  if (!turn) turn = [...s.turns].reverse().find(t => t.kind !== 'user' && turnGroundings(t).some(g => !g.onAttachment));
  return { turn, frozen, hi: key?.g };
}
function renderOverlays() {
  const { turn, frozen, hi } = overlayState(), show = ui.display.groundings, gs = show && turn ? turnGroundings(turn).filter(g => !g.onAttachment) : [];
  const camMode = (ui.tool === 'crop' || ui.tool === 'preview') && ui.cam?.frames;
  tiles.forEach(t => {
    if (camMode) return renderCamTile(t);
    t.tile.style.aspectRatio = `${GROUNDING_SPACE[t.key][0]} / ${GROUNDING_SPACE[t.key][1]}`;
    t.tile.classList.toggle('still', frozen);
    if (frozen) { const url = turn.frame.urls[t.i]; if (t.img.src !== url) t.img.src = url; }
    const lab = t.tag.children[1];
    lab.hidden = !frozen; lab.className = 'frozen'; lab.textContent = frozen ? `◼ obs ${turn.obsSeq ?? turn.frame?.seq ?? '–'}` : '';
    lab.title = frozen ? `Frame the model saw (${turn.kind === 'user' ? 'your message' : 'turn ' + (turn.id ?? '')})` : '';
    const [W, H] = GROUNDING_SPACE[t.key]; t.svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const scale = Math.min(t.tile.clientWidth / W, t.tile.clientHeight / H) || 1, fs = 10 / scale, pad = 3 / scale;
    const placed = [], parts = [];
    const place = (x, y, w) => {
      let yy = y < fs * 1.5 ? y + fs * 1.5 + pad : y;  // keep inside the frame
      for (let n = 0; n < 8 && placed.some(r => x < r.x + r.w && x + w > r.x && yy - fs * 1.4 < r.y && yy > r.y - fs * 1.4); n++) yy += fs * 1.5;
      x = Math.max(0, Math.min(x, W - w - 2)); placed.push({ x, y: yy, w }); return [x, yy];
    };
    const label = (x, y, text, on) => { const w = (text.length * 0.58 + 1) * fs; return `<g class="lab${on ? ' on' : ''}"><rect x="${x}" y="${y - fs * 1.22}" width="${w}" height="${fs * 1.42}" rx="${3 / scale}"/><text x="${x + fs * 0.45}" y="${y - fs * 0.15}" font-size="${fs}">${esc(text)}</text></g>`; };
    // a grounding's name sits beside its shape, never over a shape or another name: right of it, left, under, above,
    // then the corners; the spot that covers the least wins
    const mine = gs.filter(g => g.camera === t.key), r = 9 / scale, hgt = fs * 1.42, gap = pad * 2, taken = [];
    const boxOf = g => g.path ? [Math.min(...g.path.map(p => p[0])), Math.min(...g.path.map(p => p[1])), Math.max(...g.path.map(p => p[0])), Math.max(...g.path.map(p => p[1]))]
      : g.point ? [g.bbox[0] - r, g.bbox[1] - r, g.bbox[0] + r, g.bbox[1] + r] : g.bbox;
    const shapes = mine.map(boxOf), hit = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
    const beside = ([x1, y1, x2, y2], w) => {
      const cx = (x1 + x2) / 2 - w / 2, cy = (y1 + y2) / 2 - hgt / 2, L = x1 - gap - w, R = x2 + gap, U = y1 - gap - hgt, D = y2 + gap;
      const spots = [[R, cy], [L, cy], [cx, D], [cx, U], [R, U], [R, D], [L, U], [L, D]].map(([x, y]) => [Math.max(0, Math.min(x, W - w)), Math.max(0, Math.min(y, H - hgt))]);
      const cost = ([x, y]) => { const q = [x, y, x + w, y + hgt]; return 2 * shapes.filter(s => hit(q, s)).length + taken.filter(s => hit(q, s)).length; };
      const [x, y] = spots.reduce((best, c) => cost(c) < cost(best) ? c : best); taken.push([x, y, x + w, y + hgt]); return [x, y + fs * 1.22];
    };
    mine.forEach((g, k) => {
      const on = hi === g.key, cls = `gr ${g.user ? 'user' : 'model'}${on ? ' hi' : ''}`, [x1, y1, x2, y2] = g.bbox, text = (g.user ? 'you · ' : '') + g.label;
      const name = text ? label(...beside(shapes[k], (text.length * 0.58 + 1) * fs), text, on) : '';
      if (g.path) parts.push(`<g class="${cls}" data-key="${g.key}"><polyline class="shape" points="${g.path.map(p => p.join(',')).join(' ')}"/>${name}</g>`);
      else if (g.point) parts.push(`<g class="${cls}" data-key="${g.key}"><circle class="shape" cx="${x1}" cy="${y1}" r="${r}"/><circle class="dot" cx="${x1}" cy="${y1}" r="${r * 0.32}"/>${name}</g>`);
      else parts.push(`<g class="${cls}" data-key="${g.key}"><rect class="shape${frozen ? '' : ' stale'}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="${2 / scale}"/>${name}</g>`);
    });
    ui.drafts.filter(d => d.camera === t.key).forEach(d => parts.push(userSvg(d, scale, fs, pad, place)));
    if (t.drag) parts.push(t.drag.crop ? cropSvg(t.drag.rect) : userSvg({ bbox: t.drag.rect, label: '', id: 'drag' }, scale, fs, pad, place));
    t.svg.classList.toggle('focus', !!hi);
    t.svg.innerHTML = parts.join('');
  });
}
const cropSvg = ([x1, y1, x2, y2]) => `<rect class="crop-sel" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"/>`;
function userSvg(d, scale, fs, pad, place) {
  const [x1, y1, x2, y2] = d.bbox, c = 3.5 / scale;
  if (d.id === 'drag')  // still drawing: the white dashed rubber band
    return `<g class="gr"><rect class="ubox-shadow" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"/><rect class="ubox" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"/>` +
      [[x1, y1], [x2, y1], [x1, y2], [x2, y2]].map(([x, y]) => `<rect class="ucorner" x="${x - c}" y="${y - c}" width="${2 * c}" height="${2 * c}"/>`).join('') + '</g>';
  // drawn (being named, or in the message): the model-grounding template green, labelled as the overlay labels it
  const text = d.label ? `you · ${d.label}` : '', w = (text.length * 0.58 + 1) * fs, on = ui.hiDraft === d.id || d.id === 'pending';
  const lab = (lx, ly) => text ? `<g class="lab${on ? ' on' : ''}"><rect x="${lx}" y="${ly - fs * 1.22}" width="${w}" height="${fs * 1.42}" rx="${3 / scale}"/><text x="${lx + fs * 0.45}" y="${ly - fs * 0.15}" font-size="${fs}">${esc(text)}</text></g>` : '';
  const cls = `gr model draft${on ? ' hi' : ''}`;
  if (d.point) { const r = 9 / scale; return `<g class="${cls}" data-draft="${d.id}"><circle class="shape" cx="${x1}" cy="${y1}" r="${r}"/><circle class="dot" cx="${x1}" cy="${y1}" r="${r * 0.32}"/>${lab(...place(x1 + r * 1.4, y1 + fs * 0.5, w))}</g>`; }
  return `<g class="${cls}" data-draft="${d.id}"><rect class="shape" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="${2 / scale}"/>${lab(...place(x1, y1 - pad, w))}</g>`;
}
// Drag a box (default / Box tool), click a point (Point tool) or drag an aspect-locked crop (Inference → crop).
// The grounding the cursor is at in a camera tile: within NEAR css px of a point, a box's edge or inside it, a path's
// vertices; the nearest one, the smaller shape on a tie (a box inside a box).
const NEAR = 14;
function nearGrounding(svg, cam, [x, y]) {
  const { turn } = overlayState(); if (!turn || !ui.display.groundings) return null;
  const c = contentRect(svg, cam), thr = NEAR * c.W / (c.width || 1); let best = null;
  for (const g of turnGroundings(turn)) {
    if (g.onAttachment || g.camera !== cam) continue; const [x1, y1, x2, y2] = g.bbox;
    const d = g.path ? Math.min(...g.path.map(p => Math.hypot(p[0] - x, p[1] - y))) : Math.hypot(Math.max(x1 - x, 0, x - x2), Math.max(y1 - y, 0, y - y2)), area = (x2 - x1) * (y2 - y1);
    if (d <= thr && (!best || d < best.d || (d === best.d && area < best.area))) best = { d, area, key: g.key };
  }
  return best?.key ?? null;
}
function bindDraw(tile, svg, key, idx) {
  const t = () => tiles.find(x => x.key === key);
  const pt = e => { const c = contentRect(svg, key); return [Math.max(0, Math.min(c.W, (e.clientX - c.left) / c.width * c.W)), Math.max(0, Math.min(c.H, (e.clientY - c.top) / c.height * c.H))]; };
  let start = null;
  tile.addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.target.closest('.label-input')) return;
    start = pt(e); tile.setPointerCapture(e.pointerId); e.preventDefault();
  });
  tile.addEventListener('pointermove', e => {
    if (start) {
      const p = pt(e);
      if (ui.tool === 'crop') t().drag = { crop: true, rect: [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.max(start[0], p[0]), Math.max(start[1], p[1])] };
      else if (ui.tool === 'preview') return;
      else if (ui.tool !== 'point') t().drag = { rect: [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.max(start[0], p[0]), Math.max(start[1], p[1])] };
      renderOverlays(); return;
    }
    const draft = e.target.closest?.('g.gr')?.dataset.draft, near = draft ? null : nearGrounding(svg, key, pt(e));
    if (near !== (ui.focus?.g ?? null) || draft !== (ui.hiDraft ?? undefined)) hoverKey(near ? { turn: near.split(':')[0], g: near } : null, draft);
  });
  tile.addEventListener('pointerleave', () => { if (!start) hoverKey(null, null); });
  tile.addEventListener('pointerup', e => {
    if (!start) return; const p = pt(e), drag = t().drag; t().drag = null; const s0 = start; start = null;
    if (ui.tool === 'crop') { if (drag) setCrop(idx, drag.rect); return renderOverlays(); }
    if (ui.tool === 'preview') return;
    if (ui.tool === 'point') return askLabel(tile, svg, key, [p[0], p[1], p[0], p[1]], true);
    const box = drag?.rect, w = box && toWire(box, key);  // a box spans >= 3 units of 1000 each way (annotator rule)
    if (!box || w[2] - w[0] < 3 || w[3] - w[1] < 3) { if (Math.hypot(p[0] - s0[0], p[1] - s0[1]) < 4 && ui.tool === 'box') hint('Drag to draw a box.'); return renderOverlays(); }
    askLabel(tile, svg, key, box, false);
  });
}
// The camera image as letterboxed in its tile (canvas/img object-fit: contain, svg xMidYMid meet).
const spaceOf = key => { const i = CAMERAS.findIndex(c => c.key === key), c = ui.cam?.cams[i]; return ui.tool === 'crop' && c ? [c.render[1], c.render[0]] : ui.tool === 'preview' && c ? [camOut(c)[1], camOut(c)[0]] : GROUNDING_SPACE[key]; };
function contentRect(svg, key) {
  const r = svg.getBoundingClientRect(), [W, H] = spaceOf(key), k = Math.min(r.width / W, r.height / H);
  return { left: r.left + (r.width - W * k) / 2, top: r.top + (r.height - H * k) / 2, width: W * k, height: H * k, W, H };
}
function askLabel(tile, svg, key, box, point) {  // the shape stays (green) while its inline label is typed next to it
  document.querySelectorAll('.cam .label-input').forEach(x => x.remove()); ui.drafts = ui.drafts.filter(d => d.id !== 'pending');
  const c = contentRect(svg, key), tr = tile.getBoundingClientRect(), r = { width: c.width, height: c.height, dx: c.left - tr.left, dy: c.top - tr.top };
  const input = h('input', { placeholder: point ? 'Label, e.g. mug handle' : 'Label, e.g. red cup', value: '', maxlength: 120 });
  const done = ok => {
    const label = cleanLabel(input.value), err = ok && labelError(label);
    if (err) { input.classList.add('bad'); input.placeholder = err; return input.focus(); }
    pop.remove(); ui.drafts = ui.drafts.filter(d => d.id !== 'pending');  // Enter: the named draft; Esc: the shape is removed
    if (ok) addDraft({ bbox: box.map(Math.round), label, camera: key, point }); else renderOverlays();
  };
  const pop = h('div', { class: 'label-input', style: `left:${Math.max(0, Math.min(tr.width - 190, r.dx + box[0] / c.W * r.width))}px;top:${Math.min(tr.height - 36, r.dy + box[3] / c.H * r.height + 6)}px` }, input, ib('check', { title: 'Add to the message', onclick: () => done(true) }));
  input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); done(true); } if (e.key === 'Escape') done(false); });
  pop.addEventListener('pointerdown', e => e.stopPropagation());
  tile.append(pop); ui.drafts.push({ id: 'pending', bbox: box, camera: key, point, label: '' }); renderOverlays(); input.focus();
}
let draftId = 0, lastRange = null;
document.addEventListener('selectionchange', () => { const s = getSelection(); if (s.rangeCount && $('#input').contains(s.anchorNode)) lastRange = s.getRangeAt(0).cloneRange(); });
// Insert at the message cursor (anywhere in the text) as an atomic chip that serializes to the grounding JSON,
// with a space on a side only when the neighbouring text is not whitespace (viser_console insert()).
function insertAtCaret(node) {
  const input = $('#input'); input.focus();
  const r = lastRange && input.contains(lastRange.startContainer) ? lastRange : (() => { const x = document.createRange(); x.selectNodeContents(input); x.collapse(false); return x; })();
  r.deleteContents();
  const before = r.cloneRange(); before.setStart(input, 0); const prev = before.toString().slice(-1);
  const after = r.cloneRange(); after.setEnd(input, input.childNodes.length); const next = after.toString().slice(0, 1);
  const right = document.createTextNode(next && /\s/.test(next) ? '' : ' ');
  r.insertNode(right); r.insertNode(node); if (prev && !/\s/.test(prev) && !prev.endsWith('\u00a0')) r.insertNode(document.createTextNode(' '));
  const c = document.createRange(); c.setStartAfter(right); c.collapse(true); const s = getSelection(); s.removeAllRanges(); s.addRange(c); lastRange = c.cloneRange();
}
function addDraft(d) { d.id = 'd' + draftId++; ui.drafts.push(d); insertAtCaret(chipEl(d, true)); renderOverlays(); }
function removeDrafts(pred) { $('#input').querySelectorAll('.u-chip').forEach(c => { const d = ui.drafts.find(x => x.id === c.dataset.draft); if (d && pred(d)) c.remove(); }); ui.drafts = ui.drafts.filter(d => !pred(d)); renderOverlays(); }
function chipEl(g, draft = false, key = null) {
  const el = h('span', { class: 'g-chip' + (g.user || draft ? ' u-chip' : '') + (g.point ? ' pt' : ''), contenteditable: draft ? 'false' : null, 'data-key': key, 'data-draft': draft ? g.id : null, title: draft ? gjson(g) : `${g.point ? 'point' : 'box'} · ${g.camera}` },
    h('i'), g.label || 'box', h('small', {}, CAM_SHORT[g.camera]), draft ? h('span', { class: 'x', title: 'remove', onclick: () => removeDrafts(d => d.id === g.id) }, '×') : null);
  el.addEventListener('mouseenter', () => draft ? hoverKey(null, g.id) : hoverKey(key ? { turn: key.split(':')[0], g: key } : null));
  el.addEventListener('mouseleave', () => hoverKey(null, null));
  if (!draft) el.addEventListener('click', () => { ui.pinned = ui.pinned?.g === key ? null : { turn: key.split(':')[0], g: key }; renderOverlays(); });
  return el;
}
function hoverKey(k, draft) {
  ui.focus = k; ui.hiDraft = draft || null;
  document.querySelectorAll('.g-chip.hi, .att-ov g.hi').forEach(c => c.classList.remove('hi'));
  document.querySelectorAll('.att-ov svg').forEach(v => v.classList.toggle('focus', !!k?.g && !!v.querySelector(`[data-key="${k.g}"]`)));
  document.querySelectorAll('.turn.focus').forEach(c => c.classList.remove('focus'));
  if (k) { document.querySelectorAll(`.g-chip[data-key="${k.g}"], .att-ov g[data-key="${k.g}"]`).forEach(c => c.classList.add('hi')); document.querySelector(`[data-turn="${k.turn}"]`)?.classList.add('focus'); }
  if (draft) document.querySelectorAll(`.u-chip[data-draft="${draft}"]`).forEach(c => c.classList.add('hi'));
  renderOverlays();
}
// The task's own prompt waits in the message box whenever the box is empty: at startup, after a task or robot switch, Home, Zero Joint
// and a reset (a finished episode). What the user typed, or is typing, is never replaced.
function offerPrompt(s = S(), acted = false) {
  const p = s?.station.info?.prompt, box = $('#input');
  if (!p || s !== S() || serializeInput().trim() || ui.attachment || ui.drafts?.length || (!acted && document.activeElement === box)) return;
  fill(box, document.createTextNode(p)); if (acted) placeCaretEnd(box);
}
const placeCaretEnd = el => { const r = document.createRange(); r.selectNodeContents(el); r.collapse(false); const s = getSelection(); s.removeAllRanges(); s.addRange(r); };
function serializeInput() {
  let out = '';
  const walk = n => n.childNodes.forEach(c => {
    if (c.nodeType === 3) out += c.textContent;
    else if (c.classList?.contains('u-chip')) { const d = ui.drafts.find(x => x.id === c.dataset.draft); if (d) out += gjson(d); }
    else if (c.nodeName === 'BR') out += '\n';
    else { if (c.nodeName === 'DIV' && out && !out.endsWith('\n')) out += '\n'; walk(c); }
  });
  walk($('#input'));
  return out.replace(/ /g, ' ').trim();
}
// Box / Point tools: enlarge the cameras for drawing; Esc or the button again finishes.
function setTool(tool) {
  ui.tool = ui.tool === tool ? null : tool;
  const cams = $('#cams'), cam = ui.tool === 'crop' || ui.tool === 'preview'; cams.classList.toggle('big', !!ui.tool);
  if (!$('#cams-close')) cams.append(ib('close', { class: 'orb xs cams-close', id: 'cams-close', 'aria-label': 'Done', onclick: () => setTool(null) }));  /* zero-text way out (Esc works too) */ cams.classList.toggle('off', !ui.display.cams && !ui.tool);
  cams.dataset.hint = ui.tool === 'box' ? 'Drag on any camera to add a box at the cursor · Esc to finish' : ui.tool === 'point' ? 'Click on any camera to add a point at the cursor · Esc to finish'
    : ui.tool === 'crop' ? 'Drag a crop on any camera (full render) · Esc to fold back' : ui.tool === 'preview' ? 'Model input with the pending crop and zoom · Esc to fold back' : '';
  $('#box-btn').classList.toggle('on', ui.tool === 'box'); $('#point-btn').classList.toggle('on', ui.tool === 'point');
  if (cam && !ui.cam.frames) loadFrames(); if (!cam) tiles.forEach(t => { t.tile.classList.remove('still', 'camview'); });
  refreshSettings(); requestAnimationFrame(renderOverlays);
}
$('#box-btn').addEventListener('click', () => setTool('box'));
$('#point-btn').addEventListener('click', () => setTool('point'));
document.addEventListener('keydown', e => { if (e.key === 'Escape' && ui.tool && !e.target.closest?.('.label-input')) setTool(null); });
// ---- camera pipeline (the camera_pipeline: render -> crop -> zoom -> model input), edited in Settings
const zoomed = (v, z) => Math.max(1, Math.floor(v * z + 0.5));
const camOut = c => { const [h0, w0] = c.crop ? [c.crop[3], c.crop[2]] : c.render; return +c.zoom === 1 ? [h0, w0] : [zoomed(h0, +c.zoom), zoomed(w0, +c.zoom)]; };
const camText = c => [c.source && (c.source[0] !== c.render[0] || c.source[1] !== c.render[1]) ? `render ${c.source[1]}×${c.source[0]} → ${c.source[0] * c.render[1] === c.source[1] * c.render[0] ? 'resize' : 'centre crop'} ${c.render[1]}×${c.render[0]}` : `render ${c.render[1]}×${c.render[0]}`,
  c.crop ? `crop ${c.crop[2]}×${c.crop[3]} at (${c.crop[0]}, ${c.crop[1]})` : 'no crop', +c.zoom === 1 ? 'no zoom' : `zoom ×${+c.zoom}`, `${camOut(c)[1]}×${camOut(c)[0]}`].join(' → ');
const camErr = c => { const [h0, w0] = c.render, z = +c.zoom, e = []; if (c.crop) { const [x, y, w, h1] = c.crop; if (w < 16 || h1 < 16) e.push('crop under 16 px'); if (x < 0 || y < 0 || x + w > w0 || y + h1 > h0) e.push('crop leaves the render'); }
  if (!(z >= 0.1 && z <= 4)) e.push('zoom 0.1–4'); else if (!e.length && camOut(c).some(v => v < 16 || v > 4096)) e.push('model input 16–4096 px'); return e.join('; '); };
const clonePipe = p => p && { preset: p.preset, cams: p.cameras.map(c => ({ source: c.source, render: [...c.render], crop: c.crop ? [...c.crop] : null, zoom: c.zoom })) };
const pipeKey = p => JSON.stringify(p.cams.map(c => [c.render, c.crop, +c.zoom]));
function syncCam(force = false) {  // pending edits follow the station unless the user has edits in flight
  const live = clonePipe(S().station.info?.camera_pipeline); if (!live) { ui.cam = null; return; }
  if (force || !ui.cam || ui.cam.liveKey !== pipeKey(live) && !ui.cam.dirty) ui.cam = { ...live, liveKey: pipeKey(live), tab: ui.cam?.tab ?? 0, dirty: false };
}
function setCrop(i, [x1, y1, x2, y2]) {
  const c = ui.cam.cams[i], [W, H] = [c.render[1], c.render[0]], x = Math.max(0, Math.round(x1)), y = Math.max(0, Math.round(y1));
  const w = Math.min(W - x, Math.round(x2 - x1)), h0 = Math.min(H - y, Math.round(y2 - y1));
  c.crop = w >= W - 1 && h0 >= H - 1 ? null : [x, y, Math.max(16, w), Math.max(16, h0)]; ui.cam.tab = i; ui.cam.dirty = true; ui.cam.preset = 'Custom'; refreshSettings();
}
async function loadFrames() {
  const st = S().station, P = ui.cam; if (!st.frames) return hint('This station has no full frames', true);
  try { P.frames = await st.frames(); P.imgs = P.frames.map(u => { const im = new Image(); im.onload = drawCamFig; im.src = u; return im; }); renderOverlays(); } catch (err) { hint(err.message, true); }
}
function renderCamTile(t) {  // crop mode: full render + every pending crop; preview: the would-be model input
  const c = ui.cam.cams[t.i], [W, H] = spaceOf(t.key), src = ui.cam.frames[t.i];
  t.tile.classList.add('still', 'camview'); t.tile.style.aspectRatio = `${W} / ${H}`; t.svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (ui.tool === 'crop') { if (t.img.src !== src) t.img.src = src; t.img.style.objectFit = 'contain'; }
  else { const [h0, w0] = camOut(c), cr = c.crop || [0, 0, c.render[1], c.render[0]], cv = document.createElement('canvas'); cv.width = w0; cv.height = h0;
    const im = new Image(); im.onload = () => { cv.getContext('2d').drawImage(im, ...cr, 0, 0, w0, h0); t.img.src = cv.toDataURL('image/jpeg', 0.9); }; if (t.img.dataset.pv !== src + JSON.stringify(c)) { t.img.dataset.pv = src + JSON.stringify(c); im.src = src; } }
  const lab = t.tag.children[1]; lab.hidden = false; lab.className = 'frozen'; lab.textContent = ui.tool === 'crop' ? `${c.render[1]}×${c.render[0]}` : `${camOut(c)[1]}×${camOut(c)[0]}`;
  const r = ui.tool === 'crop' && (t.drag?.rect || (c.crop && [c.crop[0], c.crop[1], c.crop[0] + c.crop[2], c.crop[1] + c.crop[3]]));
  t.svg.innerHTML = r ? cropSvg(r) : '';
}

// ------------------------------------------------------------------ dialogue (chronological, fixed depth, scrollable)
const tr = () => $('#transcript');
tr().addEventListener('scroll', () => { const t = tr(); ui.stick = t.scrollTop + t.clientHeight >= t.scrollHeight - 4; });  // pinned exactly by the observer below
// collapsed strip shows one turn: the latest reasoning / reply (act groups and your own message only if nothing else)
const markCur = () => { const k = [...tr().children].reverse(); k.forEach(e => e.classList.remove('cur')); (k.find(e => /\bturn (think|chat|error|system|prefill)\b/.test(e.className)) || k[0])?.classList.add('cur'); };
const follow = () => { markCur(); if (ui.stick) tr().scrollTop = tr().scrollHeight; };
// stick-to-bottom for every growth (streamed text, act rows, thumbnails decoding), not only the render paths that call follow:
// at the bottom the newest lines stay in view and older ones roll up; scrolled away, nothing moves until you scroll back
{ let q = 0; const pin = () => { q = 0; if (ui.stick) tr().scrollTop = tr().scrollHeight; }, soon = () => { q ||= requestAnimationFrame(pin); };
  new MutationObserver(soon).observe(tr(), { childList: true, subtree: true, characterData: true }); tr().addEventListener('load', soon, true);
  new ResizeObserver(soon).observe(tr()); }
// The reasoning panel sits flush under the message bar: it opens by itself when a reasoning turn starts, the one
// button folds it (then a down triangle, "Expand reasoning"); "Reasoning..." shows top-left while anything generates.
const finished = t => t.done && !t.cut;  // not a turn the end of the episode cut (protocol.js settle)
const generating = s => !!s && (s.state === 'running' || !!s.chatPending || !!s.prefillPending || s.turns.some(t => !t.done && ['act', 'think', 'chat', 'prefill'].includes(t.kind)));
// The status line over the transcript: "Reasoning... (Input … tokens · Output … tokens)" while the model generates, the counters alone after.
function genStatus(gen = generating(S())) { const g = $('#gen-status'); g.classList.toggle('on', gen); $('#gen-label').hidden = !gen; g.hidden = !gen && !$('#timeline-stats').textContent; }
function renderDock() {
  const s = S(), d = $('#dialogue'), gen = generating(s), content = !!s?.turns.some(t => t.kind !== 'system'), b = $('#dlg-expand');
  // The conversation panel rises above the bar. It opens when a reply starts and folds to a preview line when the robot
  // starts to run (the station stays in view); the handle's choice holds until the robot next starts or stops.
  const run = s?.state === 'running';
  if (run !== ui.wasRun) { ui.foldUser = false; if (run) ui.folded = true; }
  else if (gen && !ui.wasGen && !run && !ui.foldUser) ui.folded = false;
  ui.wasGen = gen; ui.wasRun = run;
  d.classList.toggle('gone', !content && !gen); d.classList.toggle('folded', ui.folded); d.classList.toggle('expanded', !ui.folded);
  genStatus(gen);
  b.dataset.tip = ui.folded ? 'Show the conversation' : 'Fold the conversation'; b.setAttribute('aria-label', b.dataset.tip);
  $('#dock').classList.toggle('joined', !d.classList.contains('gone'));
  // before the first message the composer waits mid-page under the scene (a coding-agent empty state)
  const started = !!s && (s.state === 'running' || s.turns.some(t => ['user', 'act', 'think', 'chat', 'prefill'].includes(t.kind)));
  $('#dock').classList.toggle('intro', !started);
  document.body.classList.toggle('chat', chatMode(s));
}
// General understanding (an image or video alone, no robot observation) is a plain chat: the station and the camera
// tiles step aside and the conversation above the bar takes the page. It lasts while such an upload is attached,
// and after it is sent until the robot acts or a robot message follows.
function chatMode(s = S()) {
  if (ui.attachment) return !ui.attachment.robot;
  const last = s && [...s.turns].reverse().find(t => t.kind === 'user');
  return !!(last?.attachment && !last.frame) && !s.running;
}
ui.folded = false;
$('#dlg-expand').addEventListener('click', () => { ui.folded = !ui.folded; ui.foldUser = true; renderDock(); ui.stick = true; follow(); });
function rebuildTranscript() {
  const s = S(), root = tr(); root.replaceChildren(); s.nodes = new Map(); s.groups = new Map(); s.lastGroup = null;
  if (!s.turns.length) root.append(h('div', { class: 'empty' }));
  ui.stick = true; s.turns.forEach(renderTurn); renderOverlays(); renderTimeline(); renderDock(); follow();
}
function renderTurn(turn) {
  const s = S(), root = tr(); root.querySelector('.empty')?.remove();
  throttle('dock', renderDock, 50);
  if (turn.kind === 'act') { renderActGroup(turn); throttle('tl', renderTimeline, 150); return; }
  s.lastGroup = null;
  let el = s.nodes.get(turn.localId);
  const fresh = !el;
  el = turnEl(turn, el);
  if (fresh) { s.nodes.set(turn.localId, el); root.append(el); }
  el.querySelectorAll('img, video').forEach(m => m.addEventListener(m.tagName === 'IMG' ? 'load' : 'loadedmetadata', follow, { once: true }));  // media grows the turn
  follow(); throttle('ov', renderOverlays, 120); throttle('tl', renderTimeline, 150);
}
function turnEl(turn, old) {
  const el = old || h('div', { 'data-turn': turn.localId });
  const openState = old?.querySelector('details.thinking')?.open;
  el.className = `turn ${turn.kind}`; el.replaceChildren();
  const head = h('div', { class: 'turn-head' }), k = turn.kind;
  if (k === 'user') {
    add(head, h('span', { class: 'badge user' }, turn.task ? 'TASK' : 'YOU'), turn.task ? h('span', {}, 'simulator task prompt') : turn.instruction ? h('span', {}, 'instruction') : turn.attachment ? h('span', {}, turn.attachment.kind === 'video' ? (turn.frame ? 'ICL demo + observation' : 'video') : (turn.frame ? 'image + observation' : 'image')) : null, thumbs(turn));
    add(el, head, richText(turn.text, turn, 'user-text'));
    if (turn.attachment) add(el, h('div', { class: 'att' }, turn.attachment.kind === 'video' ? h('video', { src: turn.attachment.url, muted: true }) : h('img', { src: turn.attachment.url }), turn.attachment.name));
    return el;
  }
  if (k === 'system') { add(el, turn.text); return el; }
  if (k === 'error') { const [title, why] = classifyError(turn.text); add(el, h('div', { class: 'turn-head' }, h('span', { class: 'badge', style: 'color:var(--err)' }, 'ERROR'), h('b', {}, title)), h('div', { class: 'reason' }, why), h('code', { style: 'font-size:11px' }, turn.text)); return el; }
  const label = { think: 'THINK', chat: 'REPLY', prefill: 'ICL' }[k] || k.toUpperCase();
  add(head, h('span', { class: 'badge ' + k }, label), turn.obsSeq != null ? h('span', {}, `obs ${turn.obsSeq}`) : (k === 'chat' ? h('span', {}, turn.attachment ? `about ${turn.attachment}` : 'sensor-free') : null),
    k === 'prefill' ? h('span', {}, `authored by ${turn.author}`) : null, k === 'chat' && turn.thinking === false ? h('span', { class: 'tag' }, 'no reasoning') : null, metrics(turn), thumbs(turn));
  add(el, head);
  const { think, pub, closed } = parseTurnText(turn.text || '', reasons(turn)), streaming = !turn.done;
  if (turn.cut) add(head, h('span', { class: 'tag', title: 'The episode ended before this turn finished' }, turn.cut === 'task_done' ? 'task done' : 'cut off'));
  if (k === 'prefill') { add(el, richText(turn.text, turn, 'reason')); add(head, turn.cut ? null : turn.done ? h('span', {}, `applied · ${turn.tokens ?? '?'} tok`) : h('span', { class: 'spin' })); return el; }
  const emptyThought = closed && !think;
  if (emptyThought) add(head, h('span', { class: 'tag', title: 'The reply opened and closed its reasoning without text' }, 'empty reasoning'));
  if (!emptyThought && (think !== null || (streaming && reasons(turn)))) {
    const dur = (turn.tDone ?? performance.now()) - turn.t0, thinking = streaming && !closed;
    const det = h('details', { class: 'thinking' }, h('summary', {}, thinking ? h('span', { class: 'spin' }) : null, h('span', {}, thinking ? ` Thinking… ${ms(dur)}` : `Thought for ${ms(dur)}`), h('small', { class: 'muted' }, turn.tokens ? ` · ${turn.tokens} tok` : '')),
      richText(think ?? turn.text ?? '', turn, 'reason', thinking));
    det.open = openState ?? (k === 'think' || thinking); add(el, det);
  }
  if (pub || (streaming && !reasons(turn))) add(el, richText(pub || turn.text || '', turn, 'public', streaming));
  const fig = attachmentOverlay(turn); if (fig) add(el, fig);
  if (turn.debug && Object.keys(turn.debug).length) add(el, debugTable(turn.debug));
  return el;
}
function attachmentOverlay(turn) {
  const gs = turnGroundings(turn).filter(g => g.onAttachment);
  if (!gs.length || turn.attachmentKind !== 'image' || !turn.attachmentUrl) return null;
  const fig = h('div', { class: 'att-ov' }, h('img', { src: turn.attachmentUrl }), h('small', {}, turn.attachment));
  fig.insertAdjacentHTML('beforeend', `<svg class="ov" viewBox="0 0 1000 1000" preserveAspectRatio="none">${gs.map(g => { const [x1, y1, x2, y2] = g.wire;
    return `<g class="gr model" data-key="${g.key}">${g.point ? `<circle class="shape" cx="${x1}" cy="${y1}" r="14"/>` : `<rect class="shape" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"/>`}</g>`; }).join('')}</svg>`);
  fig.addEventListener('pointermove', e => { const g = e.target.closest?.('g.gr'); hoverKey(g ? { turn: g.dataset.key.split(':')[0], g: g.dataset.key } : null); });
  fig.addEventListener('pointerleave', () => hoverKey(null));
  return fig;
}
function richText(text, turn, cls, caret = false) {
  const div = h('div', { class: cls + (cls === 'user-text' && turn.instruction ? ' instr' : '') });
  let idx = 0; const all = turnGroundings(turn);
  for (const sg of scanGroundings(text.replace(/<\|[^|]*\|>/g, ''))) {
    if (typeof sg === 'string') div.append(sg);
    else { const match = all.find((g, j) => j >= idx && g.label === sg.g.label && g.wire.join() === sg.g.wire.join()); if (match) idx = all.indexOf(match) + 1; div.append(chipEl({ ...sg.g, user: turn.kind === 'user' }, false, match?.key)); }
  }
  if (caret) div.append(h('span', { class: 'caret' }));
  return div;
}
function thumbs(turn) {
  if (!turn.frame?.urls) return null;
  return h('span', { class: 'thumbs', title: 'Frames the model saw — hover to show them on the cameras', onmouseenter: () => hoverKey({ turn: turn.localId }), onmouseleave: () => hoverKey(null) }, turn.frame.urls.map(u => h('img', { src: u })));
}
function metrics(turn) {
  const m = h('span', { class: 'metrics' });
  if (turn.tRoute) m.append(h('span', {}, 'route ', h('em', {}, ms(turn.tRoute - turn.t0))));
  if (turn.tDone) m.append(h('span', {}, 'total ', h('em', {}, ms(turn.tDone - turn.t0))));
  return m;
}
function debugTable(fields) {
  return h('details', { class: 'dbg' }, h('summary', {}, `debug · ${Object.keys(fields).length} fields`), h('table', {}, Object.entries(fields).map(([k, v]) => h('tr', {}, h('td', {}, k), h('td', {}, typeof v === 'number' ? +v.toFixed(3) + '' : String(v))))));
}
function classifyError(msg) {
  const m = msg.toLowerCase();
  if (m.includes('401') || m.includes('unauthorized')) return ['Model authentication failed', 'The model API rejected authentication (401). Refresh the token for this endpoint.'];
  if (m.includes('403') || m.includes('forbidden')) return ['Model access denied', 'The model API denied access (403).'];
  if (m.includes('timeout') || m.includes('timed out')) return ['Model response timed out', 'No model response arrived before the timeout.'];
  if (m.includes('station')) return ['Station error', 'The station adapter reported an error; the model session is unaffected.'];
  if (m.includes('not supported') || m.includes('notimplemented')) return ['Not supported by this server', 'Check its capabilities under Settings → Advanced.'];
  return ['Model request failed', 'Check that the model server is running. Details are in the server log.'];
}
function renderActGroup(turn) {
  const s = S(), root = tr();
  let g = s.groups.get(turn.localId) || (s.lastGroup && !s.lastGroup.closed ? s.lastGroup : null);
  if (!g) { g = { turns: [], el: h('div', { class: 'act-group' }) }; s.lastGroup = g; root.append(g.el); }
  if (!g.turns.includes(turn)) g.turns.push(turn);
  s.groups.set(turn.localId, g);
  throttle('g' + g.turns[0].localId, () => { drawActGroup(g); follow(); }, 100);
}
const sampChip = a => a ? h('span', { class: 'samp' + (a.bad.length ? ' bad' : ''), title: `Applied by the engine (server turn ${a.turn ?? '?'}, obs ${a.seq}): text T ${f2(a.ap.tT)} top-k ${a.ap.tK}, action T ${f2(a.ap.aT)} top-k ${a.ap.aK}`
  + (a.adapt ? ` (base ${f2(a.base)}, adaptive ${a.adapt > 0 ? '+' : '−'}${f2(Math.abs(a.adapt))})` : '') + (a.sent ? `. Sent: ${f2(a.sent.tT)}/${a.sent.tK} · ${f2(a.sent.aT)}/${a.sent.aK}` : '') + (a.bad.length ? `. MISMATCH: ${a.bad.join('; ')}` : '') },
  `T ${f2(a.ap.aT)}${a.adapt ? (a.adapt > 0 ? '↑' : '↓') : ''}`) : null;
function drawActGroup(g) {
  const done = g.turns.filter(finished), lat = done.map(t => t.tDone - t.t0), budget = S().execMs;
  const open = g.el.querySelector('details')?.open ?? false, last = g.turns[g.turns.length - 1];
  const rows = h('div', { class: 'act-rows' }, [...g.turns].reverse().slice(0, 80).map(t => h('div', { class: 'act-row', 'data-turn': t.localId, onmouseenter: () => hoverKey({ turn: t.localId }), onmouseleave: () => hoverKey(null) },
    h('span', { class: 'badge act' }, 'ACT'), h('code', {}, `action_chunk(obs=${t.obsSeq})`), h('span', {}, t.actions ? `${t.actions.shape?.join('×')}` : '…'), sampChip(t.sampling),
    t.timing ? h('span', { class: 'metrics' }, ['prepare_ms', 'generate_ms', 'decode_ms'].map(k => t.timing[k] != null ? h('span', {}, k.split('_')[0] + ' ', h('em', {}, ms(t.timing[k]))) : null)) : null,
    h('span', { class: 'lat' + (finished(t) && t.tDone - t.t0 > budget ? ' over' : '') }, t.cut ? 'cut off' : t.done ? ms(t.tDone - t.t0) : h('span', { class: 'spin' })))));
  const det = h('details', {}, h('summary', {}, h('span', { class: 'badge act' }, 'ACT'), h('span', { class: 'tool-l' }, `${done.length} action chunk${done.length === 1 ? '' : 's'}`),
    h('span', { class: 'metrics' }, h('span', {}, 'p50 ', h('em', {}, ms(p50(lat)))), h('span', {}, 'max ', h('em', {}, ms(lat.length ? Math.max(...lat) : null)))), sampChip(last.sampling ?? [...g.turns].reverse().find(t => t.sampling)?.sampling),
    g.turns.some(t => t.sampling?.bad.length) ? h('span', { class: 'samp bad' }, 'sampling mismatch') : null, last.done ? null : h('span', { class: 'spin' })), rows);
  det.open = open; g.el.className = 'act-run-wrap'; fill(g.el, det);
}
const kTok = n => n < 1e3 ? String(n) : n < 1e6 ? `${(n / 1e3).toFixed(n < 1e4 ? 2 : 1)}k` : `${(n / 1e6).toFixed(2)}M`;
// The time the model has run in this conversation: it stands still while paused, and the first step of a new conversation starts it at 0.
function runClock(s, now = performance.now()) {
  let c = s.clock ??= { ms: 0, since: null }; const gen = generating(s);
  if (gen && c.stale) c = s.clock = { ms: 0, since: null };
  if (gen && c.since == null) c.since = now; else if (!gen && c.since != null) { c.ms += now - c.since; c.since = null; }
  return c.ms + (c.since != null ? now - c.since : 0);
}
const mSS = ms => { const t = Math.floor(ms / 1000); return `${Math.floor(t / 60)} m ${String(t % 60).padStart(2, '0')} s`; };
function renderTimeline() {  // the session's run time and token counters (each turn shows its own latency)
  const t = S().tok, el = $('#timeline-stats'), ran = runClock(S()); if (!t) { el.textContent = ''; return genStatus(); }
  const started = t.in != null || t.live > 0;
  el.textContent = started ? `${mSS(ran)} · Input ${t.in != null ? kTok(t.in) : '—'} tokens · Output ${kTok(t.out + t.live)} tokens` : '';
  el.title = 'Time the model has run in this conversation (paused time is not counted). Session tokens, exact from the engine at each action chunk (then live while a turn streams). Input: every token fed to the model — '
    + 'image patches, proprio state, text and chat template — summed over turns (the session prefix is kept, not re-fed). '
    + 'Output: generated action codes + reasoning / reply text.';
  genStatus();
}

// ------------------------------------------------------------------ message bar: Send / Start / Pause / Home, uploads
$('#input').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(primaryKind()); } });
$('#input').addEventListener('input', () => { const live = new Set([...$('#input').querySelectorAll('.u-chip')].map(c => c.dataset.draft)); ui.drafts = ui.drafts.filter(d => d.id === 'pending' || live.has(d.id)); renderOverlays(); });
$('#input').addEventListener('paste', e => { e.preventDefault(); document.execCommand('insertText', false, e.clipboardData.getData('text/plain')); });
$('#composer').addEventListener('submit', e => e.preventDefault());
// Send: request a reply; text keeps the run/pause state, an upload leaves actions
// paused. Start: send the new message (if any) and act after the reply; with no new text, resume (or start on the
// task prompt). Pause: stop automatic actions; the draft stays. Home: pause, then drive both arms to the home
// pose with the grippers open.
$('#send-btn').addEventListener('click', () => submit('ask'));
$('#start-btn').addEventListener('click', () => start());
$('#pause-btn').addEventListener('click', () => S().pause());
// One button: click = Home, double-click = Zero Joint. The first click stops the run, the voice and the chunk dots at
// once; the ramp starts when no second click followed (HOME_WAIT), so a double-click never starts Home first.
const HOME_WAIT = 350; let homeTimer = 0;
$('#home-btn').addEventListener('click', e => {
  const s = S(); clearTimeout(homeTimer);
  if (e.detail >= 2 && s.station.zero) return goHome('zero');
  hush(); s.station.sendView?.({ chunk: false }); s.pause();
  if (!s.station.zero) return goHome();
  homeTimer = setTimeout(() => { if (s === S()) goHome(); }, HOME_WAIT);
});
async function start() {
  const s = S();
  if (serializeInput() || ui.attachment) return submit('act');
  if (s.handshook) { try { await s.homeFirst(); } catch (e) { return hint(e.message, true); } return s.start(); }
  const t = s.station.info?.prompt; if (!t) { hint('Write an instruction first.', true); return $('#input').focus(); }
  try { ui.stick = true; await s.instruct(t); } catch (e) { hint(e.message, true); }
}
// Real station fault window (station_server pushes {type: 'fault'}): the station holds every arm at its last command
// and plays no chunk until the operator resumes (only once every fault cleared). The window never blocks the page:
// Home, Zero Joint and gravity compensation keep working (on the arms with control). X / Esc closes it and a badge
// stays while held; a new fault reopens it.
function renderFault(f = S()?.station.fault) {
  const box = $('#fault'), badge = $('#fault-badge'), held = !!f?.held;
  if (!held) { ui.faultClosed = null; box.hidden = badge.hidden = true; return box.replaceChildren(); }
  if (S().running) S().pause();
  const closed = ui.faultClosed === f.version; box.hidden = closed; badge.hidden = !closed;
  badge.textContent = `Held · ${f.faults.filter(x => x.active).map(x => x.device).join(', ') || 'faults cleared, Resume'}`;
  box.replaceChildren(h('div', { class: 'fault-card', role: 'alertdialog', 'aria-label': 'Station held' },
    h('button', { class: 'ib fault-x', title: 'Close (Esc): the station stays held', 'aria-label': 'Close', onclick: closeFault }, icon('close')),
    h('h3', {}, 'Station held: arms holding their last command'),
    h('ul', {}, ...f.faults.map(x => h('li', { class: x.active ? 'active' : 'cleared' }, h('b', {}, x.device), ` · ${x.active ? x.detail : `cleared (was: ${x.first})`}`))),
    h('p', { class: 'note' }, f.resumable ? 'Every fault cleared. Resume continues from the held pose.' : 'The robot cannot run until every fault above clears; then Resume.'),
    h('div', { class: 'fault-actions' },
      h('button', { class: 'btn', disabled: !f.arms?.length, title: 'Arms to the home pose, grippers open (an arm without control is skipped)', onclick: () => goHome() }, 'Home'),
      h('button', { class: 'btn primary', disabled: !f.resumable, onclick: async () => { try { await S().station.resume(); hint('Resumed.'); } catch (e) { hint(e.message, true); } } }, 'Resume'))));
}
function closeFault() { const f = S()?.station.fault; if (f?.held) { ui.faultClosed = f.version; renderFault(f); } }
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('#fault').hidden) closeFault(); });
$('#fault-badge').addEventListener('click', () => { ui.faultClosed = null; renderFault(); });
async function goHome(kind = 'home', o = {}) {
  const s = S(), go = kind === 'zero' ? s.station.zero : s.station.home, what = kind === 'zero' ? 'Zero Joint' : 'Home';
  if (s.homing || !go) return;
  hush(); s.station.sendView?.({ chunk: false }); s.homing = kind; renderControls(); hint(kind === 'zero' ? 'Zero Joint: all joints to 0, grippers open…' : 'Going home: arms to the home pose, grippers open…');
  // no wait for the model's turn in flight: a chunk planned before Home is skipped by the station (stale anchor)
  // this conversation ends at once (transcript and context: the arms leave where the model's context had them); the next instruction opens a new one
  try { s.pause(); archive(s); const ended = s.endEpisode(), r = await go.call(s.station, { speed: s.options.playbackSpeed ?? 1, ...o }); await ended; offerPrompt(s, true); hint(r?.metrics?.note || `${what} reached. New conversation: the model's context is clear.`); return r; }
  catch (err) { hint(err.message, true); return null; } finally { s.homing = false; renderControls(); }
}
// The model's context is full: this conversation cannot go on. The arms go home on the slow rest ramp, then (real
// station) relax into gravity compensation; a piloted robot is homed by the pod (it may run with no browser open).
function contextLimit(s, { homing, running }) {
  ui.ctxLimit = { state: homing || running ? 'homing' : 'idle' }; renderCtxLimit();
  if (!homing && !running) return;  // not acting (e.g. a chat turn): no unrequested motion
  if (!homing) return goHome('home', { relax: true }).then(ctxHomed);
  s.homing = 'home'; renderControls();
  setTimeout(() => { if (ui.ctxLimit?.state === 'homing') ctxHomed(null); }, 30000);  // no reply: the station is gone
}
function ctxHomed(m) {
  const s = S(); if (s.homing && ui.ctxLimit?.state === 'homing') { s.homing = false; renderControls(); }
  if (!ui.ctxLimit) return;
  ui.ctxLimit.state = !m ? 'failed' : m.metrics?.reached === false ? 'held' : m.metrics?.relaxed ? 'relaxed' : 'home'; renderCtxLimit();
}
function renderCtxLimit() {
  const box = $('#ctx-limit'), c = ui.ctxLimit; box.hidden = !c; if (!c) return box.replaceChildren();
  const status = { idle: 'The robot was not running: the arms did not move.', homing: 'Arms going home (slow ramp)…', home: 'Arms home.', relaxed: 'Arms home, gravity compensation on.',
    held: 'Home not reached: the arms hold the reached pose.', failed: 'Home did not complete: check the station.' }[c.state];
  box.replaceChildren(h('div', { class: 'fault-card', role: 'alertdialog', 'aria-label': 'Context limit' },
    h('button', { class: 'ib fault-x', title: 'Close', 'aria-label': 'Close', onclick: () => { ui.ctxLimit = null; renderCtxLimit(); } }, icon('close')),
    h('h3', {}, 'Context limit reached'),
    h('p', {}, "The model's context window is full, so this conversation ended. Home, Zero Joint or a new task starts a new one."),
    h('p', { class: 'note' }, status)));
}
// The model link, live: the network's round trip (a ping every second), and per action chunk the model server's own
// time, what the network added and the total against the time one chunk plays (server.py Pilot._link). The run is
// judged on the network alone: chunks in a row it made late stop the run, the arms hold their last command, and this
// window offers the playback speed the link keeps up with. Nothing slows down until the operator accepts it.
const lms = x => x == null ? '—' : `${Math.round(x)} ms`;
async function pollLink() {  // the network round trip of this session's model link, every second, run or no run
  try { ui.pings = await (await fetch('/api/link')).json(); } catch { ui.pings = {}; }
  renderLink(); setTimeout(pollLink, 1000);
}
function renderLink(last = S()?.link) {
  const ping = ui.pings?.[S()?.modelUrl], l = ping === undefined && !last ? null : { ...last, ping_ms: ping ?? null };
  const el = $('#link-stat'); el.hidden = !l; if (!l) return;
  el.classList.toggle('late', !!l.late);
  // two numbers and a verdict: the model's time, the network's time (the last chunk's, else the live ping)
  const net = l.network_ms ?? l.ping_ms;
  el.replaceChildren(h('span', {}, h('b', {}, 'Model '), lms(l.server_ms)), h('span', {}, h('b', {}, 'Network '), l.ping_ms == null && net == null ? 'unreachable' : lms(net)),
    ...(l.budget_ms ? [h('span', {}, l.late ? 'too slow' : 'OK')] : []));
  el.title = `Per action chunk. Model: the server's inference time. Network: what the link added on top (before a run: its ping, ${lms(l.ping_ms)}).`
    + (l.budget_ms ? ` Together ${lms(l.round_ms)}; at playback speed ${l.speed} they have ${lms(l.budget_ms)}, so the network may add ${lms(l.allowance_ms)}.` : '');
}
function renderLinkHeld() {
  const box = $('#link-held'), l = ui.linkHeld, s = S(); box.hidden = !l; if (!l) return box.replaceChildren();
  const close = () => { ui.linkHeld = null; renderLinkHeld(); };
  box.replaceChildren(h('div', { class: 'fault-card', role: 'alertdialog', 'aria-label': 'Network too slow' },
    h('button', { class: 'ib fault-x', title: 'Close: the arms stay held', 'aria-label': 'Close', onclick: close }, icon('close')),
    h('h3', {}, 'Network too slow: arms holding their last command'),
    h('ul', {}, h('li', {}, h('b', {}, 'Network'), ` · added ${lms(l.network_ms)} to each chunk; at speed ${l.speed} it may add ${lms(l.allowance_ms)}`),
      h('li', {}, h('b', {}, 'Model'), ` · ${lms(l.server_ms)}`), h('li', {}, h('b', {}, 'Chunk'), ` · ${lms(l.round_ms)} round trip, ${lms(l.budget_ms)} to play`)),
    h('p', {}, 'Several chunks in a row arrived after the previous one ended, so the run was stopped instead of stop-and-go motion.'),
    h('p', { class: 'note' }, l.fit ? `Playback speed ${l.fit} keeps up with this link. Nothing changes unless you accept it.` : 'No playback speed keeps up with this link: serve the model closer to the robot.'),
    h('div', { class: 'fault-actions' }, h('button', { class: 'btn', onclick: close }, 'Stay held'),
      ...(l.fit ? [h('button', { class: 'btn primary', onclick: () => { s.options.playbackSpeed = l.fit; close(); if (!$('#settings-pop').hidden) renderSettings(); s.start(); } }, `Continue at ${l.fit}×`)] : []))));
}
const primaryKind = () => (ui.attachment && !(ui.attachment.kind === 'video' && ui.attachment.robot) ? 'ask' : 'act');
// Image / Video: one click picks a file; a double click takes it from the robot's top camera instead (a snapshot, or
// a demo video: record.js). While a video records the button is red, and one click stops it.
const topCam = () => !!S()?.station.info?.demo;
function clicks(btn, once, twice) {
  let t = null;
  btn.addEventListener('click', () => { if (t) { clearTimeout(t); t = null; twice(); } else t = setTimeout(() => { t = null; once(); }, 280); });
}
clicks($('#image-btn'), () => $('#image-file').click(), () => (topCam() ? snapTop() : $('#image-file').click()));
clicks($('#video-btn'), () => (demoActive() ? toggleDemo() : $('#video-file').click()), () => (topCam() || demoActive() ? toggleDemo() : $('#video-file').click()));
function snapTop() {  // the top camera's live view, attached with the robot observation
  tiles[0].canvas.toBlob(async b => {
    if (!b) return hint('No top-camera picture yet.', true);
    await attachFile(new File([b], `top-camera-${new Date().toISOString().replace(/[:.]/g, '-')}.png`, { type: 'image/png' }), 'image');
    hint('Top-camera snapshot attached.');
  }, 'image/png');
}
$('#image-file').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) attachFile(f, 'image'); });
$('#video-file').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) attachFile(f, 'video'); });
const isMp4 = b => b.length > 12 && String.fromCharCode(...b.subarray(4, 8)) === 'ftyp' && String.fromCharCode(...b.subarray(8, 12)) !== 'qt  ';
// An upload starts as general understanding (the image or video alone, no robot observation); one click makes it a
// robot task: the image plus the current observation, or the video as an ICL demo (sent at 10 fps, size Auto) whose
// default message, "follow the demo", is the box's hint and is what an empty box sends.
const ICL_PROMPT = 'follow the demo';
async function attachFile(f, kind) {
  if (f.size > 100e6) return hint('Uploads are limited to 100 MB.', true);
  let data = new Uint8Array(await f.arrayBuffer()), name = f.name, type = f.type;
  const a = ui.attachment = { kind, name, data, url: null, robot: false, maxFps: kind === 'video' && (!S().hello || S().caps.videoSampling) ? 10 : null, maxRes: null, busy: null };
  if (kind === 'image' && !/^image\/(jpeg|png)$/.test(type)) {  // other formats: re-encode in the browser (PNG)
    try { const bm = await createImageBitmap(f), cv = document.createElement('canvas'); cv.width = bm.width; cv.height = bm.height; cv.getContext('2d').drawImage(bm, 0, 0); data = new Uint8Array(await (await new Promise(r => cv.toBlob(r, 'image/png'))).arrayBuffer()); name = name.replace(/\.[^.]+$/, '') + '.png'; type = 'image/png'; }
    catch { ui.attachment = null; renderAttachment(); return hint('This image format cannot be read by the browser. Use JPEG or PNG.', true); }
  }
  if (kind === 'video' && !isMp4(data)) {  // anything but MP4: H.264 MP4 on the UI host (ffmpeg) before it is used
    a.busy = 'Converting to MP4…'; renderAttachment();
    try { data = await tool('mp4', data); name = name.replace(/\.[^.]+$/, '') + '.mp4'; type = 'video/mp4'; } catch (err) { ui.attachment = null; renderAttachment(); return hint(`Video conversion failed: ${err.message}`, true); }
    a.busy = null;
  }
  Object.assign(a, { data, name, url: URL.createObjectURL(new Blob([data], { type: type || (kind === 'video' ? 'video/mp4' : 'image/png') })) });
  if (ui.attachment !== a) return;
  renderAttachment(); updatePlaceholder(); renderDock();
  if (kind === 'video') { try { await attachVideoMeta(a); } catch (err) { a.metaError = err.message; } refreshVideoEstimate(); }
  $('#input').focus();
}
function renderAttachment() {
  const row = $('#attach-row'), a = ui.attachment; row.hidden = !a; row.replaceChildren(); updatePlaceholder(); if (!a) return;
  if (a.busy) return add(row, h('span', { class: 'busy' }, h('span', { class: 'spin' }), a.busy, ' ', h('span', { class: 'att-name' }, a.name)));
  // one box: unticked, the upload alone (a chat); ticked, the current robot observation goes with it (an image: a robot task; a video: an ICL demo)
  const seg = h('label', { class: 'toggle obs-box', title: a.kind === 'video' ? 'Off: the video alone, a general question. On: the video is a demonstration and the robot\'s current camera views and state go with it (in-context learning).'
    : 'Off: the image alone, a general question. On: the robot\'s current camera views and state go with it (a robot task with an image prompt).' },
    h('input', { type: 'checkbox', checked: a.robot, onchange: e => { a.robot = e.target.checked; renderAttachment(); renderDock(); } }), ' Include Robot Observations');
  add(row, a.kind === 'video' ? h('video', { src: a.url, muted: true, controls: true }) : h('img', { src: a.url }), h('span', { class: 'att-name' }, `${a.name} · ${(a.data.length / 1e6).toFixed(1)} MB`), seg);
  if (a.kind === 'video') {
    const s = S(), can = !s.hello || s.caps.videoSampling, why = can ? '' : 'This server has no video sampling controls (Auto only)';
    const pick = (label, choices, cur, set) => h('label', { class: 'toggle', title: why || label }, label + ' ', h('select', { disabled: !can, onchange: e => { set(choices[e.target.value]); refreshVideoEstimate(); } },
      Object.keys(choices).map(k => h('option', { value: k, selected: JSON.stringify(choices[k]) === JSON.stringify(cur) }, k))));
    add(row, pick('fps', FPS_CHOICES, a.maxFps, v => { a.maxFps = v; }), pick('size', SIZE_CHOICES, a.maxRes, v => { a.maxRes = v; }));
  }
  add(row, h('span', { class: 'spacer' }), ib('close', { class: 'orb xs', title: 'Remove', onclick: () => { ui.attachment = null; renderAttachment(); renderDock(); } }));
  if (a.kind === 'video') add(row, h('div', { class: 'vid-est', id: 'vid-est' }, a.estimateHtml || (a.metaError ? `Video estimate unavailable: ${esc(a.metaError)}` : 'Reading video…')));
}
async function refreshVideoEstimate() {
  const a = ui.attachment, s = S(); if (!a || a.kind !== 'video' || !a.meta) return;
  const key = JSON.stringify([a.maxFps, a.maxRes]); a.estKey = key;
  const box = () => $('#vid-est'); if (box()) box().textContent = 'Estimating video input…';
  try {
    const est = await videoEstimate(s.modelUrl, a.meta, a.maxFps, a.maxRes);
    if (a.estKey !== key) return;
    const m = a.meta;
    a.estimateHtml = `${m.duration.toPrecision(3)} s · ${m.source_fps.toPrecision(3)} fps · ${m.width}×${m.height} → <b>${est.frames} frames · ${est.width}×${est.height} · ${est.tokens.toLocaleString()} visual tokens</b><div class="strip" id="vid-strip"></div>`;
    if (box()) box().innerHTML = a.estimateHtml;
    const strip = await videoFilmstrip(a, est); if (a.estKey === key && $('#vid-strip')) fill($('#vid-strip'), ...strip);
  } catch (err) { if (a.estKey === key) { a.estimateHtml = `Video estimate unavailable: ${esc(err.message)}`; if (box()) box().innerHTML = a.estimateHtml; } }
}
async function submit(kind) {
  const s = S(), a = ui.attachment, enableThinking = ui.reasoning, text = serializeInput() || (a?.kind === 'video' && a.robot ? ICL_PROMPT : '');
  if (a?.busy) return hint('The upload is still being prepared.', true);
  if (!text) {
    if (kind === 'act' && !a && s.handshook) return s.running ? s.pause() : s.start();
    return hint(a ? 'Write a message for the upload.' : 'Write an instruction first.', true);
  }
  ui.stick = true;  // sending jumps the dialogue to the latest
  try {
    if (kind === 'act' && !a) await s.instruct(text, { enableThinking });
    else await askKeepingRun(s, text, { attachment: a, includeObservation: !!a?.robot, enableThinking }, kind === 'act' ? 'act' : 'ask');
  } catch (err) { return hint(String(err.message || err), true); }
  $('#input').replaceChildren(); ui.drafts = []; ui.attachment = null; renderAttachment(); renderOverlays(); renderDock(); hint(''); if (ui.tool) setTool(null);
}
async function askKeepingRun(s, text, opts, kind) {
  // Ask keeps the run/pause state (an upload leaves actions paused); Act resumes after the reply.
  const wasRunning = s.running; if (s.running) s.pause();
  if (!s.handshook) await s.connect(text.length > 300 ? text.slice(0, 300) : text);
  await s.chat(text, opts);
  if (kind === 'act' || (wasRunning && !opts.attachment)) s.resumeAfterChat = true;
}
let hintTimer = null;  // notes fade after 10 s; errors stay until the next message
function hint(msg, err = false) { ui.hintMsg = msg; ui.hintErr = err; renderHint(); clearTimeout(hintTimer); if (msg && !err) hintTimer = setTimeout(() => { if (ui.hintMsg === msg) hint(''); }, 10000); }
function renderHint() {
  const el = $('#composer-hint'); el.replaceChildren();
  if (ui.hintMsg) add(el, h('span', { class: ui.hintErr ? 'err' : '' }, ui.hintMsg));
}

// ------------------------------------------------------------------ media tools (/tools: dictation, MP4)
let toolWs = null, toolId = 1; const toolCalls = new Map();
// Stateless request / reply: a socket the proxy cut is simply reopened, and a call it cut is retried once.
function tool(op, bytes) { return toolOnce(op, bytes).catch(e => e.message === 'tools connection closed' ? toolOnce(op, bytes) : Promise.reject(e)); }
function toolOnce(op, bytes) {
  const open = toolWs?.readyState === 1 ? Promise.resolve(toolWs) : new Promise((res, rej) => {
    const ws = new WebSocket(`${location.origin.replace(/^http/, 'ws')}/tools`); ws.binaryType = 'arraybuffer'; let expect = null;
    ws.onopen = () => { toolWs = ws; res(ws); }; ws.onerror = () => rej(new Error('UI tools are unreachable'));
    ws.onclose = () => { toolWs = null; for (const c of toolCalls.values()) c.rej(new Error('tools connection closed')); toolCalls.clear(); };
    ws.onmessage = e => {
      if (typeof e.data !== 'string') { const c = toolCalls.get(expect); toolCalls.delete(expect); expect = null; return c?.res(new Uint8Array(e.data)); }
      const m = JSON.parse(e.data), c = toolCalls.get(m.id); if (!c) return;
      if (m.error) { toolCalls.delete(m.id); return c.rej(new Error(m.error)); }
      if (m.bytes != null) { expect = m.id; return; }
      toolCalls.delete(m.id); c.res(m.value ?? m.text);
    };
  });
  return open.then(ws => new Promise((res, rej) => { const id = toolId++; toolCalls.set(id, { res, rej }); ws.send(JSON.stringify({ op, id, ...(bytes instanceof Uint8Array ? {} : bytes) })); if (bytes instanceof Uint8Array) ws.send(bytes); }));
}
// Camera pixels on the wire: JPEG quality 85, fixed (presets.JPEG_QUALITY): sim and real, every preset.

// A playground preset (presets.py, from the station hello): its decode becomes the session's sampling defaults and its
// image quality the frames on the wire (0 = raw RGB); the station applies its cameras and sim clock.
const DECODE_KEYS = { text_temperature: 'textTemperature', text_top_k: 'textTopK', action_temperature: 'actionTemperature', action_top_k: 'actionTopK' };
function applyPreset(s, p) {
  if (!p) return;
  s.defaults = Object.fromEntries(Object.entries(p.decode).map(([k, v]) => [DECODE_KEYS[k], v])); Object.assign(s.options, s.defaults); s.pushSampling?.();
  if (p.playback_speed) s.options.playbackSpeed = p.playback_speed;
  s.options.minActionTurns = p.min_action_turns ?? 0; s.options.deadlineMs = p.deadline_ms ?? 2000;
  s.options.repeatReasoning = !!p.repeat_reasoning_observation;
}
async function pickPreset(name, clock) {
  const s = S(), st = s.station; ui.camBusy = true; renderSettings();
  try { archive(s); await s.endEpisode(); await st.preset(name, clock); if (!clock) applyPreset(s, st.info.presets[name]); syncCam(true); applyStation(s); hint(`Preset ${name}${clock ? `, ${clock} clock` : ''}: applies from the next episode's reset`); }
  catch (err) { hint(err.message, true); } finally { ui.camBusy = false; renderSettings(); }
}
function presetControls() {
  const info = S().station.info || {}, names = Object.keys(info.presets || {}); if (!names.length) return [];
  const p = info.presets[info.preset], d = p?.decode;
  return [h('div', { class: 'enc-row', title: 'Cameras, sim clock, frames on the wire and decode defaults (presets.py)' }, h('span', {}, 'Preset'),
    h('select', { disabled: !!ui.camBusy || !!info.locked, onchange: e => pickPreset(e.target.value) }, ...names.map(n => h('option', { value: n, selected: n === info.preset }, n)))),
    info.sim_clocks ? h('div', { class: 'enc-row', title: 'lockstep: the world waits for a late chunk (default); realtime: physics on the wall clock, the reference eval\'s streaming' }, h('span', {}, 'Sim clock'),
      h('select', { disabled: !!ui.camBusy || !!info.locked, onchange: e => pickPreset(info.preset, e.target.value) }, ...info.sim_clocks.map(c => h('option', { value: c, selected: c === info.sim_clock }, c)))) : null,
    p ? h('p', { class: 'note' }, `${p.cameras} cameras · ${info.sim_clock || p.sim_clock} · JPEG q85 · text ${d.text_temperature}/${d.text_top_k} · action ${d.action_temperature}/${d.action_top_k}`) : null];
}
// Voice. With the pod's voice service (/voice -> voice_worker.py): dictation appears as you speak (the recording goes
// up in half-second pieces, each answer is the whole text so far) and replies are spoken by a neural voice, sentence
// by sentence. Without it: whisper.cpp dictation on the UI host after you stop (15 s max) and the browser's own voice.
const voice = { ws: null, ready: null, n: 0, on: new Map(), ctx: null, at: 0, playing: [], speaking: null };
function voiceLink() {
  if (voice.ws && voice.ws.readyState <= 1) return voice.ready;
  return voice.ready = new Promise((res, rej) => {
    const ws = voice.ws = new WebSocket(`${location.origin.replace(/^http/, 'ws')}/voice`); ws.binaryType = 'arraybuffer'; let head = null;
    ws.onmessage = e => {
      if (typeof e.data !== 'string') { const m = head; head = null; return m && voice.on.get(m.id)?.(m, e.data); }  // a sentence's audio
      const m = JSON.parse(e.data);
      if (m.type === 'hello') res(m); else if (m.type === 'speech') head = m; else voice.on.get(m.id)?.(m);
    };
    ws.onclose = () => { if (voice.ws === ws) voice.ws = null; rej(new Error('The voice service is not reachable.')); for (const f of [...voice.on.values()]) f({ type: 'error', message: 'voice connection lost' }); };
  });
}
const voiceSend = (m, bytes) => { voice.ws.send(JSON.stringify(m)); if (bytes) voice.ws.send(bytes); };
let rec = null;
$('#mic-btn').addEventListener('click', async () => {
  if (rec) return rec.stop();
  if (!ui.voice && !ui.tools.transcribe) return hint('Dictation needs the voice service (or whisper-cli and the tiny.en model) on the UI host (see README).', true);
  let stream, caps = null; try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } }); } catch (err) { return hint(`Microphone: ${err.message}`, true); }
  if (ui.voice) try { caps = await voiceLink(); } catch { }
  const live = !!caps?.transcribe, chunks = [], id = `d${++voice.n}`, node = document.createTextNode(''); let sent = Promise.resolve();
  const r = rec = new MediaRecorder(stream, MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? { mimeType: 'audio/webm;codecs=opus' } : {});
  const show = text => { if (!text) return; if (!node.parentNode) insertAtCaret(node); node.textContent = text; };
  const mic = stream.getAudioTracks()[0]?.label || 'the default microphone';
  // nothing recognized: say why (no audio arrived / the input device is silent / audio but no words), never just "nothing"
  const none = m => !m || !(m.seconds > 0.2) ? `No audio arrived from ${mic}.` : m.level < -52 ? `${mic} is silent (peak ${Math.round(m.level)} dB in ${m.seconds.toFixed(1)} s): pick another input device or raise its level.` : `No words heard in ${m.seconds.toFixed(1)} s from ${mic} (peak ${Math.round(m.level)} dB).`;
  const end = (msg, m) => { voice.on.delete(id); setMic('off'); if (msg) hint(msg, true); else if (!node.textContent) hint(none(m), true); else if (ui.hintMsg?.startsWith('Listening')) hint(''); };
  if (live) voice.on.set(id, m => { if (m.type === 'text') { show(m.text); if (m.final) end(null, m); } else if (m.type === 'error') end(`Dictation failed: ${m.message}`); });
  r.ondataavailable = e => { if (!live) return chunks.push(e.data); sent = sent.then(async () => voiceSend({ op: 'audio', id, final: false }, await e.data.arrayBuffer())).catch(() => { }); };
  r.onstop = async () => {
    stream.getTracks().forEach(t => t.stop()); rec = null; setMic('busy');
    if (live) return sent.then(() => { voiceSend({ op: 'audio', id, final: true }, new ArrayBuffer(0)); setTimeout(() => { if (voice.on.has(id)) end('Dictation failed: no answer from the voice service'); }, 15000); })
      .catch(() => end('Dictation failed: voice connection lost'));
    try { const text = await tool('transcribe', new Uint8Array(await new Blob(chunks).arrayBuffer())); if (text) insertAtCaret(document.createTextNode(text)); else hint('No speech recognized.'); }
    catch (err) { hint(`Dictation failed: ${err.message}`, true); } finally { setMic('off'); }
  };
  r.start(live ? 500 : undefined); setMic('rec'); hint(`Listening on ${mic}… press the microphone again to finish.`); setTimeout(() => { if (rec === r) r.stop(); }, live ? 30000 : 15000);
});
function setMic(st) { const b = $('#mic-btn'); b.classList.toggle('rec', st === 'rec'); b.classList.toggle('on', st === 'busy'); b.dataset.tip = { rec: 'Stop', busy: 'Transcribing', off: 'Voice' }[st]; }
$('#speaker-btn').addEventListener('click', () => {
  ui.speaker = !ui.speaker; const b = $('#speaker-btn'); b.classList.toggle('on', ui.speaker); fill(b, icon(ui.speaker ? 'speaker' : 'speakerOff')); b.dataset.tip = ui.speaker ? 'Mute replies' : 'Speak replies';
  if (!ui.speaker) return hush();
  if (ui.voice) { audio(); voiceLink().catch(() => { }); }  // this click is the gesture that lets the page play sound
});
const audio = () => { voice.ctx ||= new (window.AudioContext || window.webkitAudioContext)(); if (voice.ctx.state === 'suspended') voice.ctx.resume(); return voice.ctx; };
// Stop speaking now: Home / Zero Joint, a new conversation, a newer reply, the speaker turned off.
function hush() {
  speechSynthesis.cancel();
  if (voice.speaking) { try { voiceSend({ op: 'cancel', id: voice.speaking }); } catch { } voice.on.delete(voice.speaking); voice.speaking = null; }
  for (const src of voice.playing) try { src.stop(); } catch { }
  voice.playing = []; voice.at = 0;
}
// The neural voice: each sentence arrives as a WAV and is queued right behind the one before it.
async function say(text) {
  const caps = await voiceLink(); if (!caps.speak) throw new Error('no voice');
  const id = voice.speaking = `s${++voice.n}`, ctx = audio(); let chain = Promise.resolve();
  voice.on.set(id, (m, wav) => {
    if (m.type === 'done' || m.type === 'error') return voice.on.delete(id);
    if (m.type === 'speech' && wav) chain = chain.then(async () => {
      const buf = await ctx.decodeAudioData(wav); if (voice.speaking !== id) return;
      const src = ctx.createBufferSource(), t = Math.max(ctx.currentTime + 0.02, voice.at); src.buffer = buf; src.connect(ctx.destination); src.start(t); voice.at = t + buf.duration;
      voice.playing.push(src); src.onended = () => { voice.playing = voice.playing.filter(x => x !== src); };
    }).catch(() => { });
  });
  voiceSend({ op: 'speak', id, text });
}
function speak(turn) {
  // Speak only the public text after a completed </think>, never the reasoning; a grounding is an
  // annotation on the picture, not speech, so it is left out.
  if (!ui.speaker || !turn.done || S()?.homing) return; const { pub, closed } = parseTurnText(turn.text || '', reasons(turn));
  if (!closed || !pub || pub.length > 2048) return;
  let clean = scanGroundings(pub).filter(x => typeof x === 'string').join(' ');
  clean = clean.replace(/[<>{}[\]`]/g, '').replace(/\s+([,.;:!?])/g, '$1').replace(/\s+/g, ' ').trim(); if (!clean) return;
  const browser = () => { const u = new SpeechSynthesisUtterance(clean); u.rate = 0.95; speechSynthesis.speak(u); };
  hush(); if (ui.voice) say(clean).catch(browser); else browser();
}

// ------------------------------------------------------------------ settings (right panel): display, image encoding,
// inference, cameras, advanced. One narrow panel; every number is typeable.
$('#settings-btn').addEventListener('click', e => { e.stopPropagation(); if ($('#settings-pop').hidden) solo('#settings-pop'); togglePop('#settings-pop', '#settings-btn', renderSettings); });
function togglePop(sel, btn, render) { const p = $(sel), open = p.hidden; p.hidden = !open; $(btn)?.classList.toggle('on', open); if (open) render(); else if (sel === '#settings-pop') $('#cam-review')?.remove(); }
document.addEventListener('pointerdown', e => {
  for (const [p, b] of [['#settings-pop', '#settings-btn']]) if (!$(p).hidden && !$(p).contains(e.target) && !e.target.closest(b) && !e.target.closest('.cams, #cam-review')) { $(p).hidden = true; $(b)?.classList.remove('on'); if (p === '#settings-pop') $('#cam-review')?.remove(); }
});
// Re-render the open panel unless the user is mid-edit in it (keeps drags and typing intact).
const refreshSettings = () => { const p = $('#settings-pop'); if (!p.hidden && !p.contains(document.activeElement) && !ui.dragging) renderSettings(); };
document.addEventListener('pointerup', () => { ui.dragging = false; });
const sw = (ic, label, on, set, title = '') => h('label', { class: 'switch', title }, h('span', { class: 'lbl' }, icon(ic), label), h('input', { type: 'checkbox', checked: on, onchange: e => set(e.target.checked) }));
// label · number (typeable) · reset, with a slider under it; both edit the same value.
function numField(label, key, v, { min, max, step, set, reset = null, off = false, title = '', dflt = false }) {
  const clamp = x => Math.min(max, Math.max(min, x));
  const num = h('input', { type: 'number', class: 'num' + (dflt ? ' dflt' : ''), min, max, step, value: v, disabled: off, 'data-k': 'n-' + key,
    oninput: e => { const x = +e.target.value; if (e.target.value !== '' && Number.isFinite(x) && x >= min && x <= max) { set(x); rng.value = x; num.classList.remove('dflt'); } },
    onchange: e => { const x = clamp(+e.target.value || 0); e.target.value = x; rng.value = x; set(x); } });
  const rng = h('input', { type: 'range', min, max, step, value: v, disabled: off, 'data-k': 'r-' + key, onpointerdown: () => { ui.dragging = true; }, oninput: e => { set(+e.target.value); num.value = e.target.value; num.classList.remove('dflt'); } });
  return h('div', { class: 'nfield', title }, h('span', {}, label), num, reset ? h('button', { class: 'mini', title: 'Server default', disabled: off || reset.disabled, onclick: reset.on }, '↺') : h('span'), rng);
}
function controlSection() {
  const s = S(), o = s.options, hs = s.station.info?.hardware_lease ? s.station.info.hardware_status : null;
  return [h('h4', {}, 'Control'), numField('Playback speed', 'speed', o.playbackSpeed, { min: 0.25, max: 1, step: 0.05, set: x => { o.playbackSpeed = x; if (S().running) S().pilot(true); }, title: 'Robot execution speed 0.25–1.0' }),
    hs ? sw('robot', 'Gravity compensation · reposition by hand', !!hs.gravity, on => hwCall('gravity', { on }), 'On: the arms float (gripper changes need it). Off: hold the latched position. Sending a chunk turns it off.') : null,
    hs?.held ? h('p', { class: 'note err' }, `Held: ${hs.fault}. Resume or Home in the fault window.`) : null];
}
// Real station gripper drives: MIT = the SDK position PD with its clog limiter; FORCE_POS
// = the drive's position loop with a motor velocity limit and a torque cap (clog limiter bypassed). Changes apply to
// both grippers, only in gravity compensation, and are confirmed by the drives' own readback.
async function hwCall(type, payload = {}) {
  const st = S().station;
  try { const r = await st.hw(type, payload); if (type !== 'hardware') hint(r.applied === false ? 'Not confirmed by both grippers: check the reported L/R modes and caps.' : gripLabel(r) || 'Applied'); }
  catch (err) { hint(err.message.replace(/^\w+Error: /, ''), true); }
  renderSettings();
}
const gripLabel = hs => { const g = hs?.gripper; if (!g) return ''; const [l, r] = g.modes, f = (a, u) => `${a.map(x => +x.toFixed(2)).join('/')} ${u}`;
  return `Left ${l} · Right ${r}. FORCE_POS caps L/R: ${f(g.torque_cap_nm, 'N·m')} · velocity L/R: ${f(g.velocity_limit_rad_s, 'rad/s')} · clog limiter ${g.clog_limiter.join('/')}.`; };
function gripperControls() {
  const info = S().station.info || {}, gc = info.gripper_control, hs = info.hardware_status; if (!gc) return [];
  const g = hs?.gripper, allowed = !!hs?.online && !!hs?.gravity, bothForce = allowed && g?.modes.every(m => m === 'FORCE_POS'), u = ui.grip ||= {};
  u.cap ??= g ? Math.min(...g.torque_cap_nm) : gc.torque_range[1]; u.vel ??= g ? Math.min(...g.velocity_limit_rad_s) : gc.velocity_range[1];
  return [h('h4', {}, 'Gripper'), h('p', { class: 'note' }, hs?.online ? gripLabel(hs) + (allowed ? '' : ' Changes require gravity compensation.') : 'Hardware offline.'),
    h('div', { class: 'row tight' }, ...gc.modes.map(m => h('button', { class: 'pill' + (g?.modes.every(x => x === m) ? ' on' : ''), disabled: !allowed, onclick: () => hwCall('gripper_mode', { mode: m, torque_cap_nm: u.cap }) }, m))),
    numField('FORCE_POS torque cap (N·m)', 'grip-cap', u.cap, { min: gc.torque_range[0], max: gc.torque_range[1], step: 0.1, off: !allowed, set: x => { u.cap = x; } }),
    h('div', { class: 'row tight' }, h('button', { class: 'pill', disabled: !bothForce, onclick: () => hwCall('gripper_mode', { mode: 'FORCE_POS', torque_cap_nm: u.cap }) }, 'Confirm torque limit')),
    numField('FORCE_POS velocity limit (rad/s)', 'grip-vel', u.vel, { min: gc.velocity_range[0], max: gc.velocity_range[1], step: 0.1, off: !allowed, set: x => { u.vel = x; },
      title: 'Gripper motor angular velocity, not normalized jaw travel. Applies only in FORCE_POS.' }),
    h('div', { class: 'row tight' }, h('button', { class: 'pill', disabled: !bothForce, onclick: () => hwCall('gripper_velocity', { rad_s: u.vel }) }, 'Confirm velocity limit'))];
}
// live hardware readback while the panel is open (modes, caps, lease, faults)
setInterval(() => { const st = S()?.station; if (st?.info?.hardware_lease && !$('#settings-pop').hidden && !ui.dragging) st.hw('hardware').then(refreshSettings, () => {}); }, 1000);
// State / Action (real station): one column per arm, each with its own Commanded | Measured switch (the setpoint last
// sent to that arm, or its measured joints), live while open. Arm joints in degrees; the gripper is the canonical jaw
// value as % closed (0 = open, 100 = closed). "–": nothing commanded (the arm floats).
function stateAction() {
  const j = S().station.info?.hardware_status?.joints, show = ui.sa ||= ['command', 'state'], deg = x => (x * 180 / Math.PI).toFixed(1) + '°', pct = x => (x * 100).toFixed(0) + '%';
  const col = (side, k) => { const a = j?.[show[k]];
    return h('div', { class: 'sa-col' }, h('div', { class: 'sa-side' }, side),
      h('div', { class: 'row tight' }, ...[['command', 'Commanded'], ['state', 'Measured']].map(([key, label]) => h('button', { class: 'pill' + (show[k] === key ? ' on' : ''), onclick: () => { show[k] = key; $('#sa-table')?.replaceWith(stateAction()[1]); } }, label))),
      ...[...Array(7).keys()].map(i => h('div', { class: 'sa-row' + (i === 6 ? ' grip' : '') }, h('span', {}, i === 6 ? 'Gripper' : `J${i + 1}`), h('b', {}, a ? (i === 6 ? pct : deg)(a[7 * k + i]) : '–')))); };
  return [h('h4', {}, 'State / Action'), h('div', { id: 'sa-table', class: 'sa' }, col('Left', 0), col('Right', 1))];
}
setInterval(() => { const st = S()?.station; if (st?.info?.hardware_lease && !$('#settings-pop').hidden && ui.fold?.stateaction && $('#sa-table')) st.hw('hardware').then(() => $('#sa-table')?.replaceWith(stateAction()[1]), () => {}); }, 200);
function samplingControls() {  // the model always reasons before replies
  const s = S(), o = s.options, off = !!s.hello && !s.caps.decode, max = s.caps.actionTempMax, kmax = s.caps.textTopKMax, D = s.defaults || SAMPLING_DEFAULTS;
  const sampler = (label, key, min, hi, step, isInt = false) => numField(label, key, o[key], { min, max: hi, step, off, dflt: o[key] === D[key],
    title: `Preset default ${D[key]}. Applies to the very next observation the model receives (the robot loop and reasoning repeats included).`,
    set: x => { o[key] = isInt ? Math.round(x) : x; s.pushSampling?.(); }, reset: { disabled: o[key] === D[key], on: () => { o[key] = D[key]; s.pushSampling?.(); renderSettings(); } } });
  return [h('h4', {}, 'Sampling'), off ? h('p', { class: 'note err' }, 'This model server does not accept sampling overrides: the session refuses to run on its own defaults.') : null,
    sampler('Text temperature', 'textTemperature', 0, 2, 0.05), sampler('Text top-k', 'textTopK', 1, kmax ?? 100, 1, true),
    sampler('Action temperature', 'actionTemperature', 0, max ?? 2, 0.05), sampler('Action top-k', 'actionTopK', 1, 512, 1, true),
    max != null && o.actionTemperature > max ? h('p', { class: 'note err' }, `Action temperature is clamped to the server max ${max}.`) : null,
    kmax != null && o.textTopK > kmax ? h('p', { class: 'note err' }, `Text top-k is clamped to the server max ${kmax}.`) : null, appliedSampling(s)];
}
const f2 = x => (x == null ? '—' : (+x).toFixed(2));
// What the engine applied (its debug fields, per action turn) next to what went out: the proof a change took effect.
function appliedSampling(s) {
  if (s.hello && !s.hello.debug_fields) return h('p', { class: 'note err', id: 'applied-sampling' }, 'This server does not echo applied sampling (no debug fields): changes cannot be confirmed.');
  const a = s.lastSampling; if (!a) return h('p', { class: 'note', id: 'applied-sampling' }, 'Applied: shown from the first action turn.');
  const ad = a.adapt ? ` = base ${f2(a.base)} ${a.adapt > 0 ? '+' : '−'} adaptive ${f2(Math.abs(a.adapt))}${a.reported ? '' : ' (inferred)'}` : '';
  const fr = s.samplingFrom, pend = fr && fr.seq > a.seq ? h('p', { class: 'note' }, `Change taken by the robot loop: applies from observation ${fr.seq} (text ${f2(fr.v.text_temperature)} / ${fr.v.text_top_k} · action ${f2(fr.v.action_temperature)} / ${fr.v.action_top_k})`) : null;
  return h('div', { class: 'applied' + (a.bad.length ? ' bad' : ''), id: 'applied-sampling' },
    h('p', { class: 'note' }, `Applied at server turn ${a.turn ?? '?'} (obs ${a.seq}): text ${f2(a.ap.tT)} / ${a.ap.tK} · action ${f2(a.ap.aT)} / ${a.ap.aK}${ad}`), pend,
    a.bad.length ? h('p', { class: 'note err' }, 'Mismatch: ' + a.bad.join('; ')) : null);
}
// A fixed rig (the ABC station, or a real robot: hardware_lease): no background slots, one hardware
// variant, its own cameras only; those controls are hidden rather than offered and refused.
const fixedRig = info => Array.isArray(info?.backgrounds) && !info.backgrounds.length && (info.variant === 'abc_crank' || !!info.hardware_lease);
// Cameras: the pipeline per camera (render -> crop -> zoom). Crops are typed as x y w h in 0..1000 of
// the render (or dragged on the popped-out cameras); Preview shows the model input; Apply sends it to the station.
function cameraControls() {
  syncCam(); const st = S().station, info = st.info || {}, P = ui.cam, presets = info.camera_presets || [];
  if (!P || info.locked || (fixedRig(info) && !info.hardware_lease)) { const outs = info.camera_pipeline?.cameras?.map(c => `${c.out[1]}×${c.out[0]}`).join(' · ');
    return [h('h4', {}, 'Cameras'), h('p', { class: 'note' }, `This station has fixed cameras${outs ? `: ${outs}` : ''}.`)]; }
  const c = P.cams[P.tab], [H0, W0] = c.render, edit = f => { f(); P.dirty = true; P.preset = 'Custom'; renderSettings(); if (ui.tool) renderOverlays(); };
  const norm = c.crop ? [c.crop[0] / W0, c.crop[1] / H0, c.crop[2] / W0, c.crop[3] / H0].map(v => Math.round(v * 1000)) : [0, 0, 1000, 1000];
  const cropIn = (k, i) => h('label', { class: 'xy' }, k, h('input', { type: 'number', min: 0, max: 1000, step: 1, value: norm[i], 'data-k': `crop-${k}`,
    onchange: e => edit(() => { const n = [...norm]; n[i] = Math.min(1000, Math.max(0, Math.round(+e.target.value || 0))); const px = [n[0] * W0, n[1] * H0, n[2] * W0, n[3] * H0].map(v => Math.round(v / 1000)); px[2] = Math.min(px[2], W0 - px[0]); px[3] = Math.min(px[3], H0 - px[1]);  // rounding never leaves the render
      c.crop = n[0] === 0 && n[1] === 0 && n[2] === 1000 && n[3] === 1000 ? null : px; }) }));
  const errs = P.cams.map(camErr), live = info.camera_pipeline?.cameras, same = pipeKey(P) === pipeKey(clonePipe(info.camera_pipeline));
  // drawing needs the running render size (a new one is applied first)
  const rendered = live && P.cams.every((x, i) => x.render[0] === live[i].render[0] && x.render[1] === live[i].render[1]), why = rendered ? '' : 'Apply the new render size first';
  const pick = name => { const pr = presets.find(x => x.name === name); if (pr) { ui.cam = { ...clonePipe({ preset: name, cameras: pr.cameras }), liveKey: P.liveKey, tab: P.tab, dirty: true, frames: null }; applyCameras(); } };  // a preset is known-good: apply it now
  return [h('h4', {}, 'Cameras'),
    h('div', { class: 'enc-row' }, h('span', {}, 'Preset'), h('select', { onchange: e => pick(e.target.value) }, ...presets.map(x => h('option', { value: x.name, selected: P.preset === x.name }, x.name)), P.preset === 'Custom' ? h('option', { selected: true, value: 'Custom' }, 'Custom') : null)),
    h('div', { class: 'tabs cam-tabs' }, CAMERAS.map((x, i) => h('button', { class: P.tab === i ? 'on' : '', onclick: () => { P.tab = i; renderSettings(); } }, x.label))),
    h('div', { class: 'crop-row' }, h('span', {}, 'Crop'), ...['x', 'y', 'w', 'h'].map(cropIn)),
    h('div', { class: 'row tight' }, ib('crop', { class: 'pill' + (ui.tool === 'crop' ? ' on' : ''), disabled: !rendered, title: why, onclick: () => setTool('crop') }, 'Draw'), h('button', { class: 'pill', disabled: !c.crop, onclick: () => edit(() => { c.crop = null; }) }, 'Full')),
    camFigure(P, rendered),
    numField('Zoom', 'zoom-' + P.tab, +c.zoom, { min: 0.1, max: 4, step: 0.05, set: x => { c.zoom = x; P.dirty = true; P.preset = 'Custom'; throttle('camtxt', renderCamText, 80); } }),
    errs[P.tab] ? h('p', { class: 'note bad' }, errs[P.tab]) : null,
    h('div', { class: 'row tight' }, h('button', { class: 'pill', id: 'cam-review-btn', onclick: () => { ui.camReview = !ui.camReview; renderSettings(); } }, 'Review camera setup'), ib('eye', { class: 'pill' + (ui.tool === 'preview' ? ' on' : ''), disabled: !rendered, title: why, onclick: () => setTool('preview') }, 'Preview'),
      h('button', { class: 'pill primary', disabled: same || errs.some(Boolean) || !!ui.camBusy, onclick: applyCameras }, ui.camBusy ? 'Applying…' : 'Apply'),
      same ? null : h('button', { class: 'mini', onclick: () => { syncCam(true); setTool(null); renderSettings(); } }, 'Revert'))];
}
const camLines = (P, errs) => P.cams.map((c, i) => h('div', { class: errs[i] ? 'bad' : '' }, h('b', {}, CAMERAS[i].label + ': '), errs[i] || camText(c)));
function renderCamText() { const el = $('#cam-text'); if (el && ui.cam) fill(el, camLines(ui.cam, ui.cam.cams.map(camErr))); drawCamFig(); }
// Before/after in one figure: the full render dimmed, the crop (the model's view) bright, labelled with the final size.
// Drag on it to draw a crop. One figure for the selected camera tab.
function camFigure(P, rendered) {
  const c = P.cams[P.tab], [H0, W0] = c.render, cv = h('canvas', { class: 'cam-fig', id: 'cam-fig', width: 312 * 2, height: Math.round(312 * 2 * H0 / W0) });
  if (rendered && !P.frames && !P.loading) { P.loading = true; loadFrames().finally(() => { P.loading = false; }); }
  const at = e => { const r = cv.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * W0, Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) * H0]; };
  if (rendered) {
    cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); ui.dragging = true; P.fig = { a: at(e), b: at(e) }; };
    cv.onpointermove = e => { if (P.fig) { P.fig.b = at(e); drawCamFig(); } };
    cv.onpointerup = () => { const f = P.fig; P.fig = null; ui.dragging = false; if (!f) return; const [x1, x2] = [f.a[0], f.b[0]].sort((u, v) => u - v), [y1, y2] = [f.a[1], f.b[1]].sort((u, v) => u - v);
      if (x2 - x1 > 4 && y2 - y1 > 4) setCrop(P.tab, [x1, y1, x2, y2]); renderSettings(); if (ui.tool) renderOverlays(); };
  }
  requestAnimationFrame(drawCamFig);
  return h('div', { class: 'cam-fig-wrap', title: rendered ? 'Drag to draw the crop' : 'Apply the new render size first' }, cv);
}
function drawCamFig() {
  const cv = $('#cam-fig'), P = ui.cam; if (!cv || !P) return;
  const c = P.cams[P.tab], [H0, W0] = c.render, k = cv.width / W0, g = cv.getContext('2d'), im = P.imgs?.[P.tab];
  const f = P.fig, r = f ? [Math.min(f.a[0], f.b[0]), Math.min(f.a[1], f.b[1]), Math.abs(f.b[0] - f.a[0]), Math.abs(f.b[1] - f.a[1])] : c.crop || [0, 0, W0, H0];
  g.fillStyle = '#e9dfc2'; g.fillRect(0, 0, cv.width, cv.height); if (im?.complete && im.naturalWidth) g.drawImage(im, 0, 0, cv.width, cv.height);
  const [x, y, w, hh] = r.map(v => v * k);
  if (c.crop || f) { g.fillStyle = 'rgba(29,27,24,.58)'; g.beginPath(); g.rect(0, 0, cv.width, cv.height); g.rect(x, y, w, hh); g.fill('evenodd'); }
  g.strokeStyle = '#f2ebd5'; g.lineWidth = 3; g.strokeRect(x + 1.5, y + 1.5, w - 3, hh - 3);
  const out = f ? null : camOut(c), lab = f ? `${Math.round(r[2])}×${Math.round(r[3])}` : `${c.crop ? `${c.crop[2]}×${c.crop[3]}` : `${W0}×${H0}`}${+c.zoom === 1 ? '' : ` · ×${+c.zoom}`} → ${out[1]}×${out[0]}`;
  g.font = '600 22px ui-monospace, Menlo, monospace'; const tw = g.measureText(lab).width, lx = Math.min(Math.max(8, x + 8), cv.width - tw - 20), ly = Math.min(Math.max(8, y + 8), cv.height - 40);
  g.fillStyle = 'rgba(29,27,24,.78)'; g.fillRect(lx, ly, tw + 14, 32); g.fillStyle = '#f2ebd5'; g.fillText(lab, lx + 7, ly + 23);
}
function renderCamReview() {  // the per-camera pipeline lines, in a popover beside the Settings panel
  let p = $('#cam-review'); const b = $('#cam-review-btn');
  if (!ui.camReview || !ui.cam || !b || $('#settings-pop').hidden) { p?.remove(); return; }
  if (!p) { p = h('div', { class: 'panel pop cam-review', id: 'cam-review' }); document.body.append(p); }
  fill(p, h('div', { class: 'panel-head' }, h('span', {}, 'Camera setup'), ib('close', { class: 'orb xs', onclick: () => { ui.camReview = false; renderSettings(); } })),
    h('div', { class: 'cam-text', id: 'cam-text' }, camLines(ui.cam, ui.cam.cams.map(camErr))));
  const r = ($('#cam-fig') || b).getBoundingClientRect(); p.style.top = Math.max(62, Math.min(innerHeight - p.offsetHeight - 110, r.top)) + 'px';  // beside the figure, above the message bar
}
async function applyCameras() {
  const s = S(), st = s.station, P = ui.cam; if (!st.cameras) return;
  ui.camBusy = true; renderSettings();
  try {
    archive(s); await s.endEpisode();
    await st.cameras(P.preset !== 'Custom' && presetsMatch(P, st) ? { preset: P.preset } : { cameras: P.cams.map(c => ({ source: c.source, render: c.render, crop: c.crop, zoom: +c.zoom })) });
    syncCam(true); setTool(null); applyStation(s); hint(st.info.camera_pipeline.cameras.map(c => `${c.out[1]}×${c.out[0]}`).join(' · '));
  } catch (err) { hint(err.message, true); } finally { ui.camBusy = false; renderSettings(); }
}
const presetsMatch = (P, st) => { const pr = st.info.camera_presets?.find(x => x.name === P.preset); return pr && pipeKey(P) === pipeKey(clonePipe(pr)); };
function renderSettings() {
  const p = $('#settings-pop'), d = ui.display, keep = p.scrollTop;
  const f = ui.fold ||= {};  // Display always open; the other sections fold to their heading line (click toggles)
  const fold = (key, [hd, ...body]) => [h('h4', { class: 'fold' + (f[key] ? ' open' : ''), role: 'button', 'aria-expanded': String(!!f[key]), onclick: () => { f[key] = !f[key]; renderSettings(); } }, hd.textContent), ...(f[key] ? body : [])];
  const tog = (ic, label, on, set, title) => h('button', { class: 'pill tog' + (on ? ' on' : ''), title, onclick: () => { set(!on); renderSettings(); } }, icon(ic), label);
  fill(p, h('div', { class: 'panel-head' }, h('span', {}, 'Settings'), ib('close', { class: 'orb xs', onclick: () => $('#settings-btn').click() })), h('div', { class: 'set-body' }, h('h4', {}, 'Display'),
    h('div', { class: 'tog-row' }, tog('cams', 'Cameras', d.cams, v => { d.cams = v; $('#cams').classList.toggle('off', !v && !ui.tool); }, 'Camera views'), tog('ground', 'Groundings', d.groundings, v => { d.groundings = v; if (s3d) { s3d.overlay.visible = v; s3d.dirty(); } renderOverlays(); }, 'Model groundings on the cameras'),
      tog('chunk', 'Action chunk', d.chunks, v => { d.chunks = v; }, 'Future action chunk')),
    ...presetControls(), ...fold('cams', cameraControls()), ...fold('sampling', samplingControls()), ...fold('control', controlSection()), ...(S().station.info?.gripper_control ? fold('gripper', gripperControls()) : []), ...(S().station.info?.hardware_status?.joints ? fold('stateaction', stateAction()) : [])));  // camera pixels: JPEG q85
  p.scrollTop = keep; renderCamReview();
}

// ------------------------------------------------------------------ robot (left): arm and hardware variant
function solo(keep) {  // the right-hand panels share one spot: opening one closes the others
  for (const [p, b] of [['#settings-pop', '#settings-btn'], ['#robot-pop', '#robot-btn'], ['#scene-pop', '#scene-btn']]) if (p !== keep && !$(p).hidden) { $(p).hidden = true; $(b).classList.remove('on'); if (p === '#settings-pop') $('#cam-review')?.remove(); }
}
$('#robot-btn').addEventListener('click', () => { const p = $('#robot-pop'), open = p.hidden; if (open) solo('#robot-pop'); p.hidden = !open; $('#robot-btn').classList.toggle('on', open); renderRobot(); });
function renderRobot() {
  const p = $('#robot-pop'); if (p.hidden) return;
  const st = S().station, info = st.info || {}, hw = info.hardware, busy = ui.robotBusy;
  const head = h('div', { class: 'panel-head' }, h('span', {}, 'Robot'), ib('close', { class: 'orb xs', onclick: () => $('#robot-btn').click() }));
  // the pending configuration: every chip edits it (station, gripper, top, wrist compose), Load applies it
  const cur = hw && { base: hw.base, gripper: hw.gripper, top: hw.top, wrist: hw.wrist }, same = (a, b) => a && b && HW_KEYS.every(k => a[k] === b[k]);
  if (ui.robotCfg && (!hw || same(ui.robotCfg, cur))) ui.robotCfg = null;
  const cfg = ui.robotCfg || (busy && ui.robotLoading) || cur, pick = ui.robotCfg ? { id: hwId(ui.robotCfg), label: hwLabel(hw, ui.robotCfg), variant: ui.robotCfg.gripper } : null;
  const foot = busy ? h('p', { class: 'busy', style: 'margin:8px 4px' }, h('span', { class: 'spin' }), busy)
    : pick ? h('div', { class: 'hw-confirm' }, h('small', {}, `Switch to ${pick.label}? This ends the episode.`),
      h('button', { class: 'pill', onclick: () => { ui.robotCfg = null; renderRobot(); } }, 'Cancel'),
      h('button', { class: 'send', onclick: () => { ui.robotLoading = ui.robotCfg; ui.robotCfg = null; applyVariant(pick); } }, 'Load')) : null;
  if (!hw || (fixedRig(info) && !info.hardware_lease)) {  // fixed rig: the crank station only (a real station offers the sim's robots for its 3D view)
    const item = x => h('div', { class: 'item on', title: x.detail || '' }, h('span', { class: 'ic' }, icon('crank')), h('span', { class: 'nm' }, x.label), h('span'), h('span', { class: 'ds' }, x.detail || ''));
    return fill(p, head, h('div', { class: 'scroll' }, (info.variants || []).filter(v => v.id === info.variant).map(item), h('p', { class: 'note', style: 'margin:10px 4px' }, info.hardware_lease ? `This station is the real YAM rig ${info.rig || ''}: no scene to change.` : 'This station has the ABC crank-gripper station only.')));
  }
  // station x gripper x cameras, each its own choice; a station click sets its own parts, the other rows swap one
  const set = (kind, x) => { ui.robotCfg = kind === 'template' ? { base: x.id, gripper: x.gripper, top: x.top, wrist: x.wrist } : { ...cfg, [kind]: x.id }; ui.robotHover = [kind, x.id]; renderRobot(); };
  const card = (kind, id) => ({ onmouseenter: () => hwCard(kind, id), onmouseleave: () => hwCard() });
  // a pending pick lights its chip; the loaded robot's part keeps a dashed outline until Load / Cancel
  const row = (label, kind, xs, key) => [h('div', { class: 'group' }, label),
    h('div', { class: 'chip-row' }, xs.map(x => h('button', { class: 'chip' + (cfg[key] === x.id ? ' on' : cur[key] === x.id ? ' cur' : ''), disabled: !!busy, onclick: () => set(kind, x), ...card(kind, x.id) }, x.label)))];
  fill(p, head, h('div', { class: 'scroll robot-hw' },
    ...row('Standard Suites', 'template', hw.templates, 'base'), h('div', { class: 'hw-gap' }),
    h('div', { class: 'group' }, 'Arm'), h('div', { class: 'chip-row' }, (info.arms || []).map(x => h('button', { class: 'chip on', disabled: !!busy, ...card('arm', x.id) }, x.label))),
    ...row('Gripper', 'gripper', hw.grippers, 'gripper'),
    ...row('Top camera', 'top', hw.tops, 'top'),
    ...row('Wrist cameras', 'wrist', hw.wrists, 'wrist'),
    h('div', { class: 'hw-preview', id: 'hw-preview' }), foot));
  hwCard(); ui.hwPre ||= [...hw.templates.flatMap(x => hw.grippers.flatMap(g => hw.tops.map(t => hwCombo({ base: x.id, gripper: g.id, top: t.id })))), ...Object.values(HW_INFO).flatMap(o => Object.values(o).map(v => v[0]).filter(Boolean)).map(f => `hw/${f}.png`)].map(src => Object.assign(new Image(), { src }));  // warm the previews
}
const HW_KEYS = ['base', 'gripper', 'top', 'wrist'];
const hwId = c => `${c.base}|grip=${c.gripper}|top=${c.top}|wrist=${c.wrist}`;  // the station drops the parts that are its own
const hwLabel = (hw, c) => [hw.templates.find(x => x.id === c.base)?.label || c.base, hw.grippers.find(x => x.id === c.gripper)?.label, `${hw.tops.find(x => x.id === c.top)?.label} top`].join(' · ');
// Hover card per hardware choice: the station with that part (hw/combo/*.png: every station x gripper x top camera, rendered from the
// station's own scenes) and the part up close (hw/*.png: the component gallery's renderer, transparent background), its name and
// basic specs (the vendors' datasheet RGB maxima).
const CAM = { d405: ['Intel RealSense D405', 'Max 1280×720', '30 fps RGB'], zed: ['ZED 2i', 'Max 2208×1242', '15 fps (30 fps at 1080p)'], d435: ['Intel RealSense D435i', 'Max 1920×1080', '30 fps RGB'] };
const HW_INFO = {
  arm: { yam: ['arm-yam', 'i2rt YAM', '6 DoF per arm · bimanual'] },
  gripper: { crank: ['gripper-crank', 'ABC crank gripper', 'Type: crank-driven parallel jaw · carries the wrist D405s'], linear: ['gripper-linear', 'i2rt linear gripper', 'Type: linear parallel jaw (DM-J4310)'] },
  top: Object.fromEntries(Object.entries(CAM).map(([k, [n, r, f]]) => [k, [`top-${k}`, n, `${r} · ${f}`]])),
  wrist: { d405: ['top-d405', CAM.d405[0], `${CAM.d405[1]} · ${CAM.d405[2]}`] },
};
function hwCard(kind, id) {  // fills the space under the sections: the station as it would be with the hovered part (and that part up close), else the pending combination, else the loaded one
  const box = $('#hw-preview'), hw = S().station.info?.hardware; if (!box) return; if (!hw) return fill(box);
  if (!kind && ui.robotCfg && ui.robotHover) [kind, id] = ui.robotHover;
  const cur = ui.robotCfg || ui.robotLoading || { base: hw.base, gripper: hw.gripper, top: hw.top, wrist: hw.wrist }, t = kind === 'template' && hw.templates.find(x => x.id === id);
  const c = t ? { base: t.id, gripper: t.gripper, top: t.top, wrist: t.wrist } : HW_KEYS.includes(kind) ? { ...cur, [kind]: id } : cur, part = !t && kind ? HW_INFO[kind]?.[id] : null;
  fill(box, h('b', {}, part ? part[1] : hwLabel(hw, c)), h('small', {}, part ? part[2] : hw.templates.find(x => x.id === c.base && HW_KEYS.every(k => k === 'base' || x[k] === c[k]))?.detail || ''),
    h('img', { src: hwCombo(c), alt: hwLabel(hw, c) }), part?.[0] ? h('img', { class: 'part', src: `hw/${part[0]}.png`, alt: part[1] }) : null);
}
const hwCombo = c => `hw/combo/${c.base}-${c.gripper}-${c.top}.png`;  // the station with these parts
// A hardware change rebuilds the station scene, so it ends the episode (the next instruction opens a new one).
async function applyVariant(v) {
  const s = S(), st = s.station; if (ui.robotBusy) return;
  ui.robotBusy = `Loading ${v.label}…`; renderRobot(); const w = busyWait(`Loading the ${v.label} robot`, ['end', ['build', `Building the ${v.label} scene`], 'reset', 'gl', 'show', 'frames', 'view']);
  try {
    archive(s); await s.endEpisode(); w.step('build'); await st.reset({ variant: v.id, seed: st.info?.seed }); w.step('view');
    if (st.info?.view) await st.waitView(st.info.view.scene); applyStation(s); offerPrompt(s, true); hint(`${v.label} · new episode`);
  } catch (err) { hint(err.message, true); } finally { w.done(); ui.robotBusy = ui.robotLoading = null; renderRobot(); renderChip(); }
}
// Any station wait after the first load: an hourglass over the scene with its steps, k/N · what runs now (the station
// pushes its phases; a phase it skips is passed over) and the seconds waited, shown only past 250 ms so a warm switch
// does not flash it. plan: phase keys (PHASES' wording) or [key, wording]. Returns { step(key), done() }.
const PHASES = { end: 'Saving the episode', build: 'Building the scene', reset: 'Placing the task objects', gl: 'Uploading the meshes to the renderer',
  show: 'Preparing the 3D view', frames: 'Rendering the cameras', view: 'Drawing the 3D view' };
function busyWait(label, plan) {
  const steps = plan.map(x => (Array.isArray(x) ? x : [x, PHASES[x]])), keys = steps.map(x => x[0]), st = S().station;
  const box = $('#busy-wait'), t = $('#bw-text'), f = $('#bw-fill'), t0 = performance.now(), id = (ui.busyId = (ui.busyId || 0) + 1); let k = 0;
  const tick = () => { const sec = Math.floor((performance.now() - t0) / 1000); loadLines(t, label, `${steps[k][1]}… (${k + 1}/${keys.length}${sec >= 2 ? `, ${sec} s` : ''})`); f.style.width = `${Math.max(6, k / keys.length * 100)}%`; };
  const step = key => { const i = keys.indexOf(key); if (i > k) { k = i; tick(); } };
  const show = setTimeout(() => { tick(); box.hidden = false; }, 250), timer = setInterval(tick, 500); st.onProgress = step; tick();
  return { step, done: () => { clearTimeout(show); clearInterval(timer); if (st.onProgress === step) st.onProgress = null; if (ui.busyId === id) box.hidden = true; } };
}

// ------------------------------------------------------------------ scene (right): task search, suites, variation
initRecord(hint, async f => { await attachFile(f, 'video'); if (ui.attachment) { ui.attachment.robot = true; renderAttachment(); renderDock(); } });  // a recorded demo: attached with the robot observation (ICL)
$('#scene-btn').addEventListener('click', () => { const p = $('#scene-pop'), open = p.hidden; if (open) solo('#scene-pop'); p.hidden = !open; $('#scene-btn').classList.toggle('on', open); renderScene(); if (open) $('#scene-pop input')?.focus(); });
const sceneTabs = sc => h('div', { class: 'tabs' }, ...[['task', 'Task'], ...(fixedRig(S().station.info) ? [] : [['bg', 'Background']])].map(([k, l]) => h('button', { class: sc.tab === k ? 'on' : '', onclick: () => { sc.tab = k; renderScene(); } }, l)));
// Background: room (walls) and table, independent of the task; applied at once, kept across resets
function renderBackground(p) {
  const st = S().station, info = st.info || {}, sc = ui.scene, bgs = info.backgrounds, q = sc.bgQuery.trim().toLowerCase();
  const hit = x => !q || `${x.label} ${x.detail}`.toLowerCase().includes(q);
  const grid = (kind, key) => { const xs = (bgs?.[kind] || []).filter(hit); return xs.length ? [h('div', { class: 'group' }, kind === 'rooms' ? 'Room' : 'Table'),
    h('div', { class: 'swatches' }, xs.map(x => h('button', { class: 'swatch' + (info[key] === x.id ? ' on' : ''), title: x.detail, disabled: !!ui.sceneBusy || !st.background, onclick: () => setBackground({ [key]: x.id }) },
      h('img', { src: x.swatch, alt: '' }), h('span', {}, x.label))))] : []; };
  const body = bgs ? [...grid('rooms', 'room'), ...grid('tables', 'table')] : [];
  fill(p, h('div', { class: 'panel-head' }, sceneTabs(sc), ib('close', { class: 'orb xs', onclick: () => $('#scene-btn').click() })),
    h('div', { class: 'searchbox' }, icon('search'), h('input', { 'data-k': 'bg-q', placeholder: 'Search backgrounds', value: sc.bgQuery, oninput: e => { sc.bgQuery = e.target.value; renderScene(); } })),
    h('div', { class: 'scroll' }, body.length ? body : h('p', { class: 'empty-note' }, bgs ? 'No match' : 'This station has no backgrounds')),
    ui.sceneBusy ? h('p', { class: 'busy', style: 'padding:0 14px 10px' }, h('span', { class: 'spin' }), ui.sceneBusy) : null);
}
async function setBackground(pick) {
  const st = S().station; if (ui.sceneBusy || Object.entries(pick).every(([k, v]) => st.info?.[k] === v)) return;  // already showing it
  ui.sceneBusy = `${Object.values(pick)[0]}…`; renderScene(); const w = busyWait(`Loading the ${Object.values(pick)[0]} background`, [['build', 'Swapping the room and table'], 'show', 'frames', 'view']);
  try { await st.background(pick); if (st.info?.view) { w.step('view'); await st.waitView(st.info.view.scene); } hint(`${st.info.room} · ${st.info.table}`); } catch (err) { hint(err.message, true); } finally { w.done(); ui.sceneBusy = null; renderScene(); }
}
// Floating task preview, left of the Scene panel: the hovered task's top-camera shot (seed 0), else the picked task's.
// Every task's shot is fetched in the background (one at a time, the station answers from its cache) once the panel opens:
// a hover then shows at once.
async function prefetchPreviews(st) {
  if (!st.taskPreview || st.shotsAll) return; st.shotsAll = true;
  for (const t of (st.info?.catalog || []).flatMap(x => x.tasks)) {
    if (st !== S().station || $('#scene-pop').hidden) { st.shotsAll = false; return; }
    if (t.ready !== false) await st.taskPreview(t.name);
  }
}
function taskPreview(t, anchor) {
  let box = $('#task-preview'); const st = S().station;
  if (!t || !st.taskPreview || $('#scene-pop').hidden) return box?.remove();
  if (!box) document.body.append(box = h('div', { id: 'task-preview', class: 'task-preview' }));
  const pop = $('#scene-pop').getBoundingClientRect(), y = anchor?.isConnected ? anchor.getBoundingClientRect().top : pop.top;
  box.style.right = `${innerWidth - pop.left + 10}px`; box.style.top = `${Math.max(8, Math.min(innerHeight - 340, y - 60))}px`;
  if (box.dataset.task === t.name) return;
  box.dataset.task = t.name; const img = h('img', { alt: pretty(t.name) }), shot = h('div', { class: 'shot loading' }, img);
  fill(box, h('b', {}, pretty(t.name)), h('small', {}, t.prompt || ''), shot);
  st.taskPreview(t.name).then(url => { if (box.dataset.task !== t.name) return; shot.classList.remove('loading'); if (url) img.src = url; else fill(shot, h('small', {}, 'No preview for this task')); });
}
function renderScene() {
  const p = $('#scene-pop'); if (p.hidden) return taskPreview();
  if (ui.scene.tab === 'bg' && fixedRig(S().station.info)) ui.scene.tab = 'task';
  if (ui.scene.tab === 'bg') { taskPreview(); return renderBackground(p); }
  const st = S().station, info = st.info || {}, sc = ui.scene, catalog = info.catalog || [];
  const pool = sc.suite ? catalog.filter(x => x.suite === sc.suite) : catalog, hits = searchTasks(pool, sc.query, sc.query || sc.suite ? 200 : 40);
  const input = h('input', { 'data-k': 'scene-q', placeholder: `Search ${catalog.reduce((n, x) => n + x.tasks.length, 0)} tasks`, value: sc.query, oninput: e => { sc.query = e.target.value; renderScene(); } });
  // the variation Confirm / Load will show: the typed or drawn seed, else the next one (another task starts on its seed 0)
  const other = !!sc.pick && sc.pick !== info.task;
  const seed = h('input', { 'data-k': 'scene-seed', id: 'scene-seed', type: 'number', min: 0, step: 1, value: sc.seed ?? (other ? 0 : info.seed != null ? info.seed + 1 : 0), 'aria-label': 'Variation seed', oninput: e => { sc.seed = +e.target.value; } });
  const task = h('div', { class: 'item', title: info.prompt || '' }, h('span', { class: 'ic' }, icon('scene')), h('span', { class: 'nm' }, info.task ? pretty(info.task) : '—'), h('span', { class: 'su' }, `seed ${info.seed ?? '–'}`), h('span', { class: 'ds' }, info.prompt || ''));
  // suites in one scrollable row under the search: All (default) + each family; overflow is half-shown at the edge
  const keepX = p.querySelector('.suite-strip')?.scrollLeft || 0, keepY = p.querySelector('.scroll')?.scrollTop || 0, sameList = ui.sceneList === (ui.sceneList = `${sc.suite}|${sc.query}`), chip = (name, n, on, set) => h('button', { class: 'chip' + (on ? ' on' : ''), onclick: () => { sc.suite = set; renderScene(); } }, name, h('small', {}, String(n)));
  const strip = h('div', { class: 'suite-strip', onwheel: e => { if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) { e.currentTarget.scrollLeft += e.deltaY; e.preventDefault(); } } },
    chip('All', catalog.reduce((n, x) => n + x.tasks.length, 0), !sc.suite, null), ...catalog.map(x => chip(x.suite, x.tasks.length, sc.suite === x.suite, x.suite)));
  fill(p, h('div', { class: 'panel-head' }, sceneTabs(sc), ib('close', { class: 'orb xs', onclick: () => $('#scene-btn').click() })),
    h('div', { style: 'padding:4px 10px 0' }, h('div', { class: 'group' }, 'Current'), task),
    h('div', { class: 'searchbox' }, icon('search'), input), strip,
    h('div', { class: 'scroll' }, hits.length ? hits.map(t => h('div', { class: 'item' + (sc.pick === t.name ? ' on' : '') + (t.ready === false ? ' off' : ''), title: t.ready === false ? 'Scene assets are not installed on the station' : t.prompt, onclick: () => { sc.pick = t.name; renderScene(); }, ondblclick: () => loadScene(t.name), onmouseenter: e => taskPreview(t, e.currentTarget), onmouseleave: () => taskPreview(picked(), p.querySelector('.item.on[data-task]')), 'data-task': t.name },
      h('span', { class: 'ic' }, icon('scene')), h('span', { class: 'nm' }, pretty(t.name)), h('span', { class: 'su' }, t.suite), h('span', { class: 'ds' }, t.prompt))) : h('p', { class: 'empty-note' }, catalog.length ? 'No match' : 'This station has no task catalog')),
    h('div', { class: 'panel-foot' }, h('label', { class: 'foot-lbl', for: 'scene-seed' }, 'Variation'), seed,
      // a random variation: once per load the one the station has compiled ahead for this (info.spare_seed), then any seed
      ib('reset', { class: 'orb xs', 'data-tip': 'Change variation seed', 'aria-label': 'Change variation seed', onclick: () => { const spare = !other && sc.spare !== info.spare_seed ? info.spare_seed : null; if (spare != null) sc.spare = spare; sc.seed = spare ?? Math.floor(Math.random() * 100000); renderScene(); } }), h('span', { class: 'spacer' }),
      h('button', { class: 'send', disabled: !!ui.sceneBusy, onclick: () => loadScene(sc.pick || info.task) }, other ? 'Load' : 'Confirm')),
    ui.sceneBusy ? h('p', { class: 'busy', style: 'padding:0 14px 10px' }, h('span', { class: 'spin' }), ui.sceneBusy) : null);
  strip.scrollLeft = keepX; if (sameList) p.querySelector('.scroll').scrollTop = keepY;  // a pick leaves the list where it is
  taskPreview(picked(), p.querySelector('.item.on[data-task]')); prefetchPreviews(S().station);
  function picked() { return sc.pick ? hits.find(t => t.name === sc.pick) : null; }
}
// New task or variation: end the episode, reset the station, and put the task's prompt in the message bar.
async function loadScene(name) {
  const s = S(), st = s.station, sc = ui.scene; if (ui.sceneBusy || !name) return;
  ui.sceneBusy = name === st.info?.task ? 'New variation…' : `Loading ${pretty(name)}…`; renderScene();
  const same = name === st.info?.task;
  const w = busyWait(same ? `Loading a new variation of ${pretty(name)}` : `Loading the task ${pretty(name)}`, same ? ['end', 'reset', 'gl', 'show', 'frames', 'view'] : ['end', ['build', `Building the ${pretty(name)} scene`], 'reset', 'gl', 'show', 'frames', 'view']);
  try {
    archive(s); await s.endEpisode(); w.step(same ? 'reset' : 'build'); await st.reset({ task: name, seed: sc.seed ?? null }); sc.seed = null; sc.pick = null;
    if (st.info?.view) { w.step('view'); await st.waitView(st.info.view.scene); } applyStation(s);
    fill($('#input'), document.createTextNode(st.info.prompt || '')); ui.drafts = []; placeCaretEnd($('#input')); hint(`${pretty(st.info.task)} · seed ${st.info.seed} · press Act to start`);
  } catch (err) { hint(err.message, true); } finally { w.done(); ui.sceneBusy = null; renderScene(); renderChip(); renderSide(); }
}

function renderTelemetry() { }

// ------------------------------------------------------------------ run controls (top)
async function pollHealth() {
  try { ui.health = await (await fetch('/api/health')).json(); } catch { ui.health = []; }
  { // fallback: a session that has not started yet moves to the first ready engine when its own is down
    const s = S(), mine = ui.health.find(x => x.url === s?.modelUrl), alt = ui.health.find(x => x.ready && ui.models.includes(x.url));
    if (s && !s.handshook && s.state !== 'connecting' && mine && !mine.ready && alt) {
      s.ws?.close?.(); s.ws = null; s.linkReady = null; s.modelUrl = alt.url; if (s.state === 'error') s.setState('idle'); renderChip();
    }
  }
  const pill = $('#server-pill'), s = S(), mine = ui.health.find(x => x.url === s?.modelUrl);
  pill.className = 'status ' + (mine?.ready ? 'ok' : 'bad');
  pill.querySelector('span').textContent = mine ? `${mine.ready ? 'model ready' : 'model down'} · ${s.modelUrl.replace(/^wss?:\/\//, '')}` : 'no server';
  pill.title = mine ? `${mine.url}\n${mine.detail}` : '';
  setTimeout(pollHealth, s?.handshook ? 30000 : 5000);  // the live socket already reports a dead engine
}
const timers = {};
function throttle(k, fn, wait) { if (timers[k]) return; timers[k] = setTimeout(() => { timers[k] = null; fn(); }, wait); }

// No station for this tab (every one is in use by another tab, or the server has none) or no model: the page shows
// only that, never a stand-in robot; it asks again and loads as soon as one is free.
function noStation(station) {
  const why = ui.busy ? ui.message ? 'This page loads as soon as a robot is free.' : `${ui.busy === 1 ? 'The robot is' : `All ${ui.busy} robots are`} in use by another tab. This page loads as soon as ${ui.busy === 1 ? 'it' : 'one'} is free.`
    : !station ? 'This server has no station. Start one (scripts/playground.sh), then this page loads.' : 'This server has no model. Start one (scripts/playground.sh), then this page loads.';
  document.body.classList.add('no-station');
  document.body.append(h('div', { class: 'no-station-card', role: 'status' }, h('h3', {}, ui.busy ? ui.message || 'Waiting for a free robot' : 'Nothing to connect to'), h('p', {}, why)));
  setInterval(async () => {
    try { const c = await (await fetch(`/api/config?tab=${window.TAB}`)).json(); if (!c.busy && c.stations?.length && c.models?.length) location.reload(); } catch { }
  }, 4000);
}
// ------------------------------------------------------------------ boot
(async function boot() {
  try { const cfg = await (window.CFG || fetch('/api/config').then(r => r.json())); ui.models = cfg.models; ui.busy = cfg.busy ? cfg.total : 0; ui.message = cfg.message || ''; ui.limited = !!cfg.limited; ui.stations = cfg.stations || []; ui.diagnostics = cfg.diagnostics || []; ui.tools = cfg.tools || {}; ui.voice = !!cfg.voice; ui.task = cfg.task || null; } catch { }
  buildCams();
  const q = new URLSearchParams(location.search), station = q.get('station') || ui.stations[0];
  if (!station || !ui.models.length) return noStation(station);  // nothing is drawn in place of a robot that is not there
  newSession({ robot: q.get('robot') || 'yam-hardware', model: q.get('model') || ui.models[0], station });
  // a shared deployment takes the station back when the visit's time is up: the page then shows the waiting card
  if (ui.limited) setInterval(async () => { try { const c = await (await fetch(`/api/config?tab=${window.TAB}`)).json(); if (c.busy && c.message) location.reload(); } catch { } }, 5000);
  if (!ui.voice && !ui.tools.transcribe) $('#mic-btn').dataset.tip = 'Voice unavailable';
  requestAnimationFrame(liveLoop); pollHealth(); pollLink(); rebuildTranscript();
  window.__agentui = { ui, S };  // diagnostics (e2e reconnect tests)
  window.addEventListener('resize', () => throttle('rs', () => { renderOverlays(); renderTimeline(); }, 100));
  setInterval(() => { const s = S(); if (s.turns.some(t => !t.done)) s.turns.filter(t => !t.done && t.kind !== 'act').forEach(t => renderTurn(t)); ui.sessions.forEach(x => x !== s && runClock(x)); renderTimeline(); }, 250);
})();
// a reload shows only the beige page: hide everything (and the last 3D frame) before the browser tears it down
addEventListener('pagehide', () => { document.documentElement.classList.add('booting'); $('#view').style.visibility = $('#viser').style.visibility = 'hidden'; });
window.agentUI = { ui, voice, say, newSession, switchSession, addDraft, submit, hoverKey, renderAttachment, refreshVideoEstimate, setTool, renderSettings, loadScene, applyVariant, attachFile, goHome };
