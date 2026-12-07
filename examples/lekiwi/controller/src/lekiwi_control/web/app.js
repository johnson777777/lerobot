'use strict';
// LeKiwi PoC dashboard. Vanilla JS. All server strings are rendered via textContent only.
const $ = (id) => document.getElementById(id);
const S = { status: null, queue: { state: 'idle', items: [] }, actions: [], stations: [], missions: [], logs: [], decisions: [] };
const LEVEL_RANK = { info: 0, warn: 1, error: 2 };
const MAX_LOGS = 1000;

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k in n && k !== 'list') n[k] = v;
    else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) n.append(c);
  return n;
}
const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); };
const chip = (text, cls) => el('span', { class: 'chip ' + (cls || ''), text });
const fmtTime = (ts) => { try { return new Date(ts).toLocaleTimeString(); } catch (e) { return String(ts); } };
const fmtParams = (p) => (p && Object.keys(p).length) ? Object.entries(p).map(([k, v]) => k + '=' + v).join(', ') : '(no params)';

function toast(msg, kind) {
  const t = el('div', { class: 'toast ' + (kind || ''), text: msg });
  $('toasts').append(t);
  setTimeout(() => t.remove(), 6000);
}

async function api(method, path, body) {
  let res;
  try {
    res = await fetch(path, { method, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
  } catch (e) { const err = new Error('Network error: ' + e.message); toast(err.message); throw err; }
  let data = null;
  try { data = await res.json(); } catch (e) { /* no body */ }
  if (!res.ok) {
    const d = data && data.detail;
    const msg = typeof d === 'string' ? d : (d ? JSON.stringify(d) : 'HTTP ' + res.status);
    const err = new Error(msg); err.status = res.status; toast(msg); throw err;
  }
  return data;
}
// fire-and-forget POST; errors already toasted
const post = (path, body) => api('POST', path, body).catch(() => null);

// ---------- top bar ----------
function renderStatus() {
  const st = S.status; if (!st) return;
  const env = $('env-badge');
  const real = st.environment === 'real', sim = st.environment === 'paraflex';
  env.textContent = real ? (st.armed ? 'REAL \u2014 ARMED' : 'REAL \u2014 READ-ONLY') : sim ? 'PARAFLEX (MuJoCo simulation)'
    : String(st.environment).toUpperCase() + (st.environment === 'dummy' ? ' (no hardware)' : '');
  env.className = 'env-badge ' + (real ? 'env-real' : sim ? 'env-sim' : 'env-dummy');
  renderEnvSelect();
  $('robot-conn').hidden = !observed();
  $('robot-connect').title = sim ? 'Start the MuJoCo simulation' : 'Open read-only observation link to lekiwi_host';
  if (observed()) startRobotPoll(); else { stopRobotPoll(); S.robot = null; renderRobot(); }
  const sel = $('controller-select');
  if (sel.value !== st.controller) sel.value = st.controller;
  const r = st.robot || {};
  $('robot-status').textContent = 'Robot: ' + (r.backend || '?') + ' | ' + (r.connected ? 'connected' : 'NOT connected') + ' | armed=' + st.armed + (r.note ? ' | ' + r.note : '');
  renderActionsEnabled();
  renderWorld();
  renderMission();
  renderPanels();
}
const QSTATE_CLS = { running: 'chip-info', pause_requested: 'chip-warn', paused: 'chip-warn', stopped: 'chip-bad', blocked: 'chip-bad', completed: 'chip-ok', idle: '' };
function setWs(state) {
  const c = $('ws-state');
  c.textContent = state;
  c.className = 'chip ' + (state === 'connected' ? 'chip-ok' : 'chip-bad');
}

// ---------- actions ----------
function paramField(key, spec, required) {
  let input;
  if (spec.enum) {
    input = el('select', { name: key }, spec.enum.map((v) => el('option', { value: String(v), text: String(v) })));
    if (spec.default !== undefined) input.value = String(spec.default);
  } else if (spec.type === 'number' || spec.type === 'integer') {
    input = el('input', { type: 'number', name: key, step: spec.type === 'integer' ? '1' : 'any', min: spec.minimum, max: spec.maximum, value: spec.default });
  } else if (spec.type === 'boolean') {
    input = el('input', { type: 'checkbox', name: key, checked: !!spec.default });
  } else if (key === 'station' && S.stations.length) {
    input = el('select', { name: key }, S.stations.map((s) => el('option', { value: s.id, text: s.label || s.id })));
  } else {
    input = el('input', { type: 'text', name: key, value: spec.default });
  }
  input.dataset.type = spec.type || 'string'; input.dataset.required = required ? '1' : '';
  return el('label', null, key + (required ? ' *' : ''), input);
}
function collectParams(form) {
  const out = {};
  for (const inp of form.querySelectorAll('[data-type]')) {
    const t = inp.dataset.type; let v;
    if (t === 'boolean') v = inp.checked;
    else if (inp.value === '') { if (inp.dataset.required) { toast('Missing required parameter: ' + inp.name); return null; } continue; }
    else if (t === 'number' || t === 'integer') v = Number(inp.value);
    else v = inp.value;
    out[inp.name] = v;
  }
  return out;
}
function renderActions() {
  const body = $('actions-body'); clear(body);
  const cats = {};
  for (const a of S.actions) (cats[a.category || 'other'] = cats[a.category || 'other'] || []).push(a);
  for (const [cat, list] of Object.entries(cats)) {
    body.append(el('div', { class: 'cat', text: cat }));
    for (const a of list) {
      const props = (a.parameters && a.parameters.properties) || {};
      const req = (a.parameters && a.parameters.required) || [];
      const fields = el('div', { class: 'fields' }, Object.entries(props).map(([k, s]) => paramField(k, s, req.includes(k))));
      const impls = a.implementations || ['mock'];
      const implSel = el('select', { name: '__impl', 'aria-label': 'Implementation' }, impls.map((i) => el('option', { value: i, text: i })));
      implSel.value = a.default_implementation || impls[0];
      const form = el('fieldset', null, fields,
        el('div', { class: 'row' }, el('label', null, 'impl ', implSel),
          el('button', { type: 'button', class: 'add-btn', text: 'Add to queue', onclick: async () => {
            const params = collectParams(form); if (!params) return;
            await post('/api/queue', { action_id: a.id, parameters: params, implementation: implSel.value });
          } })));
      body.append(el('div', { class: 'action' }, el('b', { text: a.display_name || a.id }),
        a.description ? el('div', { class: 'desc', text: a.description }) : null,
        el('div', { class: 'desc', text: 'timeout ' + a.timeout_s + 's, verification: ' + a.verification }), form));
    }
  }
  renderActionsEnabled();
  const dev = $('dev-action'); clear(dev);
  for (const a of S.actions) dev.append(el('option', { value: a.id, text: a.id }));
}
function renderActionsEnabled() {
  const ctl = S.status ? S.status.controller : 'human';
  const mock = ctl !== 'human';  // mock or task controller owns the queue
  const note = $('actions-note');
  note.hidden = !mock;
  note.className = 'note warnbox';
  note.textContent = mock ? 'Controller is "' + ctl + '": the ' + (ctl === 'cap' ? 'CaP controller' : 'script controller') + ' owns the queue. Switch to "human" to add actions manually.' : '';
  for (const fs of document.querySelectorAll('#actions-body fieldset')) fs.disabled = !!mock;
}

// ---------- queue ----------
const STATUS_CLS = { PENDING: '', RUNNING: 'chip-info', AWAITING_OPERATOR: 'chip-purple', AWAITING_VERIFICATION: 'chip-purple', SUCCEEDED: 'chip-ok', FAILED: 'chip-bad', CANCELLED: 'chip-warn', TIMED_OUT: 'chip-bad' };
function renderQueue() {
  const q = S.queue, items = q.items || [];
  const sc = $('queue-state'); sc.textContent = q.state; sc.className = 'chip ' + (QSTATE_CLS[q.state] || '');
  const list = $('queue-list'); clear(list);
  if (!items.length) list.append(el('li', { class: 'note', text: 'Queue is empty.' }));
  const pendingIdx = items.filter((i) => i.status === 'PENDING');
  items.forEach((it) => {
    const r = it.result;
    const head = el('div', { class: 'qhead' }, el('b', { text: it.item_id }), chip(it.status, STATUS_CLS[it.status]),
      el('span', { text: it.action_id }), el('span', { class: 'params', text: fmtParams(it.parameters) }));
    if (it.status === 'PENDING') {
      const pi = pendingIdx.indexOf(it);
      head.append(el('span', { class: 'spacer' },
        el('button', { type: 'button', text: '↑', title: 'Move up', 'aria-label': 'Move up', disabled: pi === 0, onclick: () => post('/api/queue/' + it.item_id + '/move', { index: pi - 1 }) }),
        el('button', { type: 'button', text: '↓', title: 'Move down', 'aria-label': 'Move down', disabled: pi === pendingIdx.length - 1, onclick: () => post('/api/queue/' + it.item_id + '/move', { index: pi + 1 }) }),
        el('button', { type: 'button', text: 'Remove', onclick: () => post('/api/queue/' + it.item_id + '/remove') })));
    }
    const src = it.source === 'script_controller' ? 'script controller' : it.source === 'cap_controller' ? 'CaP controller' : (it.source || 'human');
    const meta = el('div', { class: 'qmeta' }, 'impl: ' + it.implementation + ' | source: ' + src + (it.rationale ? ' | rationale: ' + it.rationale : ''));
    const li = el('li', { class: 'qitem s-' + it.status }, head, meta);
    if (it.status === 'RUNNING' || it.status === 'AWAITING_OPERATOR' || it.progress > 0)
      li.append(el('progress', { max: 1, value: Math.max(0, Math.min(1, it.progress || 0)) }));
    if (it.message) li.append(el('div', { class: 'qmeta', text: it.message }));
    if (r) {
      const v = r.verification;
      li.append(el('div', { class: 'qmeta', text: 'duration ' + (r.duration_s != null ? Number(r.duration_s).toFixed(1) + 's' : '-') +
        ' | verification: ' + (v ? v.status + (v.notes ? ' ("' + v.notes + '")' : '') : '-') + (r.error ? ' | error: ' + r.error : '') }));
    }
    list.append(li);
  });
  const st = q.state, hasPending = pendingIdx.length > 0;
  const run = $('q-run');
  run.textContent = st === 'stopped' ? 'Restart' : 'Run';
  run.disabled = !(['idle', 'stopped', 'completed'].includes(st) && hasPending);
  run.classList.toggle('primary', !run.disabled);
  $('q-pause').disabled = st !== 'running';
  $('q-resume').disabled = st !== 'paused';
  $('q-clear').disabled = !hasPending;
  for (const id of ['q-retry', 'q-skip']) { $(id).hidden = st !== 'blocked'; }
  renderPanels();
}

// ---------- operator + verification panels ----------
const jog = { cmd: null, timer: null, src: null };
const JOG_SPEED = { vx: 0.05, vy: 0.05, wz: 15 };
const JOGS = [
  ['rotate-left', '↶', { wz: 1 }, 'Q', 0, 0], ['forward', '↑', { vx: 1 }, 'W', 0, 1], ['rotate-right', '↷', { wz: -1 }, 'E', 0, 2],
  ['left', '←', { vy: 1 }, 'A', 1, 0], ['back', '↓', { vx: -1 }, 'S', 1, 1], ['right', '→', { vy: -1 }, 'D', 1, 2],
];
function sendJog() {
  if (!jog.cmd) return;
  const c = jog.cmd;
  api('POST', '/api/base/command', { vx: (c.vx || 0) * JOG_SPEED.vx, vy: (c.vy || 0) * JOG_SPEED.vy, wz: (c.wz || 0) * JOG_SPEED.wz, ttl_ms: 300 })
    .catch(() => stopJog());
}
function startJog(cmd, src) {
  stopJog(); jog.cmd = cmd; jog.src = src;
  sendJog(); jog.timer = setInterval(sendJog, 150);
  document.querySelectorAll('.jog button').forEach((b) => b.classList.toggle('held', b.dataset.k === src));
}
function stopJog() {
  if (jog.timer) clearInterval(jog.timer);
  jog.timer = null; jog.cmd = null; jog.src = null;
  document.querySelectorAll('.jog button.held').forEach((b) => b.classList.remove('held'));
}
window.addEventListener('blur', stopJog);
document.addEventListener('visibilitychange', () => { if (document.hidden) stopJog(); });

const KEYJOG = { w: 'forward', s: 'back', a: 'left', d: 'right', q: 'rotate-left', e: 'rotate-right' };
const isInput = (t) => t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName);
document.addEventListener('keydown', (e) => {
  if (isInput(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'Escape') { e.preventDefault(); if (!e.repeat) doStop(); return; }
  const name = KEYJOG[e.key.toLowerCase()];
  if (name && document.querySelector('.jog') && !e.repeat) { e.preventDefault(); const j = JOGS.find((x) => x[0] === name); startJog(j[2], 'key:' + name); }
});
document.addEventListener('keyup', (e) => {
  const name = KEYJOG[e.key.toLowerCase()];
  if (name && jog.src === 'key:' + name) stopJog();
});

let opKey = null, verKey = null;
function renderPanels() {
  const items = S.queue.items || [];
  const op = items.find((i) => i.status === 'AWAITING_OPERATOR');
  const ver = items.find((i) => i.status === 'AWAITING_VERIFICATION');
  const opPanel = $('panel-operator'), verPanel = $('panel-verify');
  const nk = op ? op.item_id + '/' + op.execution_id : null;
  opPanel.hidden = !op;
  if (nk !== opKey) {
    opKey = nk; stopJog(); const b = $('operator-body'); clear(b);
    if (op) {
      const manual = op.implementation === 'manual';
      b.append(el('p', null, el('b', { text: op.action_id }), ' (' + op.implementation + ', ' + op.execution_id + ')'),
        el('p', { class: 'warnbox', text: manual ? 'Manual: align the base with the jog pad (hold a button), then click Done.' : 'Teleop: perform the action with the leader arm, then click Done.' }));
      if (manual) {
        const pad = el('div', { class: 'jog', role: 'group', 'aria-label': 'Base jog pad' });
        for (const [name, glyph, cmd, key, row, col] of JOGS) {
          const btn = el('button', { type: 'button', title: name + ' (' + key + ')', 'aria-label': name, text: glyph + ' ' + key });
          btn.dataset.k = 'ptr:' + name; btn.style.gridRow = row + 1; btn.style.gridColumn = col + 1;
          btn.addEventListener('pointerdown', (e) => { e.preventDefault(); try { btn.setPointerCapture(e.pointerId); } catch (x) { /* ignore */ } startJog(cmd, 'ptr:' + name); });
          for (const ev of ['pointerup', 'pointercancel', 'pointerleave', 'lostpointercapture']) btn.addEventListener(ev, () => { if (jog.src === 'ptr:' + name) stopJog(); });
          btn.addEventListener('contextmenu', (e) => e.preventDefault());
          pad.append(btn);
        }
        b.append(pad, el('div', { class: 'note', text: 'Dev defaults: vx/vy 0.05 m/s, wz 15 deg/s, ttl 300 ms, resent every 150 ms while held. Release = stop sending (deadman). Keys: WASD move, Q/E rotate.' }));
      }
      b.append(el('button', { type: 'button', class: 'primary big', text: 'Done', onclick: () => { stopJog(); post('/api/execution/operator_done', { execution_id: op.execution_id }); } }));
    }
  }
  const vk = ver ? ver.item_id + '/' + ver.execution_id : null;
  verPanel.hidden = !ver;
  if (vk !== verKey) {
    verKey = vk; const b = $('verify-body'); clear(b);
    if (ver) {
      const notes = el('textarea', { placeholder: 'Notes (optional)', 'aria-label': 'Verification notes' });
      const send = (passed) => post('/api/execution/verify', { execution_id: ver.execution_id, passed, notes: notes.value });
      b.append(el('p', null, el('b', { text: ver.action_id }), ' ' + fmtParams(ver.parameters)),
        el('div', { class: 'qmeta', text: 'execution_id: ' + ver.execution_id + ' | implementation: ' + ver.implementation }),
        el('p', { class: 'warnbox', text: 'Check the real world yourself. Mock completion does NOT mean physical success; ' +
          (S.status && S.status.environment === 'real' ? 'the real backend is READ-ONLY and moved nothing.'
            : S.status && S.status.environment === 'paraflex' ? 'The ParaFlex MuJoCo scene is a simulation: nothing physical moved, and sim state is not real-world evidence.'
            : 'dummy backend moved nothing.') }),
        el('div', { class: 'camrow' }, camNames().map((n) => (robotLive() && camHasFrame(n))
          ? el('img', { src: '/api/camera/' + encodeURIComponent(n) + '.jpg?width=480&t=' + Date.now(), alt: n + ' snapshot at verification' })
          : el('div', { class: 'cam-ph', text: n + ': no camera stream' }))),
        notes, el('div', { class: 'bigrow' },
          el('button', { type: 'button', class: 'big pass', text: 'Pass', onclick: () => send(true) }),
          el('button', { type: 'button', class: 'big fail', text: 'Fail', onclick: () => send(false) })));
    }
  }
}

// ---------- world ----------
function renderWorld() {
  const w = S.status && S.status.world_state; const b = $('world-body'); clear(b);
  if (!w) return;
  b.append(el('div', { class: 'prov', text: w.provenance || 'dummy beliefs (not physical)' }));
  const t = el('table', { class: 'kv' });
  const row = (k, v) => t.append(el('tr', null, el('td', { text: k }), el('td', { text: String(v) })));
  row('environment', w.environment); row('station', w.station || '-'); row('held object', w.held_object || 'none');
  for (const [o, s] of Object.entries(w.objects || {})) row('object: ' + o, s);
  b.append(t);
}

// ---------- mission / decisions ----------
function renderMissionSelect() {
  const sel = $('mission-select'), cur = sel.value; clear(sel);
  for (const m of S.missions) sel.append(el('option', { value: m.id, text: m.name || m.id, title: m.description || '' }));
  if (cur) sel.value = cur;
}
const missionController = (id) => { const m = S.missions.find((x) => x.id === id); return (m && m.controller) || 'script'; };
const DETAIL_KEYS = [['node', 'node'], ['item', 'current item'], ['sorted', 'sorted'], ['retries', 'retries'], ['skips', 'skips'],
  ['given_up', 'given up'], ['patrols', 'patrols'], ['edge_guard_interventions', 'edge guard interventions'],
  ['edge_guard_violations', 'edge guard violations'], ['elapsed_s', 'elapsed (sim s)'], ['time_limit_s', 'time limit (s)'],
  ['verification', 'verification'], ['end_reason', 'end reason']];
function renderMission() {
  const m = S.status && S.status.mission, ctl = S.status ? S.status.controller : 'human';
  const active = !!(m && m.state === 'running');
  const want = missionController($('mission-select').value);
  $('m-start').disabled = active || !S.missions.length;
  $('m-stop').disabled = !active;
  $('m-competition').disabled = active || want !== 'script';
  const d = $('mission-state'); clear(d);
  d.append(m ? 'Mission ' + m.mission_id + ': ' + m.state + ' (step ' + m.step + ')'
    : 'No mission. ' + (ctl === want ? '' : 'Selected mission needs controller "' + want + '"; Start will offer to switch.'));
  const box = $('mission-details'); clear(box);
  if (m && m.details) {
    const t = el('table', { class: 'kv' });
    for (const [k, label] of DETAIL_KEYS) if (m.details[k] != null) t.append(el('tr', null, el('td', { text: label }), el('td', { text: String(m.details[k]) })));
    box.append(t);
  }
}
function addDecision(d, scroll) {
  const li = el('li', null, el('b', { text: fmtTime(d.ts) + ' ' + d.action_id }), ' ' + fmtParams(d.parameters), el('div', { class: 'qmeta', text: d.rationale || '' }));
  const ul = $('decision-list'); ul.append(li); if (scroll !== false) ul.scrollTop = ul.scrollHeight;
}
function renderDecisions() { clear($('decision-list')); S.decisions.forEach((d) => addDecision(d, false)); $('decision-list').scrollTop = 1e9; }

// ---------- real robot (read-only): env select, connect, state, cameras ----------
function renderEnvSelect() {
  const sel = $('env-select'), st = S.status; if (!st) return;
  const key = JSON.stringify(st.available_environments) + st.environment;
  if (sel.dataset.key !== key) {
    sel.dataset.key = key; clear(sel);
    for (const e of st.available_environments || []) {
      sel.append(el('option', { value: e.id, disabled: !e.available, title: e.reason || '',
        text: e.id + (e.available ? '' : ' (unavailable: ' + e.reason + ')') }));
    }
  }
  if (sel.value !== st.environment) sel.value = st.environment;
}
const camNames = () => (S.robot && S.robot.cameras && Object.keys(S.robot.cameras).length) ? Object.keys(S.robot.cameras) : ['front', 'wrist'];
const OBSERVED_ENVS = ['real', 'paraflex'];  // environments with a connected backend, robot state and cameras
const observed = () => !!(S.status && OBSERVED_ENVS.includes(S.status.environment));
const robotLive = () => !!(observed() && S.robot && S.robot.backend === S.status.environment && S.robot.connected);
const camHasFrame = (n) => !!(S.robot && S.robot.cameras && S.robot.cameras[n] && S.robot.cameras[n].shape);
const fmtNum = (v, d) => (v == null ? '-' : Number(v).toFixed(d));
const camTiles = {};  // name -> {root, label, slot, img, retryAt}
function renderCams() {
  const box = $('cams'); const names = camNames(); const real = observed();
  const envName = S.status ? S.status.environment : '';
  for (const n of Object.keys(camTiles)) if (!names.includes(n)) { dropImg(camTiles[n]); camTiles[n].root.remove(); delete camTiles[n]; }
  for (const n of names) {
    let t = camTiles[n];
    if (!t) {
      t = camTiles[n] = { label: el('div', { class: 'camlbl' }), slot: el('div'), img: null, retryAt: 0 };
      t.root = el('div', { class: 'cam' }, el('b', { text: n }), t.label, t.slot); box.append(t.root);
    }
    const c = (S.robot && S.robot.cameras && S.robot.cameras[n]) || {};
    t.label.textContent = real ? ('shape ' + (c.shape ? c.shape.join('x') : '-') + ' | age ' + fmtNum(c.age_s, 2) + ' s | obs ' + fmtNum(S.robot && S.robot.fps, 1) + ' fps') : '';
    const live = robotLive() && camHasFrame(n);
    if (live && !t.img && Date.now() >= t.retryAt) {
      clear(t.slot);
      t.img = el('img', { alt: n + ' camera (live, ' + (envName === 'paraflex' ? 'simulated' : 'live') + ')', src: '/api/camera/' + encodeURIComponent(n) + '.mjpg' });
      t.img.addEventListener('error', () => { dropImg(t); t.retryAt = Date.now() + 2000; });
      t.slot.append(t.img);
    } else if (!live) {
      if (t.img) dropImg(t);
      const msg = !real ? 'No camera stream \u2014 dummy backend'
        : (!S.robot || S.robot.age_s == null) ? 'No camera stream \u2014 ' + envName + ' backend not connected'
        : !S.robot.connected ? 'Observations STALE \u2014 stream paused'
        : (envName === 'paraflex' && /cameras off|rendering disabled/.test(S.robot.note || '')) ? 'Simulation cameras off (see Robot state)'
        : 'No frame yet from ' + n;
      if (!t.slot.firstChild || t.slot.firstChild.textContent !== msg) { clear(t.slot); t.slot.append(el('div', { class: 'cam-ph', text: msg })); }
    }
  }
}
function dropImg(t) { if (t.img) { t.img.removeAttribute('src'); t.img.remove(); t.img = null; } }
function renderRobot() {
  const b = $('robot-body'), p = $('panel-robot'); clear(b);
  const r = S.robot; const sim = S.status && S.status.environment === 'paraflex';
  p.classList.remove('fresh-ok', 'fresh-warn', 'fresh-bad');
  if (!observed()) {
    
    if (s2 && S.sim) {
      const t = el('table', { class: 'kv' }), row = (k, v) => t.append(el('tr', null, el('td', { text: k }), el('td', { class: 'num', text: v })));
      const r2 = S.sim.robot_true, o = S.sim.odom, g = S.sim.edge_guard;
      b.append(el('div', { class: 'sim-banner', text: 'SIMULATION (2D world): nothing physical moves.' }));
      row('sim time (s)', fmtNum(S.sim.t_s, 1));
      row('true pose x, y (m), deg', fmtNum(r2.x_m, 2) + ', ' + fmtNum(r2.y_m, 2) + ', ' + fmtNum(r2.theta_deg, 0));
      row('odometry x, y (m), deg', fmtNum(o.x_m, 2) + ', ' + fmtNum(o.y_m, 2) + ', ' + fmtNum(o.theta_deg, 0));
      row('held', S.sim.held || '-');
      row('edge guard', g.interventions + ' interventions' + (g.needs_spin ? ' | NEEDS SPIN' : ''));
      row('min true clearance (m)', fmtNum(g.min_true_clearance_m, 3) + ' (footprint ' + fmtNum(g.footprint_radius_m, 2) + ')');
      row('guard violations', String(g.violations));
      b.append(t);
    } else {
      b.append(el('div', { class: 'note', text: 'Dummy backend: no robot state. Select environment "real" for the LeKiwi or "paraflex" for the MuJoCo simulation.' }));
    }
    renderCams(); return;
  }
  b.append(sim ? el('div', { class: 'sim-banner', text: 'SIMULATION (MuJoCo): nothing physical moves. Manual jog drives the simulated base.' })
    : el('div', { class: 'ro-banner', text: 'READ-ONLY: observations only, this app never sends robot commands.' }));
  if (!r) { b.append(el('div', { class: 'note', text: 'loading...' })); renderCams(); return; }
  let fcls = 'chip-bad', ftxt = 'NOT connected';
  if (r.connected) { fcls = 'chip-ok'; ftxt = 'fresh'; p.classList.add('fresh-ok'); }
  else if (r.age_s != null && r.age_s < 3) { fcls = 'chip-warn'; ftxt = 'STALE'; p.classList.add('fresh-warn'); }
  else if (r.age_s != null) { ftxt = 'STALE'; p.classList.add('fresh-bad'); }
  b.append(el('div', { class: 'row' }, chip(ftxt, fcls), 'age ' + fmtNum(r.age_s, 2) + ' s', ' | ', fmtNum(r.fps, 1) + ' obs/s'));
  const t = el('table', { class: 'kv' });
  const row = (k, v) => t.append(el('tr', null, el('td', { text: k }), el('td', { class: 'num', text: v })));
  for (const [k, v] of Object.entries(r.joints || {})) row(k, fmtNum(v, 2));
  for (const [k, v] of Object.entries(r.base_vel || {})) row(k, fmtNum(v, 3));
  if (!r.joints) row('joints', sim ? 'none (model has no arm map)' : 'unknown');
  if (r.sim) {
    const ps = r.sim.pose;
    row('sim pose x, y (m)', ps ? fmtNum(ps.x_m, 3) + ', ' + fmtNum(ps.y_m, 3) : '-');
    row('sim heading (deg)', ps ? fmtNum(ps.theta_rad * 180 / Math.PI, 1) : '-');
    row('sim time (s)', fmtNum(r.sim.time_s, 1));
    row('geofence', (r.sim.geofence_active ? 'AT BOUNDARY' : 'inside') + ' | hits ' + r.sim.geofence_hits);
  }
  b.append(t);
  if (r.note && sim && r.note.includes(' | ')) b.append(el('div', { class: 'qmeta', text: r.note }));  // only extra info (camera errors)
  renderCams();
}
let robotTimer = null, robotBusy = false;
async function pollRobot() {
  if (robotBusy) return; robotBusy = true;
  try { const res = await fetch('/api/robot/state'); if (res.ok) { S.robot = await res.json(); renderRobot(); } }
  catch (e) { /* ws indicator shows server loss */ } finally { robotBusy = false; }
}
function startRobotPoll() { if (!robotTimer) { robotTimer = setInterval(pollRobot, 500); pollRobot(); } }
function stopRobotPoll() { if (robotTimer) { clearInterval(robotTimer); robotTimer = null; } }

// ---------- logs ----------
function logVisible(l) {
  const f = $('log-filter').value;
  if (f === 'all') return true;
  return (LEVEL_RANK[l.level] || 0) >= LEVEL_RANK[f === 'error' ? 'error' : f];
}
function logNode(l) {
  const extra = l.data && Object.keys(l.data).length ? ' ' + JSON.stringify(l.data) : '';
  return el('div', { class: 'lv-' + l.level, text: fmtTime(l.ts) + ' [' + String(l.level).toUpperCase() + '] ' + l.source + ': ' + l.message + extra });
}
function renderLogs() {
  const box = $('log-list'); clear(box);
  S.logs.filter(logVisible).forEach((l) => box.append(logNode(l)));
  box.scrollTop = box.scrollHeight;
}
function addLog(l) {
  S.logs.push(l); if (S.logs.length > MAX_LOGS) S.logs.shift();
  if (!logVisible(l)) return;
  const box = $('log-list');
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
  box.append(logNode(l));
  while (box.childElementCount > MAX_LOGS) box.firstChild.remove();
  if (atBottom) box.scrollTop = box.scrollHeight;
}

// ---------- data load + websocket ----------
async function loadAll(initial) {
  const get = (p) => fetch(p).then((r) => (r.ok ? r.json() : Promise.reject(new Error(p + ' ' + r.status))));
  const jobs = [
    get('/api/status').then((v) => { S.status = v; }),
    get('/api/queue').then((v) => { S.queue = v; }),
    get('/api/logs?limit=200').then((v) => { S.logs = v; renderLogs(); }),
    get('/api/decisions').then((v) => { S.decisions = v; renderDecisions(); }),
  ];
  if (initial) jobs.push(
    get('/api/stations').then((v) => { S.stations = v; }),
    get('/api/actions').then((v) => { S.actions = v; }),
    get('/api/missions').then((v) => { S.missions = v; }));
  const res = await Promise.allSettled(jobs);
  res.filter((r) => r.status === 'rejected').forEach((r) => toast('Load failed: ' + r.reason.message));
  if (initial) { renderActions(); renderMissionSelect(); }
  renderStatus(); renderQueue();
}
let ws = null, backoff = 500;
function connect() {
  setWs('reconnecting');
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  try { ws = new WebSocket(proto + location.host + '/ws/events'); } catch (e) { return scheduleReconnect(); }
  ws.onopen = () => { backoff = 500; setWs('connected'); loadAll(false); };
  ws.onmessage = (ev) => {
    let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
    if (m.type === 'snapshot') { S.status = m.data.status; S.queue = m.data.queue; renderStatus(); renderQueue(); }
    else if (m.type === 'log') addLog(m.data);
    else if (m.type === 'decision') { S.decisions.push(m.data); addDecision(m.data); }
  };
  ws.onclose = () => { ws = null; scheduleReconnect(); };
  ws.onerror = () => { try { ws.close(); } catch (e) { /* ignore */ } };
}
function scheduleReconnect() {
  setWs('reconnecting');
  setTimeout(connect, backoff);
  backoff = Math.min(5000, backoff * 2);
}

// ---------- wiring ----------
function doStop() { stopJog(); post('/api/execution/stop'); }
$('stop-btn').addEventListener('click', doStop);
$('controller-select').addEventListener('change', async (e) => {
  try { await api('POST', '/api/controller/select', { controller: e.target.value }); }
  catch (x) { if (S.status) e.target.value = S.status.controller; }
});
$('env-select').addEventListener('change', async (e) => {
  try { await api('POST', '/api/environment/select', { environment: e.target.value }); }
  catch (x) { if (S.status) e.target.value = S.status.environment; }
});
async function robotCmd(path, btn) {
  btn.disabled = true;
  try { await api('POST', path); await pollRobot(); } catch (e) { /* toast shown */ } finally { btn.disabled = false; }
}
$('robot-connect').addEventListener('click', (e) => robotCmd('/api/robot/connect', e.currentTarget));
$('robot-disconnect').addEventListener('click', (e) => robotCmd('/api/robot/disconnect', e.currentTarget));
$('robot-arm').addEventListener('click', (e) => robotCmd('/api/robot/arm', e.currentTarget));
$('robot-disarm').addEventListener('click', (e) => robotCmd('/api/robot/disarm', e.currentTarget));
$('q-run').addEventListener('click', () => post('/api/queue/run'));
$('q-pause').addEventListener('click', () => post('/api/queue/pause'));
$('q-resume').addEventListener('click', () => post('/api/queue/resume'));
$('q-clear').addEventListener('click', () => post('/api/queue/clear'));
$('q-retry').addEventListener('click', () => post('/api/queue/retry'));
$('q-skip').addEventListener('click', () => post('/api/queue/skip'));
$('m-start').addEventListener('click', async () => {
  const id = $('mission-select').value; if (!id) return;
  const want = missionController(id);
  if (S.status && S.status.controller !== want) {
    if (!confirm('Mission "' + id + '" requires controller "' + want + '". Switch the controller to ' + want + ' now?')) return;
    try { await api('POST', '/api/controller/select', { controller: want }); } catch (e) { return; }
  }
  post('/api/mission/start', { mission_id: id, competition: $('m-competition').checked });
});
$('mission-select').addEventListener('change', renderMission);
$('m-stop').addEventListener('click', () => post('/api/mission/stop'));
$('log-filter').addEventListener('change', renderLogs);
$('log-copy').addEventListener('click', async () => {
  const text = S.logs.map((l) => JSON.stringify(l)).join('\n');
  try { await navigator.clipboard.writeText(text); toast('Copied ' + S.logs.length + ' log lines', 'info'); return; } catch (e) { /* fall through */ }
  const ta = el('textarea', { value: text, style: 'position:fixed;opacity:0' }); document.body.append(ta); ta.select();
  let ok = false; try { ok = document.execCommand('copy'); } catch (e) { /* ignore */ }
  ta.remove(); toast(ok ? 'Copied ' + S.logs.length + ' log lines' : 'Copy failed (clipboard unavailable)', ok ? 'info' : '');
});
$('dev-apply').addEventListener('click', () => {
  const a = $('dev-action').value; if (!a) return;
  post('/api/dev/inject', { action_id: a, mode: $('dev-mode').value }).then((r) => { if (r) toast('Injection set: ' + a + ' = ' + $('dev-mode').value, 'info'); });
});

loadAll(true).then(connect);
