// CaP run replay: pick a run, play / scrub its timeline; cameras (recorded frames), the last
// detect_obs boxes drawn on the front camera, the current turn's reasoning, code, tool calls, output.
// Data: GET /api/replays, /api/replays/<id>, /api/replays/<id>/frames/<cam>/<n>.jpg (api/replays.py).
"use strict";

const $ = (id) => document.getElementById(id);
const CAMS = ["front", "wrist", "overview"];
const MOTION = new Set(["move_forward", "rotate", "inference_vla"]);
const S = { run: null, t: 0, dur: 1, playing: false, speed: 1, last: 0, turns: [], calls: [], frameN: {} };

// ------------------------------------------------------------------ helpers
const fmt = (t) => { t = Math.max(0, t); const m = Math.floor(t / 60); return `${m}:${(t - 60 * m).toFixed(1).padStart(4, "0")}`; };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const short = (v, n = 160) => { let s; try { s = JSON.stringify(v); } catch { s = String(v); } return s && s.length > n ? s.slice(0, n - 1) + "…" : s; };
function lastAtOrBefore(arr, t, key) {           // binary search: index of the last item with key(item) <= t, or -1
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (key(arr[mid]) <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
  return ans;
}
function reasoning(reply) {
  return (reply || "").split("```")[0].split("\n").filter((l) => !["CONTINUE", "FINISH"].includes(l.trim())).join("\n").trim();
}

// --------------------------------------------------------- python highlight
const KW = new Set("and as assert break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield".split(" "));
const TOOLS = new Set(["approach_and_pick", "approach_and_place", "move_forward", "rotate", "detect_obs", "detect_obs_vlm", "ask_vision", "inference_vla", "get_pose", "read_memory", "write_memory", "add_note", "print"]);
function highlight(line) {
  const frag = document.createDocumentFragment();
  const re = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)/g;
  let i = 0, m;
  while ((m = re.exec(line))) {
    if (m.index > i) frag.append(line.slice(i, m.index));
    const cls = m[1] ? "com" : m[2] ? "str" : m[3] ? "num" : KW.has(m[4]) ? "kw" : TOOLS.has(m[4]) ? "fn" : null;
    frag.append(cls ? el("span", cls, m[0]) : m[0]);
    i = m.index + m[0].length;
  }
  if (i < line.length) frag.append(line.slice(i));
  return frag;
}

// ------------------------------------------------------------------ loading
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status} ${await r.text()}`); return r.json(); }

async function loadList(selectId) {
  const runs = await getJSON("/api/replays");
  const sel = $("run-select");
  sel.innerHTML = "";
  if (!runs.length) { sel.append(el("option", "", "no runs in logs/cap yet")); return; }
  for (const r of runs) {
    const d = new Date(r.ts * 1000);
    const when = `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
    const llm = (r.llm || "?").replace("openrouter:", "");
    const res = r.sorted != null ? `${r.sorted} sorted` : (r.finished ? "done" : "no result");
    const o = el("option", "", `${when}  ${llm}  ${r.environment || "?"}  |  ${res}, ${r.turns} turns, ${fmt(r.duration_s)}${r.cost_usd != null ? `, $${r.cost_usd.toFixed(4)}` : ""}${r.has_frames ? "  [video]" : ""}`);
    o.value = r.run_id;
    sel.append(o);
  }
  const want = selectId || new URLSearchParams(location.hash.slice(1)).get("run");
  if (want && runs.some((r) => r.run_id === want)) sel.value = want;
  await loadRun(sel.value);
}

async function loadRun(id) {
  pause();
  const run = await getJSON(`/api/replays/${encodeURIComponent(id)}`);
  const keepT = new URLSearchParams(location.hash.slice(1));
  history.replaceState(null, "", `#run=${encodeURIComponent(id)}${keepT.get("run") === id && keepT.get("t") ? "&t=" + keepT.get("t") : ""}`);
  S.run = run;
  // turn times: [start (model asked), program start (reply in), end]; old logs: from the previous turn's end
  let prev = 0;
  S.turns = run.turns.map((e) => {
    const end = Number(e.elapsed_s) || prev;
    const t0 = e.t_model != null ? e.t_model : prev;
    const tp = e.t_reply != null ? e.t_reply : (e.calls && e.calls.length && e.calls[0].t0 != null ? e.calls[0].t0 : t0 + 0.6 * (end - t0));
    prev = end;
    return { e, t0, tp, end };
  });
  // calls, with times (old logs: spread evenly over the program part of the turn)
  S.calls = [];
  for (const [ti, T] of S.turns.entries()) {
    const cs = T.e.calls || [];
    cs.forEach((c, k) => {
      const est = T.tp + ((T.end - T.tp) * k) / Math.max(1, cs.length);
      const t0 = c.t0 != null ? c.t0 : est;
      const t1 = c.t1 != null ? c.t1 : T.tp + ((T.end - T.tp) * (k + 1)) / Math.max(1, cs.length);
      S.calls.push({ c, t0, t1, turn: ti, k });
    });
  }
  const frameEnd = Math.max(0, ...Object.values(run.frames).map((v) => (v.length ? v[v.length - 1][1] : 0)));
  S.dur = Math.max(1, run.summary.duration_s || 0, frameEnd, S.turns.length ? S.turns[S.turns.length - 1].end : 0);
  $("seek").max = S.dur;
  S.frameN = {};
  buildLanes();
  buildTurns();
  buildSummary();
  for (const cam of CAMS) {
    const box = $(`cam-${cam}`);
    box.querySelector(".none")?.remove();
    box.querySelector("img").removeAttribute("src");
    if (!(run.frames[cam] || []).length) {
      box.append(el("div", "none", run.summary.has_frames ? `no ${cam} camera in this run` :
        "no camera recording for this run (runs from before the recorder, or a backend without cameras)"));
    }
  }
  S.curTurn = -1;
  const t0 = Number(new URLSearchParams(location.hash.slice(1)).get("t"));
  seek(Number.isFinite(t0) ? t0 : 0);
}

// ---------------------------------------------------------------- building
function buildLanes() {
  const lanes = $("lanes");
  lanes.innerHTML = "";
  const pct = (t) => `${(100 * t) / S.dur}%`;
  for (const T of S.turns) {
    const m = el("div", "seg model"); m.style.left = pct(T.t0); m.style.width = pct(Math.max(0, T.tp - T.t0)); lanes.append(m);
    const p = el("div", "seg prog" + (T.e.stderr ? " err" : "")); p.style.left = pct(T.tp); p.style.width = pct(Math.max(0, T.end - T.tp));
    p.title = `turn ${T.e.turn}`; lanes.append(p);
  }
  for (const C of S.calls) {
    if (C.c.tool !== "inference_vla") continue;
    const r = C.c.result || {};
    const k = el("div", "mark " + (r.refused ? "ref" : r.ok ? "ok" : "bad"));
    k.style.left = pct(C.t1); k.title = `${C.c.args && C.c.args.instruction}: ${r.refused ? "refused" : r.ok ? "ok" : "failed"}`;
    lanes.append(k);
  }
  const head = el("div", "head"); head.id = "head"; lanes.append(head);
}

function buildTurns() {
  const box = $("turns");
  box.innerHTML = "";
  S.turns.forEach((T, i) => {
    const b = el("button", T.e.stderr ? "err" : "", `${T.e.turn}${T.e.decision === "finish" ? " (finish)" : ""}`);
    b.type = "button"; b.title = `turn ${T.e.turn}: ${fmt(T.t0)} - ${fmt(T.end)}`;
    b.onclick = () => seek(T.t0 + 0.01);
    box.append(b);
  });
}

function buildSummary() {
  const s = S.run.summary, end = S.run.end;
  const rows = [["run", s.run_id], ["model", s.llm], ["environment", s.environment],
    ["result", end ? `${end.message} (${end.reason})` : "no end line (older log, or stopped)"],
    ["turns / duration", `${s.turns} / ${fmt(s.duration_s)}`], ["cost", s.cost_usd != null ? `US$ ${s.cost_usd.toFixed(4)}` : "-"]];
  const t = $("summary"); t.innerHTML = "";
  for (const [k, v] of rows) { const tr = el("tr"); tr.append(el("td", "note", k), el("td", "", v ?? "-")); t.append(tr); }
}

function showTurn(i) {
  S.curTurn = i;
  [...$("turns").children].forEach((b, k) => b.classList.toggle("cur", k === i));
  const code = $("code"), calls = $("calls"), out = $("out");
  code.innerHTML = ""; calls.innerHTML = "";
  if (i < 0) { $("reason").textContent = ""; out.textContent = ""; return; }
  const e = S.turns[i].e;
  $("reason").textContent = reasoning(e.reply) || "(no reasoning text)";
  for (const line of (e.code || (e.decision === "finish" ? "# FINISH: the model ended the run" : "# (no program)")).split("\n")) {
    const l = el("span", "l"); l.append(highlight(line)); code.append(l);
  }
  for (const C of S.calls.filter((x) => x.turn === i)) {
    const r = C.c.result, err = C.c.error || (r && (r.error || r.refused));
    const li = el("li");
    li.append(el("span", "t", fmt(C.t0)), `${C.c.tool}(${short(C.c.args, 70).replace(/^\{|\}$/g, "")}) → ${short(C.c.error ? "ERROR " + C.c.error : r, 220)}`);
    li.title = short(C.c.error || r, 2000);
    li.dataset.k = C.k; li.dataset.bad = err ? "1" : "";
    li.onclick = () => seek(C.t0 + 0.01);
    calls.append(li);
  }
  out.textContent = (e.stdout || "") + (e.stderr ? "\n" + e.stderr : "") || "(nothing printed)";
  out.classList.toggle("err", !!e.stderr);
}

// ------------------------------------------------------------------ render
function render() {
  const t = S.t;
  $("seek").value = t;
  $("rp-time").textContent = `${fmt(t)} / ${fmt(S.dur)}`;
  $("head").style.left = `${(100 * t) / S.dur}%`;
  // turn + phase
  let ti = lastAtOrBefore(S.turns, t, (T) => T.t0);
  if (ti !== S.curTurn) showTurn(ti);
  const T = ti >= 0 ? S.turns[ti] : null;
  $("phase").textContent = !T ? "start: folding the arm, first observation" :
    t < T.tp ? `turn ${T.e.turn}: the model is writing its program` :
    t <= T.end ? `turn ${T.e.turn}: program running` : `turn ${T.e.turn} done; waiting for the next reply`;
  // calls of this turn: past / running / future
  let cur = null;
  for (const li of $("calls").children) {
    const C = S.calls.find((x) => x.turn === ti && String(x.k) === li.dataset.k);
    if (!C) continue;
    li.classList.toggle("future", t < C.t0);
    li.classList.toggle("run", t >= C.t0 && t <= C.t1);
    li.classList.toggle("okc", t > C.t1 && !li.dataset.bad);
    li.classList.toggle("badc", t > C.t1 && !!li.dataset.bad);
    if (t >= C.t0) cur = { li, C };
  }
  if (cur && S.playing) cur.li.scrollIntoView({ block: "nearest" });
  for (const l of $("code").children) l.classList.remove("hit");
  if (cur) {   // heuristic: lines that call this tool by name (calls inside approach_and_* show the approach line)
    const names = [cur.C.c.tool, "approach_and_pick", "approach_and_place"];
    const lines = [...$("code").children];
    let hit = lines.filter((l) => l.textContent.includes(cur.C.c.tool + "("));
    if (!hit.length) hit = lines.filter((l) => names.slice(1).some((n) => l.textContent.includes(n + "(")));
    hit.forEach((l) => l.classList.add("hit"));
  }
  // cameras
  for (const cam of CAMS) {
    const fr = S.run.frames[cam] || [];
    const k = lastAtOrBefore(fr, t, (f) => f[1]);
    if (k < 0) continue;
    const n = fr[k][0];
    if (S.frameN[cam] !== n) {
      S.frameN[cam] = n;
      $(`cam-${cam}`).querySelector("img").src = `/api/replays/${encodeURIComponent(S.run.summary.run_id)}/frames/${cam}/${n}.jpg`;
      if (S.playing) for (let j = 1; j <= 4 && k + j < fr.length; j++) new Image().src = `/api/replays/${encodeURIComponent(S.run.summary.run_id)}/frames/${cam}/${fr[k + j][0]}.jpg`;
    }
  }
  drawDetections(t);
}

function drawDetections(t) {
  const canvas = $("cam-front").querySelector("canvas"), img = $("cam-front").querySelector("img");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const list = $("det-list"); list.innerHTML = "";
  // the last finished front detect_obs; stale once a motion started after it
  let k = -1;
  for (let i = 0; i < S.calls.length; i++) {
    const C = S.calls[i];
    if (C.t1 > t) break;
    if ((C.c.tool === "detect_obs" || C.c.tool === "detect_obs_vlm") && Array.isArray(C.c.result) &&
        ((C.c.args || {}).camera || "front") === "front") k = i;
  }
  if (k < 0) return;
  const D = S.calls[k];
  const stale = S.calls.some((C) => C.t0 > D.t1 && C.t0 <= t && MOTION.has(C.c.tool));
  // image area inside the box (object-fit: contain)
  const iw = img.naturalWidth || 4, ih = img.naturalHeight || 3;
  const sc = Math.min(w / iw, h / ih), ox = (w - iw * sc) / 2, oy = (h - ih * sc) / 2, W = iw * sc, H = ih * sc;
  ctx.globalAlpha = stale ? 0.35 : 1;
  ctx.font = "12px system-ui, sans-serif";
  for (const d of D.c.result) {
    if (!d.box) continue;
    const [u0, v0, u1, v1] = d.box;
    const col = d.kind === "container" ? "#22d3ee" : d.warning ? "#f59e0b" : "#a3e635";
    ctx.strokeStyle = col; ctx.lineWidth = 2;
    ctx.strokeRect(ox + u0 * W, oy + v0 * H, (u1 - u0) * W, (v1 - v0) * H);
    const txt = `${d.label} ${d.distance_m != null ? d.distance_m.toFixed(2) + " m" : ""} ${d.bearing_deg != null ? (d.bearing_deg >= 0 ? "+" : "") + d.bearing_deg.toFixed(0) + "°" : ""}`;
    const tw = ctx.measureText(txt).width + 6, ty = Math.max(oy + 14, oy + v0 * H - 2);
    ctx.fillStyle = "rgba(0,0,0,.65)"; ctx.fillRect(ox + u0 * W, ty - 13, tw, 15);
    ctx.fillStyle = col; ctx.fillText(txt, ox + u0 * W + 3, ty - 2);
  }
  ctx.globalAlpha = 1;
  const head = el("div", stale ? "stale" : "", `detect_obs at ${fmt(D.t1)}${stale ? " (robot moved since: boxes are stale)" : ""}: ` +
    (D.c.result.length ? "" : "nothing in view"));
  list.append(head);
  for (const d of D.c.result) {
    list.append(el("div", stale ? "stale" : "", `  ${d.kind === "container" ? "[C]" : "[I]"} ${d.label}  bearing ${d.bearing_deg != null ? d.bearing_deg.toFixed(1) : "?"}°  ` +
      `dist ${d.distance_m != null ? d.distance_m.toFixed(3) : "?"} m  conf ${d.conf != null ? d.conf.toFixed(2) : "?"}${d.warning ? "  ⚠ " + d.warning : ""}`));
  }
}

// ---------------------------------------------------------------- playback
function seek(t) { S.t = Math.min(S.dur, Math.max(0, t)); render(); }
function play() { if (S.t >= S.dur) S.t = 0; S.playing = true; S.last = performance.now(); $("play").textContent = "Pause"; requestAnimationFrame(tick); }
function pause() { S.playing = false; $("play").textContent = "Play"; }
function tick(now) {
  if (!S.playing) return;
  S.t += ((now - S.last) / 1000) * S.speed; S.last = now;
  if (S.t >= S.dur) { S.t = S.dur; render(); pause(); return; }
  render();
  requestAnimationFrame(tick);
}
function stepCall(dir) {
  const i = lastAtOrBefore(S.calls, S.t - 1e-6, (C) => C.t0);
  const j = Math.min(S.calls.length - 1, Math.max(0, dir > 0 ? i + 1 : i - (S.calls[i] && S.t - S.calls[i].t0 < 0.05 ? 1 : 0)));
  if (S.calls[j]) seek(S.calls[j].t0 + 0.01);
}
function stepTurn(dir) {
  const i = lastAtOrBefore(S.turns, S.t - 1e-6, (T) => T.t0);
  const j = Math.min(S.turns.length - 1, Math.max(0, i + dir));
  if (S.turns[j]) seek(S.turns[j].t0 + 0.01);
}

$("play").onclick = () => (S.playing ? pause() : play());
$("speed").onchange = (e) => { S.speed = Number(e.target.value); };
$("seek").oninput = (e) => seek(Number(e.target.value));
$("lanes").onclick = (e) => { const r = e.currentTarget.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * S.dur); };
$("run-select").onchange = (e) => loadRun(e.target.value).catch(showError);
$("reload").onclick = () => loadList($("run-select").value).catch(showError);
document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) && e.key !== " ") return;
  if (e.key === " ") { e.preventDefault(); S.playing ? pause() : play(); }
  else if (e.key === "ArrowRight") seek(S.t + 2);
  else if (e.key === "ArrowLeft") seek(S.t - 2);
  else if (e.key === "]") stepTurn(1);
  else if (e.key === "[") stepTurn(-1);
  else if (e.key === ".") stepCall(1);
  else if (e.key === ",") stepCall(-1);
});
window.addEventListener("resize", () => render());
$("cam-front").querySelector("img").addEventListener("load", () => drawDetections(S.t));
function showError(err) { $("phase").textContent = String(err); console.error(err); }
loadList().catch(showError);
