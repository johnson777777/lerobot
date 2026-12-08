"""Live web dashboard for run_servo.py --dashboard PORT (http://localhost:PORT): both cameras live, the last look with
the detector's boxes, the mission's phase / stats / odometry map, Claude's verdicts and spend, VLA inference latency
and the event log. Read-only; a stdlib HTTP server in a daemon thread, bound to localhost."""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from ..skills.vla import GRIPPER
from .vision import annotate

QUIET = {"judge_log"}  # chatty kinds left out of the page's event list


def _jpeg(img_bgr: np.ndarray) -> bytes:
    import cv2  # noqa: PLC0415

    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


class Dashboard:
    def __init__(self, mission: Any, provider: Any = None, frames_bgr: bool = False) -> None:
        self.m, self.provider, self.bgr = mission, provider, frames_bgr
        self._look: tuple[int, bytes] | None = None  # (id of the look, its annotated jpeg)
        self.server: ThreadingHTTPServer | None = None

    # ------------------------------------------------------------------ data
    def state(self) -> dict[str, Any]:
        m, now = self.m, time.time()
        events = list(m.log.recent)
        phase = next((e["what"] for e in reversed(events) if e["kind"] == "phase"), "-")
        judge = next((e for e in reversed(events) if e["kind"] == "judge"), None)
        p = m.port.latest().odom
        lat, starved = [], None
        run = getattr(self.provider, "current", None)
        if run is not None and not getattr(run, "mock", True):
            lat, starved = list(run.latencies), run.starved
        mp = m.eyes.map
        return {
            "now": now,
            "elapsed_s": round(m.clock() - m.t0, 1) if hasattr(m, "t0") else None,
            "phase": phase,
            "stats": m.stats,
            "pose": [round(p.x, 3), round(p.y, 3), round(math.degrees(p.yaw), 1)],
            "gripper": round(float(m.port.arm_state().get(GRIPPER, 0.0)), 1),
            "judge_usd": round(float(m.judge.spent), 4) if m.judge is not None else None,
            "judge": judge,
            "vla": {"latency_ms": round(1000 * float(np.median(lat))) if lat else None, "starved": starved},
            "map": {"items": [{"label": s.label, "category": s.category, "xy": [round(c, 3) for c in s.xy],
                               "done": s.done, "failures": s.failures, "pinned": getattr(s, "pinned", False)}
                              for s in mp.items],
                    "boxes": [{"label": b.label, "xy": [round(c, 3) for c in b.xy]} for b in mp.boxes.values()],
                    "max_m": m.cfg.map_max_m},
            "events": [e for e in events if e["kind"] not in QUIET][-60:][::-1],
        }

    def live(self, cam: str) -> bytes | None:
        img = self.m.port.state.last_obs.get(cam)
        if img is None:
            return None
        img = np.asarray(img)
        return _jpeg(img if self.bgr else np.ascontiguousarray(img[..., ::-1]))

    def look(self) -> bytes | None:
        look = self.m.log.look
        if look is None:
            return None
        if self._look is None or self._look[0] != id(look):  # annotate once per look
            self._look = (id(look), _jpeg(annotate(look.images, look.dets, "last look", self.m.cfg)))
        return self._look[1]

    # ------------------------------------------------------------------ server
    def start(self, port: int) -> int:
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                try:
                    if path == "/":
                        body, ctype = PAGE.encode(), "text/html; charset=utf-8"
                    elif path == "/state.json":
                        body, ctype = json.dumps(dash.state(), default=str).encode(), "application/json"
                    elif path in ("/live/front.jpg", "/live/wrist.jpg"):
                        body, ctype = dash.live(path[6:-4]), "image/jpeg"
                    elif path == "/look.jpg":
                        body, ctype = dash.look(), "image/jpeg"
                    else:
                        body, ctype = None, ""
                except Exception as e:  # noqa: BLE001  never take the mission down; show the error instead
                    body, ctype = f"{type(e).__name__}: {e}".encode(), "text/plain"
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:  # quiet: the page polls several times a second
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True, name="dashboard").start()
        return self.server.server_address[1]

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeKiwi servo</title>
<style>
:root{color-scheme:dark;--bg:#111418;--panel:#1a1f25;--line:#2b323b;--text:#e6e8eb;--dim:#8b949e;--ok:#3fb950;
--bad:#f85149;--warn:#d29922;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:baseline;padding:10px 16px;border-bottom:1px solid var(--line)}
header b{font-size:18px}.kv{color:var(--dim)}.kv span{color:var(--text);font-variant-numeric:tabular-nums}
#phase{color:var(--acc);font-weight:600}#conn.bad{color:var(--bad)}
main{display:grid;grid-template-columns:1fr 1fr 340px;gap:12px;padding:12px 16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;min-width:0}
.panel h2{margin:0 0 8px;font-size:13px;font-weight:600;color:var(--dim);text-transform:uppercase;letter-spacing:.04em}
img{width:100%;max-height:28vh;object-fit:contain;display:block;border-radius:4px;background:#000}
#look{grid-column:1/3}#side{grid-column:3;grid-row:1/4;display:flex;flex-direction:column;gap:12px}
#stats{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-variant-numeric:tabular-nums}
#stats span:nth-child(odd){color:var(--dim)}
#events{list-style:none;margin:0;padding:0;max-height:52vh;overflow:auto;font:12px/1.35 ui-monospace,monospace}
#events li{padding:4px 0;border-bottom:1px solid var(--line);word-break:break-word;font:13px/1.4 system-ui,sans-serif}
#events .t{color:var(--dim);font:11px ui-monospace,monospace;margin-right:6px}
#events .k{font-weight:600}.k.phase{color:var(--acc)}.k.judge{color:#d2a8ff}.k.bad{color:var(--bad)}.k.good{color:var(--ok)}
#judge{font-size:13px}#judge .r{color:var(--dim)}
svg{width:100%;height:auto;background:#0d1014;border-radius:4px}
@media (max-width:1100px){main{grid-template-columns:1fr}#look,#side{grid-column:auto;grid-row:auto}}
</style></head><body>
<header><b>LeKiwi servo</b>
<span id="phase">-</span>
<span class="kv">elapsed <span id="elapsed">-</span></span>
<span class="kv">sorted <span id="sorted">-</span></span>
<span class="kv">gripper <span id="gripper">-</span></span>
<span class="kv">VLA <span id="vla">-</span></span>
<span class="kv">Claude <span id="usd">-</span></span>
<span class="kv" id="conn">live</span></header>
<main>
<section class="panel"><h2>Front (live)</h2><img id="front" alt="front camera"></section>
<section class="panel"><h2>Wrist (live)</h2><img id="wrist" alt="wrist camera"></section>
<section class="panel" id="look"><h2>Last look: detections</h2><img id="lookimg" alt="last look with detections"></section>
<div id="side">
<section class="panel"><h2>Map (odometry, start = centre)</h2><svg id="map" viewBox="-130 -130 260 260"></svg></section>
<section class="panel"><h2>Stats</h2><div id="stats"></div></section>
<section class="panel"><h2>Claude</h2><div id="judge">-</div></section>
<section class="panel"><h2>Events</h2><ul id="events"></ul></section>
</div></main>
<script>
const $=id=>document.getElementById(id);
const COL={markers:"#ff4fd8",screws:"#ffb000",tools:"#3fb0ff"};
const BAD=new Set(["item_failed","abort","place_outside","item_error","dropped","box_not_found","grab_pushed"]);
const GOOD=new Set(["place_result","grab_result","place_wrist"]);
function reload(img,src){if(img.dataset.busy)return;img.dataset.busy=1;const n=new Image();
 n.onload=()=>{img.src=n.src;delete img.dataset.busy};n.onerror=()=>{delete img.dataset.busy};n.src=src+"?t="+Date.now()}
function esc(s){return String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"})[c])}
function brief(e){const o={...e};delete o.t;delete o.kind;return JSON.stringify(o)}
const CAT={markers:"marker",screws:"螺絲",tools:"工具"};const c=x=>CAT[x]||x;
const m=x=>x==null?"?":(+x).toFixed(2)+" m";const Q={after_grab:"夾到了嗎",after_place:"放進箱子了嗎",field_left:"場上還有東西嗎"};
function describe(e){switch(e.kind){
 case "phase":return "▶ "+e.what;
 case "target":return `選定目標：${e.label}（${c(e.category)}），地圖位置 (${e.xy})，已失敗 ${e.failures} 次`;
 case "track":return `前鏡頭追蹤 ${c(e.what)}：${{done:"wrist 已看到",near:"已靠近",lost:"追丟"}[e.status]||e.status}`;
 case "approach":return e.status==="handoff"?"接近完成，交給 wrist 鏡頭":`接近失敗（${e.status}）`+(e.range_m?`，離目標 ${m(e.range_m)}`:"");
 case "grab_servo":return `wrist 對位到夾取位置：${{at_goal:"到位",not_found:"找不到物體",max_iters:"次數用完"}[e.status]||e.status}，${(e.rounds||[]).length} 輪`;
 case "regrab":case "reposition":return `重新定位被撞走的物體：${e.status}`;
 case "grab_result":return `夾取${e.ok?"成功":"失敗"}：夾爪 ${e.gripper}`+(e.error?`，${e.error}`:"");
 case "judge":return e.error?`Claude（${Q[e.ask]||e.ask}）沒回答：${e.error}`:`Claude（${Q[e.ask]||e.ask}，${e.s} s）：${e.holding||e.result||e.object} — ${e.reason}`;
 case "judge_overrides":return `最後判定 ${e.judge_ok?"有夾到":"沒夾到"}（Claude 說 ${e.judge_said??"?"}，夾爪 ${e.gripper}，本地規則 ${e.local_ok?"有":"沒有"}）`;
 case "grab_pushed":return `物體被撞走（在 ${e.at||"畫面中"}），夾爪 ${e.gripper??"?"}，重新定位再夾`;
 case "item_failed":return `${c(e.category)} 失敗：${e.why}（第 ${e.failures} 次）`+(e.skipped?"，跳過這個物體":"");
 case "box_servo":return `前鏡頭對位到箱子（第 ${e.attempt} 次）：${e.status}`;
 case "place_wrist":return `wrist ${e.status==="seen"?"看到":"沒看到"} ${e.box}，往前挪了 ${e.creeps} 次`;
 case "place_result":return `放置 VLA 完成（${e.vla&&e.vla.attempts} 次嘗試）`;
 case "place_vla_failed":return "放置 VLA 失敗："+e.error;
 case "place_outside":return `${c(e.category)} 掉在 ${e.box} 外面，加回地圖再夾`;
 case "centre":return `回到場地中心（離中心 ${m(e.from_m)}）`;case "centre_failed":return "回中心失敗："+e.error;
 case "sweep":return e.found ? `邊轉邊找：看到東西，停下來確認（拍了 ${e.views} 張）` : `邊轉邊找：轉完一圈沒看到東西`;
 case "empty_sweep":return `掃描一圈沒找到東西（連續 ${e.count} 次）`;
 case "field_check":return `Claude 看到場上還有 ${e.object}，開 ${m(e.drive_m)} 過去再掃一次`;
 case "retarget":return `wrist 看到的是 ${c(e.now)}，不是 ${c(e.was)}，改夾這個`;
 case "own_part":return `${e.cam} 鏡頭的 ${e.label} 跟著車子動：是機器人自己，之後忽略`;
 case "dropped":return `東西在路上掉了（夾爪 ${e.gripper}）`;case "box_not_found":return `找不到 ${e.box}，這類物體先不處理`;
 case "item_error":return "動作錯誤："+e.error;case "abort":return "任務中止："+e.error;
 case "mission_end":return `任務結束（${e.end}）：放進箱子 ${e.sorted}，夾 ${e.grab_ok}/${e.grab_attempts}，${e.elapsed_s} s`;
 default:return e.kind+" "+brief(e)}}
function drawMap(s){const sc=100/s.map.max_m,P=xy=>[-xy[1]*sc,-xy[0]*sc];let h="";
 h+=`<circle r="${100}" fill="none" stroke="#2b323b" stroke-dasharray="4 4"/>`;
 h+=`<path d="M-6 0H6M0 -6V6" stroke="#8b949e"/>`;
 for(const b of s.map.boxes){const[x,y]=P(b.xy);h+=`<rect x="${x-7}" y="${y-7}" width="14" height="14" fill="none" stroke="#e6e8eb"><title>${esc(b.label)}</title></rect>`}
 for(const it of s.map.items){const[x,y]=P(it.xy),c=COL[it.category]||"#ccc";
  h+=`<circle cx="${x}" cy="${y}" r="5" fill="${it.done?"none":c}" stroke="${c}" stroke-width="2" ${it.pinned?'stroke-dasharray="2 2"':""}><title>${esc(it.label)} fails ${it.failures}${it.done?" (done)":""}</title></circle>`}
 const[rx,ry]=P(s.pose),a=s.pose[2]*Math.PI/180,f=[-Math.sin(a),-Math.cos(a)],l=[-Math.cos(a),Math.sin(a)];
 const pt=(d,w)=>`${rx+f[0]*d+l[0]*w},${ry+f[1]*d+l[1]*w}`;
 h+=`<polygon points="${pt(12,0)} ${pt(-7,7)} ${pt(-7,-7)}" fill="#3fb950"/>`;$("map").innerHTML=h}
async function poll(){try{const s=await (await fetch("/state.json",{cache:"no-store"})).json();
 $("conn").textContent="live";$("conn").className="kv";
 $("phase").textContent=s.phase;$("elapsed").textContent=s.elapsed_s==null?"-":s.elapsed_s+" s";
 $("sorted").textContent=s.stats.sorted;$("gripper").textContent=s.gripper;
 $("vla").textContent=s.vla.latency_ms==null?"idle":`${s.vla.latency_ms} ms, starved ${s.vla.starved}`;
 $("usd").textContent=s.judge_usd==null?"off":"$"+s.judge_usd.toFixed(4);
 $("stats").innerHTML=Object.entries(s.stats).map(([k,v])=>`<span>${esc(k)}</span><span>${esc(v)}</span>`).join("");
 const j=s.judge;$("judge").innerHTML=j?`<b>${esc(j.ask||"")}</b> ${esc(j.result||j.holding||j.object||j.error||"")} <span class="r">(${j.s} s)</span><br><span class="r">${esc(j.reason||"")}</span>`:"-";
 $("events").innerHTML=s.events.map(e=>{const c=e.kind==="phase"?"phase":e.kind==="judge"?"judge":BAD.has(e.kind)||e.ok===false?"bad":GOOD.has(e.kind)?"good":"";
  return `<li title="${esc(e.kind+" "+brief(e))}"><span class="t">${new Date(e.t*1000).toLocaleTimeString()}</span><span class="k ${c}">${esc(describe(e))}</span></li>`}).join("");
 drawMap(s)}catch(err){$("conn").textContent="disconnected";$("conn").className="kv bad"}}
setInterval(()=>{reload($("front"),"/live/front.jpg");reload($("wrist"),"/live/wrist.jpg")},150);
setInterval(()=>reload($("lookimg"),"/look.jpg"),500);setInterval(poll,500);poll();
</script></body></html>"""
