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
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeKiwi servo</title>
<style>
:root{color-scheme:dark;--bg:#0b0e12;--panel:#141a21;--panel2:#1a2129;--line:#252e38;--text:#e8ecf1;--dim:#8a96a3;
--ok:#3fb950;--bad:#f85149;--warn:#e3b341;--acc:#58a6ff;--vla:#c297ff;--scale:1;--side:400px;--gap:10px}
html{font-size:calc(14px*var(--scale))}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--text);
 font:1rem/1.4 system-ui,"Noto Sans CJK TC","Noto Sans TC",sans-serif;overflow:hidden}
body.stacked{height:auto;overflow:auto}
button,select,input{font:inherit;color:inherit}
/* header */
header{display:flex;align-items:center;gap:.6rem;padding:.5rem .8rem;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
.brand{font-weight:700;font-size:1.15rem;letter-spacing:.02em;white-space:nowrap}
.brand small{color:var(--dim);font-weight:500;font-size:.75rem;margin-left:.3rem}
#phase{font-weight:650;font-size:1.15rem;padding:.25rem .75rem;border-radius:999px;background:#1d2a3a;color:var(--acc);
 max-width:34vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#phase.vla{background:#2a1f3d;color:var(--vla)}#phase.bad{background:#3a1d1d;color:var(--bad)}#phase.end{background:#1d3324;color:var(--ok)}
.kpis{display:flex;gap:.4rem;flex-wrap:wrap;flex:1}
.kpi{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:.15rem .6rem;min-width:4.6rem}
.kpi .l{display:block;font-size:.68rem;color:var(--dim);text-transform:uppercase;letter-spacing:.05em}
.kpi .v{font-size:1.05rem;font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{height:3px;background:var(--line);border-radius:2px;margin-top:2px}.bar i{display:block;height:100%;background:var(--acc);border-radius:2px}
#conn{display:flex;align-items:center;gap:.35rem;color:var(--dim);font-size:.85rem;white-space:nowrap}
#conn::before{content:"";width:.6rem;height:.6rem;border-radius:50%;background:var(--ok);box-shadow:0 0 6px var(--ok)}
#conn.bad::before{background:var(--bad);box-shadow:0 0 6px var(--bad)}#conn.bad{color:var(--bad)}
.btn{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:.25rem .6rem;cursor:pointer}
.btn:hover{border-color:var(--acc)}
/* main layout */
main{flex:1;min-height:0;display:grid;grid-template-columns:1fr var(--side);gap:var(--gap);padding:var(--gap)}
main.noside{grid-template-columns:1fr}
#stage{display:flex;flex-direction:column;gap:var(--gap);min-width:0;min-height:0}
.row{display:flex;gap:var(--gap);min-height:0}
.row>.panel{flex:1;min-width:0}
#side{display:flex;flex-direction:column;gap:var(--gap);min-height:0;min-width:0}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:.5rem;display:flex;flex-direction:column;min-height:0;min-width:0}
.panel h2{margin:0 0 .4rem;font-size:.72rem;font-weight:650;color:var(--dim);text-transform:uppercase;letter-spacing:.07em;
 display:flex;justify-content:space-between;gap:.5rem}
.panel h2 em{font-style:normal;text-transform:none;letter-spacing:0;color:var(--dim)}
.media{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;background:#000;border-radius:6px;overflow:hidden}
.media img{width:100%;height:100%;object-fit:contain;display:block}
.hidden{display:none!important}
body.stacked main{grid-template-columns:1fr}body.stacked .row{height:45vh}body.stacked #side>.panel{min-height:30vh}
/* map */
#mapp{flex:0 0 auto}#mapp .media{background:#080b0e;aspect-ratio:1/1;flex:none}
#map{width:100%;height:100%}
.legend{display:flex;gap:.7rem;flex-wrap:wrap;font-size:.75rem;color:var(--dim);margin-top:.35rem}
.legend i{display:inline-block;width:.6rem;height:.6rem;border-radius:50%;margin-right:.25rem;vertical-align:middle}
/* claude */
#judge .verdict{font-size:1.15rem;font-weight:650}#judge .q{color:var(--dim);font-size:.8rem}
#judge .reason{color:#c9d1d9;font-size:.9rem;margin-top:.2rem}#judge.good .verdict{color:var(--ok)}#judge.bad .verdict{color:var(--bad)}
/* stats */
#stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(5.5rem,1fr));gap:.35rem}
#stats div{background:var(--panel2);border-radius:6px;padding:.2rem .45rem}
#stats span{display:block;font-size:.65rem;color:var(--dim);text-transform:uppercase;letter-spacing:.04em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#stats b{font-size:1.05rem;font-variant-numeric:tabular-nums}
/* events */
#evp{flex:1}
#events{list-style:none;margin:0;padding:0;overflow:auto;flex:1;min-height:0}
#events li{padding:.3rem .45rem;border-left:3px solid transparent;border-bottom:1px solid var(--line);font-size:.9rem;word-break:break-word}
#events .t{color:var(--dim);font:.72rem ui-monospace,monospace;margin-right:.4rem}
#events li.phase{border-left-color:var(--acc)}#events li.phase .k{color:var(--acc);font-weight:600}
#events li.judge{border-left-color:var(--vla)}#events li.judge .k{color:var(--vla)}
#events li.bad{border-left-color:var(--bad);background:#22151633}#events li.bad .k{color:#ff8a84}
#events li.good{border-left-color:var(--ok)}#events li.good .k{color:#7ee08a}
/* settings */
#settings{position:fixed;top:3.4rem;right:.8rem;z-index:10;width:21rem;max-height:calc(100vh - 4rem);overflow:auto;background:var(--panel);
 border:1px solid var(--line);border-radius:12px;padding:.8rem;box-shadow:0 12px 40px #000a}
#settings h3{margin:.1rem 0 .6rem;font-size:1rem}
#settings label{display:flex;justify-content:space-between;align-items:center;gap:.6rem;margin:.45rem 0;font-size:.9rem}
#settings input[type=range]{flex:1;max-width:10rem}
#settings .grid{display:grid;grid-template-columns:1fr 1fr;gap:.1rem .6rem}
#settings .grid label{justify-content:flex-start;margin:.2rem 0}
#settings .keys{color:var(--dim);font-size:.78rem;margin-top:.6rem}
#settings select{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:.15rem .3rem}
</style></head><body>
<header>
 <div class="brand">LeKiwi servo<small>v1.2</small></div>
 <div id="phase">-</div>
 <div class="kpis" id="kpis">
  <div class="kpi"><span class="l">elapsed</span><span class="v" id="elapsed">-</span></div>
  <div class="kpi"><span class="l">sorted</span><span class="v" id="sorted">-</span></div>
  <div class="kpi"><span class="l">grab</span><span class="v" id="grab">-</span></div>
  <div class="kpi"><span class="l">place</span><span class="v" id="place">-</span></div>
  <div class="kpi"><span class="l">gripper</span><span class="v" id="gripper">-</span><div class="bar"><i id="gbar" style="width:0"></i></div></div>
  <div class="kpi"><span class="l">VLA</span><span class="v" id="vla">-</span></div>
  <div class="kpi"><span class="l">Claude</span><span class="v" id="usd">-</span></div>
 </div>
 <div id="conn">live</div>
 <button class="btn" id="fsbtn" title="Fullscreen (F)">⛶</button>
 <button class="btn" id="setbtn" title="Layout settings (S)">⚙</button>
</header>
<main id="main">
 <div id="stage"></div>
 <div id="side">
  <section class="panel" id="mapp" data-p="map"><h2>Map <em>odometry, start = centre</em></h2>
   <div class="media"><svg id="map" viewBox="-130 -130 260 260"></svg></div>
   <div class="legend"><span><i style="background:#ff4fd8"></i>markers</span><span><i style="background:#ffb000"></i>screws</span>
    <span><i style="background:#3fb0ff"></i>tools</span><span><i style="background:#3fb950"></i>robot</span><span>□ box</span><span>○ done</span></div></section>
  <section class="panel" id="judgep" data-p="claude"><h2>Claude</h2><div id="judge">-</div></section>
  <section class="panel" id="statsp" data-p="stats"><h2>Stats</h2><div id="stats"></div></section>
  <section class="panel" id="evp" data-p="events"><h2>Events</h2><ul id="events"></ul></section>
 </div>
</main>
<div id="pool" class="hidden">
 <section class="panel" id="frontp" data-p="front"><h2>Front <em>live</em></h2><div class="media"><img id="front" alt="front camera"></div></section>
 <section class="panel" id="wristp" data-p="wrist"><h2>Wrist <em>live</em></h2><div class="media"><img id="wrist" alt="wrist camera"></div></section>
 <section class="panel" id="lookp" data-p="look"><h2>Last look <em>detections</em></h2><div class="media"><img id="lookimg" alt="last look with detections"></div></section>
</div>
<div id="settings" class="hidden">
 <h3>Layout</h3>
 <label>Preset <select id="s_layout">
  <option value="balanced">Balanced: cameras top, look below</option>
  <option value="front">Front camera big</option>
  <option value="look">Last look big</option>
  <option value="cams">Cameras only, side by side</option>
  <option value="stacked">Stacked (scroll, small screens)</option></select></label>
 <label>Text size <input type="range" id="s_scale" min="0.7" max="2.2" step="0.05"><span id="v_scale"></span></label>
 <label>Sidebar width <input type="range" id="s_side" min="220" max="900" step="10"><span id="v_side"></span></label>
 <label>Top row height <input type="range" id="s_split" min="25" max="80" step="1"><span id="v_split"></span></label>
 <label>Map size <input type="range" id="s_mapH" min="15" max="70" step="1"><span id="v_mapH"></span></label>
 <label>Spacing <input type="range" id="s_gap" min="2" max="24" step="1"><span id="v_gap"></span></label>
 <h3>Panels</h3>
 <div class="grid" id="s_panels"></div>
 <div style="display:flex;gap:.5rem;margin-top:.7rem"><button class="btn" id="s_reset">Reset</button><button class="btn" id="s_close">Close</button></div>
 <div class="keys">Keys: S settings · F fullscreen · + / − text size · 1–5 presets · H hide header numbers. Saved in this browser.</div>
</div>
<script>
const $=id=>document.getElementById(id);
/* ---------- layout settings ---------- */
const PANELS={front:"Front camera",wrist:"Wrist camera",look:"Last look",map:"Map",claude:"Claude",stats:"Stats",events:"Events",kpis:"Header numbers"};
const DEF={layout:"balanced",scale:1.1,side:420,split:58,gap:10,mapH:34,show:Object.fromEntries(Object.keys(PANELS).map(k=>[k,true]))};
let S;try{S=Object.assign({},DEF,JSON.parse(localStorage.getItem("servoDash")||"{}"));S.show=Object.assign({},DEF.show,S.show||{})}catch(e){S=structuredClone(DEF)}
const save=()=>localStorage.setItem("servoDash",JSON.stringify(S));
const LAYOUTS={balanced:[["front","wrist"],["look"]],front:[["front"],["wrist","look"]],look:[["look"],["front","wrist"]],
 cams:[["front","wrist"]],stacked:[["front"],["wrist"],["look"]]};
function apply(){
 const r=document.documentElement.style;r.setProperty("--scale",S.scale);r.setProperty("--side",S.side+"px");r.setProperty("--gap",S.gap+"px");
 document.body.classList.toggle("stacked",S.layout==="stacked");
 const stage=$("stage"),pool=$("pool");
 for(const p of ["frontp","wristp","lookp"])pool.appendChild($(p));
 stage.innerHTML="";
 const rows=LAYOUTS[S.layout].map(r=>r.filter(k=>S.show[k])).filter(r=>r.length);
 rows.forEach((r,i)=>{const d=document.createElement("div");d.className="row";
  d.style.flex=rows.length===1?"1":(i===0?S.split:(100-S.split)/(rows.length-1))+" 1 0";
  for(const k of r)d.appendChild($(k+"p"));stage.appendChild(d)});
 stage.classList.toggle("hidden",!rows.length);
 for(const k of ["map","claude","stats","events"])document.querySelector(`[data-p="${k}"]`).classList.toggle("hidden",!S.show[k]);
 const side=["map","claude","stats","events"].some(k=>S.show[k]);
 $("side").classList.toggle("hidden",!side);$("main").classList.toggle("noside",!side);
 if(!rows.length&&side)$("main").style.gridTemplateColumns="1fr";else $("main").style.gridTemplateColumns="";
 $("kpis").classList.toggle("hidden",!S.show.kpis);
 $("s_layout").value=S.layout;
 for(const[k,f]of[["scale",v=>Math.round(v*100)+"%"],["side",v=>v+" px"],["split",v=>v+"%"],["gap",v=>v+" px"],["mapH",v=>v+"%"]]){$("s_"+k).value=S[k];$("v_"+k).textContent=f(S[k])}
 for(const k in PANELS)$("c_"+k).checked=S.show[k];
 fitMap()}
function fitMap(){/* keep the map square but never taller than ~45% of the sidebar */
 const m=document.querySelector("#mapp .media");if(!m)return;const h=$("side").clientHeight;m.style.maxHeight=Math.max(120,h*S.mapH/100)+"px";
 m.style.maxWidth=m.style.maxHeight;m.style.margin="0 auto";m.style.width="100%"}
$("s_panels").innerHTML=Object.entries(PANELS).map(([k,n])=>`<label><input type="checkbox" id="c_${k}"> ${n}</label>`).join("");
for(const k in PANELS)$("c_"+k).onchange=e=>{S.show[k]=e.target.checked;save();apply()};
$("s_layout").onchange=e=>{S.layout=e.target.value;save();apply()};
for(const k of ["scale","side","split","gap","mapH"])$("s_"+k).oninput=e=>{S[k]=+e.target.value;save();apply()};
$("s_reset").onclick=()=>{S=structuredClone(DEF);save();apply()};
const toggleSet=()=>$("settings").classList.toggle("hidden");
$("setbtn").onclick=toggleSet;$("s_close").onclick=toggleSet;
const fs=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
$("fsbtn").onclick=fs;
addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT")return;const k=e.key;
 if(k==="s"||k==="S")toggleSet();else if(k==="f"||k==="F")fs();else if(k==="h"||k==="H"){S.show.kpis=!S.show.kpis;save();apply()}
 else if(k==="+"||k==="="){S.scale=Math.min(2.2,+(S.scale+.05).toFixed(2));save();apply()}
 else if(k==="-"||k==="_"){S.scale=Math.max(.7,+(S.scale-.05).toFixed(2));save();apply()}
 else if(k==="Escape")$("settings").classList.add("hidden");
 else{const L=Object.keys(LAYOUTS)[+k-1];if(L){S.layout=L;save();apply()}}});
addEventListener("resize",fitMap);
apply();
/* ---------- data ---------- */
const COL={markers:"#ff4fd8",screws:"#ffb000",tools:"#3fb0ff"};
const BAD=new Set(["item_failed","abort","place_outside","item_error","dropped","box_not_found","grab_pushed","place_vla_failed","centre_failed"]);
const GOOD=new Set(["place_result","grab_result","place_wrist"]);
function reload(img,src){if(img.dataset.busy||img.offsetParent===null)return;img.dataset.busy=1;const n=new Image();
 n.onload=()=>{img.src=n.src;delete img.dataset.busy};n.onerror=()=>{delete img.dataset.busy};n.src=src+"?t="+Date.now()}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"})[c])}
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
 for(const r of [25,50,75])h+=`<circle r="${r}" fill="none" stroke="#1a2129"/>`;
 h+=`<circle r="100" fill="none" stroke="#33404d" stroke-dasharray="4 4"/>`;
 h+=`<path d="M-120 0H120M0 -120V120" stroke="#161d24"/><path d="M-6 0H6M0 -6V6" stroke="#8a96a3"/>`;
 for(const b of s.map.boxes){const[x,y]=P(b.xy);h+=`<rect x="${x-8}" y="${y-8}" width="16" height="16" rx="2" fill="#ffffff10" stroke="#e8ecf1"><title>${esc(b.label)}</title></rect>`+
  `<text x="${x}" y="${y+18}" fill="#8a96a3" font-size="8" text-anchor="middle">${esc(b.label)}</text>`}
 for(const it of s.map.items){const[x,y]=P(it.xy),c=COL[it.category]||"#ccc";
  h+=`<circle cx="${x}" cy="${y}" r="5.5" fill="${it.done?"none":c}" stroke="${c}" stroke-width="2" ${it.pinned?'stroke-dasharray="2 2"':""}><title>${esc(it.label)} fails ${it.failures}${it.done?" (done)":""}</title></circle>`;
  if(it.failures&&!it.done)h+=`<text x="${x+7}" y="${y-5}" fill="#f85149" font-size="8">×${it.failures}</text>`}
 const[rx,ry]=P(s.pose),a=s.pose[2]*Math.PI/180,f=[-Math.sin(a),-Math.cos(a)],l=[-Math.cos(a),Math.sin(a)];
 const pt=(d,w)=>`${rx+f[0]*d+l[0]*w},${ry+f[1]*d+l[1]*w}`;
 h+=`<polygon points="${pt(13,0)} ${pt(-8,8)} ${pt(-8,-8)}" fill="#3fb950" stroke="#0b0e12"/>`;$("map").innerHTML=h}
const mmss=s=>s==null?"-":`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,"0")}`;
async function poll(){try{const s=await (await fetch("/state.json",{cache:"no-store"})).json();const st=s.stats||{};
 $("conn").textContent="live";$("conn").className="";
 const ph=$("phase");ph.textContent=s.phase;ph.title=s.phase;
 const last=s.events[0]||{};ph.className=/VLA/.test(s.phase)?"vla":last.kind==="abort"?"bad":last.kind==="mission_end"?"end":"";
 $("elapsed").textContent=mmss(s.elapsed_s);$("sorted").textContent=st.sorted??"-";
 $("grab").textContent=st.grab_attempts!=null?`${st.grab_ok}/${st.grab_attempts}`:"-";
 $("place").textContent=st.place_attempts!=null?`${st.place_ok}/${st.place_attempts}`:"-";
 $("gripper").textContent=s.gripper;$("gbar").style.width=Math.max(0,Math.min(100,s.gripper))+"%";
 $("vla").textContent=s.vla.latency_ms==null?"idle":`${s.vla.latency_ms} ms`;$("vla").title=s.vla.starved==null?"":`starved ticks ${s.vla.starved}`;
 $("usd").textContent=s.judge_usd==null?"off":"$"+s.judge_usd.toFixed(4);
 $("stats").innerHTML=Object.entries(st).map(([k,v])=>`<div><span title="${esc(k)}">${esc(k.replace(/_/g," "))}</span><b>${esc(v)}</b></div>`).join("");
 const j=s.judge,J=$("judge");
 if(j){const ans=j.error||j.result||j.holding||j.object||"";const good=!j.error&&(j.result==="in_box"||(j.holding&&j.holding!=="none"));
  J.className=j.error?"bad":good?"good":"";
  J.innerHTML=`<div class="q">${esc(Q[j.ask]||j.ask||"")} · ${j.s??"?"} s · ${new Date(j.t*1000).toLocaleTimeString()}</div><div class="verdict">${esc(ans)}</div><div class="reason">${esc(j.reason||"")}</div>`}
 else{J.className="";J.textContent="-"}
 $("events").innerHTML=s.events.map(e=>{const c=e.kind==="phase"?"phase":e.kind==="judge"?(e.error?"bad":"judge"):BAD.has(e.kind)||e.ok===false?"bad":GOOD.has(e.kind)?"good":"";
  return `<li class="${c}" title="${esc(e.kind+" "+brief(e))}"><span class="t">${new Date(e.t*1000).toLocaleTimeString()}</span><span class="k">${esc(describe(e))}</span></li>`}).join("");
 if(S.show.map)drawMap(s)}catch(err){$("conn").textContent="disconnected";$("conn").className="bad"}}
setInterval(()=>{reload($("front"),"/live/front.jpg");reload($("wrist"),"/live/wrist.jpg")},150);
setInterval(()=>reload($("lookimg"),"/look.jpg"),500);setInterval(poll,500);poll();
</script></body></html>"""
