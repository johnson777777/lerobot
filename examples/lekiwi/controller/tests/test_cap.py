"""Code-as-policy controller in the dummy environment with a scripted language model (no network,
no robot): the tools, the VLA guard, the sandbox limits, stop, and a full sorting run in the 2D
dummy world. Tests the controller's plumbing, not a model and not the robot."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from conftest import REPO, make_config, wait_until
from lekiwi_control.api.app import create_app
from lekiwi_control.cap.llm import ScriptedLlm, parse_reply
from lekiwi_control.cap.prompts import CapPrompts, task_fill
from lekiwi_control.cap.sandbox import Sandbox
from lekiwi_control.core.config import load_config
from lekiwi_control.navigation.slots import SlotTable
from lekiwi_control.perception.detections import CategoryMap

SLOTS = """
pick_standoff_m: 0.26
place_standoff_m: 0.35
standoff_by_category: {screws: 0.246, markers: 0.262, tools: 0.277}
seats:
  - {name: white_bin,   kind: home, home: white_bin, heading_deg: 0,   distance_m: 0.50}
  - {name: blue_marker, kind: item, category: markers, label: blue marker, heading_deg: 36, distance_m: 0.38}
  - {name: blue_box,    kind: home, home: blue_box,  heading_deg: 108, distance_m: 0.50}
  - {name: green_box,   kind: home, home: green_box, heading_deg: 252, distance_m: 0.50}
  - {name: screw_1,     kind: item, category: screws, label: screw, heading_deg: 288, distance_m: 0.38}
"""

_FAKE = yaml.safe_load((REPO / "configs" / "cap" / "fake_replies_example.yaml").read_text())["replies"]
HELPERS, ONE_STEP = _FAKE[0], _FAKE[1]   # helper definitions; one subtask per turn


def slots_file(tmp_path: Path) -> Path:
    p = tmp_path / "slots.yaml"
    p.write_text(SLOTS)
    return p


def cap_config(tmp_path: Path, **cap: object):
    return make_config(tmp_path, poc=False, controller="cap", paths={"slots": str(slots_file(tmp_path))},
                       cap={"log_dir": str(tmp_path / "cap"), "send_images": False, **cap})


@pytest.fixture
def capc(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(cap_config(tmp_path))) as c:
        yield c


def run(c: TestClient, replies: list, timeout: float = 30.0) -> dict:
    rt = c.app.state.runtime
    llm = ScriptedLlm(replies)
    rt.cap_llm_factory = lambda: llm
    r = c.post("/api/mission/start", json={"mission_id": "cap_sort"})
    assert r.status_code == 200, r.text
    wait_until(lambda: c.get("/api/status").json()["mission"]["state"] != "running", timeout)
    return c.get("/api/status").json()["mission"]


# ------------------------------------------------------------------ pieces
def test_parse_reply() -> None:
    assert parse_reply("CONTINUE\n```python\nx = 1\n```").code == "x = 1"
    assert parse_reply("thinking: I could FINISH later...\nCONTINUE\n```python\nprint(1)\n```").decision == "continue"
    assert parse_reply("All done.\nFINISH").decision == "finish"
    assert parse_reply("**FINISH**").decision == "finish"
    r = parse_reply("Let me look first.\n```python\nx=1\n```")      # keyword dropped: still run
    assert r.decision == "continue" and r.code == "x=1" and "missing" in r.problem
    r = parse_reply("draft:\n```python\nbad()\n```\nCONTINUE</think>CONTINUE\n```python\ngood()\n```")
    assert r.code == "good()"                                         # leaked reasoning ignored
    assert parse_reply("CONTINUE but no code").decision == "invalid"
    assert parse_reply("CONTINUE\n```python\nprint('FINISH')\n```").decision == "continue"


def test_sandbox_limits() -> None:
    sb = Sandbox({"tool": lambda: 42})
    assert sb.run("x = tool()\nprint(x)", "<t1>", 5) == ("42\n", "")
    assert sb.run("print(x + 1)", "<t2>", 5) == ("43\n", "")          # variables survive between programs
    out, err = sb.run("import os", "<t3>", 5)
    assert "not allowed" in err
    out, err = sb.run("open('/etc/passwd')", "<t4>", 5)
    assert "NameError" in err
    t0 = time.monotonic()
    out, err = sb.run("while True:\n    try:\n        pass\n    except Exception:\n        pass", "<t5>", 0.3)
    assert "ProgramAborted" in err and time.monotonic() - t0 < 3
    out, err = sb.run("def f():\n    return 1 / 0\nf()", "<t6>", 5)
    assert "ZeroDivisionError" in err and "<t6>, line 2" in err and "return 1 / 0" in err


def test_prompt_and_api_doc_filled(tmp_path: Path) -> None:
    cfg = cap_config(tmp_path)
    cats = CategoryMap.load(cfg.resolve(cfg.paths.categories))
    slots = SlotTable.load(slots_file(tmp_path), cats)
    fill = task_fill(slots, cats, cfg.cap, 600.0, cfg.circle.hfov_deg)
    text = CapPrompts(cfg.resolve(cfg.cap.prompts_dir), cfg.cap.task).system(fill)
    for s in ("Grab the screw", "Place the screw in the green box", "Grasp the marker", "Place the marker in the white bin"):
        assert f'"{s}"' in text
    assert "Pick up the tool" not in text           # no tools in this seat table: only the 4 sentences that apply
    assert "2 items" in text and "1 screws" in text and "screws 0.25 m" in text and "containers: 0.35 m" in text
    assert "def " not in text and "{" not in text.replace("{\"", "").replace("{}", "").split("# Tools")[0]
    for name in ("move_forward(distance_m: float)", "rotate(angle_deg: float)", "detect_obs(camera: str = 'front')",
                 "inference_vla(instruction: str)", "write_memory(key: str, value: object)"):
        assert name in text


def test_default_prompts_load_with_contest_seats() -> None:
    cfg = load_config(REPO / "configs" / "default.yaml", use_local=False)
    cats = CategoryMap.load(cfg.resolve(cfg.paths.categories))
    slots = SlotTable.load(cfg.resolve(cfg.paths.slots), cats)
    text = CapPrompts(cfg.resolve(cfg.cap.prompts_dir), cfg.cap.task).system(
        task_fill(slots, cats, cfg.cap, 600.0, cfg.circle.hfov_deg))
    assert text.count('"Pick up the tool"') == 2     # task text + API doc: all 6 sentences, twice each
    assert "7 items" in text


# ------------------------------------------------------------------- runs
def test_cap_needs_cap_controller(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, poc=False, controller="script", paths={"slots": str(slots_file(tmp_path))})
    with TestClient(create_app(cfg)) as c:
        assert c.post("/api/mission/start", json={"mission_id": "cap_sort"}).status_code == 409


def test_cap_sorts_every_item_in_dummy(capc: TestClient, tmp_path: Path) -> None:
    m = run(capc, [HELPERS] + [ONE_STEP] * 6)
    d = m["details"]
    assert m["state"] == "completed" and d["end_reason"] == "all_sorted", d
    assert d["sorted"] == 2 and d["refusals"] == 0 and d["turn"] == 5 and d["program_errors"] == 0
    cc = capc.app.state.runtime.cap_controller
    assert cc.transcript[0]["stdout"] == "helpers ready\n"
    assert [t["stdout"].strip() for t in cc.transcript[1:]] == [
        "pick markers True None", "place markers True None", "pick screws True None", "place screws True None"]
    assert cc.memory.data["notes"] == ["sorted one markers", "sorted one screws"]
    # every robot action went through the queue as a CaP step
    items = capc.get("/api/queue").json()["items"]
    assert items and all(i["source"] == "cap_controller" for i in items)
    assert {i["action_id"] for i in items} >= {"drive", "turn", "arm_pose", "pick", "place"}
    # the turn log: system prompt + one line per turn
    log = next((tmp_path / "cap").glob("cap_sort-*.jsonl")).read_text().splitlines()
    assert json.loads(log[0])["kind"] == "start" and "Grab the screw" in json.loads(log[0])["system"]
    assert len(log) == 1 + 5 + 1 and json.loads(log[-1])["kind"] == "end"
    assert json.loads(log[-1])["stats"]["end_reason"] == "all_sorted"
    assert all("t0" in c and "t1" in c for c in json.loads(log[2])["calls"])
    # the model saw the observation each turn: detections and time left
    second_user = cc.llm.calls[1][-1]["content"]
    assert "Turn 1: your last program ran." in second_user and "Time left:" in second_user
    # the replay API reads the same log
    runs = capc.get("/api/replays").json()
    assert runs[0]["run_id"] == m["details"]["run_id"] and runs[0]["sorted"] == 2 and runs[0]["finished"]
    rp = capc.get(f"/api/replays/{runs[0]['run_id']}").json()
    assert len(rp["turns"]) == 5 and rp["end"]["reason"] == "all_sorted" and rp["frames"] == {}
    assert capc.get("/api/replays/..%2F..%2Fetc").status_code == 404
    assert capc.get(f"/api/replays/{runs[0]['run_id']}/frames/front/0.jpg").status_code == 404
    assert capc.get("/replay.html").status_code == 200 and capc.get("/replay.js").status_code == 200


def test_frame_recorder(tmp_path: Path) -> None:
    import asyncio

    import numpy as np

    from lekiwi_control.cap.recorder import FrameRecorder
    from lekiwi_control.core.jpeg import default_jpeg_encoder

    frames = {"front": np.zeros((48, 64, 3), np.uint8), "wrist": np.full((48, 64, 3), 200, np.uint8)}
    clock = {"t": 0.0}

    async def go() -> FrameRecorder:
        rec = FrameRecorder(tmp_path / "run", ["front", "wrist", "overview"], 50.0, frames.get,
                            default_jpeg_encoder()[0], lambda: clock["t"])
        rec.start()
        await asyncio.sleep(0.1)
        frames["front"] = np.ones((48, 64, 3), np.uint8)   # a new front frame; wrist unchanged
        clock["t"] = 1.5
        await asyncio.sleep(0.1)
        rec.stop()
        return rec

    rec = asyncio.run(go())
    assert rec.count == {"front": 2, "wrist": 1}       # unchanged frames are not saved twice; no overview camera
    idx = [json.loads(ln) for ln in (tmp_path / "run" / "frames.jsonl").read_text().splitlines()]
    assert [(i["cam"], i["n"], i["t"]) for i in idx] == [("front", 0, 0.0), ("wrist", 0, 0.0), ("front", 1, 1.5)]
    assert (tmp_path / "run" / "frames" / "front" / "00001.jpg").read_bytes()[:2] == b"\xff\xd8"


APPROACH_STEP = '''One item: pick and place it.
CONTINUE
```python
p = read_memory()["progress"]
cat = [c for c, n in p["total"].items() if p["placed"][c] < n][0]
r = approach_and_pick(cat)
print("pick", cat, r["ok"], r["error"], r["refused"])
if r["ok"]:
    r = approach_and_place()
    print("place", r["ok"], r["error"], r["refused"])
```'''


def test_approach_tools_sort_every_item_in_dummy(capc: TestClient) -> None:
    m = run(capc, [APPROACH_STEP] * 4, timeout=60)
    d = m["details"]
    assert m["state"] == "completed" and d["end_reason"] == "all_sorted", d
    assert d["sorted"] == 2 and d["refusals"] == 0 and d["program_errors"] == 0 and d["turn"] == 2, d
    cc = capc.app.state.runtime.cap_controller
    assert [t["stdout"].split() for t in cc.transcript] == [
        ["pick", "markers", "True", "None", "None", "place", "True", "None", "None"],
        ["pick", "screws", "True", "None", "None", "place", "True", "None", "None"]]
    # nothing held: place refuses at once; unknown category: ToolError (catchable)
    out = run(capc, ['CONTINUE\n```python\nprint(approach_and_place()["refused"])\n'
                     'try:\n    approach_and_pick("socks")\nexcept ToolError as e:\n    print("E", e)\n```'])
    assert out["state"] in {"completed", "failed"}
    cc = capc.app.state.runtime.cap_controller
    assert cc.transcript[0]["stdout"].splitlines()[0] == "nothing is held"
    assert cc.transcript[0]["stdout"].splitlines()[1].startswith("E category must be one of")


def test_vla_guard_refuses(capc: TestClient) -> None:
    prog = '''CONTINUE
```python
print(inference_vla("grab the screw")["refused"])
print(inference_vla("Grab the screw")["refused"])
print(inference_vla("Place the screw in the green box")["refused"])
print(inference_vla("Pick up the tool")["refused"])
```'''
    m = run(capc, [prog, "FINISH"])
    assert m["details"]["end_reason"] == "model_finish" and m["details"]["refusals"] == 4
    out = capc.app.state.runtime.cap_controller.transcript[0]["stdout"].splitlines()
    assert "is not one of the sentences" in out[0]
    assert out[1].startswith("no recent sighting of a screws item") or "need bearing" in out[1]
    assert out[2] == "not holding anything"
    assert "is not one of the sentences" in out[3]   # no tools on this seat table
    assert not [i for i in capc.get("/api/queue").json()["items"] if i["action_id"] in ("pick", "place")]


def test_move_limits_and_bad_arguments(capc: TestClient) -> None:
    prog = '''CONTINUE
```python
print(move_forward(5.0)["error"])
print(move_forward(-1.0)["error"])
print(rotate(270)["error"])
r = move_forward(0.1)
print(r["ok"], r["moved_m"], r["pose"])
try:
    move_forward("far")
except Exception as e:
    print(type(e).__name__, e)
```'''
    run(capc, [prog, "FINISH"])
    out = capc.app.state.runtime.cap_controller.transcript[0]["stdout"].splitlines()
    assert out[0].startswith("refused") and out[1].startswith("refused") and out[2].startswith("refused")
    assert out[3] == "True 0.1 {'x': 0.1, 'y': 0.0, 'heading_deg': 0.0}"
    assert out[4].startswith("ToolError")


def test_program_error_and_time_limit_feed_the_next_turn(tmp_path: Path) -> None:
    with TestClient(create_app(cap_config(tmp_path, turn_timeout_s=0.3))) as c:
        m = run(c, ["CONTINUE\n```python\nundefined_name\n```", "CONTINUE\n```python\nwhile True:\n    pass\n```",
                    "no keyword here", "FINISH"])
        cc = c.app.state.runtime.cap_controller
        assert m["details"]["end_reason"] == "model_finish" and m["details"]["program_errors"] == 2
        assert "NameError" in cc.transcript[0]["stderr"]
        assert "ProgramAborted" in cc.transcript[1]["stderr"]
        assert cc.transcript[2]["decision"] == "invalid"
        assert "NameError" in cc.llm.calls[1][-1]["content"]                 # the model saw its error
        assert "could not be used" in cc.llm.calls[3][-1]["content"]        # and the format problem


def test_tool_call_limit(tmp_path: Path) -> None:
    with TestClient(create_app(cap_config(tmp_path, max_calls_per_turn=3))) as c:
        run(c, ["CONTINUE\n```python\nfor i in range(10):\n    get_pose()\n```", "FINISH"])
        t = c.app.state.runtime.cap_controller.transcript[0]
        assert "tool call limit (3 per program)" in t["stderr"] and len(t["calls"]) == 3


def test_stop_aborts_the_program(capc: TestClient) -> None:
    rt = capc.app.state.runtime
    rt.cap_llm_factory = lambda: ScriptedLlm(["CONTINUE\n```python\nfor i in range(25):\n    rotate(10)\n```"])
    assert capc.post("/api/mission/start", json={"mission_id": "cap_sort"}).status_code == 200
    wait_until(lambda: any(i["action_id"] == "turn" for i in capc.get("/api/queue").json()["items"]))
    capc.post("/api/mission/stop")
    wait_until(lambda: capc.get("/api/status").json()["mission"]["state"] == "stopped")
    sb = rt.cap_controller.sandbox
    wait_until(lambda: sb.abort_reason is not None)
    time.sleep(0.3)
    n = len([i for i in capc.get("/api/queue").json()["items"] if i["action_id"] == "turn"])
    time.sleep(0.3)
    assert len([i for i in capc.get("/api/queue").json()["items"] if i["action_id"] == "turn"]) == n < 25


def test_vision_tools_with_scripted_model(tmp_path: Path) -> None:
    """detect_obs_vlm / ask_vision: boxes through the camera geometry, call limit, no API (scripted model)."""
    import numpy as np

    from lekiwi_control.cap.vision import parse_boxes

    assert parse_boxes('ok: [{"label": "Screw", "box_2d": [500, 400, 600, 450], "confidence": 0.9},'
                       ' {"label": "dog", "box_2d": [1, 1, 2, 2]}]', ["screw"]) == [
        {"label": "screw", "conf": 0.9, "box": [0.4, 0.5, 0.45, 0.6]}]
    with TestClient(create_app(cap_config(tmp_path, vision={"max_calls_per_run": 2}))) as c:
        rt = c.app.state.runtime
        vis = ScriptedLlm(['[{"label": "white bin", "box_2d": [600, 450, 900, 550], "confidence": 0.8}]',
                           "The gripper is empty."])
        rt.cap_vision_factory = lambda: vis
        rt.cap_controller.frame_source = lambda cam: np.zeros((480, 640, 3), np.uint8)
        prog = '''CONTINUE
```python
d = detect_obs_vlm()
print(d[0]["label"], d[0]["kind"], d[0]["distance_m"] is not None, d[0]["bearing_deg"] is not None)
print(ask_vision("Is the gripper holding anything?", camera="wrist"))
try:
    ask_vision("again?")
except ToolError as e:
    print("limit:", e)
```'''
        run(c, [prog, "FINISH"])
        cc = rt.cap_controller
        out = cc.transcript[0]["stdout"].splitlines()
        assert out[0] == "white bin container True True", cc.transcript[0]
        assert out[1] == "The gripper is empty."
        assert out[2].startswith("limit: vision call limit reached (2 per run)")
        assert len(vis.calls) == 2 and cc.stats["vision_calls"] == 2


def test_detector_service_source_caches_until_motion(tmp_path: Path) -> None:
    """cap.detector.source = service: real HTTP client against a fake service; one call per robot pose,
    a new (settled) frame after motion, overlapping labels reduced to the best one, unknown labels dropped."""
    import http.server
    import threading

    import numpy as np

    calls: list[float] = []

    class Fake(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(time.monotonic())
            body = json.dumps({"model": "fake", "ms": 1.0, "dets": [
                {"label": "white bin", "conf": 0.9, "box": [0.45, 0.6, 0.55, 0.9]},
                {"label": "green box", "conf": 0.4, "box": [0.45, 0.6, 0.55, 0.9]},
                {"label": "dog", "conf": 0.9, "box": [0.1, 0.6, 0.2, 0.7]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = cap_config(tmp_path, detector={"source": "service", "url": f"http://127.0.0.1:{srv.server_port}",
                                             "settle_s": 0.2})
        with TestClient(create_app(cfg)) as c:
            cc = c.app.state.runtime.cap_controller
            cc.frame_timed = lambda cam: (np.zeros((480, 640, 3), np.uint8), cc.clock())
            prog = '''CONTINUE
```python
a = detect_obs()
b = detect_obs()
rotate(10)
d = detect_obs()
print([x["label"] for x in a], a[0]["distance_m"] is not None, a == b, len(d))
```'''
            run(c, [prog, "FINISH"])
            t = cc.transcript[0]
            assert t["stdout"].strip() == "['white bin'] True True 1", t
            # turn 1's observation detected once; the program's first call reused it, the second too (no
            # motion); after rotate() one more call
            assert len(calls) == 2, calls
    finally:
        srv.shutdown()


def test_detector_service_app() -> None:
    import io

    from PIL import Image

    sys_path = str(REPO / "scripts")
    import sys

    sys.path.insert(0, sys_path)
    try:
        from detector_service import create_app as service_app
    finally:
        sys.path.remove(sys_path)
    seen = []
    app = service_app(lambda img, conf: seen.append((img.size, conf)) or [
        {"label": "screw", "conf": 0.8, "box": [0.1, 0.2, 0.3, 0.4]}], "fake.pt", ["screw"])
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, "JPEG")
    with TestClient(app) as s:
        assert s.get("/health").json() == {"ok": True, "model": "fake.pt", "classes": ["screw"]}
        r = s.post("/detect?conf=0.4", content=buf.getvalue()).json()
        assert r["dets"][0]["label"] == "screw" and r["width"] == 640 and seen == [((640, 480), 0.4)]
        assert s.post("/detect", content=b"not a jpeg").status_code == 400


@pytest.mark.slow
def test_cap_in_paraflex_sorts_two_items(tmp_path: Path) -> None:
    """The scripted programs above in the teammate's MuJoCo scene (real time, a few minutes): real
    drive / turn skills on odometry, the oracle detector on the scene's ground truth, the mock VLA,
    every step checked by the ground-truth verifier. Simulation only; no model is involved."""
    import asyncio
    import math

    from lekiwi_control.backends.paraflex import paraflex_unavailable_reason
    from lekiwi_control.core.runtime import Runtime

    cfg = cap_config(tmp_path)
    reason = paraflex_unavailable_reason(cfg.paraflex, REPO)
    if reason is not None:
        pytest.skip(f"paraflex unavailable: {reason}")

    async def go() -> tuple[dict, list, float, float]:
        rt = Runtime(cfg)
        await rt.select_environment("paraflex")
        try:
            rt.cap_llm_factory = lambda: ScriptedLlm([HELPERS] + [ONE_STEP] * 8)
            rt.start_mission("cap_sort", competition=True)
            while rt.cap_controller.active:
                await asyncio.sleep(0.2)
            b = rt.paraflex_backend()
            dist = []
            for item, box in (("marker_blue", "mesh_pen_cup"), ("m5x40_screw_a", "green_box")):
                o, c = b.object_xyz(item), b.object_xyz(box)
                dist.append(math.hypot(o[0] - c[0], o[1] - c[1]))
            return rt.cap_controller.mission.details, rt.executor.queue_view()["items"], *dist
        finally:
            await rt.shutdown()

    d, items, d_marker, d_screw = asyncio.run(go())
    failed = [(i["action_id"], i["result"] and i["result"]["verification"]) for i in items if i["status"] != "SUCCEEDED"]
    assert d["end_reason"] == "all_sorted" and d["sorted"] == 2, (d, failed)
    assert d_marker < 0.1 and d_screw < 0.1


def test_llm_error_fails_the_mission(capc: TestClient) -> None:
    from lekiwi_control.cap.llm import LlmError

    def boom(messages: list) -> str:
        raise LlmError("no credit")

    m = run(capc, [boom])
    assert m["state"] == "failed" and m["details"]["end_reason"] == "llm_error"
