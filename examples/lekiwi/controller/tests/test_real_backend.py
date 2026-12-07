"""Real LeKiwi backend (READ-ONLY) against a fake LeKiwiClient. No lerobot, no network."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lekiwi_control.api.app import create_app
from lekiwi_control.backends import real as real_mod
from lekiwi_control.backends.real import ReadOnlyError, RealLeKiwiBackend, real_unavailable_reason
from lekiwi_control.core.config import RealConfig

from conftest import at_station, enqueue, make_config, wait_status, wait_until
from fake_lekiwi import FakeFactory, fake_jpeg

TEST_IP = "192.0.2.10"  # RFC 5737 documentation address, never routable
REAL = {"remote_ip": TEST_IP, "polling_hz": 100, "stale_after_s": 0.3, "stream": {"max_fps": 30}}


def make_real_client(tmp_path: Path, factory: FakeFactory, **real: Any) -> TestClient:
    cfg = make_config(tmp_path, real={**REAL, **real})
    return TestClient(create_app(cfg, real_client_factory=factory, jpeg_encoder=fake_jpeg))


@pytest.fixture
def factory() -> FakeFactory:
    return FakeFactory()


@pytest.fixture
def rc(tmp_path: Path, factory: FakeFactory) -> Iterator[TestClient]:
    with make_real_client(tmp_path, factory) as c:
        assert c.post("/api/environment/select", json={"environment": "real"}).status_code == 200
        yield c


def connect(c: TestClient) -> dict[str, Any]:
    r = c.post("/api/robot/connect")
    assert r.status_code == 200, r.text
    return wait_until(lambda: (s := c.get("/api/robot/state").json())["connected"] and s)


# ------------------------------------------------------------- availability
def test_availability_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    assert real_unavailable_reason(RealConfig()) == "real.remote_ip not set (configs/local.yaml)"
    assert real_unavailable_reason(RealConfig(remote_ip=TEST_IP), FakeFactory()) is None

    def no_lerobot(name: str) -> Any:
        raise ImportError(f"No module named {name.split('.')[0]!r}")

    monkeypatch.setattr(real_mod, "_import_error", [])
    monkeypatch.setattr(real_mod.importlib, "import_module", no_lerobot)
    reason = real_unavailable_reason(RealConfig(remote_ip=TEST_IP))
    assert reason == "lerobot LeKiwi client not importable (ImportError: No module named 'lerobot')"


def test_status_lists_real_with_reason_and_rejects_select(tmp_path: Path) -> None:
    with TestClient(create_app(make_config(tmp_path))) as c:  # default config: no IP
        envs = c.get("/api/status").json()["available_environments"]
        assert {"id": "real", "available": False, "reason": "real.remote_ip not set (configs/local.yaml)"} in envs
        r = c.post("/api/environment/select", json={"environment": "real"})
        assert r.status_code == 400 and "remote_ip" in r.json()["detail"]


def test_select_real_resets_world_and_status_is_read_only(tmp_path: Path, factory: FakeFactory) -> None:
    with make_real_client(tmp_path, factory) as c:
        assert {"id": "real", "available": True} in c.get("/api/status").json()["available_environments"]
        assert c.post("/api/robot/connect").status_code == 409  # dummy env
        s = c.post("/api/environment/select", json={"environment": "real"}).json()
        assert s["environment"] == "real"
        assert s["world_state"]["provenance"] == "real: human-verified beliefs"
        assert s["world_state"]["held_object"] is None and s["world_state"]["station"] == "home"
        assert s["robot"] == {"backend": "real", "connected": False, "note": "READ-ONLY | disconnected"}
        assert factory.clients == []  # selecting never connects


# --------------------------------------------------------- connect / observe
def test_connect_observe_disconnect_sends_nothing(rc: TestClient, factory: FakeFactory) -> None:
    state = connect(rc)
    snap = rc.get("/api/status").json()["robot"]
    assert snap["backend"] == "real" and snap["connected"] is True and snap["note"].startswith("READ-ONLY")
    assert set(state) == {"backend", "connected", "fresh", "age_s", "fps", "joints", "base_vel", "cameras", "note",
                          "armed", "motion_enabled", "sent_commands", "odom_gap_s"}
    assert state["fresh"] is True and 0 <= state["age_s"] < 0.3
    assert state["odom_gap_s"] is None
    assert set(state["joints"]) == {"arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
                                    "arm_wrist_flex.pos", "arm_wrist_roll.pos", "arm_gripper.pos"}
    assert state["base_vel"] == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    assert state["cameras"]["front"]["shape"] == [480, 640, 3]
    assert state["cameras"]["wrist"]["shape"] == [640, 480, 3]
    assert wait_until(lambda: (rc.get("/api/robot/state").json()["fps"] or 0) > 5)
    assert rc.post("/api/robot/connect").status_code == 200  # idempotent: no second client
    assert len(factory.clients) == 1
    rc.post("/api/execution/stop")  # Stop in real env: no-op on the backend, sends nothing
    r = rc.post("/api/robot/disconnect")
    assert r.status_code == 200 and r.json()["connected"] is False and r.json()["joints"] is None
    client = factory.clients[0]
    assert client.connect_calls == 1 and client.disconnect_calls == 1 and client.observe_calls > 0
    assert factory.sent_actions == []


def test_connect_failure_is_502(tmp_path: Path) -> None:
    factory = FakeFactory(fail_connect="Timeout waiting for LeKiwi Host to connect expired.")
    with make_real_client(tmp_path, factory) as c:
        c.post("/api/environment/select", json={"environment": "real"})
        r = c.post("/api/robot/connect")
        assert r.status_code == 502 and "Timeout waiting for LeKiwi Host" in r.json()["detail"]
        assert c.get("/api/robot/state").json()["connected"] is False
        assert factory.sent_actions == []


def test_stale_observations_flip_connected_false(rc: TestClient, factory: FakeFactory) -> None:
    connect(rc)
    factory.clients[0].producing = False  # host stops publishing; client keeps returning the cached dict
    state = wait_until(lambda: (s := rc.get("/api/robot/state").json())["connected"] is False and s, timeout=3)
    assert state["fresh"] is False and state["age_s"] >= 0.3
    assert rc.get("/api/status").json()["robot"]["note"] == "READ-ONLY | observations STALE"
    factory.clients[0].producing = True
    wait_until(lambda: rc.get("/api/robot/state").json()["connected"], timeout=3)


@pytest.mark.anyio
async def test_backend_read_only_methods() -> None:
    factory = FakeFactory()
    b = RealLeKiwiBackend(RealConfig(remote_ip=TEST_IP, polling_hz=100), factory)
    await b.connect()
    with pytest.raises(ReadOnlyError):
        await b.send_action({"x.vel": 0.1}, owner="ex-1", ttl_s=0.1)
    await b.stop()
    await asyncio.sleep(0.05)
    obs = await b.get_observation()
    assert "arm_gripper.pos" in obs and "front" in obs
    await b.disconnect()
    await b.disconnect()  # idempotent
    assert await b.get_observation() == {}
    assert factory.sent_actions == []


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ---------------------------------------------------------------- cameras
def test_camera_jpg(rc: TestClient) -> None:
    assert rc.get("/api/camera/front.jpg").status_code == 503  # not connected
    assert rc.get("/api/camera/rear.jpg").status_code == 404
    connect(rc)
    r = rc.get("/api/camera/front.jpg?quality=50")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content.startswith(b"\xff\xd8") and b"(480, 640, 3)" in r.content and b"q=50" in r.content
    assert float(r.headers["x-frame-age-s"]) < 1.0
    assert rc.get("/api/camera/rear.mjpg").status_code == 404


def test_camera_mjpg_parts(rc: TestClient) -> None:
    assert rc.get("/api/camera/wrist.mjpg").status_code == 503
    connect(rc)
    r = rc.get("/api/camera/wrist.mjpg?limit=3&width=320")
    assert r.status_code == 200
    assert r.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
    parts = [p for p in r.content.split(b"--frame\r\n") if p]
    assert len(parts) == 3
    seqs = []
    for part in parts:
        head, _, body = part.partition(b"\r\n\r\n")
        assert b"Content-Type: image/jpeg" in head
        length = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        jpg = body[:length]
        assert jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9") and b"w=320" in jpg
        seqs.append(int(jpg.split(b"seq=")[1].split(b" ")[0]))
    assert seqs == sorted(set(seqs))  # only new frames are sent


def test_camera_without_encoder_is_503(tmp_path: Path, factory: FakeFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    from lekiwi_control.api import app as app_module
    monkeypatch.setattr(app_module, "default_jpeg_encoder", lambda: (None, "no JPEG encoder: test"))
    cfg = make_config(tmp_path, real=REAL)
    with TestClient(create_app(cfg, real_client_factory=factory)) as c:
        c.post("/api/environment/select", json={"environment": "real"})
        connect(c)
        r = c.get("/api/camera/front.jpg")
        assert r.status_code == 503 and r.json()["detail"] == "no JPEG encoder: test"


# ------------------------------------------------------------------ safety
def test_base_command_and_manual_rejected_in_real(rc: TestClient, factory: FakeFactory) -> None:
    connect(rc)
    r = rc.post("/api/base/command", json={"vx": 0.05, "vy": 0, "wz": 0, "ttl_ms": 200})
    assert r.status_code == 409 and r.json()["detail"] == "real backend is read-only"
    r = rc.post("/api/queue", json={"action_id": "adjust_base_position", "parameters": {}})
    assert r.status_code == 409 and "read-only" in r.json()["detail"]
    r = rc.post("/api/queue", json={"action_id": "move_to_station", "parameters": {"station": "cube"},
                                    "implementation": "manual"})
    assert r.status_code == 409
    at_station(rc, "cube")
    t = enqueue(rc, "pick_cube", implementation="teleop")  # human teleoperates outside this app
    rc.post("/api/queue/run")
    wait_status(rc, t["item_id"], "AWAITING_OPERATOR")
    rc.post("/api/execution/stop")
    assert factory.sent_actions == []


def test_manual_queued_in_dummy_fails_at_dispatch_in_real(tmp_path: Path, factory: FakeFactory) -> None:
    with make_real_client(tmp_path, factory) as c:
        item = enqueue(c, "adjust_base_position")  # manual, allowed in dummy
        assert c.post("/api/environment/select", json={"environment": "real"}).status_code == 200
        c.post("/api/queue/run")
        done = wait_status(c, item["item_id"], "FAILED")
        assert "read-only" in done["result"]["error"]


def test_env_switch_rejected_while_busy(rc: TestClient) -> None:
    connect(rc)
    a = enqueue(rc, "move_to_station", parameters={"station": "cube"})
    rc.post("/api/queue/run")
    wait_status(rc, a["item_id"], "AWAITING_VERIFICATION")
    assert rc.post("/api/environment/select", json={"environment": "dummy"}).status_code == 409
    rc.post("/api/execution/stop")
    assert rc.post("/api/environment/select", json={"environment": "dummy"}).status_code == 200
    # leaving real disconnects the client
    assert rc.app.state.runtime.real_backend().is_open is False


def test_script_mission_on_real_needs_arming_and_sends_nothing(rc: TestClient, factory: FakeFactory) -> None:
    connect(rc)
    assert rc.post("/api/controller/select", json={"controller": "script"}).status_code == 200
    r = rc.post("/api/mission/start", json={"mission_id": "dry_centre"})
    assert r.status_code == 409 and "arm" in r.json()["detail"]
    assert rc.get("/api/status").json()["mission"] is None
    rc.post("/api/robot/disconnect")
    assert factory.sent_actions == []
    assert all(c.observe_calls > 0 for c in factory.clients)