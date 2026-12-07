from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import fields
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from lekiwi_control.api import app as app_module
from lekiwi_control.api.app import create_app
from lekiwi_control.backends.base import BackendStatus
from lekiwi_control.backends.dummy import DummyBackend
from lekiwi_control.skills.base import SkillContext
from lekiwi_control.skills.mock import MockSkill

from conftest import enqueue, make_config, wait_status


def test_status_shape(client: TestClient) -> None:
    s = client.get("/api/status").json()
    assert s["environment"] == "dummy" and s["controller"] == "human"
    assert s["queue_state"] == "idle" and s["armed"] is False and s["active_item_id"] is None
    assert s["available_environments"][0] == {"id": "dummy", "available": True}
    assert {"id": "real", "available": False, "reason": "real.remote_ip not set (configs/local.yaml)"} in s["available_environments"]
    assert s["robot"] == {"backend": "dummy", "connected": True, "note": "Dummy backend: no hardware"}
    assert s["world_state"] == {
        "environment": "dummy", "station": "home", "held_object": None,
        "objects": {"cube": "on_table", "tissue": "on_table", "marker": "on_table"},
        "provenance": "dummy beliefs (not physical)",
    }
    assert s["mission"] is None
    assert s["manual_control"] == {"active": False, "execution_id": None}


def test_websocket_snapshot_on_connect_and_after_change(client: TestClient) -> None:
    with client.websocket_connect("/ws/events") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "snapshot"
        assert msg["data"]["status"]["queue_state"] == "idle"
        assert msg["data"]["queue"] == {"state": "idle", "items": []}
        enqueue(client, "pick_cube")
        types = []
        for _ in range(10):
            m = ws.receive_json()
            types.append(m["type"])
            if m["type"] == "snapshot":
                assert m["data"]["queue"]["items"][0]["action_id"] == "pick_cube"
                break
        assert "log" in types and types[-1] == "snapshot"


def test_logs_and_jsonl(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    with TestClient(create_app(cfg)) as client:
        enqueue(client, "pick_cube")
        logs = client.get("/api/logs?limit=2").json()
        assert len(logs) == 2 and set(logs[-1]) == {"ts", "level", "source", "message", "data"}
        assert "enqueued" in logs[-1]["message"]
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(e["type"] == "log" and "enqueued" in e["message"] for e in lines)


class FakeHardwareBackend:
    """Stands in for a real robot adapter; records every command it receives."""

    name = "fake_hw"

    def __init__(self) -> None:
        self.actions: list[tuple[dict, str]] = []
        self.stops = 0

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def get_observation(self) -> dict:
        return {}

    async def send_action(self, action, owner, ttl_s=None) -> None:
        self.actions.append((dict(action), owner))

    async def stop(self) -> None:
        self.stops += 1

    def get_status(self) -> BackendStatus:
        return BackendStatus("fake_hw", True, "fake hardware adapter (test)")

    def capabilities(self) -> set[str]:
        return {"base", "arm"}


def _imports_backends(module_name: str) -> bool:
    import ast
    import importlib

    tree = ast.parse(inspect.getsource(importlib.import_module(module_name)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "backends" in node.module:
            return True
        if isinstance(node, ast.Import) and any("backends" in a.name for a in node.names):
            return True
    return False


def test_mock_skills_cannot_reach_backend(tmp_path: Path) -> None:
    # Structural: the only thing a skill receives is SkillContext (no backend field) and parameters.
    # `robot` (ownership-checked port, classical skills) and `sim` (sim2d mock hooks) are set only
    # in sim2d (2026-12-05); checked to be None everywhere else below.
    assert {f.name for f in fields(SkillContext)} == {
        "execution_id", "action_id", "implementation", "injected", "report_progress", "log", "wait_for_operator",
        "robot", "sim"}
    assert list(inspect.signature(MockSkill.run).parameters) == ["self", "ctx", "parameters"]
    for module in ("skills.base", "skills.mock", "skills.operator", "skills", "core.executor"):
        assert not _imports_backends(f"lekiwi_control.{module}"), module
        if module != "core.executor":  # no skill module even names a command method
            src = inspect.getsource(importlib.import_module(f"lekiwi_control.{module}"))
            assert "send_action" not in src and "base_command" not in src, module
    # Behavioral: run every mock skill against a fake hardware adapter; it receives no command.
    fake = FakeHardwareBackend()
    with TestClient(create_app(make_config(tmp_path), backend=fake)) as client:
        rt = client.app.state.runtime
        for env in ("dummy", "real", "mujoco"):
            rt.environment = env
            assert all(rt._skill_ports("ex-x", impl) == (None, None) for impl in ("mock", "classical", "policy"))
        rt.environment = "dummy"
        items = [enqueue(client, "move_to_station", parameters={"station": "cube"}), enqueue(client, "pick_cube")]
        client.post("/api/queue/run")
        for it in items:
            done = wait_status(client, it["item_id"], "AWAITING_VERIFICATION")
            client.post("/api/execution/verify", json={"execution_id": done["execution_id"], "passed": True})
            wait_status(client, it["item_id"], "SUCCEEDED")
        assert fake.actions == []
        # only a manual item awaiting the operator may command, with its execution_id as owner
        m = enqueue(client, "adjust_base_position")
        client.post("/api/queue/run")
        manual = wait_status(client, m["item_id"], "AWAITING_OPERATOR")
        client.post("/api/base/command", json={"vx": 0.01, "vy": 0, "wz": 0, "ttl_ms": 100})
        assert fake.actions == [({"x.vel": 0.01, "y.vel": 0.0, "theta.vel": 0.0}, manual["execution_id"])]
        client.post("/api/execution/stop")
        assert fake.stops >= 1


@pytest.mark.anyio
async def test_dummy_backend_ttl_expiry() -> None:
    now = [0.0]
    b = DummyBackend(clock=lambda: now[0])
    with pytest.raises(PermissionError):
        await b.send_action({"x.vel": 0.1}, owner="")
    await b.send_action({"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}, owner="ex-1", ttl_s=0.5)
    now[0] = 2.0  # command expired after 0.5 s
    obs = await b.get_observation()
    assert obs["x.vel"] == 0.0
    assert obs["dummy_pose"]["x_m"] == pytest.approx(0.05)


@pytest.mark.anyio
async def test_asgi_transport_actions(tmp_path: Path) -> None:
    app = create_app(make_config(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.get("/api/actions")
        assert r.status_code == 200 and len(r.json()) == 8  # tests/data/skills_poc.yaml
        r = await ac.post("/api/queue/q-1/move", json={"index": 0})
        assert r.status_code == 404 and r.json() == {"detail": "unknown item 'q-1'"}


def test_dashboard_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "html" in r.headers["content-type"]
    assert client.get("/../pyproject.toml").status_code == 404
    assert client.get("/api/nope").status_code == 404


def test_dashboard_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "WEB_DIR", tmp_path / "missing")
    with TestClient(create_app(make_config(tmp_path))) as client:
        r = client.get("/")
        assert r.status_code == 200 and "Dashboard not installed" in r.text
        assert client.get("/app.js").status_code == 404


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
