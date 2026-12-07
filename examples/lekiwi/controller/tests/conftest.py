from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lekiwi_control.api.app import create_app
from lekiwi_control.core.config import load_config

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"


def make_config(tmp_path: Path, poc: bool = True, **overrides: Any):
    """Test config. poc=True: the generic proof-of-concept skills of tests/data (executor / queue
    tests); poc=False: the contest skills of configs/ (script controller tests)."""
    base: dict[str, Any] = {
        "mock": {"min_duration_s": 0.05, "max_duration_s": 0.05, "progress_steps": 4},
        "paths": {"events_log": str(tmp_path / "events.jsonl"), "rollouts_log": str(tmp_path / "rollouts.jsonl")},
    }
    if poc:
        base["paths"].update(skills=str(DATA / "skills_poc.yaml"), stations=str(DATA / "stations_poc.yaml"))
        base["world"] = {"initial_station": "home", "objects": ["cube", "tissue", "marker"]}
    for key, value in overrides.items():
        base[key] = {**base.get(key, {}), **value} if isinstance(value, dict) else value
    return load_config(REPO / "configs" / "default.yaml", overrides=base, use_local=False)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(make_config(tmp_path))) as c:
        yield c


def wait_until(predicate: Callable[[], Any], timeout: float = 5.0, interval: float = 0.01) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


def get_item(client: TestClient, item_id: str) -> dict[str, Any]:
    return next(i for i in client.get("/api/queue").json()["items"] if i["item_id"] == item_id)


def wait_status(client: TestClient, item_id: str, status: str, timeout: float = 5.0) -> dict[str, Any]:
    return wait_until(lambda: (it := get_item(client, item_id))["status"] == status and it, timeout)


def queue_state(client: TestClient) -> str:
    return client.get("/api/queue").json()["state"]


def enqueue(client: TestClient, action_id: str, **body: Any) -> dict[str, Any]:
    r = client.post("/api/queue", json={"action_id": action_id, "parameters": body.pop("parameters", {}), **body})
    assert r.status_code == 200, r.text
    return r.json()


def at_station(client: TestClient, station: str) -> None:
    """Put the dummy robot's believed station somewhere without running a move (test setup only)."""
    runtime = client.app.state.runtime
    runtime.world.get(runtime.environment).station = station
