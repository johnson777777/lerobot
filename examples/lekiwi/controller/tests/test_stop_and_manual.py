from __future__ import annotations

import time

from fastapi.testclient import TestClient

from conftest import enqueue, get_item, queue_state, wait_status, wait_until, at_station

CMD = {"vx": 0.05, "vy": 0.0, "wz": 10.0, "ttl_ms": 200}


def stop(client: TestClient) -> None:
    assert client.post("/api/execution/stop").status_code == 200


def assert_no_dispatch(client: TestClient, item_id: str) -> None:
    time.sleep(0.2)
    assert get_item(client, item_id)["status"] == "PENDING"
    assert queue_state(client) == "stopped"


def test_stop_while_running(tmp_path) -> None:
    from conftest import make_config
    from lekiwi_control.api.app import create_app

    cfg = make_config(tmp_path, mock={"min_duration_s": 1.0, "max_duration_s": 1.0})
    with TestClient(create_app(cfg)) as client:
        at_station(client, "cube")
        a = enqueue(client, "pick_cube")
        b = enqueue(client, "move_to_station", parameters={"station": "cube"})
        client.post("/api/queue/run")
        wait_status(client, a["item_id"], "RUNNING")
        stop(client)
        item = get_item(client, a["item_id"])
        assert item["status"] == "CANCELLED" and item["result"]["status"] == "CANCELLED"
        assert client.get("/api/status").json()["active_item_id"] is None
        assert_no_dispatch(client, b["item_id"])
        assert client.post("/api/queue/run").status_code == 200
        wait_status(client, b["item_id"], "AWAITING_VERIFICATION")


def test_stop_while_awaiting_verification(client: TestClient) -> None:
    at_station(client, "cube")
    a = enqueue(client, "pick_cube")
    b = enqueue(client, "move_to_station", parameters={"station": "cube"})
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    stop(client)
    assert get_item(client, a["item_id"])["status"] == "CANCELLED"
    r = client.post("/api/execution/verify", json={"execution_id": item["execution_id"], "passed": True})
    assert r.status_code == 409  # late verification of the cancelled execution
    assert client.get("/api/status").json()["world_state"]["held_object"] is None
    assert_no_dispatch(client, b["item_id"])


def test_manual_base_ownership_and_stop(client: TestClient) -> None:
    assert client.post("/api/base/command", json=CMD).status_code == 409  # nothing owns the base
    a = enqueue(client, "move_to_station", parameters={"station": "cube"}, implementation="manual")
    b = enqueue(client, "pick_cube")
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "AWAITING_OPERATOR")
    status = client.get("/api/status").json()
    assert status["manual_control"] == {"active": True, "execution_id": item["execution_id"]}

    r = client.post("/api/base/command", json={"vx": 5.0, "vy": -5.0, "wz": 999.0, "ttl_ms": 60000})
    assert r.status_code == 200
    body = r.json()
    assert body["clamped"] is True
    assert body["applied"] == {"vx": 0.1, "vy": -0.1, "wz": 30.0, "ttl_ms": 500}
    assert client.post("/api/base/command", json={"vx": "fast", "vy": 0, "wz": 0, "ttl_ms": 100}).status_code == 400

    stop(client)
    assert get_item(client, a["item_id"])["status"] == "CANCELLED"
    assert client.get("/api/status").json()["manual_control"] == {"active": False, "execution_id": None}
    assert client.post("/api/base/command", json=CMD).status_code == 409  # late command rejected
    r = client.post("/api/execution/operator_done", json={"execution_id": item["execution_id"]})
    assert r.status_code == 409
    assert_no_dispatch(client, b["item_id"])


def test_manual_operator_done_flow(client: TestClient) -> None:
    a = enqueue(client, "move_to_station", parameters={"station": "basket"}, implementation="manual")
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "AWAITING_OPERATOR")
    assert client.post("/api/base/command", json=CMD).status_code == 200
    assert client.post("/api/execution/verify", json={"execution_id": item["execution_id"], "passed": True}).status_code == 409
    assert client.post("/api/execution/operator_done", json={"execution_id": "ex-bogus"}).status_code == 409
    assert client.post("/api/execution/operator_done", json={"execution_id": item["execution_id"]}).status_code == 200
    wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert client.post("/api/base/command", json=CMD).status_code == 409  # ownership ends with operator phase
    client.post("/api/execution/verify", json={"execution_id": item["execution_id"], "passed": True})
    wait_status(client, a["item_id"], "SUCCEEDED")
    assert client.get("/api/status").json()["world_state"]["station"] == "basket"


def test_teleop_does_not_own_base(client: TestClient) -> None:
    at_station(client, "cube")
    a = enqueue(client, "pick_cube", implementation="teleop")
    client.post("/api/queue/run")
    wait_status(client, a["item_id"], "AWAITING_OPERATOR")
    assert client.post("/api/base/command", json=CMD).status_code == 409
    stop(client)


def test_stop_works_in_every_state(client: TestClient) -> None:
    stop(client)
    assert queue_state(client) == "stopped"
    stop(client)
    a = enqueue(client, "move_to_station", parameters={"station": "cube"})
    client.post("/api/queue/run")
    wait_until(lambda: get_item(client, a["item_id"])["status"] == "AWAITING_VERIFICATION")
    client.post("/api/queue/pause")
    stop(client)
    assert queue_state(client) == "stopped"
