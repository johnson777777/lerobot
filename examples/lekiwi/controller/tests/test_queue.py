from __future__ import annotations

from fastapi.testclient import TestClient

from conftest import enqueue, get_item, queue_state, wait_status, wait_until, at_station


def verify(client: TestClient, execution_id: str, passed: bool = True):
    return client.post("/api/execution/verify", json={"execution_id": execution_id, "passed": passed})


def run_and_verify(client: TestClient, item_id: str) -> dict:
    item = wait_status(client, item_id, "AWAITING_VERIFICATION")
    assert verify(client, item["execution_id"]).status_code == 200
    return wait_status(client, item_id, "SUCCEEDED")


def test_sequential_run_and_world_effects(client: TestClient) -> None:
    a = enqueue(client, "move_to_station", parameters={"station": "cube"})
    b = enqueue(client, "pick_cube")
    assert client.post("/api/queue/run").status_code == 200
    item_a = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert item_a["progress"] == 1.0 and item_a["result"]["verification"]["status"] == "pending"
    assert get_item(client, b["item_id"])["status"] == "PENDING"  # strictly sequential
    # unverified completion does not change world state
    assert client.get("/api/status").json()["world_state"]["station"] == "home"
    verify(client, item_a["execution_id"])
    wait_status(client, a["item_id"], "SUCCEEDED")
    run_and_verify(client, b["item_id"])
    wait_until(lambda: queue_state(client) == "completed")
    ws = client.get("/api/status").json()["world_state"]
    assert ws["station"] == "cube" and ws["held_object"] == "cube" and ws["objects"]["cube"] == "held"
    assert ws["provenance"] == "dummy beliefs (not physical)"
    result = get_item(client, b["item_id"])["result"]
    assert result["status"] == "SUCCEEDED" and result["verification"]["status"] == "passed"
    assert result["environment"] == "dummy" and result["implementation"] == "mock"


def test_progress_updates(tmp_path) -> None:
    from conftest import make_config
    from lekiwi_control.api.app import create_app

    cfg = make_config(tmp_path, mock={"min_duration_s": 0.4, "max_duration_s": 0.4})
    with TestClient(create_app(cfg)) as client:
        at_station(client, "cube")
        _check_progress(client)


def _check_progress(client: TestClient) -> None:
    item = enqueue(client, "pick_cube")
    seen: set[float] = set()
    client.post("/api/queue/run")

    def poll():
        it = get_item(client, item["item_id"])
        if it["status"] == "RUNNING":
            seen.add(it["progress"])
        return it["status"] == "AWAITING_VERIFICATION"

    wait_until(poll, interval=0.002)
    assert len(seen) >= 2  # mock reports >= 4 progress steps; polling sees several


def test_queue_edit(client: TestClient) -> None:
    ids = [enqueue(client, "move_to_station", parameters={"station": s})["item_id"] for s in ("cube", "basket", "home")]
    assert client.post(f"/api/queue/{ids[2]}/move", json={"index": 0}).status_code == 200
    assert [i["item_id"] for i in client.get("/api/queue").json()["items"]] == [ids[2], ids[0], ids[1]]
    assert client.post(f"/api/queue/{ids[2]}/move", json={"index": 5}).status_code == 400
    assert client.post(f"/api/queue/{ids[1]}/remove").status_code == 200
    assert client.post("/api/queue/q-999/remove").status_code == 404
    client.post("/api/queue/run")
    running = wait_status(client, ids[2], "AWAITING_VERIFICATION")
    assert client.post(f"/api/queue/{ids[2]}/remove").status_code == 409
    client.post("/api/queue/clear")
    assert [i["item_id"] for i in client.get("/api/queue").json()["items"]] == [ids[2]]
    verify(client, running["execution_id"])


def test_pause_at_boundary_and_resume(client: TestClient) -> None:
    a = enqueue(client, "move_to_station", parameters={"station": "cube"})
    b = enqueue(client, "pick_cube")
    client.post("/api/queue/run")
    item_a = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert client.post("/api/queue/pause").status_code == 200
    assert queue_state(client) == "pause_requested"
    verify(client, item_a["execution_id"])
    wait_until(lambda: queue_state(client) == "paused")
    assert get_item(client, a["item_id"])["status"] == "SUCCEEDED"
    assert get_item(client, b["item_id"])["status"] == "PENDING"
    assert client.post("/api/queue/pause").status_code == 409
    assert client.post("/api/queue/resume").status_code == 200
    run_and_verify(client, b["item_id"])
    wait_until(lambda: queue_state(client) == "completed")


def test_stale_verify_rejected(client: TestClient) -> None:
    a = enqueue(client, "move_to_station", parameters={"station": "cube"})
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert verify(client, "ex-unknown").status_code == 409
    verify(client, item["execution_id"])
    wait_status(client, a["item_id"], "SUCCEEDED")
    r = verify(client, item["execution_id"])
    assert r.status_code == 409 and "detail" in r.json()


def test_failure_injection_blocks_then_retry(client: TestClient) -> None:
    at_station(client, "cube")
    r = client.post("/api/dev/inject", json={"action_id": "pick_cube", "mode": "fail"})
    assert r.status_code == 200
    a = enqueue(client, "pick_cube")
    b = enqueue(client, "move_to_station", parameters={"station": "basket"})
    client.post("/api/queue/run")
    failed = wait_status(client, a["item_id"], "FAILED")
    assert "injected failure" in failed["result"]["error"]
    wait_until(lambda: queue_state(client) == "blocked")
    assert get_item(client, b["item_id"])["status"] == "PENDING"
    assert client.post("/api/queue/run").status_code == 409
    assert client.post("/api/queue/retry").status_code == 200
    retried = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert retried["execution_id"] != failed["execution_id"]
    assert verify(client, failed["execution_id"]).status_code == 409  # old execution is stale
    verify(client, retried["execution_id"])
    run_and_verify(client, b["item_id"])
    assert client.post("/api/queue/retry").status_code == 409


def test_verification_failed_blocks_then_skip(client: TestClient) -> None:
    at_station(client, "cube")
    a = enqueue(client, "pick_cube")
    b = enqueue(client, "move_to_station", parameters={"station": "basket"})
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    verify(client, item["execution_id"], passed=False)
    wait_until(lambda: queue_state(client) == "blocked")
    assert client.get("/api/status").json()["world_state"]["held_object"] is None
    assert client.post("/api/queue/skip").status_code == 200
    skipped = get_item(client, a["item_id"])
    assert skipped["status"] == "FAILED" and skipped["result"]["verification"]["status"] == "skipped"
    run_and_verify(client, b["item_id"])


def test_precondition_failure_blocks(client: TestClient) -> None:
    a = enqueue(client, "place_cube_in_basket")
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "FAILED")
    assert "precondition failed" in item["result"]["error"]
    assert queue_state(client) == "blocked"
    client.post("/api/queue/clear")
    assert queue_state(client) == "idle"


def test_timeout(client: TestClient) -> None:
    at_station(client, "cube")
    client.app.state.runtime.registry.get("pick_cube").timeout_s = 0.2
    client.post("/api/dev/inject", json={"action_id": "pick_cube", "mode": "timeout"})
    a = enqueue(client, "pick_cube")
    client.post("/api/queue/run")
    item = wait_status(client, a["item_id"], "TIMED_OUT")
    assert "timed out" in item["result"]["error"]
    wait_until(lambda: queue_state(client) == "blocked")


def test_inject_none_and_unknown(client: TestClient) -> None:
    at_station(client, "cube")
    client.post("/api/dev/inject", json={"action_id": "pick_cube", "mode": "fail"})
    client.post("/api/dev/inject", json={"action_id": "pick_cube", "mode": "none"})
    a = enqueue(client, "pick_cube")
    client.post("/api/queue/run")
    wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert client.post("/api/dev/inject", json={"action_id": "nope", "mode": "fail"}).status_code == 400
    assert client.post("/api/dev/inject", json={"action_id": "pick_cube", "mode": "explode"}).status_code == 400


def test_pick_requires_being_at_object_station(client: TestClient) -> None:
    a = enqueue(client, "pick_cube")  # dummy robot starts at home
    client.post("/api/queue/run")
    failed = wait_status(client, a["item_id"], "FAILED")
    assert "not at station cube" in (failed["result"]["error"] or "")
    assert queue_state(client) == "blocked"
