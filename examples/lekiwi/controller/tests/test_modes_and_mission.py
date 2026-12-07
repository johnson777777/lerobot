"""Controller / environment switching and the script controller's missions in the dummy environment
(mock stand-ins for every skill: tests the flow, not any robot)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import at_station, enqueue, make_config, wait_status, wait_until
from lekiwi_control.api.app import create_app


@contextmanager
def auto_verifier(client: TestClient, passed: bool = True) -> Iterator[None]:
    """Stands in for the human: verifies every item awaiting verification."""
    done = threading.Event()

    def loop() -> None:
        while not done.is_set():
            for item in client.get("/api/queue").json()["items"]:
                if item["status"] == "AWAITING_VERIFICATION":
                    client.post("/api/execution/verify", json={"execution_id": item["execution_id"], "passed": passed})
            done.wait(0.01)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join()


def mission(client: TestClient) -> dict:
    return client.get("/api/status").json()["mission"]


@pytest.fixture
def sc(tmp_path: Path) -> Iterator[TestClient]:
    """Contest config, script controller, two items (a screw and a marker)."""
    cfg = make_config(tmp_path, poc=False, controller="script", script={"order": ["screw_1", "blue_marker"]})
    with TestClient(create_app(cfg)) as c:
        yield c


def test_controller_and_environment_switch_rejected_while_busy(client: TestClient) -> None:
    at_station(client, "cube")
    a = enqueue(client, "pick_cube")
    client.post("/api/queue/run")
    wait_status(client, a["item_id"], "AWAITING_VERIFICATION")
    assert client.post("/api/controller/select", json={"controller": "script"}).status_code == 409
    assert client.post("/api/environment/select", json={"environment": "dummy"}).status_code == 409
    client.post("/api/execution/stop")
    assert client.post("/api/environment/select", json={"environment": "real"}).status_code == 400
    assert client.post("/api/environment/select", json={"environment": "mars"}).status_code == 400
    assert client.post("/api/controller/select", json={"controller": "vlm"}).status_code == 400
    r = client.post("/api/environment/select", json={"environment": "dummy"})
    assert r.status_code == 200 and r.json()["world_state"]["station"] == "home"
    assert client.post("/api/controller/select", json={"controller": "script"}).json()["controller"] == "script"


def test_enqueue_rejected_while_controller_script(sc: TestClient) -> None:
    r = sc.post("/api/queue", json={"action_id": "gripper", "parameters": {"action": "cycle"}})
    assert r.status_code == 409


def test_missions_listed_and_need_script_controller(sc: TestClient) -> None:
    assert {m["id"] for m in sc.get("/api/missions").json()} == {
        "dry_centre", "dry_direct", "dry_contest", "scripted_centre", "scripted_direct", "contest", "cap_sort"}
    assert sc.post("/api/mission/start", json={"mission_id": "nope"}).status_code == 400
    sc.post("/api/controller/select", json={"controller": "human"})
    assert sc.post("/api/mission/start", json={"mission_id": "dry_centre"}).status_code == 409


def test_dry_centre_route(sc: TestClient) -> None:
    """Dry run: seat, gripper cycle, centre, container, gripper cycle, centre - per item; no VLA,
    no arm poses. Competition mode without ground truth: steps pass on the skill report."""
    r = sc.post("/api/mission/start", json={"mission_id": "dry_centre", "competition": True})
    assert r.status_code == 200 and r.json()["state"] == "running"
    wait_until(lambda: mission(sc)["state"] == "completed", timeout=20)
    items = sc.get("/api/queue").json()["items"]
    steps = [(i["action_id"], i["parameters"]) for i in items]
    one = [("go_to_slot", {"seat": "screw_1"}), ("gripper", {"action": "cycle"}), ("return_to_centre", {"mode": "forward"}),
           ("go_to_slot", {"seat": "green_box"}), ("gripper", {"action": "cycle"}), ("return_to_centre", {"mode": "forward"})]
    assert steps[:6] == one
    assert steps[6] == ("go_to_slot", {"seat": "blue_marker"}) and steps[9] == ("go_to_slot", {"seat": "white_bin"})
    assert len(steps) == 12
    assert all(i["source"] == "script_controller" and i["implementation"] == "mock" for i in items)
    assert all(i["result"]["verification"]["method"] == "skill_report" for i in items)
    d = mission(sc)["details"]
    assert d["dry_run"] is True and d["end_reason"] == "dry_run_done" and d["sorted"] == 2


def test_dry_direct_route(sc: TestClient) -> None:
    sc.post("/api/mission/start", json={"mission_id": "dry_direct", "competition": True})
    wait_until(lambda: mission(sc)["state"] == "completed", timeout=20)
    steps = [i["action_id"] for i in sc.get("/api/queue").json()["items"]]
    assert steps == ["go_to_slot", "gripper", "go_to_slot", "gripper"] * 2  # straight on; at the centre already


def test_scripted_centre_dev_mode(sc: TestClient) -> None:
    """Step-by-step (competition off): a human passes every step."""
    with auto_verifier(sc):
        sc.post("/api/mission/start", json={"mission_id": "scripted_centre", "competition": False})
        wait_until(lambda: mission(sc)["state"] == "completed", timeout=30)
    steps = [(i["action_id"], i["parameters"]) for i in sc.get("/api/queue").json()["items"]]
    assert steps[:6] == [
        ("arm_pose", {"pose": "carry", "gripper": "close"}),
        ("go_to_slot", {"seat": "screw_1"}),
        ("arm_pose", {"pose": "home", "gripper": "pose"}),
        ("pick", {"item_id": "screw_1", "category": "screws"}),
        ("arm_pose", {"pose": "carry", "gripper": "close"}),
        ("return_to_centre", {"mode": "forward"}),
    ]
    assert ("go_to_slot", {"seat": "green_box"}) in steps and ("go_to_slot", {"seat": "white_bin"}) in steps
    d = mission(sc)["details"]
    assert d["sorted"] == 2 and d["given_up"] == 0 and d["end_reason"] == "script_done"
    decisions = sc.get("/api/decisions").json()
    assert decisions[0]["rationale"].startswith("ARM_POSE")


def test_scripted_pick_failure_is_retried(sc: TestClient) -> None:
    sc.post("/api/dev/inject", json={"action_id": "pick", "mode": "fail"})  # first pick only
    with auto_verifier(sc):
        sc.post("/api/mission/start", json={"mission_id": "scripted_centre", "competition": False})
        wait_until(lambda: mission(sc)["state"] == "completed", timeout=30)
    d = mission(sc)["details"]
    assert d["retries"] == 1 and d["sorted"] == 2 and d["pick_attempts"] == 3


def test_scripted_all_failing_gives_up_and_completes(sc: TestClient) -> None:
    with auto_verifier(sc, passed=False):
        sc.post("/api/mission/start", json={"mission_id": "scripted_centre", "competition": False})
        wait_until(lambda: mission(sc)["state"] == "completed", timeout=30)
    d = mission(sc)["details"]
    assert d["sorted"] == 0 and d["given_up"] == 2


def test_mission_stop_and_restart(sc: TestClient) -> None:
    sc.post("/api/mission/start", json={"mission_id": "scripted_centre", "competition": False})
    wait_until(lambda: any(i["status"] == "AWAITING_VERIFICATION" for i in sc.get("/api/queue").json()["items"]))
    assert sc.post("/api/mission/stop").status_code == 200
    assert mission(sc)["state"] == "stopped"
    assert sc.get("/api/queue").json()["state"] == "stopped"
    with auto_verifier(sc):
        assert sc.post("/api/mission/start", json={"mission_id": "dry_centre", "competition": False}).status_code == 200
        wait_until(lambda: mission(sc)["state"] == "completed", timeout=20)
