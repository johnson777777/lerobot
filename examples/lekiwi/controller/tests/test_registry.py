from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from lekiwi_control.api.app import create_app

from conftest import REPO, make_config

EXPECTED = {  # tests/data/skills_poc.yaml (test fixture)
    "move_to_station", "adjust_base_position", "pick_cube", "place_cube_in_basket",
    "pick_tissue", "place_tissue_in_trash_bin", "pick_marker", "place_marker_in_tool_bin",
}
CONTEST = {"go_to_slot", "return_to_centre", "drive", "turn", "arm_pose", "gripper", "pick", "place"}  # configs/skills.yaml


def test_contest_registry(tmp_path) -> None:
    from conftest import REPO
    from lekiwi_control.core.registry import Registry

    reg = Registry.load(REPO / "configs" / "skills.yaml", REPO / "configs" / "stations.yaml")
    assert {spec.id for spec in reg.all()} == CONTEST


def test_registry_exposes_all_actions(client: TestClient) -> None:
    actions = {a["id"]: a for a in client.get("/api/actions").json()}
    assert set(actions) == EXPECTED
    move = actions["move_to_station"]
    assert move["category"] == "navigation"
    assert move["implementations"] == ["mock", "manual"]
    assert move["parameters"]["required"] == ["station"]
    assert move["parameters"]["properties"]["station"]["enum"] == [
        "home", "cube", "basket", "tissue", "trash_bin", "marker", "tool_bin"]
    assert actions["adjust_base_position"]["category"] == "alignment"
    assert actions["pick_cube"]["implementations"] == ["mock", "teleop", "policy"]
    assert set(move) == {"id", "display_name", "description", "parameters", "implementations",
                         "default_implementation", "timeout_s", "verification", "category"}


def test_stations(client: TestClient) -> None:
    stations = client.get("/api/stations").json()
    assert {"id": "cube", "label": "Cube area", "pose": None} in stations
    assert all(s["pose"] is None for s in stations)


def test_skill_added_only_in_yaml_appears(tmp_path: Path) -> None:
    skills = yaml.safe_load((REPO / "configs" / "skills.yaml").read_text())
    skills["skills"].append({
        "id": "wave_hello", "display_name": "Wave hello", "category": "manipulation",
        "implementations": ["mock"], "default_implementation": "mock", "timeout_s": 5,
        "preconditions": ["gripper_empty"], "effects": [],
    })
    path = tmp_path / "skills.yaml"
    path.write_text(yaml.safe_dump(skills))
    cfg = make_config(tmp_path, paths={"skills": str(path)})
    with TestClient(create_app(cfg)) as c:
        assert "wave_hello" in {a["id"] for a in c.get("/api/actions").json()}
        item = c.post("/api/queue", json={"action_id": "wave_hello"}).json()
        assert item["status"] == "PENDING"
        c.post("/api/queue/run")
        from conftest import wait_status
        wait_status(c, item["item_id"], "AWAITING_VERIFICATION")


def test_enqueue_validation(client: TestClient) -> None:
    def post(body):
        return client.post("/api/queue", json=body)

    r = post({"action_id": "fly_away", "parameters": {}})
    assert r.status_code == 400 and "unknown action" in r.json()["detail"]
    r = post({"action_id": "move_to_station", "parameters": {"station": "moon"}})
    assert r.status_code == 400
    r = post({"action_id": "move_to_station", "parameters": {}})
    assert r.status_code == 400
    r = post({"action_id": "pick_cube", "parameters": {}, "implementation": "policy"})
    assert r.status_code == 400 and r.json()["detail"] == "no checkpoint configured"
    r = post({"action_id": "pick_cube", "parameters": {}, "implementation": "manual"})
    assert r.status_code == 400
    r = post({"action_id": "pick_cube", "parameters": {"extra": 1}})
    assert r.status_code == 400
    r = post({"parameters": {}})  # body validation also maps to 400
    assert r.status_code == 400 and "detail" in r.json()
    item = post({"action_id": "move_to_station", "parameters": {"station": "cube"}}).json()
    assert item["implementation"] == "mock" and item["source"] == "human" and item["execution_id"] is None
