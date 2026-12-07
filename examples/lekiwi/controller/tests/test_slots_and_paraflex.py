"""Seat table (per-category standoffs) and the paraflex simulator. The simulator tests are `slow`
(they need mujoco, cv2 and the scene assets: `pytest -m slow`); a pass is simulation only."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest
from conftest import REPO, make_config

from lekiwi_control.backends.paraflex import paraflex_unavailable_reason, seat_world_xy
from lekiwi_control.navigation.slots import SlotTable
from lekiwi_control.perception.detections import CategoryMap

CATS = CategoryMap.load(REPO / "configs" / "categories.yaml")


def test_standoffs_per_category() -> None:
    t = SlotTable.load(REPO / "configs" / "slots.yaml", CATS)
    by = {s.name: t.standoff(s) for s in t.seats}
    assert by["screw_1"] == 0.246 and by["blue_marker"] == 0.262 and by["tool_cutter"] == 0.277
    assert by["green_box"] == by["white_bin"] == by["blue_box"] == 0.35
    for s in t.seats:  # every seat leaves something to drive
        assert s.distance_m > t.standoff(s)
    with pytest.raises(ValueError, match="unknown categories"):
        SlotTable.from_dict({"seats": [], "standoff_by_category": {"bolts": 0.2}}, CATS)


def test_test_seat_table_loads() -> None:
    t = SlotTable.load(REPO / "configs" / "slots_test.yaml", CATS)
    assert len(t.items()) == 7 and all(t.home_seat(s.category) for s in t.items())


def test_seat_world_xy_forward_is_plus_y() -> None:
    """Robot forward is world +y at sim yaw 0; headings are counter-clockwise."""
    x, y = seat_world_xy(0.0, 0.5, 0.0)
    assert (round(x, 6), round(y, 6)) == (0.0, 0.5)
    x, y = seat_world_xy(90.0, 0.5, 0.0)   # to the robot's left = world -x
    assert (round(x, 6), round(y, 6)) == (-0.5, 0.0)
    x, y = seat_world_xy(0.0, 0.5, 90.0)   # robot turned left: forward = world -x
    assert (round(x, 6), round(y, 6)) == (-0.5, 0.0)


SIM_REASON = paraflex_unavailable_reason(make_config(Path("/tmp")).paraflex, REPO)


@pytest.mark.slow
@pytest.mark.skipif(SIM_REASON is not None, reason=f"paraflex unavailable: {SIM_REASON}")
@pytest.mark.parametrize("mission", ["dry_centre", "scripted_centre"])
def test_paraflex_mission_one_item(tmp_path: Path, mission: str) -> None:
    """One screw through the whole route in the teammate's MuJoCo scene (real time, ~30-60 s):
    every step passes the ground-truth verifier; the screw ends in the green box."""
    from lekiwi_control.core.runtime import Runtime

    cfg = make_config(tmp_path, poc=False, controller="script", script={"order": ["screw_1"]})

    async def run() -> dict:
        rt = Runtime(cfg)
        await rt.select_environment("paraflex")
        try:
            rt.start_mission(mission, competition=True)
            while rt.script_controller.active:
                await asyncio.sleep(0.2)
            items = rt.executor.queue_view()["items"]
            assert all(i["result"]["verification"]["status"] == "passed" for i in items), \
                [(i["action_id"], i["result"]["verification"]) for i in items]
            b = rt.paraflex_backend()
            x, y, _ = b.robot_pose()
            assert math.hypot(x - b.start_xy[0], y - b.start_xy[1]) < 0.05
            if mission == "scripted_centre":
                o, c = b.object_xyz("m5x40_screw_a"), b.object_xyz("green_box")
                assert math.hypot(o[0] - c[0], o[1] - c[1]) < 0.1
            return rt.script_controller.mission.details
        finally:
            await rt.shutdown()

    d = asyncio.run(run())
    assert d["sorted"] == 1 and d["end_reason"] in ("dry_run_done", "script_done")
