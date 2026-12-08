"""scripts/tune_vla.py run statistics (no robot, no GPU)."""

from __future__ import annotations

from pathlib import Path


def test_tune_vla_stats_see_a_stall_and_a_jump() -> None:
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("tune_vla", root / "scripts" / "tune_vla.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    smooth = [(i * 0.05, {"arm_a.pos": float(i), "arm_gripper.pos": 0.0}, False, 1) for i in range(20)]
    st = mod.vla_stats(smooth, [0.1, 0.12], 0, [0.05, 0.2])
    assert st["control_hz"] == 20.0 and st["jump_p95"]["a"] == 1.0 and st["jerk_deg_p95"] == 0.0
    assert st["latency_ms_p50"] == 110 and st["obs_age_ms_max"] == 200 and st["attempts"] == 1
    # chunk switch kink at tick 15; then a second attempt from far away (arm sent home: never counted);
    # the gripper snapping 2 -> 60 is not arm jerk
    kink = [(i * 0.05, {"arm_a.pos": float(i), "arm_gripper.pos": 2.0}, False, 1) for i in range(15)]
    kink += [(0.75 + i * 0.05, {"arm_a.pos": 20.0 + i, "arm_gripper.pos": 60.0}, i == 0, 1) for i in range(5)]
    kink += [(3.0 + i * 0.05, {"arm_a.pos": 100.0 + i, "arm_gripper.pos": 2.0}, False, 2) for i in range(5)]
    st = mod.vla_stats(kink, [], 0)
    assert st["attempts"] == 2 and st["tick_gap_ms_max"] == 50
    assert st["jerk_switch_deg_max"] == 5.0 and st["jerk_other_deg_p95"] == 0.0
