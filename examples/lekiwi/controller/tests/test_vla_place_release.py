"""Place succeeds when the gripper OPENED during the VLA run, even if it closes again before home.
Real robot 2026-12-07: the marker went into the bin, then the policy closed the gripper on the way back
to home (final 2), and the old final-value check failed the place and retried with an empty gripper."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from lekiwi_control.core.config import ScriptConfig, VlaRunConfig
from lekiwi_control.perception.detections import CategoryMap
from lekiwi_control.skills.base import SkillContext, SkillError
from lekiwi_control.skills.vla import GRIPPER, VlaSkill

from conftest import REPO

HOME = ScriptConfig().poses["home"]


class Port:
    dt = 0.05

    def __init__(self) -> None:
        self.t = 0.0
        self.arm = dict(HOME)

    def clock(self) -> float:
        return self.t

    def arm_state(self) -> dict[str, float]:
        return dict(self.arm)

    async def act(self, vx: float, vy: float, wz: float, arm: dict[str, float] | None = None) -> Any:
        self.t += self.dt
        self.arm.update(arm or {})


class Policy:
    """Away from home with the gripper opening to `peak`, then back home with the gripper closed."""

    mock = True
    name = "scripted"

    def __init__(self, peak: float) -> None:
        self.peak = peak

    def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
        out = dict(HOME)
        if t < 3.0:
            out["arm_elbow_flex.pos"] = HOME["arm_elbow_flex.pos"] - 40.0
            out[GRIPPER] = self.peak if t > 1.5 else HOME[GRIPPER]
        return out


def run_place(peak: float) -> dict[str, Any]:
    import asyncio  # noqa: PLC0415

    provider = SimpleNamespace(make=lambda kind, instr, params: Policy(peak))
    script = ScriptConfig(vla=VlaRunConfig(still_s=0.5, attempt_timeout_s=20.0))
    settings = SimpleNamespace(vla=provider, script=script,
                               categories=CategoryMap.load(REPO / "configs" / "categories.yaml"))
    ctx = SkillContext("ex", "place", "policy", None, lambda *_: None, lambda *_: None, None, robot=Port())
    return asyncio.run(VlaSkill("place", settings).run(ctx, {"item_id": "blue_marker", "station": "markers"}))


def test_place_counts_an_open_gripper_during_the_run() -> None:
    out = run_place(peak=55.0)
    assert out["released"] and out["gripper"] < 5 and out["max_gripper"] == 55.0


def test_place_fails_if_the_gripper_never_opened() -> None:
    with pytest.raises(SkillError, match="never opened"):
        run_place(peak=10.0)
