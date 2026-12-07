"""VLA stop rule and attempts (author's design 2026-12-07): done = still for still_s and near home, checked
after min_run_s; not done after attempt_timeout_s -> near home: done, else arm home and run again (max 3)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from lekiwi_control.core.config import ScriptConfig, VlaRunConfig
from lekiwi_control.perception.detections import CategoryMap
from lekiwi_control.skills.base import SkillContext, SkillError
from lekiwi_control.skills.vla import GRIPPER, VlaSkill, VlaStopRule

from conftest import REPO

HOME = ScriptConfig().poses["home"]
ELBOW = "arm_elbow_flex.pos"


def test_rule_never_done_before_min_run_plus_still() -> None:
    rule = VlaStopRule(VlaRunConfig(), HOME)
    t, end = 0.0, None
    while end is None:                       # arm sits at home the whole time
        end = rule.update(t, HOME)
        t = round(t + 0.1, 3)
    assert end == "home" and t >= 4.0        # min_run 2 s, then still for 2 s


def test_rule_noise_below_tolerance_counts_as_still() -> None:
    rule = VlaStopRule(VlaRunConfig(), HOME)
    ends = [rule.update(i / 10, {**HOME, ELBOW: HOME[ELBOW] + (0.6 if i % 2 else -0.6)}) for i in range(60)]
    assert "home" in ends


def test_rule_timeout_near_home_is_done_far_is_timeout() -> None:
    cfg = VlaRunConfig()
    moving = [VlaStopRule(cfg, HOME), VlaStopRule(cfg, HOME)]
    near, far = None, None
    for i in range(int(cfg.attempt_timeout_s * 10) + 10):
        t = i / 10
        wobble = 5.0 * (1 if i % 2 else -1)   # never still
        near = near or moving[0].update(t, {**HOME, ELBOW: HOME[ELBOW] + wobble})
        far = far or moving[1].update(t, {**HOME, ELBOW: HOME[ELBOW] - 40 + wobble})
    assert near == "home" and far == "timeout"


class Port:
    dt = 0.1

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


class WanderThenHome:
    """Attempts listed in `wander`: True = wanders away and never returns; False = returns home, holding."""

    mock = True
    name = "scripted"

    def __init__(self, wander: bool) -> None:
        self.wander = wander

    def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
        out = dict(HOME)
        if self.wander or t < 3.0:
            out[ELBOW] = HOME[ELBOW] - 40.0
        out[GRIPPER] = 8.0                      # closed on an item
        return out


def run_pick(plan: list[bool]) -> dict[str, Any]:
    it = iter(plan)
    provider = SimpleNamespace(make=lambda kind, instr, params: WanderThenHome(next(it)))
    settings = SimpleNamespace(vla=provider, script=ScriptConfig(),
                               categories=CategoryMap.load(REPO / "configs" / "categories.yaml"))
    ctx = SkillContext("ex", "pick", "policy", None, lambda *_: None, lambda *_: None, None, robot=Port())
    return asyncio.run(VlaSkill("pick", settings).run(ctx, {"item_id": "blue_marker", "category": "markers"}))


def test_retry_after_wandering_then_success() -> None:
    out = run_pick([True, False])
    assert out["attempts"] == 2 and [t["ended"] for t in out["tries"]] == ["timeout", "home"]
    assert out["holding"]


def test_three_attempts_then_fail() -> None:
    with pytest.raises(SkillError, match="3 attempts"):
        run_pick([True, True, True])
