"""Teleop / manual skills: the operator does the work and clicks Done."""

from __future__ import annotations

from typing import Any

from .base import SkillContext, SkillError


class OperatorSkill:
    operator_driven = True

    def __init__(self, kind: str) -> None:
        self.kind = kind  # "teleop" (leader arm) or "manual" (base jog via /api/base/command)

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        if ctx.injected == "fail":
            raise SkillError("injected failure")
        hint = "jog the base, then click Done" if self.kind == "manual" else "teleoperate, then click Done"
        await ctx.wait_for_operator(f"{ctx.action_id}: {hint}")
        return {"operator": self.kind}


class PolicySkill:
    operator_driven = False

    def __init__(self, checkpoint: str | None) -> None:
        self.checkpoint = checkpoint

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        raise SkillError(f"policy runner not implemented in PoC (checkpoint {self.checkpoint!r})")
