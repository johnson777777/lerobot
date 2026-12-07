"""Mock skill: sleeps with progress updates. Never touches a robot backend."""

from __future__ import annotations

import asyncio
import random
from typing import Any

from .base import SkillContext, SkillError


class MockSkill:
    operator_driven = False

    def __init__(self, min_duration_s: float, max_duration_s: float, progress_steps: int = 5) -> None:
        self.min_duration_s = min_duration_s
        self.max_duration_s = max(max_duration_s, min_duration_s)
        self.progress_steps = max(4, progress_steps)

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        if ctx.injected == "timeout":
            ctx.report_progress(0.0, "hanging (injected timeout, mock)")
            await asyncio.Event().wait()  # until the executor's timeout cancels us
        duration = random.uniform(self.min_duration_s, self.max_duration_s)
        steps = self.progress_steps
        fail_at = steps // 2 if ctx.injected == "fail" else None
        for i in range(1, steps + 1):
            await asyncio.sleep(duration / steps)
            if i == fail_at:
                raise SkillError("injected failure (mock)")
            ctx.report_progress(i / steps, f"{ctx.action_id} {i}/{steps} (mock)")
        return {"mock": True, "duration_s": round(duration, 3)}
