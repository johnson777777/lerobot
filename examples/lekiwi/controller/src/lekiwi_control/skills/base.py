"""Skill interface.

`SkillContext` carries no backend handle: skills report progress and wait for
the operator through callbacks owned by the executor. Motor commands go only
through the executor/runtime ownership check: `classical` and `policy` skills get an
ownership-checked `robot` port (keep-in circle inside); mock skills get none, so they
have no code path to a robot backend.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol


class SkillError(Exception):
    """Skill finished unsuccessfully (item -> FAILED)."""


@dataclass(frozen=True, slots=True)
class SkillContext:
    execution_id: str
    action_id: str
    implementation: str
    injected: str | None  # dev fault injection: "fail" | "timeout" | None
    report_progress: Callable[[float, str], None]
    log: Callable[[str], None]
    wait_for_operator: Callable[[str], Awaitable[None]]
    # Ownership-checked base interface (navigation.RobotPort) for `classical` skills only,
    # and `policy` skills, on a running paraflex sim or an armed real robot. None otherwise.
    robot: Any = None
    # Unused here (kept for the executor's interface); never set for the real backend.
    sim: Any = None


class Skill(Protocol):
    operator_driven: bool  # True: no execution timeout, ends with operator_done

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]: ...
