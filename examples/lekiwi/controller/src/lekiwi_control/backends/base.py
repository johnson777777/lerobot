"""Robot backend protocol (docs/CONTRACTS.md section 3) and shared command clamp."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..core.config import BaseLimits

CommandToken = str
Observation = dict[str, Any]
RobotAction = Mapping[str, float]


@dataclass(frozen=True)
class BackendStatus:
    backend: str
    connected: bool
    note: str

    def as_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "connected": self.connected, "note": self.note}


@runtime_checkable
class RobotBackend(Protocol):
    name: str

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def get_observation(self) -> Observation: ...
    async def send_action(self, action: RobotAction, owner: CommandToken, ttl_s: float | None = None) -> None: ...
    async def stop(self) -> None: ...
    def get_status(self) -> BackendStatus: ...
    def capabilities(self) -> set[str]: ...


@dataclass(frozen=True)
class BaseCommand:
    vx: float  # m/s, body frame
    vy: float  # m/s, body frame
    wz: float  # deg/s
    ttl_ms: int

    def as_action(self) -> dict[str, float]:
        # LeRobot LeKiwi base keys (CONTRACTS.md section 4; verify on hardware)
        return {"x.vel": self.vx, "y.vel": self.vy, "theta.vel": self.wz}


def _clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def clamp_base_command(vx: float, vy: float, wz: float, ttl_ms: int, limits: BaseLimits) -> tuple[BaseCommand, bool]:
    cmd = BaseCommand(
        vx=_clip(vx, limits.max_vx_m_s),
        vy=_clip(vy, limits.max_vy_m_s),
        wz=_clip(wz, limits.max_wz_deg_s),
        ttl_ms=min(ttl_ms, limits.max_ttl_ms),
    )
    clamped = (cmd.vx, cmd.vy, cmd.wz, cmd.ttl_ms) != (vx, vy, wz, ttl_ms)
    return cmd, clamped
