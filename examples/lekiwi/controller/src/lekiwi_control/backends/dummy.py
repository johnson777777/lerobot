"""Dummy backend: no hardware. Integrates a fake planar pose from base commands."""

from __future__ import annotations

import math
import time

from .base import BackendStatus, CommandToken, Observation, RobotAction


class DummyBackend:
    name = "dummy"

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._connected = True
        self._pose = {"x_m": 0.0, "y_m": 0.0, "theta_rad": 0.0}  # dummy odometry frame, not the table frame
        self._vel = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        self._expires_at = 0.0
        self._last_t = clock()
        self.commands_received = 0

    def _integrate(self) -> None:
        now = self._clock()
        active_until = min(now, self._expires_at)
        dt = max(0.0, active_until - self._last_t)
        if dt > 0:
            th = self._pose["theta_rad"]
            vx, vy = self._vel["x.vel"], self._vel["y.vel"]
            self._pose["x_m"] += (vx * math.cos(th) - vy * math.sin(th)) * dt
            self._pose["y_m"] += (vx * math.sin(th) + vy * math.cos(th)) * dt
            self._pose["theta_rad"] += math.radians(self._vel["theta.vel"]) * dt
        if now >= self._expires_at:
            self._vel = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        self._last_t = now

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def get_observation(self) -> Observation:
        self._integrate()
        return {**self._vel, "dummy_pose": dict(self._pose)}

    async def send_action(self, action: RobotAction, owner: CommandToken, ttl_s: float | None = None) -> None:
        if not owner:
            raise PermissionError("command without owner token")
        self._integrate()
        self._vel = {k: float(action.get(k, 0.0)) for k in ("x.vel", "y.vel", "theta.vel")}
        self._expires_at = self._clock() + (ttl_s if ttl_s is not None else 0.0)
        self.commands_received += 1

    async def stop(self) -> None:
        self._integrate()
        self._vel = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        self._expires_at = 0.0

    def pose(self) -> dict[str, float]:
        self._integrate()
        return dict(self._pose)

    def get_status(self) -> BackendStatus:
        return BackendStatus(backend="dummy", connected=self._connected, note="Dummy backend: no hardware")

    def capabilities(self) -> set[str]:
        return {"base"}
