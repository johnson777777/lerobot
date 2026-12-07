"""Motion timeouts start at the first tick of the move, not at the (possibly old) latest perception.
Real robot 2026-12-07: in step mode the operator took ~13 s to answer Pass/Fail, and the following 22 cm
return_to_centre timed out after 1 s with the whole distance left."""

from __future__ import annotations

import math

import pytest
from lekiwi_control.core.config import CircleConfig
from lekiwi_control.geometry2d import Pose2, integrate
from lekiwi_control.navigation.motion import NavError, Perception, back_out, drive_straight


class FakePort:
    """Port whose latest perception is `stale_s` old; each act() advances the clock by dt and moves."""

    dt = 0.1

    def __init__(self, stale_s: float, moves: bool = True, pose: Pose2 | None = None) -> None:
        self.t = 1000.0
        self.moves = moves
        self.last = Perception(self.t - stale_s, pose or Pose2(0.2, 0.0, 0.0), None)  # stale: before the wait

    def latest(self) -> Perception:
        return self.last

    async def act(self, vx: float, vy: float, wz_deg_s: float, arm=None) -> Perception:
        self.t += self.dt
        odom = integrate(self.last.odom, vx, vy, math.radians(wz_deg_s), self.dt) if self.moves else self.last.odom
        self.last = Perception(self.t, odom, None)
        return self.last

    async def hold(self, seconds: float) -> Perception:
        return self.last


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_drive_straight_ignores_age_of_latest_perception() -> None:
    port = FakePort(stale_s=60.0)
    p = await drive_straight(port, -0.217, 0.08)  # 0.217 m back at 8 cm/s, latest perception 60 s old
    assert p.odom.x == pytest.approx(0.2 - 0.217, abs=0.006)


@pytest.mark.anyio
async def test_drive_straight_still_times_out_when_not_moving() -> None:
    port = FakePort(stale_s=0.0, moves=False)
    with pytest.raises(NavError, match="timed out"):
        await drive_straight(port, 0.1, 0.05)       # limit 0.1 / 0.05 * 3 + 5 = 11 s of ticks
    assert 10.9 < port.t - 1000.0 < 11.5


@pytest.mark.anyio
async def test_back_out_retraces_the_arrival_line() -> None:
    """Direct route: at a seat standoff (arrived along the ray), back straight to the via radius; no turn."""
    a = math.radians(-36)
    port = FakePort(stale_s=0.0, pose=Pose2(0.23 * math.cos(a), 0.23 * math.sin(a), a))
    out = await back_out(port, CircleConfig(), 0.12)
    o = port.last.odom
    assert out["how"] == "retrace"
    assert math.hypot(o.x, o.y) == pytest.approx(0.12, abs=0.007)
    assert o.yaw == pytest.approx(a, abs=1e-6)


@pytest.mark.anyio
async def test_back_out_faces_centre_when_line_misses_it() -> None:
    """Arrival line 0.3 m beside the centre: back to the closest approach, then face the centre and drive."""
    port = FakePort(stale_s=0.0, pose=Pose2(0.1, 0.3, 0.0))      # facing +x, centre behind-right
    out = await back_out(port, CircleConfig(), 0.12)
    o = port.last.odom
    assert out["how"] == "retrace+face"
    assert math.hypot(o.x, o.y) == pytest.approx(0.12, abs=0.01)


@pytest.mark.anyio
async def test_back_out_noop_inside_radius() -> None:
    port = FakePort(stale_s=0.0, pose=Pose2(0.05, 0.0, 1.0))
    assert (await back_out(port, CircleConfig(), 0.12))["how"] == "none"
    assert port.t == 1000.0
