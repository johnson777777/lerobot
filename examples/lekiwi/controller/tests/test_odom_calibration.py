"""Real backend odometry: per-axis scale, gap guard (lost motion disarms), observation-rate gate for arming.
Fake LeKiwi client and a controllable clock: no lerobot, no network."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fake_lekiwi import ARM_KEYS, FakeFactory
from lekiwi_control.backends.real import FPS_WINDOW_S, RealLeKiwiBackend
from lekiwi_control.core.config import OdomScale, RealConfig, RealMotionConfig, load_config
from lekiwi_control.core.errors import Conflict
from lekiwi_control.geometry2d import Pose2
from lekiwi_control.navigation.odom_calib import relative, scale_yaml, suggest_scale

REPO = Path(__file__).resolve().parents[1]
TEST_IP = "192.0.2.10"  # RFC 5737 documentation address, never routable


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def obs(vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> dict[str, float]:
    o = {k: float(i) for i, k in enumerate(ARM_KEYS)}
    o.update({"x.vel": vx, "y.vel": vy, "theta.vel": wz})
    return o


def cfg(**kw) -> RealConfig:
    motion = kw.pop("motion", RealMotionConfig(enabled=True))
    return RealConfig(remote_ip=TEST_IP, polling_hz=100, motion=motion, **kw)


@pytest.fixture
async def rig() -> AsyncIterator[tuple[RealLeKiwiBackend, FakeFactory, Clock]]:
    """Connected backend on a frozen clock; the fake stops producing so only the test's synthetic
    observations (recorded at chosen times) reach the odometry."""
    clock, f = Clock(), FakeFactory()
    b = RealLeKiwiBackend(cfg(min_obs_rate_hz=0, odom_scale=OdomScale(x=0.9, y=1.1, theta=1.05)), f, clock=clock)
    await b.connect()
    deadline = time.monotonic() + 2.0
    while not b._obs and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    f.clients[0].producing = False
    await asyncio.sleep(0.05)
    b._record(obs(), clock.t)  # odometry time origin
    try:
        yield b, f, clock
    finally:
        await b.disconnect()


def step(b: RealLeKiwiBackend, clock: Clock, dt: float, **vel: float) -> None:
    clock.t += dt
    b._record(obs(**vel), clock.t)


# ---------------------------------------------------------------- scale
@pytest.mark.anyio
async def test_odometry_scale_per_axis(rig) -> None:
    b, _, clock = rig
    x0 = b._odom
    for _ in range(10):
        step(b, clock, 0.1, vx=0.05)        # 0.05 m/s for 1 s, reported
    assert b._odom.x - x0.x == pytest.approx(0.9 * 0.05, rel=1e-6)
    y0 = b._odom.y
    for _ in range(10):
        step(b, clock, 0.1, vy=0.05)
    assert b._odom.y - y0 == pytest.approx(1.1 * 0.05, rel=1e-3)
    yaw0 = b._odom.yaw
    for _ in range(10):
        step(b, clock, 0.1, wz=20.0)        # 20 deg/s for 1 s
    assert math.degrees(b._odom.yaw - yaw0) == pytest.approx(1.05 * 20.0, rel=1e-6)
    assert b.snapshot()["base_odom"]["yaw_rad"] == pytest.approx(b._odom.yaw)


# ------------------------------------------------------------- gap guard
@pytest.mark.anyio
async def test_gap_while_moving_disarms_on_next_command(rig) -> None:
    b, f, clock = rig
    b.arm()
    await b.send_action({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    step(b, clock, 0.05, vx=0.05)
    x_before = b._odom.x
    step(b, clock, 0.6, vx=0.05)            # 0.6 s without observations while driving: motion lost
    assert b._odom.x == x_before            # not integrated
    assert b.robot_state()["odom_gap_s"] == pytest.approx(0.6)
    n = len(f.sent_actions)
    with pytest.raises(Conflict, match="observation gap"):
        await b.send_action({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    assert not b.armed
    assert all(a["x.vel"] == 0.0 for a in f.sent_actions[n:])  # only the disarm's zero command
    b.arm()                                  # re-arming clears the flag
    assert b.robot_state()["odom_gap_s"] is None


@pytest.mark.anyio
async def test_gap_while_standing_still_is_harmless(rig) -> None:
    b, f, clock = rig
    b.arm()
    await b.send_action({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    step(b, clock, 0.05, vx=0.05)
    await b.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    step(b, clock, 0.1)                       # stopped
    step(b, clock, 2.0)                       # long gap (e.g. waiting for the operator), standing still
    step(b, clock, 0.05)
    assert b.robot_state()["odom_gap_s"] is None
    await b.send_action({"x.vel": 0.02, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    assert b.armed and f.sent_actions[-1]["x.vel"] == 0.02


@pytest.mark.anyio
async def test_gap_with_wheel_jitter_while_commanded_still_is_harmless(rig) -> None:
    """Real run 2026-12-09: VLA grab, base at zero for 13 s, a 0.21 s gap disarmed on wheel-reading jitter."""
    b, _, clock = rig
    b.arm()
    await b.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    step(b, clock, 1.0)                                   # the host has long stopped the base
    step(b, clock, 0.05, vx=0.002, wz=0.5)                # jitter while the arm moves
    step(b, clock, 0.21, vx=-0.003, wz=-0.4)              # observation gap
    assert b.robot_state()["odom_gap_s"] is None
    await b.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    assert b.armed


@pytest.mark.anyio
async def test_gap_right_after_a_move_command_counts_as_moving(rig) -> None:
    """The host keeps executing the last command for 0.5 s even if the reported velocity is still 0."""
    b, _, clock = rig
    b.arm()
    await b.send_action({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
    step(b, clock, 0.5)                       # gap starts right after the command, velocities read 0
    with pytest.raises(Conflict, match="observation gap"):
        await b.send_action({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, "ex")


@pytest.mark.anyio
async def test_gap_while_not_armed_is_ignored(rig) -> None:
    b, _, clock = rig
    step(b, clock, 1.0, vx=0.05)
    assert b.robot_state()["odom_gap_s"] is None


# ------------------------------------------------------------- rate gate
@pytest.mark.anyio
async def test_arming_refused_on_slow_link() -> None:
    clock, f = Clock(), FakeFactory()
    b = RealLeKiwiBackend(cfg(min_obs_rate_hz=25), f, clock=clock)
    await b.connect()
    try:
        deadline = time.monotonic() + 2.0
        while not b._obs and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        f.clients[0].producing = False
        await asyncio.sleep(0.05)
        assert b.arm_reason() is None         # inside the first rate window: not judged yet
        for _ in range(int(FPS_WINDOW_S * 3)):  # 3 Hz for one window
            step(b, clock, 1 / 3)
        reason = b.arm_reason()
        assert reason is not None and "observation rate" in reason
        with pytest.raises(Conflict, match="observation rate"):
            b.arm()
        for _ in range(int(FPS_WINDOW_S * 30)):  # 30 Hz again
            step(b, clock, 1 / 30)
        assert b.arm_reason() is None
    finally:
        await b.disconnect()
    assert f.sent_actions == []


# ------------------------------------------------------------- config + calibration math
def test_defaults_and_yaml(tmp_path: Path) -> None:
    c = load_config(REPO / "configs" / "default.yaml", use_local=False)
    assert c.real.motion.max_obs_age_s <= c.real.odom_max_gap_s
    assert c.real.odom_scale == OdomScale()
    assert c.real.min_obs_rate_hz == 25
    c2 = load_config(REPO / "configs" / "default.yaml", use_local=False,
                     overrides={"real": {"odom_scale": {"x": 0.97, "y": 1.1, "theta": 1.05}}})
    assert (c2.real.odom_scale.x, c2.real.odom_scale.y, c2.real.odom_scale.theta) == (0.97, 1.1, 1.05)
    with pytest.raises(ValueError):
        OdomScale(x=3.0)                      # a typo, not a calibration


def test_relative_and_suggest_scale() -> None:
    r = relative(Pose2(1.0, 1.0, math.pi / 2), Pose2(1.0, 1.2, math.pi / 2 + 0.1))
    assert (r.x, r.y, r.yaw) == pytest.approx((0.2, 0.0, 0.1))
    # 2026-12-07 creep test: tape vs raw odometry (mm, deg)
    s = suggest_scale({"x": [(54.7, 55.0), (51.7, -55.0)], "y": [(54.9, 50.0)], "theta": [(30.0, 28.6)]})
    assert s == {"x": pytest.approx(0.967, abs=1e-3), "y": pytest.approx(1.098, abs=1e-3),
                 "theta": pytest.approx(1.049, abs=1e-3)}
    assert suggest_scale({"x": [(100.0, 50.0)]}, current={"x": 0.5})["x"] == 1.0  # already scaled odometry
    assert suggest_scale({})["y"] is None
    assert scale_yaml({"x": 0.967, "y": None, "theta": 1.049}) == "real:\n  odom_scale: {x: 0.967, y: 1.0, theta: 1.049}"
