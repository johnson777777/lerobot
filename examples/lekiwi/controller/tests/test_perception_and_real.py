"""Perception types, keep-in circle, live port odometry / ownership, and the gated real
backend (base, gripper, whole arm). Fakes only: passing proves control logic, not robot success.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO, make_config
from fake_lekiwi import ARM_KEYS, FakeFactory

from lekiwi_control.backends.real import ReadOnlyError, RealLeKiwiBackend
from lekiwi_control.core.config import (
    BaseLimits,
    CircleConfig,
    RealConfig,
    RealMotionConfig,
)
from lekiwi_control.core.errors import Conflict, InvalidInput
from lekiwi_control.geometry2d import Pose2
from lekiwi_control.navigation.live_port import LiveCirclePort, LiveCircleState
from lekiwi_control.perception.camera_model import CameraModel
from lekiwi_control.perception.detections import CategoryMap, Detection, pixel_bearing
from lekiwi_control.safety.keep_in import KeepInCircle, KeepInConfig

pytestmark = pytest.mark.anyio
CATS = CategoryMap.load(REPO / "configs" / "categories.yaml")

# ------------------------------------------------------------------ perception
def test_category_map() -> None:
    assert CATS.classify("Marker") == ("item", "markers")
    assert CATS.classify("white bin") == ("home", "markers")
    assert CATS.classify("unicorn") == ("item", None)
    assert CATS.home_for("screws").name == "green_box"
    assert CATS.home_for("tools").name == "blue_box"
    assert set(CATS.categories) == {"markers", "tools", "screws"}
    assert "green box" in CATS.label_vocabulary()
    # the contest task set, word for word (policy instructions)
    assert [CATS.instruction("pick", c) for c in ("screws", "tools", "markers")] == [
        "Grab the screw", "Pick up the tool", "Grasp the marker"]
    assert [CATS.instruction("place", c) for c in ("screws", "tools", "markers")] == [
        "Place the screw in the green box", "Place the tool in the blue box", "Place the marker in the white bin"]
    assert CATS.instruction("pick", None) is None
    assert CATS.annotate("unicorn", (0, 0, 1, 1)) is None


def test_pixel_bearing_signs() -> None:
    assert pixel_bearing(0.5, 100) == 0.0
    assert pixel_bearing(0.0, 100) == pytest.approx(math.radians(50))   # left edge = +half FOV
    assert pixel_bearing(1.0, 100) == pytest.approx(-math.radians(50))


def test_camera_model_box_moves_down_as_object_nears() -> None:
    cam = CameraModel()
    bottoms = [cam.box_of((x, 0.0), 0.025, 0.05)[3] for x in (0.6, 0.45, 0.33)]
    assert bottoms == sorted(bottoms)                  # nearer -> lower in the image
    assert cam.box_of((-0.3, 0.0), 0.025, 0.05) is None  # behind
    left = cam.box_of((0.4, 0.1), 0.025, 0.05)
    assert left is not None and (left[0] + left[2]) / 2 < 0.5  # +y (left) -> left half of the image


# ------------------------------------------------------------------ keep-in
def test_keep_in_circle() -> None:
    k = KeepInCircle(KeepInConfig(radius_m=0.5, slow_band_m=0.1, dt_s=0.1))
    assert k.filter((0.1, 0.0, 0.0), Pose2(0.1, 0.0, 0.0)) == ((0.1, 0.0, 0.0), [])      # well inside
    out, r = k.filter((0.1, 0.0, 10.0), Pose2(0.5, 0.0, 0.0))                              # on the boundary, outward
    assert r == ["keep_in_stop"] and out[0] == pytest.approx(0.0) and out[2] == 10.0       # rotation kept
    out, r = k.filter((-0.1, 0.0, 0.0), Pose2(0.5, 0.0, 0.0))                              # inward allowed
    assert r == [] and out[0] == -0.1
    out, r = k.filter((0.1, 0.0, 0.0), Pose2(0.45, 0.0, 0.0))                              # slow band
    assert r == ["keep_in_slow"] and 0.0 < out[0] < 0.1
    out, r = k.filter((0.0, 0.1, 0.0), Pose2(0.5, 0.0, -math.pi / 2))                      # body +y = world +x
    assert r == ["keep_in_stop"] and abs(out[1]) < 1e-9
    out, _ = k.filter((0.0, 0.1, 0.0), Pose2(0.5, 0.0, 0.0))                               # tangential kept
    assert out[1] == pytest.approx(0.1)


# ------------------------------------------------------------------ stop rules
def _det(bottom: float, cx: float = 0.5, top: float | None = None) -> Detection:
    top = bottom - 0.1 if top is None else top
    return Detection("pen", "stationery", "item", (cx - 0.05, top, cx + 0.05, bottom))



# ------------------------------------------------------------- live port
class FakeStream:
    """Streaming backend: integrates commanded velocity, reports it as measured velocity."""

    def __init__(self) -> None:
        self.cmd = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        self.sent: list[dict] = []
        self.age_s: float | None = 0.01
        self.stopped = 0
        self.dets: list[dict] = []

    async def send_action(self, action: dict, owner: str, ttl_s: float | None = None) -> None:
        self.cmd = dict(action)
        self.sent.append(dict(action))

    async def get_observation(self) -> dict:
        return {**self.cmd, "front_detections": self.dets}

    async def stop(self) -> None:
        self.stopped += 1


async def test_live_port_odometry_keep_in_and_ownership() -> None:
    cfg = CircleConfig(keep_in_radius_m=0.2, keep_in_slow_band_m=0.0, control_hz=30)
    fb = FakeStream()
    fb.dets = [{"label": "pen", "kind": "item", "category": "stationery", "box": [0.4, 0.5, 0.5, 0.6]}]
    owner = ["ex-1"]
    port = LiveCirclePort(fb, LiveCircleState(cfg, 1 / 30), lambda: owner[0], cfg,
                          BaseLimits(max_vx_m_s=0.1, max_vy_m_s=0.1, max_wz_deg_s=30, max_ttl_ms=500),
                          CATS, lambda kind: None, control_hz=30,
                          clock=lambda: len(fb.sent) / 30)  # deterministic: one tick per command
    p, reasons = None, set()
    for _ in range(120):
        p = await port.act(0.5, 0.0, 0.0)          # clamped to 0.1 m/s
        reasons |= set(p.guard_reasons)
    assert all(abs(a["x.vel"]) <= 0.1 + 1e-9 for a in fb.sent)
    assert p is not None and p.odom.x == pytest.approx(0.2, abs=0.02)  # held at the keep-in radius
    assert reasons & {"keep_in_stop", "keep_in_slow"}
    assert p.frame.boxes[0].label == "pen"
    owner[0] = None
    with pytest.raises(PermissionError):
        await port.act(0.0, 0.0, 0.0)
    owner[0] = "ex-1"
    fb.age_s = 5.0
    from lekiwi_control.navigation.motion import NavError

    with pytest.raises(NavError):
        await port.act(0.0, 0.0, 0.0)
    assert fb.stopped == 1


# ------------------------------------------------------------- real: gated motion
def real_backend(factory: FakeFactory, enabled: bool) -> RealLeKiwiBackend:
    cfg = RealConfig(remote_ip="192.0.2.10", polling_hz=100, stale_after_s=0.3,
                     motion=RealMotionConfig(enabled=enabled, max_vx_m_s=0.05, max_obs_age_s=0.3))
    return RealLeKiwiBackend(cfg, factory)


async def wait_fresh(b: RealLeKiwiBackend) -> None:
    for _ in range(200):
        if b.fresh and all(k in b._obs for k in ARM_KEYS):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("no fresh observation")


async def test_real_read_only_unless_enabled_and_armed() -> None:
    f = FakeFactory()
    b = real_backend(f, enabled=False)
    await b.connect()
    try:
        await wait_fresh(b)
        with pytest.raises(ReadOnlyError):
            await b.send_action({"x.vel": 0.01, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        with pytest.raises(Conflict):
            b.arm()
        await b.stop()
        assert f.sent_actions == []  # still strictly read-only
    finally:
        await b.disconnect()
    assert f.sent_actions == []


async def test_real_armed_sends_base_with_arm_hold_and_clamps() -> None:
    f = FakeFactory()
    b = real_backend(f, enabled=True)
    await b.connect()
    try:
        await wait_fresh(b)
        b.arm()
        await b.send_action({"x.vel": 0.5, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        a = f.sent_actions[-1]
        assert a["x.vel"] == 0.05                          # clamped to real.motion
        assert set(ARM_KEYS) <= set(a)                     # arm held at its observed positions
        with pytest.raises(InvalidInput):
            await b.send_action({"arm_gripper.pos": 10.0}, "ex")  # arm keys never commanded
        n = len(f.sent_actions)
        await b.stop()
        assert len(f.sent_actions) == n + 1 and f.sent_actions[-1]["x.vel"] == 0.0
        f.clients[0].producing = False                     # link stalls -> stale -> refuse + disarm
        await asyncio.sleep(0.4)
        with pytest.raises(Conflict):
            await b.send_action({"x.vel": 0.01, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        assert not b.armed
    finally:
        await b.disconnect()


async def test_real_gripper_gate_clamp_and_hold() -> None:
    """Dry-run gripper (2026-12-07): only arm_gripper.pos, only when enabled AND a range is set,
    clamped into the range; later base commands hold the last COMMANDED gripper value."""
    f = FakeFactory()
    cfg = RealConfig(remote_ip="192.0.2.10", polling_hz=100, stale_after_s=0.3,
                     motion=RealMotionConfig(enabled=True, max_obs_age_s=0.3, gripper_enabled=True))
    b = RealLeKiwiBackend(cfg, f)
    await b.connect()
    try:
        await wait_fresh(b)
        b.arm()
        with pytest.raises(InvalidInput, match="gripper_range"):     # enabled but no range: refused
            await b.send_action({"arm_gripper.pos": 50.0}, "ex")
        assert f.sent_actions == []
        cfg.motion.gripper_range = (2.0, 60.0)
        await b.send_action({"arm_gripper.pos": 95.0}, "ex")
        observed = {k: f.sent_actions[-1][k] for k in ARM_KEYS if k != "arm_gripper.pos"}
        assert f.sent_actions[-1]["arm_gripper.pos"] == 60.0              # clamped to the range
        await b.send_action({"x.vel": 0.01, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        assert f.sent_actions[-1]["arm_gripper.pos"] == 60.0              # held at the commanded value
        assert {k: f.sent_actions[-1][k] for k in observed} == observed  # other joints: observed hold
        with pytest.raises(InvalidInput):
            await b.send_action({"arm_elbow_flex.pos": 10.0}, "ex")       # other arm joints: never
        with pytest.raises(InvalidInput):
            await b.send_action({"arm_gripper.pos": float("nan")}, "ex")
    finally:
        await b.disconnect()
    f2 = FakeFactory()
    b2 = real_backend(f2, enabled=True)                                  # gripper not enabled
    await b2.connect()
    try:
        await wait_fresh(b2)
        b2.arm()
        with pytest.raises(InvalidInput, match="gripper_enabled"):
            await b2.send_action({"arm_gripper.pos": 10.0}, "ex")
        assert f2.sent_actions == []
    finally:
        await b2.disconnect()


async def test_real_whole_arm_gate_step_limit_and_hold() -> None:
    """VLA runs / arm poses (gate 4): every arm joint only with motion.arm_enabled; each target at most
    arm_max_step_deg from the observed position; base commands then hold the last COMMANDED joints."""
    f = FakeFactory()
    cfg = RealConfig(remote_ip="192.0.2.10", polling_hz=100, stale_after_s=0.3,
                     motion=RealMotionConfig(enabled=True, max_obs_age_s=0.3, arm_enabled=True, arm_max_step_deg=10.0))
    b = RealLeKiwiBackend(cfg, f)
    await b.connect()
    try:
        await wait_fresh(b)
        b.arm()
        obs = await b.get_observation()
        elbow = float(obs["arm_elbow_flex.pos"])
        await b.send_action({"arm_elbow_flex.pos": elbow + 50.0, "arm_gripper.pos": 120.0}, "ex")
        sent = f.sent_actions[-1]
        assert sent["arm_elbow_flex.pos"] == pytest.approx(elbow + 10.0)   # step-limited
        assert sent["arm_gripper.pos"] == 100.0                            # no range set: 0..100
        assert sent["x.vel"] == 0.0
        await b.send_action({"x.vel": 0.01, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        assert f.sent_actions[-1]["arm_elbow_flex.pos"] == pytest.approx(elbow + 10.0)  # commanded goal held
        with pytest.raises(InvalidInput):
            await b.send_action({"arm_elbow_flex.pos": float("inf")}, "ex")
        b.cfg.motion.arm_max_step_deg = None                               # no limit: the target as sent
        await b.send_action({"arm_elbow_flex.pos": elbow + 50.0}, "ex")
        assert f.sent_actions[-1]["arm_elbow_flex.pos"] == pytest.approx(elbow + 50.0)
        b.cfg.motion.arm_max_step_deg = 10.0
        b.arm()                                                            # re-arming forgets the goals
        await b.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, "ex")
        assert f.sent_actions[-1]["arm_elbow_flex.pos"] == pytest.approx(elbow)
    finally:
        await b.disconnect()
    f2 = FakeFactory()
    b2 = real_backend(f2, enabled=True)                                    # arm not enabled
    await b2.connect()
    try:
        await wait_fresh(b2)
        b2.arm()
        with pytest.raises(InvalidInput, match="arm_enabled"):
            await b2.send_action({"arm_elbow_flex.pos": 10.0}, "ex")
        assert f2.sent_actions == []
    finally:
        await b2.disconnect()

def test_real_arm_api_and_classical_gate(tmp_path: Path) -> None:
    from conftest import wait_until
    from fastapi.testclient import TestClient

    from lekiwi_control.api.app import create_app

    f = FakeFactory()
    cfg = make_config(tmp_path, poc=False, controller="human",
                      real={"remote_ip": "192.0.2.10", "polling_hz": 100, "stale_after_s": 0.3,
                            "motion": {"enabled": True}})
    with TestClient(create_app(cfg, real_client_factory=f)) as c:
        assert c.post("/api/environment/select", json={"environment": "real"}).status_code == 200
        go = {"action_id": "go_to_slot", "parameters": {"seat": "screw_1"}, "implementation": "classical"}
        r = c.post("/api/queue", json=go)
        assert r.status_code == 409                       # not armed: classical refused
        assert c.post("/api/robot/arm").status_code == 409  # not connected
        assert c.post("/api/robot/connect").status_code == 200
        wait_until(lambda: c.get("/api/robot/state").json()["connected"])
        r = c.post("/api/robot/arm")
        assert r.status_code == 200 and r.json()["armed"] is True
        assert c.get("/api/status").json()["armed"] is True
        r = c.post("/api/queue", json=go)
        assert r.status_code == 200, r.text
        assert c.post("/api/execution/stop").status_code == 200   # Stop disarms
        wait_until(lambda: c.get("/api/status").json()["armed"] is False)
        assert all(a["x.vel"] == 0.0 for a in f.sent_actions)     # only zero commands were sent here


async def test_real_safety_off_sends_commands_as_given() -> None:
    """real.safety false (operator's choice): no clamping, and a stale observation neither disarms nor refuses."""
    f = FakeFactory()
    cfg = RealConfig(remote_ip="192.0.2.10", polling_hz=100, stale_after_s=0.3, safety=False,
                     motion=RealMotionConfig(enabled=True, max_vx_m_s=0.05, max_obs_age_s=0.3, arm_enabled=True,
                                             gripper_range=(2.0, 60.0), arm_max_step_deg=10.0))
    b = RealLeKiwiBackend(cfg, f)
    await b.connect()
    try:
        await wait_fresh(b)
        b.arm()
        elbow = float((await b.get_observation())["arm_elbow_flex.pos"])
        f.clients[-1].producing = False                                    # the link stops delivering
        await asyncio.sleep(0.5)
        await b.send_action({"x.vel": 0.4, "y.vel": 0.0, "theta.vel": 0.0, "arm_elbow_flex.pos": elbow + 50.0,
                             "arm_gripper.pos": 95.0}, "ex")
        sent = f.sent_actions[-1]
        assert b.armed and sent["x.vel"] == 0.4                            # not clamped to 0.05, not disarmed
        assert sent["arm_elbow_flex.pos"] == pytest.approx(elbow + 50.0) and sent["arm_gripper.pos"] == 95.0
    finally:
        await b.disconnect()
