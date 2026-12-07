"""View alignment (navigation/align.py): camera model round trip, real-demo targets, look-move on a fake robot."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest
from lekiwi_control.core.align_config import AlignConfig
from lekiwi_control.core.config import CircleConfig
from lekiwi_control.geometry2d import Pose2, integrate, to_frame
from lekiwi_control.navigation.align import Pinhole, align_view, move_for, target_point


def test_pinhole_round_trip():
    cfg = AlignConfig()
    for name in ("wrist", "front"):
        cam = Pinhole(cfg.cameras[name])
        for fwd, left in ((0.26, 0.0), (0.3, 0.05), (0.42, -0.08)):
            px = cam.pixel(fwd, left, 0.01)
            if px is None or not (0 <= px[0] <= 1 and 0 <= px[1] <= 1):
                continue
            back = cam.ground(*px, 0.01)
            assert back == pytest.approx((fwd, left), abs=2e-3)  # r rounded to 4 decimals


def test_pick_targets_match_the_real_grasp_distances():
    """The wrist targets (median box of the real demos) through the sim-calibrated camera land near the real grasp
    medians of the teammate's arena.py (screws 0.246, markers 0.262, tools 0.277 m ahead), roughly straight ahead."""
    cfg = AlignConfig()
    cam = Pinhole(cfg.cameras["wrist"])
    for cat, ref in (("screws", 0.246), ("markers", 0.262), ("tools", 0.277)):
        fwd, left = target_point(cfg.targets[f"pick/{cat}"], cam)
        assert abs(fwd - ref) < 0.03, (cat, fwd)
        assert abs(left) < 0.05, (cat, left)
    for cat in ("screws", "markers", "tools"):  # containers: near top rim 0.38-0.43 m ahead in the real demos
        fwd, _ = target_point(cfg.targets[f"place/{cat}"], Pinhole(cfg.cameras["front"]))
        assert 0.3 < fwd < 0.5, (cat, fwd)


@pytest.mark.parametrize("obj,order", [((0.30, 0.04), "turn_drive"), ((0.22, -0.03), "drive_turn")])
def test_move_for_brings_the_object_to_the_goal(obj, order):
    cfg = AlignConfig()
    goal = (0.26, 0.0)
    got, turn, drive = move_for(obj, goal, cfg)
    assert got == order
    x, y = obj
    for step in order.split("_"):
        if step == "turn":  # the base turns by `turn`: the object turns by -turn in the base frame
            c, s = math.cos(-turn), math.sin(-turn)
            x, y = c * x - s * y, s * x + c * y
        else:
            x -= drive
    assert (x, y) == pytest.approx(goal, abs=1e-9)
    assert order == "turn_drive" or drive < 0  # backward only before the turn (along the line driven in on)


class FakePort:
    """Base with exact odometry; the camera sees one object at a fixed world point (projected with the same model)."""

    dt = 0.1

    def __init__(self, obj_world, camera, z, half=0.01, noise_px=0.0):
        self.pose = Pose2(0.0, 0.0, 0.0)
        self.obj, self.camera, self.z, self.half = obj_world, camera, z, half
        self.cfg = CircleConfig(seat_yaw_tol_deg=0.5)
        self.state = SimpleNamespace(last_obs={camera: np.zeros((480, 640, 3), np.uint8)})
        self.t = 0.0
        self.moves = []

    def latest(self):
        return SimpleNamespace(t=self.t, odom=self.pose, guard_reasons=())

    async def act(self, vx, vy, wz):
        self.pose = integrate(self.pose, vx, vy, math.radians(wz), self.dt)
        self.t += self.dt
        self.moves.append((vx, wz))
        return self.latest()

    async def hold(self, seconds):
        return self.latest()

    def detect(self, cam, point):
        def fn(img, prompts):
            fwd, left = to_frame(self.pose, self.obj)
            px = cam.pixel(fwd, left, self.z)
            if px is None:
                return []
            u, v = px
            v0 = v if point == "top" else v - self.half
            return [{"label": prompts[0] if prompts else "x", "score": 0.9,
                     "box": (u - self.half, v0, u + self.half, v0 + 2 * self.half)}]
        return fn


@pytest.mark.parametrize("key,offset", [("pick/tools", (0.06, 0.05)), ("pick/markers", (-0.05, -0.05)),
                                        ("place/screws", (0.07, -0.04)), ("pick/screws", (0.0, 0.01)),
                                        ("pick/tools", (-0.07, 0.02))])
def test_align_view_on_a_fake_robot(key, offset):
    cfg = AlignConfig(enabled=True, snapshot_dir=None)
    tgt = cfg.targets[key]
    cam = Pinhole(cfg.cameras[tgt.camera])
    goal = target_point(tgt, cam)
    port = FakePort((goal[0] + offset[0], goal[1] + offset[1]), tgt.camera, tgt.z)
    out = asyncio.run(align_view(port, port.detect(cam, tgt.point), key, ["thing"], cfg, port.cfg))
    fwd, left = to_frame(port.pose, port.obj)
    err = math.hypot(fwd - goal[0], left - goal[1])
    if math.hypot(*offset) <= cfg.tol_m:  # within the demos' spread: left to the VLA
        assert out["status"] == "ok" and not port.moves
    else:
        assert out["status"] in ("aligned", "moved"), out
        assert err < cfg.tol_m, out


def test_align_view_not_found_does_not_move():
    cfg = AlignConfig(enabled=True, snapshot_dir=None)
    port = FakePort((5.0, 5.0), "wrist", 0.0)
    out = asyncio.run(align_view(port, lambda img, p: [], "pick/tools", [], cfg, port.cfg))
    assert out["status"] == "not_found" and not port.moves


def test_far_box_is_ignored():
    """A box farther than gate_m from the target point is another object: no move."""
    cfg = AlignConfig(enabled=True, snapshot_dir=None)
    tgt = cfg.targets["pick/tools"]
    cam = Pinhole(cfg.cameras["wrist"])
    goal = target_point(tgt, cam)
    port = FakePort((goal[0] + 0.0, goal[1] + 0.3), "wrist", tgt.z)
    out = asyncio.run(align_view(port, port.detect(cam, "centre"), "pick/tools", ["tool"], cfg, port.cfg))
    assert out["status"] == "not_found" and not port.moves


def test_wrong_frame_shape_is_not_used():
    """A wrist frame of another shape (e.g. the stock 90 deg rotation, 640x480 portrait) is not matched."""
    cfg = AlignConfig(enabled=True, snapshot_dir=None)
    port = FakePort((0.3, 0.0), "wrist", 0.0)
    import numpy as np  # noqa: PLC0415

    port.state.last_obs["wrist"] = np.zeros((640, 480, 3), np.uint8)
    out = asyncio.run(align_view(port, lambda img, p: [{"label": "x", "score": 1, "box": (0.2, 0.2, 0.3, 0.3)}],
                                 "pick/tools", [], cfg, port.cfg))
    assert out["status"] == "not_found" and "frame" in out["rounds"][0]["why"] and not port.moves


def test_snapshot_written(tmp_path):
    pytest.importorskip("cv2")
    cfg = AlignConfig(enabled=True, snapshot_dir=str(tmp_path))
    tgt = cfg.targets["pick/tools"]
    cam = Pinhole(cfg.cameras["wrist"])
    goal = target_point(tgt, cam)
    port = FakePort((goal[0] + 0.08, goal[1]), "wrist", tgt.z)
    out = asyncio.run(align_view(port, port.detect(cam, "centre"), "pick/tools", ["tool"], cfg, port.cfg))
    shots = sorted(tmp_path.glob("*.jpg"))
    assert shots and out["rounds"][0]["snapshot"].endswith(".jpg")
