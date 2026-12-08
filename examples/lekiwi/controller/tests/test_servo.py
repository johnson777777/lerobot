"""Visual-servo mission (src/lekiwi_control/servo) on a fake 2-D world: exact odometry, a detector that projects the
objects through the same camera models, a fake VLA. Checks the logic (servo convergence, the divergence guard, the
sorted filter, the whole loop), not the real robot."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lekiwi_control.core.align_config import FRONT, WRIST_HOME, CameraModelConfig
from lekiwi_control.core.config import CircleConfig, MockConfig, ScriptConfig, VlaRunConfig
from lekiwi_control.core.errors import Conflict
from lekiwi_control.geometry2d import Pose2, integrate, to_frame
from lekiwi_control.navigation.align import Pinhole
from lekiwi_control.navigation.motion import Perception
from lekiwi_control.perception.detections import CategoryMap
from lekiwi_control.servo.config import COMP_START_POSE, ServoConfig
from lekiwi_control.servo.mission import ServoMission
from lekiwi_control.servo.servo import Eyes, RunLog, ServoError, approach_item, pixel_servo, track
from lekiwi_control.servo.vision import Det, Sighting, WorldMap, confirm, floor_item, in_container, typed
from lekiwi_control.skills import SkillSettings

ROOT = Path(__file__).resolve().parents[1]
GRIP = "arm_gripper.pos"
RIM = 0.08
GRAB_AT = (0.26, -0.03)   # floor point (base frame) of the test grab goal
BOX_AT = 0.42             # box centre this far ahead at the test place goal


def goals_from_model() -> dict[str, Any]:
    """Pixel goals consistent with the camera models (the real ones come from the demos)."""
    wrist, front = Pinhole(CameraModelConfig(**WRIST_HOME)), Pinhole(CameraModelConfig(**FRONT))
    gu, gv = wrist.pixel(GRAB_AT[0], GRAB_AT[1], 0.01)
    pu, pv = front.pixel(BOX_AT - 0.08, 0.0, RIM)
    return {c: {"grab": {"camera": "wrist", "u": gu, "v": gv, "tol": 0.03, "measured": True},
                "place": {"camera": "front", "point": "top", "u": pu, "v": pv, "tol": 0.03, "z": RIM, "measured": True},
                "holding_min": 4.0} for c in ("markers", "screws", "tools")}


def servo_cfg(**kw: Any) -> ServoConfig:
    return ServoConfig(goals=goals_from_model(), **kw)


@dataclass
class Obj:
    label: str
    xy: tuple[float, float]
    state: str = "floor"   # floor | held | sorted


@dataclass
class World:
    items: list[Obj]
    boxes: dict[str, tuple[float, float]] = field(default_factory=dict)
    pose: Pose2 = Pose2(0.0, 0.0, 0.0)
    arm: dict[str, float] = field(default_factory=lambda: dict(COMP_START_POSE))
    t: float = 0.0


class FakePort:
    def __init__(self, world: World, odom_scale: float = 1.0, fence_m: float = 3.0, fail_after: int | None = None
                 ) -> None:
        self.fence, self.fail_after, self.acts = fence_m, fail_after, 0
        self.w = world
        self.cfg = CircleConfig(keep_in_radius_m=3.0)
        self.dt = 0.1
        self.odom = Pose2(0.0, 0.0, 0.0)
        self.scale = odom_scale
        self.state = type("S", (), {})()
        self._obs()

    def clock(self) -> float:
        return self.w.t

    def _obs(self) -> None:
        self.state.last_obs = {"front": np.zeros((480, 640, 3), np.uint8), "wrist": np.zeros((480, 640, 3), np.uint8),
                               "sim_time_s": self.w.t, **self.w.arm}

    def latest(self) -> Perception:
        return Perception(self.w.t, self.odom, None)

    def arm_state(self) -> dict[str, float]:
        return dict(self.w.arm)

    async def act(self, vx: float, vy: float, wz: float, arm: dict[str, float] | None = None) -> Perception:
        await asyncio.sleep(0.002)  # yield like LivePort.act (asyncio.sleep(dt)): detection on the move runs meanwhile
        self.acts += 1
        if self.fail_after is not None and self.acts > self.fail_after:
            raise Conflict("observations stale (0.5 s): disarmed")
        vx, wz = max(-0.1, min(0.1, vx)), max(-30.0, min(30.0, wz))
        nxt = integrate(self.odom, vx, vy, math.radians(wz), self.dt)
        if math.hypot(nxt.x, nxt.y) > self.fence and math.hypot(nxt.x, nxt.y) > math.hypot(self.odom.x, self.odom.y):
            self.w.t += self.dt  # keep-in fence: the outward part of the command is dropped
            self._obs()
            return Perception(self.w.t, self.odom, None, ("keep_in_stop",))
        self.w.pose = integrate(self.w.pose, vx * self.scale, vy, math.radians(wz), self.dt)
        self.odom = nxt
        held = [o for o in self.w.items if o.state == "held"]
        if arm:
            self.w.arm.update({k: float(v) for k, v in arm.items()})
            if held:  # the jaw stops on the item: closing reads the item's width
                self.w.arm[GRIP] = max(self.w.arm[GRIP], 7.0)
        self.w.t += self.dt
        for o in held:
            o.xy = (self.w.pose.x, self.w.pose.y)
        self._obs()
        return self.latest()

    async def hold(self, seconds: float) -> Perception:
        for _ in range(max(1, round(seconds / self.dt))):
            await self.act(0.0, 0.0, 0.0)
        return self.latest()


class FakeDetector:
    """Projects the world through the camera models. flip_wrist: the wrist image mirrored top-bottom (a camera
    mounted the other way round than the model says)."""

    def __init__(self, world: World, cfg: ServoConfig, flip_wrist: bool = False) -> None:
        self.w, self.cfg, self.flip = world, cfg, flip_wrist
        self.front, self.wrist = Pinhole(cfg.cameras["front"]), Pinhole(cfg.cameras["wrist"])

    def _rel(self, xy: tuple[float, float]) -> tuple[float, float]:
        return to_frame(self.w.pose, xy)

    def detect_many(self, images: list[Any]) -> list[list[dict[str, Any]]]:
        front, wrist = [], []
        for o in self.w.items:
            if o.state != "floor":
                continue
            f, l_ = self._rel(o.xy)
            if f <= 0.05:
                continue
            near, far = self.front.pixel(f - 0.01, l_, 0.0), self.front.pixel(f + 0.01, l_, 0.02)
            if near and far and 0 <= near[0] <= 1 and 0 <= near[1] <= 1:
                front.append({"label": o.label, "score": 0.9,
                              "box": (near[0] - 0.02, far[1], near[0] + 0.02, near[1])})
            p = self.wrist.pixel(f, l_, 0.01)
            if p and 0.03 <= p[0] <= 0.97 and 0.03 <= p[1] <= 0.97:
                v = 1 - p[1] if self.flip else p[1]
                wrist.append({"label": o.label, "score": 0.9, "box": (p[0] - 0.03, v - 0.03, p[0] + 0.03, v + 0.03)})
        for label, xy in self.w.boxes.items():
            f, l_ = self._rel(xy)
            if f <= 0.12:
                continue
            top = self.front.pixel(f - 0.08, l_, RIM)
            bl, br = self.front.pixel(f - 0.08, l_ + 0.12, 0.0), self.front.pixel(f - 0.08, l_ - 0.12, 0.0)
            if top is None or not 0 <= top[0] <= 1:
                continue
            bottom = self.front.pixel(f - 0.08, l_, 0.0)
            v1 = 1.0 if bottom is None or bottom[1] > 1 else bottom[1]
            u0 = bl[0] if bl else 0.0
            u1 = br[0] if br else 1.0
            front.append({"label": label, "score": 0.9, "box": (max(0.0, u0), max(0.0, top[1]), min(1.0, u1), v1)})
        return [front, wrist]


class FakeVla:
    """`make` returns a run that, after 0.5 s, grabs the floor item at the grab point (gripper 7) or misses
    (gripper 2); a place opens the gripper over the box (60) and puts the held item in it."""

    mock = True

    def __init__(self, world: World) -> None:
        self.w = world
        self.calls: list[str] = []

    def make(self, kind: str, instruction: str, params: dict[str, Any]) -> Any:
        self.calls.append(instruction)
        w = self.w
        home = {k: v for k, v in COMP_START_POSE.items() if k != GRIP}

        class Run:
            name = "fake"
            mock = True
            done = False

            def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
                if kind == "pick":
                    g = 2.0
                    if t > 0.5 and not self.done:
                        self.done = True
                        for o in w.items:
                            f, l_ = to_frame(w.pose, o.xy)
                            if o.state == "floor" and math.dist((f, l_), GRAB_AT) <= 0.05:
                                o.state = "held"
                                break
                    if any(o.state == "held" for o in w.items):
                        g = 7.0
                    return {**home, GRIP: g}
                g = 60.0 if 0.5 < t < 1.5 else 2.0
                if t > 0.5:
                    for o in w.items:
                        if o.state == "held":
                            o.state = "sorted"
                return {**home, GRIP: g}

        return Run()

    def release(self, station: str) -> dict[str, Any]:
        return {}


def settings(vla: Any) -> SkillSettings:
    script = ScriptConfig(poses={"home": dict(COMP_START_POSE)},
                          vla=VlaRunConfig(min_run_s=1.0, still_s=1.0, attempt_timeout_s=8.0, gripper_empty_max=2.4))
    return SkillSettings(MockConfig(), categories=CategoryMap.load(ROOT / "configs" / "categories.yaml"),
                         script=script, vla=vla)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


# ----------------------------------------------------------------------------------------------------- pure helpers
def test_in_container_and_floor_rules() -> None:
    box = Det("front", "white_bin", 0.9, (0.3, 0.5, 0.6, 0.95), "container", "markers")
    inside = Det("front", "red_marker", 0.9, (0.4, 0.4, 0.45, 0.8), "item", "markers")       # sticks out of the bin
    in_front = Det("front", "red_marker", 0.9, (0.4, 0.9, 0.5, 0.98), "item", "markers")     # on the floor before it
    beside = Det("front", "screw", 0.9, (0.7, 0.8, 0.75, 0.85), "item", "screws")
    assert in_container(inside, [box])
    assert not in_container(in_front, [box])
    assert not in_container(beside, [box])
    huge = Det("wrist", "green_box", 0.8, (0.0, 0.0, 0.9, 1.0), "container", "screws")
    screw = Det("wrist", "screw", 0.7, (0.2, 0.4, 0.3, 0.45), "item", "screws")
    assert not in_container(screw, [huge])          # whole-frame false box ignored
    cfg = servo_cfg()
    pole = Det("front", "red_marker", 0.5, (0.68, 0.05, 0.72, 1.0), "item", "markers")
    floor = Det("front", "red_marker", 0.9, (0.75, 0.9, 0.84, 1.0), "item", "markers")
    held = Det("wrist", "small_screwdriver", 0.6, (0.13, 0.45, 0.88, 0.55), "item", "tools")
    assert not floor_item(pole, cfg) and floor_item(floor, cfg) and not floor_item(held, cfg)
    assert floor_item(screw, cfg)


def test_typed_drops_the_robots_own_parts_and_nested_items() -> None:
    """Real run 2026-12-09 with OWLv2: gripper bolts as `screw`, the red marker's cap as `screw`."""
    cfg = servo_cfg()
    wrist = typed([{"label": "screw", "score": 0.2, "box": (0.62, 0.30, 0.66, 0.36)},        # bolt on the gripper
                   {"label": "red_marker", "score": 0.7, "box": (0.00, 0.40, 0.13, 0.50)},
                   {"label": "screw", "score": 0.2, "box": (0.09, 0.42, 0.12, 0.48)},        # the marker's cap
                   {"label": "screw", "score": 0.3, "box": (0.30, 0.60, 0.34, 0.65)}], "wrist", cfg)  # a real screw
    assert [(d.label, d.box[0]) for d in wrist] == [("red_marker", 0.0), ("screw", 0.30)]
    front = typed([{"label": "screw", "score": 0.4, "box": (0.40, 0.30, 0.42, 0.33)},        # gripper, above the floor
                   {"label": "white_bin", "score": 0.6, "box": (0.30, 0.55, 0.50, 0.92)}], "front", cfg)
    assert [d.label for d in front] == ["white_bin"]


def test_typed_drops_a_screw_on_an_arena_stand_foot() -> None:
    """Real run 2026-12-09 03:38: OWLv2 `screw` 0.33 on a stand's pole bolt, the mission drove to the arena corner."""
    cfg = servo_cfg()
    front = typed([{"label": "stand", "score": 0.2, "box": (0.02, 0.86, 0.12, 0.94)},
                   {"label": "screw", "score": 0.3, "box": (0.06, 0.84, 0.08, 0.87)},       # on the foot
                   {"label": "screw", "score": 0.33, "box": (0.07, 0.75, 0.08, 0.76)},      # the bolt on its pole
                   {"label": "screw", "score": 0.2, "box": (0.50, 0.80, 0.52, 0.83)},      # a real screw
                   {"label": "red_marker", "score": 0.6, "box": (0.10, 0.85, 0.30, 0.95)},   # only screws are dropped
                   {"label": "green_box", "score": 0.6, "box": (0.00, 0.70, 0.40, 1.00)},    # the screws' box stays
                   {"label": "stand", "score": 0.2, "box": (0.30, 0.70, 0.90, 1.00)}],       # a wall, not a foot
                  "front", cfg)
    assert [(d.label, d.box[0]) for d in front] == [("screw", 0.50), ("red_marker", 0.10), ("green_box", 0.0)]


def test_place_creeps_until_the_wrist_sees_the_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrist sees the box's colour from 6 cm closer: two creeps, then the place; never past place_wrist_creeps."""
    from lekiwi_control.servo import mission as mission_mod

    cfg = servo_cfg()
    world = World([])
    port, eyes = make(world, cfg)
    m = ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock)
    seen_from = 0.055
    monkeypatch.setattr(mission_mod, "colour_boxes", lambda img, cam, c, have: [
        Det("wrist", "blue_box", 0.5, (0.0, 0.4, 0.4, 1.0), "container", "tools")] if port.odom.x >= seen_from else [])
    run(m._wrist_on_box("blue_box"))
    assert seen_from <= port.odom.x <= seen_from + cfg.place_creep_m  # stopped at the first look that sees it
    run(m._wrist_on_box("white_bin"))  # no colour to check: no motion
    x = port.odom.x
    seen_from = 1.0
    run(m._wrist_on_box("green_box"))  # never seen: place_wrist_creeps steps, then the place goes on
    assert (cfg.place_wrist_creeps - 1) * cfg.place_creep_m < port.odom.x - x <= cfg.place_wrist_creeps * cfg.place_creep_m


def test_map_never_offers_an_item_next_to_a_known_box() -> None:
    m = WorldMap(servo_cfg())  # box_keepout_m 0.25
    m.add(Det("wrist", "red_marker", 0.9, (0.2, 0.4, 0.3, 0.5), "item", "markers"), (0.60, 0.0))  # seen without box
    m.add(Det("front", "screw", 0.9, (0.4, 0.8, 0.45, 0.85), "item", "screws"), (0.30, 0.30))
    assert len(m.candidates()) == 2
    m.add(Det("front", "white_bin", 0.9, (0.3, 0.5, 0.6, 0.95), "container", "markers"), (0.50, 0.0))
    assert [s.category for s in m.candidates()] == ["screws"]


def test_confirm_drops_flicker_and_keeps_cameras_apart() -> None:
    a = Det("front", "screw", 0.8, (0.1, 0.8, 0.2, 0.9), "item", "screws")
    a2 = Det("front", "screw", 0.6, (0.11, 0.8, 0.21, 0.9), "item", "screws")
    ghost = Det("front", "tool_cutter", 0.5, (0.5, 0.8, 0.6, 0.9), "item", "tools")
    w = Det("wrist", "screw", 0.9, (0.1, 0.8, 0.2, 0.9), "item", "screws")
    out = confirm([[a, ghost, w], [a2]])
    assert [d.label for d in out] == ["screw"] and out[0].cam == "front" and abs(out[0].score - 0.7) < 1e-9


# ------------------------------------------------------------------------------------------------------- servo
def make(world: World, cfg: ServoConfig, flip: bool = False, odom_scale: float = 1.0, **kw: Any
         ) -> tuple[FakePort, Eyes]:
    port = FakePort(world, odom_scale, **kw)
    return port, Eyes(port, FakeDetector(world, cfg, flip), cfg, RunLog(None))


@pytest.mark.parametrize("offset", [(0.05, 0.0), (0.0, 0.06), (-0.06, -0.04), (0.04, 0.06)])
def test_wrist_servo_converges(offset: tuple[float, float]) -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (GRAB_AT[0] + offset[0], GRAB_AT[1] + offset[1]))])
    port, eyes = make(world, cfg, odom_scale=1.1)  # 10 % odometry error
    goal = cfg.goals["screws"].grab
    res = run(pixel_servo(eyes, goal, track("screws", "wrist", goal, cfg), "grab"))
    assert res["status"] == "at_goal", res
    f, l_ = to_frame(world.pose, world.items[0].xy)
    assert math.dist((f, l_), GRAB_AT) < 0.03


def test_wrist_servo_stops_when_the_error_grows() -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (GRAB_AT[0] + 0.02, GRAB_AT[1] + 0.07))])
    port, eyes = make(world, cfg, flip=True)
    goal = cfg.goals["screws"].grab
    with pytest.raises(ServoError):
        run(pixel_servo(eyes, goal, track("screws", "wrist", goal, cfg), "grab"))
    f, l_ = to_frame(world.pose, world.items[0].xy)
    assert math.dist((f, l_), GRAB_AT) < 0.25  # stopped before driving far away


def test_approach_hands_over_to_the_wrist() -> None:
    cfg = servo_cfg()
    world = World([Obj("tool_cutter", (0.85, 0.30))])
    port, eyes = make(world, cfg)
    look = run(eyes.look("start"))
    assert any(d.cam == "front" and d.label == "tool_cutter" for d in look.dets)
    target = eyes.map.nearest(port.latest().odom)
    assert target is not None and target.category == "tools"
    res = run(approach_item(eyes, target, GRAB_AT))
    assert res["status"] == "handoff", res


def test_approach_drives_on_the_move_smoothly() -> None:
    """Item 0.85 m ahead, 20 deg left: one continuous drive (turn and drive blended, ramped), no stop-and-look."""
    cfg = servo_cfg()
    world = World([Obj("tool_cutter", (0.80, 0.29))])
    port, eyes = make(world, cfg)
    run(eyes.look("start"))
    target = eyes.map.nearest(port.latest().odom)
    cmds: list[tuple[float, float]] = []
    act = port.act

    async def record(vx: float, vy: float, wz: float, arm: Any = None) -> Perception:
        cmds.append((vx, wz))
        return await act(vx, vy, wz, arm)

    port.act = record  # type: ignore[method-assign]
    assert run(approach_item(eyes, target, GRAB_AT))["status"] == "handoff"
    first = next(i for i, (vx, _) in enumerate(cmds) if vx > 0.005)
    span = cmds[first:next((i for i in range(first, len(cmds)) if cmds[i][0] <= 0.0), len(cmds))]
    assert sum(vx for vx, _ in span) * port.dt > 0.4                    # most of the ~0.6 m in one go, no stops
    assert all(abs(b[0] - a[0]) <= 0.15 * port.dt * 2 + 1e-9 for a, b in zip(span, span[1:], strict=False))  # ramped
    assert any(vx > 0.01 and abs(wz) > 0.5 for vx, wz in span) or all(abs(wz) <= 0.5 for _, wz in span)


# ----------------------------------------------------------------------------------------------------- mission
def test_mission_sorts_everything_and_ends_when_the_field_is_empty() -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (0.75, 0.25)), Obj("red_marker", (-0.30, 0.70))],
                  boxes={"green_box": (0.10, -0.95), "white_bin": (-0.95, 0.0), "blue_box": (0.95, -0.2)})
    port, eyes = make(world, cfg)
    vla = FakeVla(world)
    m = ServoMission(port, eyes, settings(vla), cfg, clock=port.clock, time_limit_s=3000)
    out = run(m.run())
    assert out["end"] == "field_empty", out
    assert [o.state for o in world.items] == ["sorted", "sorted"], out
    assert out["sorted"] == 2 and out["grab_ok"] == 2
    assert "Grab the screw" in vla.calls and "Place the marker in the white bin" in vla.calls


def test_mission_gives_up_on_a_phantom_after_one_approach(monkeypatch: pytest.MonkeyPatch) -> None:
    """Front sees it, the wrist never does (real run 2026-12-09: tripod feet as red_marker): one approach, then skip."""
    import lekiwi_control.servo.mission as mission_mod

    cfg = servo_cfg(max_failures=2)
    world = World([Obj("red_marker", (0.60, 0.0))], boxes={"white_bin": (-0.95, 0.0)})
    port, eyes = make(world, cfg)
    see = eyes.detector.detect_many
    eyes.detector.detect_many = lambda imgs: [see(imgs)[0], []]  # the wrist sees nothing
    calls = []

    async def counted(*a: Any, **k: Any) -> Any:
        calls.append(1)
        return await approach_item(*a, **k)

    monkeypatch.setattr(mission_mod, "approach_item", counted)
    out = run(ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock, time_limit_s=3000).run())
    assert out["end"] == "field_empty" and out["skipped"] == 1 and len(calls) == 1, out
    assert math.hypot(port.odom.x - 0.60, port.odom.y) > 0.15  # never crept onto it


def test_mission_skips_an_item_it_keeps_missing() -> None:
    cfg = servo_cfg(max_failures=2)
    world = World([Obj("screw", (0.70, 0.0))], boxes={"green_box": (0.0, -0.95)})
    port, eyes = make(world, cfg)

    class Miss(FakeVla):
        def make(self, kind: str, instruction: str, params: dict[str, Any]) -> Any:
            self.calls.append(instruction)

            class Run:
                name, mock = "miss", True

                def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
                    return {**COMP_START_POSE, GRIP: 2.0}

            return Run()

    m = ServoMission(port, eyes, settings(Miss(world)), cfg, clock=port.clock, time_limit_s=3000)
    out = run(m.run())
    assert out["grab_attempts"] == 2 and out["skipped"] == 1, out
    assert out["end"] == "field_empty"


def test_mission_repositions_when_the_vla_pushes_the_item_away() -> None:
    """First VLA run knocks the screw 25 cm ahead: the front camera sees it there, the VLA stops, the base moves onto
    it and the second run grabs it."""
    cfg = servo_cfg(max_failures=1, push_watch_s=0.005)
    world = World([Obj("screw", (0.70, 0.0))], boxes={"green_box": (0.0, -0.95)})
    port, eyes = make(world, cfg)

    class Pusher(FakeVla):
        def make(self, kind: str, instruction: str, params: dict[str, Any]) -> Any:
            if kind != "pick" or any(c.startswith("Grab") for c in self.calls):
                return super().make(kind, instruction, params)
            self.calls.append(instruction)
            w = self.w

            class Run:
                name, mock = "push", True

                def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
                    o = w.items[0]
                    if t > 0.2 and math.dist(to_frame(w.pose, o.xy), GRAB_AT) <= 0.05:
                        f, l_ = GRAB_AT[0] + 0.25, GRAB_AT[1]
                        c, s_ = math.cos(w.pose.yaw), math.sin(w.pose.yaw)
                        o.xy = (w.pose.x + c * f - s_ * l_, w.pose.y + s_ * f + c * l_)
                    away = {k: v + 30.0 for k, v in COMP_START_POSE.items() if k != GRIP}  # down at the item
                    return {**away, GRIP: 30.0}

            return Run()

    vla = Pusher(world)
    out = run(ServoMission(port, eyes, settings(vla), cfg, clock=port.clock, time_limit_s=3000).run())
    assert world.items[0].state == "sorted" and out["grab_ok"] == 1 and out["skipped"] == 0, out
    assert out["grab_attempts"] == 2 and sum(c.startswith("Grab") for c in vla.calls) == 2, (out, vla.calls)


class WorldJudge:
    """Fake Claude judge: answers from the fake world's truth."""

    def __init__(self, world: World, fail: bool = False) -> None:
        self.w, self.fail, self.calls, self.spent = world, fail, 0, 0.0

    def after_grab(self, images: Any, cat: str) -> Any:
        from lekiwi_control.servo.judge import AfterGrab

        self.calls += 1
        if self.fail:
            raise RuntimeError("no network")
        if any(o.state == "held" for o in self.w.items):
            return AfterGrab(holding=cat.rstrip("s"), target="none", reason="held")
        return AfterGrab(holding="none", target="front", reason="pushed ahead")


def test_judge_catches_a_push_the_gripper_hides_and_the_mission_regrabs() -> None:
    """No push watch; the VLA knocks the screw ahead and ends at home with the gripper half open (reads like
    holding). The judge says nothing is held and the screw is in front: reposition, grab again."""
    cfg = servo_cfg(max_failures=1, push_watch_s=0.0)
    world = World([Obj("screw", (0.70, 0.0))], boxes={"green_box": (0.0, -0.95)})
    port, eyes = make(world, cfg)

    class PushHome(FakeVla):
        def make(self, kind: str, instruction: str, params: dict[str, Any]) -> Any:
            if kind != "pick" or any(c.startswith("Grab") for c in self.calls):
                return super().make(kind, instruction, params)
            self.calls.append(instruction)
            w = self.w

            class Run:
                name, mock = "push", True

                def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
                    o = w.items[0]
                    if math.dist(to_frame(w.pose, o.xy), GRAB_AT) <= 0.05:
                        c, s_ = math.cos(w.pose.yaw), math.sin(w.pose.yaw)
                        f, l_ = GRAB_AT[0] + 0.25, GRAB_AT[1]
                        o.xy = (w.pose.x + c * f - s_ * l_, w.pose.y + s_ * f + c * l_)
                    return {**COMP_START_POSE, GRIP: 30.0}

            return Run()

    vla, judge = PushHome(world), WorldJudge(world)
    out = run(ServoMission(port, eyes, settings(vla), cfg, clock=port.clock, time_limit_s=3000, judge=judge).run())
    assert world.items[0].state == "sorted" and out["grab_ok"] == 1 and out["skipped"] == 0, out
    assert out["grab_attempts"] == 2 and judge.calls == 2, (out, judge.calls)


def test_a_failing_judge_falls_back_to_the_local_check() -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (0.75, 0.25))], boxes={"green_box": (0.10, -0.95)})
    port, eyes = make(world, cfg)
    judge = WorldJudge(world, fail=True)
    out = run(ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock, time_limit_s=3000,
                           judge=judge).run())
    assert out["end"] == "field_empty" and out["sorted"] == 1 and judge.calls >= 1, out


def test_claude_judge_builds_its_request_offline() -> None:
    """The real ClaudeJudge (auto_pilot.py prompt + auto_ref images) with the API call replaced."""
    import base64

    import cv2
    from lekiwi_control.servo.judge import AfterGrab, ClaudeJudge

    judge = ClaudeJudge("haiku", 1.0, print)
    seen: dict[str, Any] = {}

    def ask(content: list[dict[str, Any]], schema: Any) -> Any:
        seen["content"], seen["schema"] = content, schema
        return AfterGrab(holding="none", target="wrist", reason="test")

    judge.pilot.ask = ask
    red = np.zeros((480, 640, 3), np.uint8)
    red[..., 0] = 255  # RGB red
    v = judge.after_grab({"front": red, "wrist": red}, "screws")
    assert v.target == "wrist" and seen["schema"] is AfterGrab and judge.pilot.model == "claude-haiku-5-5"
    imgs = [b for b in seen["content"] if b["type"] == "image"]
    assert len(imgs) >= 8  # catalog + held references + the two live frames
    live = cv2.imdecode(np.frombuffer(base64.standard_b64decode(imgs[-1]["source"]["data"]), np.uint8), 1)
    assert live[..., 2].mean() > 200 and live[..., 0].mean() < 50  # still red after RGB -> jpeg (BGR)
    assert "grab a screw" in seen["content"][-1]["text"]


class AnswerJudge:
    """Fake judge with fixed answers for after_place / field_left."""

    def __init__(self, **answers: Any) -> None:
        self.answers, self.calls, self.spent = answers, [], 0.0

    def __getattr__(self, what: str) -> Any:
        if what not in self.answers:
            raise AttributeError(what)
        return lambda *a: (self.calls.append(what), self.answers[what])[1]


def test_place_check_puts_a_fallen_item_back_on_the_map_next_to_its_box() -> None:
    from lekiwi_control.servo.judge import AfterPlace

    cfg = servo_cfg()
    world = World([])
    port, eyes = make(world, cfg)
    eyes.map.boxes["blue_box"] = Sighting("container", "blue_box", "tools", (0.45, 0.0))
    u, v = Pinhole(cfg.cameras["front"]).pixel(0.50, 0.10, 0.0)  # fell 10 cm beside the box: inside its keep-out
    m = ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock,
                     judge=AnswerJudge(after_place=AfterPlace(result="outside", u=u, v=v, reason="t")))
    assert not run(m._place_check("tools", "blue_box"))
    (s,) = eyes.map.candidates()
    assert s.pinned and s.category == "tools" and math.dist(s.xy, (0.50, 0.10)) < 0.02
    m.judge = AnswerJudge(after_place=AfterPlace(result="in_box", u=-1, v=-1, reason="t"))
    assert run(m._place_check("tools", "blue_box")) and len(eyes.map.items) == 1
    m.judge = None  # no judge: no look, counted as placed
    assert run(m._place_check("tools", "blue_box"))


def test_field_check_drives_toward_what_the_judge_saw_then_gives_up() -> None:
    from lekiwi_control.servo.judge import FieldLeft

    cfg = servo_cfg()
    world = World([])
    port, eyes = make(world, cfg)
    u, v = Pinhole(cfg.cameras["front"]).pixel(0.70, 0.0, 0.0)
    m = ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock,
                     judge=AnswerJudge(field_left=FieldLeft(view=1, u=u, v=v, object="screw", reason="t")))
    m.sweep_views = [(Pose2(0.0, 0.0, 0.0), None), (Pose2(0.0, 0.0, math.pi / 2), None)]  # view 1 looks left
    m.t0 = 0.0
    assert run(m._field_check())
    left = math.dist((port.odom.x, port.odom.y), (0.0, 0.70))
    assert abs(left - cfg.field_check_stop_m) < 0.03 and port.odom.y > 0.35
    assert run(m._field_check()) and not run(m._field_check())  # field_checks (2) used up
    m.stats["field_checks"] = 0
    m.judge = AnswerJudge(field_left=FieldLeft(view=-1, u=-1, v=-1, object="none", reason="t"))
    assert not run(m._field_check())


def test_claude_judge_builds_place_and_field_requests_offline() -> None:
    from lekiwi_control.servo.judge import AfterPlace, ClaudeJudge, FieldLeft

    judge = ClaudeJudge("haiku", 1.0, print)
    seen: list[tuple[list[dict[str, Any]], Any]] = []
    judge.pilot.ask = lambda content, schema: seen.append((content, schema)) or schema.model_construct()
    img = np.zeros((480, 640, 3), np.uint8)
    judge.after_place({"front": img, "wrist": img}, "tools", "blue_box")
    judge.field_left([img] * 9)
    (pc, ps), (fc, fs) = seen
    assert ps is AfterPlace and "put a tool into the blue box" in pc[-1]["text"]
    assert sum(b["type"] == "image" for b in pc) == 5  # catalog + 2 place-end references + front + wrist
    assert fs is FieldLeft and sum(b["type"] == "image" for b in fc) == 10 and "View 8:" in fc[-3]["text"]


def test_colour_fallback_finds_the_green_box() -> None:
    pytest.importorskip("cv2")
    from lekiwi_control.servo.vision import colour_boxes

    cfg = servo_cfg()
    img = np.full((480, 640, 3), 60, np.uint8)
    img[355:480, 60:560] = (196, 214, 118)  # RGB of the real green box at place distance (HSV ~ 30, 115, 214)
    img[100:110, 300:310] = (40, 80, 200)   # a small blue thing: below colour_min_area
    out = colour_boxes(img, "front", cfg, set())
    assert [d.label for d in out] == ["green_box"]
    assert abs(out[0].box[1] - 355 / 480) < 0.01 and out[0].box[3] == 1.0
    assert colour_boxes(img, "front", cfg, {"green_box"}) == []  # YOLO already has it


def test_shipped_config_loads_and_every_goal_has_a_jacobian() -> None:
    from lekiwi_control.servo.config import load_servo_config

    cfg = load_servo_config(ROOT / "configs" / "servo.yaml")  # the validator builds every goal's Jacobian
    assert not cfg.placeholders()
    with pytest.raises(ValueError, match="does not meet"):
        ServoConfig(goals={**goals_from_model(), "tools": {
            "grab": goals_from_model()["tools"]["grab"],
            "place": {"camera": "front", "point": "top", "u": 0.35, "v": 0.73, "z": 0.08}}})


def test_mission_items_seen_together_and_close_neighbours() -> None:
    """Three items in the first view (two screws 9 cm apart): the ones out of view after the first delivery are
    faced from the map, and a picked screw's map entry does not hide its neighbour."""
    cfg = servo_cfg()
    world = World([Obj("screw", (0.70, 0.10)), Obj("screw", (0.70, 0.19)), Obj("tool_cutter", (0.72, -0.30))],
                  boxes={"green_box": (-0.2, -0.95), "blue_box": (-0.95, 0.1)})
    port, eyes = make(world, cfg)
    out = run(ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock, time_limit_s=5000).run())
    assert [o.state for o in world.items] == ["sorted"] * 3, out
    assert out["end"] == "field_empty"


def test_mission_survives_the_keep_in_fence() -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (1.30, 0.0))], boxes={"green_box": (-0.5, -0.6)})
    port, eyes = make(world, cfg, fence_m=0.7)
    out = run(ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock, time_limit_s=3000).run())
    assert out["end"] == "field_empty" and out["skipped"] == 1, out
    assert math.hypot(port.odom.x, port.odom.y) < 0.75


def test_mission_ends_when_the_robot_link_disarms() -> None:
    cfg = servo_cfg()
    world = World([Obj("screw", (0.70, 0.0))], boxes={"green_box": (-0.5, -0.6)})
    port, eyes = make(world, cfg, fail_after=60)
    out = run(ServoMission(port, eyes, settings(FakeVla(world)), cfg, clock=port.clock, time_limit_s=3000).run())
    assert out["end"].startswith("stopped by the robot link"), out


def test_run_servo_startup_check_and_overrides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """scripts/run_servo.py wiring without a robot: the config overrides load, the startup check reads a backend
    snapshot (numpy frames as the LeKiwi client gives them), runs the detector and writes the snapshots."""
    pytest.importorskip("cv2")
    import argparse
    import importlib.util

    from lekiwi_control.core.config import load_config

    spec = importlib.util.spec_from_file_location("run_servo", ROOT / "scripts" / "run_servo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = servo_cfg()
    a = argparse.Namespace(policy="someone/lekiwi-comp-smolvla", subfolder=None)
    app = load_config(ROOT / "configs" / "default.yaml", overrides=mod.overrides(cfg, a), use_local=False)
    assert app.script.policy == "smolvla" and app.script.smolvla.path == "someone/lekiwi-comp-smolvla"
    assert app.script.poses["home"] == COMP_START_POSE and app.circle.keep_in_radius_m == cfg.keep_in_radius_m

    class Backend:
        def snapshot(self) -> dict[str, Any]:
            return {"front": np.zeros((480, 640, 3), np.uint8), "wrist": np.zeros((480, 640, 3), np.uint8),
                    **{k: v + 1.0 for k, v in COMP_START_POSE.items()}}

    class Detector:
        def detect_many(self, images: list[Any]) -> list[list[dict[str, Any]]]:
            return [[{"label": "blue_box", "score": 0.9, "box": (0.1, 0.7, 0.5, 1.0)}],
                    [{"label": "screw", "score": 0.8, "box": (0.2, 0.4, 0.3, 0.45)}]]

    log = RunLog(tmp_path)
    mod.startup_check(Backend(), Detector(), cfg, log)
    out = capsys.readouterr().out
    assert "screw" in out and "on the floor" in out and "blue_box" in out
    assert (tmp_path / "startup_front.jpg").exists() and list(tmp_path.glob("*_startup.jpg"))
