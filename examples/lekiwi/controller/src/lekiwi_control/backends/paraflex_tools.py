"""Paraflex simulation helpers for the script controller: the mock VLA and the ground-truth verifier.

Mock VLA: a timed arm trajectory home -> above the target -> target -> home (poses from a forward-
kinematics search toward the object's actual position, in real-calibration degrees). At the grasp
moment the object is attached if it is within `paraflex.grasp_radius_m` of the gripper point (else
the jaw closes on nothing); at the release moment it drops into the container if the gripper point is
within `paraflex.place_radius_m` of it. It never says "done": the VLA skill's stop rule (arm back
home and still) decides, as with SmolVLA. Simulation only, not evidence of physical success.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from ..core.schemas import Verification, utcnow
from .paraflex import ParaflexBackend

GRIP = "arm_gripper.pos"


class SimWorld:
    """Seat table + backend: which object / container a seat or category means, in the sim."""

    def __init__(self, backend: ParaflexBackend, slots: Any) -> None:
        self.b = backend
        self.slots = slots

    def object_of(self, seat_name: str) -> str | None:
        return self.b.cfg.objects.get(seat_name)

    def container_of(self, category: str) -> str | None:
        seat = self.slots.home_seat(category) if self.slots is not None else None
        return None if seat is None else self.b.cfg.objects.get(seat.name)


class MockVla:
    mock = True

    def __init__(self, world: SimWorld, kind: str, params: dict[str, Any], home: dict[str, float], cfg: Any,
                 outcome: str | None = None) -> None:
        self.w, self.kind, self.params, self.cfg, self.outcome = world, kind, params, cfg, outcome
        self.name = f"mock_vla{'/' + outcome if outcome else ''}"
        b = world.b
        h = {k: float(v) for k, v in home.items() if k != GRIP}
        s = 1.0 / cfg.speed
        if kind == "pick":
            self.oid = world.object_of(str(params.get("item_id")))
            tgt = b.object_xyz(self.oid) if self.oid else b.gripper_xyz()
            grasp = b.reach_pose(np.array([tgt[0], tgt[1], max(0.01, float(tgt[2]))]), h)
            above = b.reach_pose(np.array([tgt[0], tgt[1], float(tgt[2]) + 0.07]), grasp)
            self.wps = [(0.0, h), (2.0 * s, above), (3.5 * s, grasp), (4.5 * s, grasp), (6.0 * s, above), (8.0 * s, h)]
            self.event_t = 4.2 * s
        else:
            self.container = world.container_of(str(params.get("station")))
            tgt = b.object_xyz(self.container) if self.container else b.gripper_xyz()
            over = b.reach_pose(np.array([tgt[0], tgt[1], float(tgt[2]) + 0.15]), h)
            self.wps = [(0.0, h), (2.5 * s, over), (4.0 * s, over), (6.5 * s, h)]
            self.event_t = 3.2 * s
        self.grip: float | None = None
        self.fired = False
        self.result: dict[str, Any] = {}

    def _pose_at(self, t: float) -> dict[str, float]:
        wps = self.wps
        if self.outcome == "stuck" and t >= wps[1][0]:
            return dict(wps[1][1])
        if self.outcome == "timeout" and t >= wps[1][0]:
            a, b = wps[1][1], wps[2][1]
            f = 0.5 - 0.5 * math.cos(2 * math.pi * (t - wps[1][0]) / 3.0)
            return {k: a[k] + (b[k] - a[k]) * f for k in a}
        if t >= wps[-1][0]:
            return dict(wps[-1][1])
        for (t0, p0), (t1, p1) in itertools.pairwise(wps):
            if t0 <= t < t1:
                f = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                f = 0.5 - 0.5 * math.cos(math.pi * f)  # smooth start and stop
                return {k: p0[k] + (p1[k] - p0[k]) * f for k in p0}
        return dict(wps[0][1])

    def step(self, t: float, arm: dict[str, float]) -> dict[str, float]:
        cfg, b = self.cfg, self.w.b
        if self.kind == "pick" and self.grip is None:
            self.grip = cfg.open_gripper
        if not self.fired and t >= self.event_t and self.outcome not in ("stuck", "timeout"):
            self.fired = True
            if self.kind == "pick":
                got = self.outcome != "miss" and self.oid is not None and b.try_grasp(self.oid, b.cfg.grasp_radius_m)
                self.grip = cfg.holding_gripper if got else 0.0
                self.result = {"grasped": got}
            else:
                self.result = b.release(self.container, b.cfg.place_radius_m)
                self.grip = cfg.open_gripper
        out = self._pose_at(t)
        if self.grip is not None:
            out[GRIP] = self.grip
        return out


class MockVlaProvider:
    """`SkillSettings.vla` in paraflex: one MockVla per call; `forced` queues outcomes (tests)."""

    def __init__(self, world: SimWorld, script: Any) -> None:
        self.w = world
        self.script = script
        self.forced: list[str | None] = []

    def make(self, kind: str, instruction: str, params: dict[str, Any]) -> MockVla:
        outcome = self.forced.pop(0) if self.forced else None
        return MockVla(self.w, kind, params, self.script.poses["home"], self.script.mock_vla, outcome)

    def release(self, station: str) -> dict[str, Any]:
        return self.w.b.release(self.w.container_of(station), self.w.b.cfg.place_radius_m)


class ParaflexVerifier:
    """Competition-mode verification from simulator ground truth (never used on the real robot)."""

    def __init__(self, world: SimWorld, standoff: Any, centre_tol_m: float = 0.08, seat_tol_m: float = 0.06,
                 seat_tol_deg: float = 10.0, in_container_m: float = 0.10) -> None:
        self.w = world
        self.standoff = standoff   # Seat -> standoff (SlotTable.standoff)
        self.centre_tol_m = centre_tol_m
        self.seat_tol_m = seat_tol_m
        self.seat_tol_deg = seat_tol_deg
        self.in_container_m = in_container_m

    async def verify(self, item: Any, outputs: dict[str, Any]) -> Verification:
        action_id, params = item.action_id, item.parameters
        b, w = self.w.b, self.w
        if action_id == "go_to_slot":
            seat = w.slots.seat(str(params.get("seat")))
            x, y, fwd = b.robot_pose()
            sx, sy = b.seat_xy[seat.name]
            dist = math.hypot(sx - x, sy - y)
            bearing = math.degrees(math.atan2(math.sin(math.atan2(sy - y, sx - x) - fwd),
                                              math.cos(math.atan2(sy - y, sx - x) - fwd)))
            want = self.standoff(seat)
            ok = abs(dist - want) <= self.seat_tol_m and abs(bearing) <= self.seat_tol_deg
            why = f"seat {dist:.3f} m away (want {want:.3f}), {bearing:+.1f} deg off the heading"
        elif action_id == "return_to_centre":
            x, y, _ = b.robot_pose()
            e = math.hypot(x - b.start_xy[0], y - b.start_xy[1])
            ok, why = e <= self.centre_tol_m, f"{e:.3f} m from the start spot"
        elif action_id == "pick":
            want = w.object_of(str(params.get("item_id")))
            ok, why = b.held is not None and b.held == want, f"holding {b.held or 'nothing'} (want {want})"
        elif action_id == "place" and params.get("release"):
            ok, why = b.held is None, "release only: gripper emptied"
        elif action_id == "place":
            oid = w.object_of(str(params.get("item_id")))
            cont = w.container_of(str(params.get("station")))
            if oid is None or cont is None or b.held is not None:
                ok, why = False, f"held {b.held}; object {oid}; container {cont}"
            else:
                o, c = b.object_xyz(oid), b.object_xyz(cont)
                d = math.hypot(o[0] - c[0], o[1] - c[1])
                ok, why = d <= self.in_container_m, f"{oid} {d:.3f} m from the {cont} centre"
        else:
            ok, why = True, "execution finished"
        return Verification(method="sim_ground_truth", status="passed" if ok else "failed",
                            notes=f"paraflex: {why}", verified_at=utcnow())
