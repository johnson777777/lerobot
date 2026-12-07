"""Keep-in circle: the circle plan's base safety filter (DECISIONS 2026-12-06).

The robot starts at the centre of the object circle (odometry origin). Every base
command is filtered so the robot centre never leaves a circle of `radius_m` around
that origin (by odometry):

- outside or on the boundary: the outward (radial) velocity component is removed;
  moving along or back inside is allowed, rotation always is;
- inside the slow band: the outward component is scaled down linearly;
- predictive: the outward step for one tick never crosses the boundary.

There is no tape detection. It relies on
odometry, which drifts: pick `radius_m` with a margin (object circle radius +
standoff, well inside the table edge) and keep runs short. Values are config,
never measured here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry2d import Pose2


@dataclass(frozen=True)
class KeepInConfig:
    radius_m: float = 0.6          # PLACEHOLDER: set from the arena (object circle radius + standoff + margin)
    slow_band_m: float = 0.1
    dt_s: float = 0.1              # predictive check horizon (one control tick)


class KeepInCircle:
    def __init__(self, cfg: KeepInConfig, centre: tuple[float, float] = (0.0, 0.0)) -> None:
        self.cfg = cfg
        self.centre = centre
        self.interventions = 0

    def distance(self, odom: Pose2) -> float:
        return math.hypot(odom.x - self.centre[0], odom.y - self.centre[1])

    def filter(self, cmd: tuple[float, float, float], odom: Pose2) -> tuple[tuple[float, float, float], list[str]]:
        vx, vy, wz = cmd
        c = self.cfg
        px, py = odom.x - self.centre[0], odom.y - self.centre[1]
        r = math.hypot(px, py)
        if r < 1e-6 or (vx == 0.0 and vy == 0.0):
            return cmd, []
        cs, sn = math.cos(odom.yaw), math.sin(odom.yaw)
        wx, wy = cs * vx - sn * vy, sn * vx + cs * vy      # world (odometry) frame
        ux, uy = px / r, py / r
        vr = wx * ux + wy * uy                              # outward speed
        if vr <= 0.0:
            return cmd, []
        reasons: list[str] = []
        inner = c.radius_m - c.slow_band_m
        if r >= c.radius_m:
            scale, reasons = 0.0, ["keep_in_stop"]
        elif r > inner and c.slow_band_m > 0:
            scale, reasons = (c.radius_m - r) / c.slow_band_m, ["keep_in_slow"]
        else:
            scale = 1.0
        new_vr = vr * scale
        room = max(0.0, c.radius_m - r)
        if new_vr * c.dt_s > room:                         # never step across the boundary
            new_vr = room / c.dt_s
            if "keep_in_stop" not in reasons:
                reasons = ["keep_in_stop" if new_vr == 0 else "keep_in_slow"]
        if not reasons:
            return cmd, []
        self.interventions += 1
        wx += (new_vr - vr) * ux
        wy += (new_vr - vr) * uy
        return (cs * wx + sn * wy, -sn * wx + cs * wy, wz), reasons
