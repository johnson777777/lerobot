"""Base motion primitives on odometry: turn, drive straight, return to the centre.

No simulator imports: the same code drives the ParaFlex MuJoCo sim and the real LeKiwi
through a `MotionPort` (navigation/live_port.py). Units: metres, radians in the odometry
frame (origin = robot pose at mission start, +x = the robot's heading at start, CCW yaw).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from ..core.config import CircleConfig
from ..geometry2d import Pose2, wrap
from ..perception.detections import Detection


class NavError(Exception):
    """A motion could not finish (timeout, stale observation, keep-in boundary ...)."""


@dataclass(frozen=True)
class Perception:
    """State after the latest control tick. `frame`: front camera detections (`.boxes`) and image."""

    t: float                             # sensor clock, seconds
    odom: Pose2                          # odometry frame
    frame: Any | None
    guard_reasons: tuple[str, ...] = ()  # safety filter changes applied to the last command
    needs_spin: bool = False


class MotionPort(Protocol):
    dt: float
    cfg: CircleConfig

    def latest(self) -> Perception: ...
    async def act(self, vx: float, vy: float, wz_deg_s: float, arm: dict[str, float] | None = None) -> Perception: ...
    async def hold(self, seconds: float) -> Perception: ...


def boxes(p: Perception) -> list[Detection]:
    return list(getattr(p.frame, "boxes", None) or []) if p.frame is not None else []


# Smooth base: speed ramps up at most this fast; drive_straight also brakes along sqrt(2 a d) instead of in one tick.
ACCEL_M_S2 = 0.15
ACCEL_WZ_DEG_S2 = 60.0


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


async def turn_to(port: MotionPort, yaw: float, cfg: CircleConfig, tol_deg: float | None = None) -> Perception:
    tol = cfg.yaw_tol_deg if tol_deg is None else tol_deg
    p = port.latest()
    wz = 0.0
    for _ in range(int(4 * 360 / max(1.0, tol))):
        err = wrap(yaw - p.odom.yaw)
        if abs(math.degrees(err)) <= tol:
            return p
        target = _clamp(math.degrees(cfg.k_yaw * err), cfg.scan_wz_deg_s)
        wz = math.copysign(max(cfg.min_wz_deg_s, min(abs(target), abs(wz) + ACCEL_WZ_DEG_S2 * port.dt)), target)
        p = await port.act(0.0, 0.0, wz)
    raise NavError("turn did not converge")


async def drive_straight(port: MotionPort, distance: float, speed: float) -> Perception:
    """Drive `distance` m along the current heading (negative = backward), by odometry."""
    p = port.latest()
    start, yaw = (p.odom.x, p.odom.y), p.odom.yaw
    # The timeout clock starts at the first tick of THIS move: port.latest() may be minutes old (the operator
    # answering Pass/Fail in step mode), which once timed a 22 cm return out after 1 s (real robot, 2026-12-07).
    t0: float | None = None
    limit = abs(distance) / max(1e-3, speed) * 3 + 5
    blocked = 0
    v = 0.0
    while True:
        done = (p.odom.x - start[0]) * math.cos(yaw) + (p.odom.y - start[1]) * math.sin(yaw)
        rem = distance - done
        if abs(rem) <= 0.005:
            return p
        if t0 is not None and p.t - t0 > limit:
            raise NavError(f"drive_straight timed out ({rem:+.3f} m left; guard: {', '.join(p.guard_reasons) or 'none'})")
        blocked = blocked + 1 if "keep_in_stop" in p.guard_reasons else 0
        if blocked > 5:
            raise NavError(f"keep-in boundary reached ({rem:+.3f} m left)")
        v = min(speed, abs(v) + ACCEL_M_S2 * port.dt,
                max(0.01, min(abs(rem) / max(port.dt, 1e-3), math.sqrt(2 * ACCEL_M_S2 * abs(rem)))))
        v = math.copysign(v, rem)
        p = await port.act(v, 0.0, 0.0)
        if t0 is None:
            t0 = p.t


async def back_out(port: MotionPort, cfg: CircleConfig, radius: float) -> dict[str, Any]:
    """Direct route, between seats: get within `radius` of the centre without driving along the ring.

    Driving from one seat's standoff straight to the next seat brushes the container in between
    (sim 2026-12-07: the robot snagged and turned 22-54 deg). Instead back straight along the line just
    driven in on (camera rule: known free space) until the robot is `radius` from the centre; the next
    reach_seat then approaches almost radially. If that line does not pass within `radius` (or the robot
    faces the centre), finish by facing the centre and driving forward."""
    p = port.latest()
    r0 = math.hypot(p.odom.x, p.odom.y)
    how = "none"
    if r0 > radius + cfg.centre_tol_m:
        c, s = math.cos(p.odom.yaw), math.sin(p.odom.yaw)
        along = p.odom.x * c + p.odom.y * s          # > 0: the centre is behind the robot
        lateral = -p.odom.x * s + p.odom.y * c
        if along > 0:
            back = along - math.sqrt(max(0.0, radius * radius - lateral * lateral))
            if back > 0.005:
                how = "retrace"
                p = await drive_straight(port, -back, cfg.max_speed_m_s)
        r = math.hypot(p.odom.x, p.odom.y)
        if r > radius + cfg.centre_tol_m:
            how = "retrace+face" if how == "retrace" else "face_and_drive"
            p = await turn_to(port, math.atan2(-p.odom.y, -p.odom.x), cfg)
            p = await drive_straight(port, r - radius, cfg.max_speed_m_s)
    return {"from_m": round(r0, 3), "radius_m": round(math.hypot(p.odom.x, p.odom.y), 3), "how": how}


async def return_to_centre(port: MotionPort, cfg: CircleConfig, face_yaw: float | None = None,
                           mode: str = "forward") -> dict[str, Any]:
    """Back to the odometry origin, then optionally face `face_yaw`.

    mode `forward` (camera rule, docs/HIGH_LEVEL_CONTROLLER.md): if the robot stands on the line it
    drove out along (facing away from the centre), back straight along that path; otherwise turn
    to face the centre and drive forward. Never sideways, never backward into unseen space.
    mode `omni`: drive straight there without turning (sideways / backward as needed)."""
    p = port.latest()
    t0: float | None = None  # omni timeout: from the first tick of this return (see drive_straight)
    d0 = math.hypot(p.odom.x, p.odom.y)
    if mode == "forward":
        how = "none"
        if d0 > cfg.centre_tol_m:
            c, s = math.cos(p.odom.yaw), math.sin(p.odom.yaw)
            along = p.odom.x * c + p.odom.y * s          # > 0: centre is behind the robot
            lateral = -p.odom.x * s + p.odom.y * c
            if along > 0 and abs(lateral) <= cfg.centre_tol_m:
                how = "retrace"
                p = await drive_straight(port, -along, cfg.max_speed_m_s)
            else:
                how = "face_and_drive"
                p = await turn_to(port, math.atan2(-p.odom.y, -p.odom.x), cfg)
                p = await drive_straight(port, math.hypot(p.odom.x, p.odom.y), cfg.max_speed_m_s)
        if face_yaw is not None:
            p = await turn_to(port, face_yaw, cfg)
        return {"from_m": round(d0, 3), "residual_m": round(math.hypot(p.odom.x, p.odom.y), 3), "mode": how}
    while True:
        d = math.hypot(p.odom.x, p.odom.y)
        if d <= cfg.centre_tol_m:
            break
        if t0 is not None and p.t - t0 > cfg.return_timeout_s:
            raise NavError(f"return to centre timed out ({d:.2f} m away)")
        sp = min(cfg.max_speed_m_s, max(cfg.min_speed_m_s, cfg.k_lin * d))
        wx, wy = -p.odom.x / d * sp, -p.odom.y / d * sp
        c, s = math.cos(p.odom.yaw), math.sin(p.odom.yaw)
        p = await port.act(c * wx + s * wy, -s * wx + c * wy, 0.0)
        if t0 is None:
            t0 = p.t
    if face_yaw is not None:
        p = await turn_to(port, face_yaw, cfg)
    return {"from_m": round(d0, 3), "residual_m": round(math.hypot(p.odom.x, p.odom.y), 3), "mode": "omni"}
