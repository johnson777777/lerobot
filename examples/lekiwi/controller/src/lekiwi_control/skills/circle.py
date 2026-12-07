"""Base motion skills, implementation `classical`: `go_to_slot(seat)` (fixed seats,
configs/slots.yaml), `return_to_centre(mode, face_heading_deg)`, and the CaP primitives
`drive(distance_m)` (straight along the heading, by odometry) and `turn(angle_deg)` (in place, relative). They drive through
`ctx.robot`, a live robot port (ParaFlex sim, or the armed real backend)."""

from __future__ import annotations

import math
from typing import Any

from ..core.registry import SkillSpec
from ..navigation.motion import NavError, back_out, drive_straight, return_to_centre, turn_to
from ..navigation.slots import reach_seat
from . import SkillSettings
from .base import SkillContext, SkillError


class MotionSkill:
    operator_driven = False

    def __init__(self, kind: str, slots: Any = None) -> None:
        self.kind = kind
        self.slots = slots

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port = ctx.robot
        if port is None or not hasattr(port, "latest"):
            raise SkillError("base motion needs a live robot port (paraflex, or real connected and armed)")
        if ctx.injected == "fail":
            raise SkillError("injected failure")
        ctx.report_progress(0.05, f"{ctx.action_id}: running")
        cfg = port.cfg
        try:
            if self.kind == "go_to_slot":
                if self.slots is None:
                    raise SkillError("no seat table loaded (paths.slots, configs/slots.yaml)")
                seat = self.slots.seat(parameters["seat"])
                if seat is None:
                    raise SkillError(f"unknown seat {parameters['seat']!r} (configs/slots.yaml)")
                via = parameters.get("via_m")
                backed = None if via is None else await back_out(port, cfg, float(via))
                out = await reach_seat(port, seat, self.slots.standoff(seat), cfg,
                                       float(parameters.get("refine_deg") or 0.0))
                if backed is not None:
                    out["back_out"] = backed
            elif self.kind == "drive":
                d = float(parameters["distance_m"])
                p0 = port.latest()
                p = await drive_straight(port, d, cfg.max_speed_m_s if d > 0 else cfg.back_speed_m_s)
                out = {"distance_m": d, "travelled_m": round(math.hypot(p.odom.x - p0.odom.x, p.odom.y - p0.odom.y), 3),
                       "pose": _pose(p)}
            elif self.kind == "turn":
                a = float(parameters["angle_deg"])
                p0 = port.latest()
                # an explicit turn is a correction (e.g. centring a target): the tight tolerance, not the 3 deg scan one
                p = await turn_to(port, p0.odom.yaw + math.radians(a), cfg, cfg.seat_yaw_tol_deg)
                out = {"angle_deg": a, "pose": _pose(p)}
            else:
                face = parameters.get("face_heading_deg")
                out = await return_to_centre(port, cfg, None if face is None else math.radians(face),
                                             str(parameters.get("mode") or "forward"))
        except NavError as exc:
            raise SkillError(str(exc)) from exc
        except PermissionError as exc:
            raise SkillError(f"command rejected: {exc}") from exc
        ctx.report_progress(1.0, f"{ctx.action_id}: done")
        return {"implementation": "classical", **out}


def _pose(p: Any) -> dict[str, float]:
    return {"x_m": round(p.odom.x, 3), "y_m": round(p.odom.y, 3), "yaw_deg": round(math.degrees(p.odom.yaw), 1)}


def drive_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("drive")


def turn_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("turn")


def return_to_centre_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("return_to_centre")


def go_to_slot_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("go_to_slot", settings.slots)
