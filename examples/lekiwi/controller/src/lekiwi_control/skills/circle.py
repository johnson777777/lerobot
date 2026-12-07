"""Base motion skills, implementation `classical`: `go_to_slot(seat)` (fixed seats,
configs/slots.yaml) and `return_to_centre(mode, face_heading_deg)`. They drive through
`ctx.robot`, a live robot port (ParaFlex sim, or the armed real backend)."""

from __future__ import annotations

import math
from typing import Any

from ..core.registry import SkillSpec
from ..navigation.motion import NavError, back_out, return_to_centre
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


def return_to_centre_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("return_to_centre")


def go_to_slot_classical(settings: SkillSettings, spec: SkillSpec) -> MotionSkill:
    return MotionSkill("go_to_slot", settings.slots)
