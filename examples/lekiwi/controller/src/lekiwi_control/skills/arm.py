"""`arm_pose(pose, gripper)`: move the arm to a named pose (`script.poses`: home, carry, ...) and
wait until every joint is within `script.pose_tol_deg` (implementation `classical`).

gripper: `pose` (the pose's own value), `hold` (keep the observed value, minus
`gripper_hold_offset` toward closed), `open`, `close`. The base is held at zero meanwhile.
Poses (core.config.ARM_POSES) are in real-calibration degrees: home = the real rest pose,
carry = elbow 70 / wrist 40 (wrist camera ahead; tuned on the real robot). On the real robot this needs `real.motion.arm_enabled`
(the backend limits every joint target to `arm_max_step_deg` from the observed position).
"""

from __future__ import annotations

from typing import Any

from ..core.registry import SkillSpec
from . import SkillSettings
from .base import SkillContext, SkillError
from .vla import ARM_JOINT_KEYS, GRIPPER, _now


class ArmPoseSkill:
    operator_driven = False

    def __init__(self, settings: SkillSettings) -> None:
        self.s = settings

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port, script = ctx.robot, self.s.script
        if port is None or not hasattr(port, "arm_state"):
            raise SkillError("arm_pose needs a live robot port with an arm (paraflex, or real armed)")
        if script is None:
            raise SkillError("no script config")
        name = parameters["pose"]
        if name not in script.poses:
            raise SkillError(f"unknown arm pose {name!r} (script.poses: {', '.join(script.poses)})")
        await port.act(0.0, 0.0, 0.0)
        cur = port.arm_state()
        if not cur:
            raise SkillError("backend reports no arm joints")
        targets = {k: float(v) for k, v in script.poses[name].items()}
        g = parameters.get("gripper", "pose")
        if g == "hold":
            targets[GRIPPER] = max(0.0, cur.get(GRIPPER, 0.0) - script.gripper_hold_offset)
        elif g == "open":
            targets[GRIPPER] = script.mock_vla.open_gripper
        elif g == "close":
            targets[GRIPPER] = 0.0
        t0 = _now(port)
        ok = 0
        err = float("inf")
        while True:
            arm = port.arm_state()
            err = max((abs(arm[k] - targets[k]) for k in ARM_JOINT_KEYS if k in arm and k in targets), default=0.0)
            ok = ok + 1 if err <= script.pose_tol_deg else 0
            if ok >= 2:
                break
            if _now(port) - t0 > script.pose_timeout_s:
                raise SkillError(f"arm did not reach {name!r} within {script.pose_timeout_s:.0f} s "
                                 f"(worst joint off by {err:.1f} deg)")
            await port.act(0.0, 0.0, 0.0, arm=targets)
            ctx.report_progress(min(0.95, (_now(port) - t0) / script.pose_timeout_s), f"arm -> {name}")
        return {"pose": name, "gripper_mode": g, "gripper": round(port.arm_state().get(GRIPPER, 0.0), 1),
                "error_deg": round(err, 2), "duration_s": round(_now(port) - t0, 2), "implementation": "classical"}


class GripperSkill:
    """`gripper(action)`: open / close / cycle (open, wait, close) with `script.dry` values.
    Only `arm_gripper.pos` is commanded; the base is held at zero. No success check (dry run)."""

    operator_driven = False

    def __init__(self, settings: SkillSettings) -> None:
        self.s = settings

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port, script = ctx.robot, self.s.script
        if port is None or not hasattr(port, "arm_state"):
            raise SkillError("gripper needs a live robot port (paraflex, or real armed)")
        dry = script.dry if script is not None else None
        if dry is None or dry.open is None or dry.closed is None:
            raise SkillError("set script.dry.open and script.dry.closed in configs/local.yaml (LeRobot 0-100 units)")
        action = parameters["action"]
        steps = {"open": [dry.open], "close": [dry.closed], "cycle": [dry.open, dry.closed]}[action]
        seen: list[float] = []
        for i, target in enumerate(steps):
            t0 = _now(port)
            ctx.report_progress(i / len(steps), f"gripper -> {target:.0f}")
            while _now(port) - t0 < dry.move_s + (dry.wait_s if action == "cycle" and i == 0 else 0.0):
                await port.act(0.0, 0.0, 0.0, arm={GRIPPER: target})
            seen.append(round(port.arm_state().get(GRIPPER, float("nan")), 1))
        return {"action": action, "targets": steps, "observed": seen, "implementation": "classical",
                "note": "dry run: gripper only, no VLA, no success check"}


def gripper_classical(settings: SkillSettings, spec: SkillSpec) -> GripperSkill:
    return GripperSkill(settings)


def arm_pose_classical(settings: SkillSettings, spec: SkillSpec) -> ArmPoseSkill:
    return ArmPoseSkill(settings)
