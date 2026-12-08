"""VLA execution as a skill: `pick` / `place` with implementation `policy` (scripted controller,
docs/HIGH_LEVEL_CONTROLLER.md).

The skill owns the robot for the whole execution: every control tick it reads the arm state,
asks the policy for `arm_*.pos` targets and sends them with the base forced to zero. It ends the
execution itself (the policy does not say "done"):

Stop rule (author's design 2026-12-07; numbers in `script.vla`, core.config.VlaRunConfig):
not checked during the first `min_run_s`; then the run is **done** when no arm joint moved more
than `still_tol_deg` over the last `still_s` AND every joint is within `home_tol_deg` of home.
An attempt that is not done after `attempt_timeout_s` ends there: near home -> done anyway,
otherwise the arm is brought back to home and the VLA runs again, up to `max_attempts` in all.
Then the gripper decides success (pick: closed on something; place: opened during the run).

`place(release=true)` skips the policy and only opens the gripper where the arm is (last resort
after failed places, so the next pick starts with an empty gripper).

The policy comes from `SkillSettings.vla` (a provider with `make(kind, instruction, params)` and
`release(station)`): the paraflex mock VLA (backends/paraflex_tools.py) or SmolVLA
(skills/smolvla.py). Mock results are not evidence.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

from ..core.registry import SkillSpec
from . import SkillSettings
from .base import SkillContext, SkillError

ARM_JOINT_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
                  "arm_wrist_flex.pos", "arm_wrist_roll.pos")  # gripper excluded
GRIPPER = "arm_gripper.pos"


class VlaStopRule:
    """Decides when one VLA attempt is over from the arm joint stream (degrees)."""

    def __init__(self, cfg: Any, home: dict[str, float]) -> None:
        self.cfg = cfg
        self.home = {k: float(v) for k, v in home.items() if k in ARM_JOINT_KEYS}
        if not self.home:
            raise ValueError("home pose has no arm joints")
        self.hist: deque[tuple[float, dict[str, float]]] = deque()
        self.max_away = 0.0

    def distance(self, arm: dict[str, float]) -> float:
        return max(abs(float(arm[k]) - v) for k, v in self.home.items() if k in arm)

    def still(self, t: float) -> bool:
        """No joint moved more than still_tol_deg over the last still_s (needs that much history)."""
        if not self.hist or self.hist[0][0] > t - self.cfg.still_s + 1e-9:
            return False
        return all(max(a[k] for _, a in self.hist) - min(a[k] for _, a in self.hist) <= self.cfg.still_tol_deg
                   for k in self.home)

    def update(self, t: float, arm: dict[str, float]) -> str | None:
        """t: seconds since the attempt started. Returns "home" (done), "timeout" or None (keep going)."""
        c = self.cfg
        dist = self.distance(arm)
        self.max_away = max(self.max_away, dist)
        if t < c.min_run_s:
            return None          # stillness only counts from min_run_s on: done no earlier than min_run + still
        self.hist.append((t, {k: float(arm[k]) for k in self.home if k in arm}))
        while len(self.hist) > 1 and self.hist[1][0] <= t - c.still_s:
            self.hist.popleft()   # keep exactly one sample at or before the window start
        near = dist <= c.home_tol_deg
        if near and self.still(t):
            return "home"
        if t >= c.attempt_timeout_s:
            return "home" if near else "timeout"
        return None


def _now(port: Any) -> float:
    """Simulator time when the backend reports it (a sim may run slower than real time)."""
    obs = getattr(getattr(port, "state", None), "last_obs", None) or {}
    return float(obs["sim_time_s"]) if "sim_time_s" in obs else float(port.clock())


class VlaSkill:
    operator_driven = False

    def __init__(self, kind: str, settings: SkillSettings) -> None:
        self.kind = kind
        self.s = settings

    def _provider(self) -> Any:
        v = self.s.vla
        return v() if callable(v) and not hasattr(v, "make") else v

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port = ctx.robot
        if port is None or not hasattr(port, "arm_state"):
            raise SkillError("the VLA needs a live robot port with an arm (environment paraflex, or real armed)")
        provider = self._provider()
        script = self.s.script
        if provider is None or script is None:
            raise SkillError("no VLA runner here (script.policy: mock needs environment paraflex; "
                             "smolvla needs lerobot + torch)")
        if ctx.injected == "fail":
            raise SkillError("injected failure")
        await port.act(0.0, 0.0, 0.0)  # fresh observation, base stopped
        if not port.arm_state():
            raise SkillError("backend reports no arm joints")
        if self.kind == "place" and parameters.get("release"):
            return await self._release(ctx, port, provider, script, parameters)
        cats = self.s.categories
        category = parameters.get("category") if self.kind == "pick" else parameters.get("station")
        instruction = cats.instruction(self.kind, category) if cats is not None and category else None
        if not instruction:
            raise SkillError(f"no instruction for {self.kind} {category!r} (configs/categories.yaml)")
        if hasattr(provider, "ensure_loaded"):  # SmolVLA: load the model off the event loop
            ctx.report_progress(0.02, "loading the VLA model")
            await asyncio.to_thread(provider.ensure_loaded)
            await port.act(0.0, 0.0, 0.0)  # fresh observation after the wait
        vcfg = script.vla
        t_start = _now(port)
        arm = port.arm_state()
        max_grip = float(arm.get(GRIPPER, 0.0))
        tries: list[dict[str, Any]] = []
        abort = parameters.get("abort")  # optional callable: a reason to stop the VLA now (servo: item pushed away)
        end, policy, rule = None, None, None
        for attempt in range(1, vcfg.max_attempts + 1):
            if attempt > 1:  # not near home after attempt_timeout_s: arm back home, run the VLA again
                ctx.report_progress(0.05, f"VLA attempt {attempt}/{vcfg.max_attempts}: arm back to home first")
                await self._to_home(port, script, keep_gripper=self.kind == "place")
            policy = provider.make(self.kind, instruction, parameters)
            rule = VlaStopRule(vcfg, script.poses["home"])
            ctx.report_progress(0.05, f"VLA: {instruction} (attempt {attempt}/{vcfg.max_attempts})")
            t0 = _now(port)
            end = None
            arm = port.arm_state()
            try:
                while end is None:
                    t = _now(port) - t0
                    end = rule.update(t, arm)
                    if end is None and abort is not None and abort():
                        end = "aborted"
                    if end is not None:
                        break
                    targets = policy.step(t, arm) or {}
                    await port.act(0.0, 0.0, 0.0, arm=targets)  # base forced to zero during the VLA
                    arm = port.arm_state()
                    max_grip = max(max_grip, float(arm.get(GRIPPER, 0.0)))
                    ctx.report_progress(min(0.95, 0.05 + t / vcfg.attempt_timeout_s),
                                        f"VLA: {instruction} ({t:.0f} s, attempt {attempt})")
            finally:
                if hasattr(policy, "close"):  # the RTC engine's background thread
                    policy.close()
            tries.append({"ended": end, "duration_s": round(_now(port) - t0, 2),
                          "end_from_home_deg": round(rule.distance(arm), 1), "max_away_deg": round(rule.max_away, 1)})
            if end in ("home", "aborted"):
                break
        assert rule is not None
        gripper = float(arm.get(GRIPPER, 0.0))
        out: dict[str, Any] = {"instruction": instruction, "ended": end, "attempts": len(tries), "tries": tries,
                               "duration_s": round(_now(port) - t_start, 2),
                               "gripper": round(gripper, 1), "max_gripper": round(max_grip, 1),
                               "end_from_home_deg": round(rule.distance(arm), 1),
                               "max_away_deg": round(rule.max_away, 1),
                               "policy": getattr(policy, "name", "?"), "mock": bool(getattr(policy, "mock", False)),
                               "physical_evidence": not getattr(policy, "mock", False)}
        if end != "home":
            raise SkillError(f"VLA did not finish ({len(tries)} attempts, {out['duration_s']} s, last ended "
                             f"{out['end_from_home_deg']} deg from home, gripper {gripper:.0f}): {instruction}")
        if self.kind == "pick":
            out["holding"] = gripper > script.vla.gripper_empty_max
            if not out["holding"]:
                raise SkillError(f"gripper closed on nothing ({gripper:.0f} <= {script.vla.gripper_empty_max:.0f}): "
                                 f"{instruction} missed")
        else:
            # Released = the gripper OPENED during the run: the demos (real robot 2026-12-07) open over the
            # container, then close the gripper again on the way back to home, so the final value is ~2.
            out["released"] = max_grip >= script.vla.gripper_open_min
            if not out["released"]:
                raise SkillError(f"gripper never opened (max {max_grip:.0f} < {script.vla.gripper_open_min:.0f}) "
                                 f"during: {instruction}")
        ctx.report_progress(1.0, f"VLA done: {instruction}")
        return out

    async def _to_home(self, port: Any, script: Any, keep_gripper: bool) -> None:
        """Between VLA attempts: arm to the home pose (the backend step-limits every target). Gives up
        silently after script.pose_timeout_s; the next attempt starts from wherever the arm is."""
        cur = port.arm_state()
        targets = {k: float(v) for k, v in script.poses["home"].items()}
        if keep_gripper:
            targets[GRIPPER] = cur.get(GRIPPER, targets.get(GRIPPER, 0.0))
        t0, ok = _now(port), 0
        while _now(port) - t0 <= script.pose_timeout_s and ok < 2:
            await port.act(0.0, 0.0, 0.0, arm=targets)
            arm = port.arm_state()
            err = max((abs(arm[k] - targets[k]) for k in ARM_JOINT_KEYS if k in arm), default=0.0)
            ok = ok + 1 if err <= script.pose_tol_deg else 0

    async def _release(self, ctx: SkillContext, port: Any, provider: Any, script: Any,
                       parameters: dict[str, Any]) -> dict[str, Any]:
        arm = port.arm_state()
        targets = {**{k: v for k, v in arm.items() if k in ARM_JOINT_KEYS}, GRIPPER: script.mock_vla.open_gripper}
        t0 = _now(port)
        while _now(port) - t0 < 3.0 and port.arm_state().get(GRIPPER, 0.0) < script.vla.gripper_open_min:
            await port.act(0.0, 0.0, 0.0, arm=targets)
        drop = provider.release(str(parameters.get("station") or "table"))
        ctx.report_progress(1.0, "gripper opened (release without the VLA)")
        return {"released": True, "release_only": True, "gripper": round(port.arm_state().get(GRIPPER, 0.0), 1),
                **(drop or {})}


def pick_vla(settings: SkillSettings, spec: SkillSpec) -> VlaSkill:
    return VlaSkill("pick", settings)


def place_vla(settings: SkillSettings, spec: SkillSpec) -> VlaSkill:
    return VlaSkill("place", settings)
