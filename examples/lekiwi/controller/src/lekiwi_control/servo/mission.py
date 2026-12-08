"""The visual-servo mission: until the field is empty, at the arena centre (odometry origin):

1. sweep: turn in `scan.step_deg` steps, look with both cameras, put every floor item and box on the odometry map
   (items in a box - `in_container` - are never added); stop at the first stop with an unsorted item;
2. approach the nearest item on the map with the front camera until the wrist camera sees an item;
3. wrist pixel servo: the item to where it sat at the start of the grab demos (goals.<category>.grab);
4. VLA grab (skills/vla.py VlaSkill: stop rule, retries); success = the gripper reads above
   goals.<category>.holding_min AND the wrist no longer sees the item at the goal;
5. back out, find the box of that category, approach it, front pixel servo to the place goal;
6. VLA place (fails -> gripper opened where it is), back out, back to the centre.

The arm stays at the lekiwi-comp start pose (`pose`) the whole time: the views then match the demos and the VLA starts
where its demos started. Items that failed `max_failures` times are skipped. Ends when `scan.empty_sweeps` full
sweeps in a row see no unsorted item, at the time limit, on ServoError, when the robot link disarms, or after
MAX_ERRORS_IN_ROW items in a row ended in a motion or arm error.
"""

from __future__ import annotations

import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

from ..core.errors import Conflict
from ..navigation.motion import NavError, return_to_centre
from ..skills.arm import ArmPoseSkill
from ..skills.base import SkillContext, SkillError
from ..skills.vla import GRIPPER, VlaSkill
from .config import ServoConfig
from .servo import Eyes, ServoError, approach_box, approach_item, drive, pixel_servo, track, turn_by

MAX_ERRORS_IN_ROW = 3


class ServoMission:
    def __init__(self, port: Any, eyes: Eyes, settings: Any, cfg: ServoConfig,
                 confirm: Callable[[str], Awaitable[None]] | None = None, clock: Callable[[], float] = time.monotonic,
                 time_limit_s: float | None = None) -> None:
        self.port, self.eyes, self.settings, self.cfg = port, eyes, settings, cfg
        self.log = eyes.log
        self.confirm = confirm
        self.clock = clock
        self.limit = time_limit_s or cfg.time_limit_s
        self.stats: dict[str, Any] = {"sorted": 0, "grab_attempts": 0, "grab_ok": 0, "place_attempts": 0,
                                      "place_ok": 0, "skipped": 0, "sweeps": 0, "errors": 0}
        self.blocked: set[str] = set()  # categories whose box could not be found: their items are left

    # ------------------------------------------------------------------ helpers
    def _ctx(self, action: str) -> SkillContext:
        async def wait(msg: str) -> None:
            if self.confirm:
                await self.confirm(msg)

        return SkillContext(execution_id=f"servo-{action}", action_id=action, implementation="policy", injected=None,
                            report_progress=lambda f, m: None, log=lambda m: self.log.event("skill_log", msg=m),
                            wait_for_operator=wait, robot=self.port)

    async def _step(self, what: str) -> None:
        self.log.event("phase", what=what, elapsed_s=round(self.clock() - self.t0, 1))
        if self.confirm:
            await self.confirm(what)

    async def _pose(self, gripper: str = "pose") -> None:
        await ArmPoseSkill(self.settings).run(self._ctx("arm_pose"), {"pose": "home", "gripper": gripper})

    def _time_left(self) -> float:
        return self.limit - (self.clock() - self.t0)

    def _candidates(self) -> list[Any]:
        return [c for c in self.eyes.map.candidates() if c.category not in self.blocked]

    def _nearest(self) -> Any:
        p = self.port.latest().odom
        c = self._candidates()
        return min(c, key=lambda s: math.dist(s.xy, (p.x, p.y))) if c else None

    def _holding(self) -> bool:
        return float(self.port.arm_state().get(GRIPPER, 0.0)) > min(g.holding_min for g in self.cfg.goals.values())

    async def _release_if_holding(self) -> None:
        if not self._holding():
            return
        try:  # open the gripper where the arm is: the next grab needs an empty gripper
            await VlaSkill("place", self.settings).run(self._ctx("release"), {"station": "floor", "release": True})
            self.log.event("released")
        except (SkillError, NavError) as e:
            self.log.event("release_failed", error=str(e))

    async def _recover_pose(self) -> None:
        try:
            await self._pose()
        except (SkillError, NavError) as e:
            self.log.event("pose_failed", error=str(e))

    async def _centre(self) -> None:
        try:
            r = await return_to_centre(self.port, self.port.cfg, mode="forward")
            self.log.event("centre", **r)
        except NavError as e:
            self.log.event("centre_failed", error=str(e))

    # ----------------------------------------------------------------- the loop
    async def run(self) -> dict[str, Any]:
        self.t0 = self.clock()
        end = "time_limit"
        try:
            await self._step("arm to the start pose")
            await self._pose()
            empty = errors_in_row = 0
            while self._time_left() > 0:
                target = self._nearest()
                if target is None:
                    found = await self.sweep()
                    if not found:
                        empty += 1
                        self.log.event("empty_sweep", count=empty)
                        if empty >= self.cfg.scan.empty_sweeps:
                            end = "field_empty"
                            break
                        continue
                    empty = 0
                    target = self._nearest()
                    if target is None:
                        continue
                try:
                    await self.handle(target)
                    errors_in_row = 0
                except (NavError, SkillError) as e:  # keep-in fence, motion timeout, arm pose: this item only
                    self.stats["errors"] += 1
                    errors_in_row += 1
                    self.log.event("item_error", error=f"{type(e).__name__}: {e}", in_row=errors_in_row)
                    self._failed(target, type(e).__name__)
                    if errors_in_row >= MAX_ERRORS_IN_ROW:  # not this item: the link or the robot
                        end = f"aborted: {errors_in_row} errors in a row, last {type(e).__name__}: {e}"
                        break
                    await self._release_if_holding()
                    await self._recover_pose()
                await self._centre()
        except ServoError as e:
            end = f"aborted: {e}"
            self.log.event("abort", error=str(e))
        except (Conflict, PermissionError) as e:  # the backend disarmed (stale link, odometry gap) or refused
            end = f"stopped by the robot link: {type(e).__name__}: {e}"
            self.log.event("abort", error=end)
        out = {**self.stats, "end": end, "elapsed_s": round(self.clock() - self.t0, 1)}
        self.log.event("mission_end", **out)
        return out

    async def sweep(self) -> bool:
        """Turn in steps (one full turn at most) until an unsorted item is on the map."""
        self.stats["sweeps"] += 1
        await self._step("sweep")
        n = int(math.ceil(360 / self.cfg.scan.step_deg))
        for k in range(n):
            look = await self.eyes.look(f"sweep{k}")
            cands = self._candidates()
            self.eyes.snap(look, f"sweep{k}", f"sweep {k + 1}/{n}: {len(cands)} unsorted item(s) on the map, boxes "
                           f"{sorted(self.eyes.map.boxes)}")
            if cands:
                return True
            if k < n - 1:
                await turn_by(self.port, math.radians(self.cfg.scan.step_deg), self.cfg.approach.turn_tol_deg)
        return False

    async def handle(self, target: Any) -> None:
        cfg = self.cfg
        self.log.event("target", category=target.category, label=target.label, xy=[round(v, 3) for v in target.xy],
                       failures=target.failures)
        goal = cfg.goals[target.category].grab
        gbase = self.eyes.cams["wrist"].ground(goal.u, goal.v, goal.z) or (0.25, 0.0)
        await self._step(f"approach {target.label}")
        res = await approach_item(self.eyes, target, gbase)
        self.log.event("approach", **res)
        if res["status"] != "handoff":
            self._failed(target, "approach")
            return
        # which item the wrist sees: nearest to its own category's grab goal
        look = await self.eyes.look("wrist_select")
        cands = look.items("wrist", cfg)
        if not cands:
            self._failed(target, "wrist lost it")
            return
        det = min(cands, key=lambda d: math.dist(d.point(cfg.goals[d.category].grab.point),
                                                 (cfg.goals[d.category].grab.u, cfg.goals[d.category].grab.v)))
        cat = det.category
        if cat != target.category:
            self.log.event("retarget", was=target.category, now=cat)
            target.category, target.label = cat, det.label
        goal = cfg.goals[cat].grab
        await self._step(f"wrist servo {det.label}")
        sres = await pixel_servo(self.eyes, goal, track(cat, "wrist", goal, cfg), f"grab_{cat}")
        self.log.event("grab_servo", status=sres["status"], rounds=sres["rounds"])
        if sres["status"] != "at_goal":
            self._failed(target, f"grab servo {sres['status']}")
            await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
            return
        if await self.grab(target, cat):
            await self.deliver(target, cat)
        else:
            await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)

    def _failed(self, target: Any, why: str) -> None:
        target.failures += 1
        if target.failures >= self.cfg.max_failures:
            target.done = True
            self.stats["skipped"] += 1
        self.log.event("item_failed", category=target.category, why=why, failures=target.failures,
                       skipped=target.done)

    async def grab(self, target: Any, cat: str) -> bool:
        cfg = self.cfg
        goal = cfg.goals[cat].grab
        self.stats["grab_attempts"] += 1
        await self._step(f"VLA grab {cat}")
        try:
            out = await VlaSkill("pick", self.settings).run(self._ctx("pick"), {"category": cat})
        except SkillError as e:
            self.log.event("grab_vla_failed", error=str(e))
            self._failed(target, "grab VLA")
            return False
        grip = float(self.port.arm_state().get(GRIPPER, 0.0))
        look = await self.eyes.look("grab_check", holding=True)
        tu, tv = goal.tols()
        still = [d for d in look.items("wrist", cfg, cat)
                 if abs(d.point(goal.point)[0] - goal.u) <= 2 * tu and abs(d.point(goal.point)[1] - goal.v) <= 2 * tv]
        ok = grip > cfg.goals[cat].holding_min and not still
        self.eyes.snap(look, "grab_check", f"grab {cat}: gripper {grip:.1f} (holding > {cfg.goals[cat].holding_min}), "
                       f"item still at goal: {bool(still)} -> {'OK' if ok else 'MISSED'}", goal)
        self.log.event("grab_result", ok=ok, gripper=round(grip, 1), still_seen=bool(still),
                       vla={k: out.get(k) for k in ("ended", "attempts", "duration_s", "max_gripper")})
        if not ok:
            self._failed(target, "grab missed")
            return False
        if target in self.eyes.map.items:  # picked: its entry must not swallow a neighbour's sightings
            self.eyes.map.items.remove(target)
        self.stats["grab_ok"] += 1
        return True

    async def deliver(self, target: Any, cat: str) -> None:
        cfg = self.cfg
        label = cfg.container_for(cat)
        # gripper fully closed while carrying (real runs 2026-12-07, 61c565a11: items slipped with "hold")
        await self._pose(gripper="close")
        await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
        res: dict[str, Any] = {"status": "not_found"}
        for attempt in (1, 2):
            await self._step(f"to the {label} (try {attempt})")
            res = await approach_box(self.eyes, label, cfg.goals[cat].place)
            self.log.event("box_servo", attempt=attempt, status=res["status"], phase=res.get("phase"),
                           rounds=res.get("rounds"))
            if res["status"] in ("at_goal", "max_iters"):
                break
            await self._centre()  # box not found / lost: look again from the centre
        grip = float(self.port.arm_state().get(GRIPPER, 0.0))
        if grip <= min(g.holding_min for g in cfg.goals.values()):
            self.log.event("dropped", gripper=round(grip, 1))  # lost on the way: nothing to place
            return
        if res["status"] not in ("at_goal", "max_iters"):
            # no box to place into: put the item down here and leave this category alone from now on
            self.blocked.add(cat)
            self.log.event("box_not_found", box=label, blocked=sorted(self.blocked))
            await self._release_if_holding()
            await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
            await self._pose()
            return
        self.stats["place_attempts"] += 1
        await self._step(f"VLA place {cat} ({res['status']})")
        params = {"station": cat}
        try:
            out = await VlaSkill("place", self.settings).run(self._ctx("place"), params)
            self.stats["place_ok"] += 1
            self.stats["sorted"] += 1
            self.log.event("place_result", ok=True, at_goal=res["status"] == "at_goal",
                           vla={k: out.get(k) for k in ("ended", "attempts", "duration_s", "max_gripper")})
        except SkillError as e:
            self.log.event("place_vla_failed", error=str(e))
            await self._release_if_holding()
        await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
        await self._pose()
