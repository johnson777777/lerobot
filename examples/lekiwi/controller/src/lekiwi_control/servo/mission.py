"""The visual-servo mission: until the field is empty, at the arena centre (odometry origin):

1. sweep: turn in `scan.step_deg` steps, look with both cameras, put every floor item and box on the odometry map
   (items in a box - `in_container` - are never added); stop at the first stop with an unsorted item;
2. approach the nearest item on the map with the front camera until the wrist camera sees an item;
3. wrist pixel servo: the item to where it sat at the start of the grab demos (goals.<category>.grab);
4. VLA grab (skills/vla.py VlaSkill: stop rule, retries); success = the gripper reads above
   goals.<category>.holding_min AND the wrist no longer sees the item at the goal;
5. back out, find the box of that category, approach it, front pixel servo to the place goal;
6. VLA place (fails -> gripper opened where it is), back out, back to the centre.
With a Claude judge (--judge): it also decides the grab check (4), checks every place (outside the box: the item goes
back on the map) and, before the mission ends on an empty field, looks at the last sweep for anything OWL missed.

The arm stays at the lekiwi-comp start pose (`pose`) the whole time: the views then match the demos and the VLA starts
where its demos started. Items that failed `max_failures` times are skipped. Ends when `scan.empty_sweeps` full
sweeps in a row see no unsorted item, at the time limit, on ServoError, when the robot link disarms, or after
MAX_ERRORS_IN_ROW items in a row ended in a motion or arm error.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

from ..core.errors import Conflict
from ..geometry2d import to_frame
from ..navigation.motion import NavError, return_to_centre
from ..skills.arm import ArmPoseSkill
from ..skills.base import SkillContext, SkillError
from ..skills.vla import GRIPPER, VlaSkill
from .config import ServoConfig
from .servo import (
    Eyes,
    Look,
    ServoError,
    approach_box,
    approach_item,
    drive,
    move,
    pixel_servo,
    spin_scan,
    track,
    turn_by,
)
from .vision import Sighting, colour_boxes, floor_pos, to_world

PUSH_FAR_M = 0.6  # farther than this from the grab point: another item, not the pushed target


class PushWatch:
    """During a VLA grab (base still): front-camera glances for the target knocked away from the grab point. Two
    sightings in a row of a new floor item of its category push_m..PUSH_FAR_M from the grab point = pushed."""

    def __init__(self, eyes: Eyes, target: Any, cat: str, grab_xy: tuple[float, float], grip_open: float) -> None:
        self.eyes, self.cat, self.grab_xy, self.grip_open = eyes, cat, grab_xy, grip_open
        self.others = [s.xy for s in eyes.map.items if s is not target and s.category == cat]
        self.at: tuple[float, float] | None = None

    def moved(self, look: Look) -> tuple[float, float] | None:
        cfg = self.eyes.cfg
        for d in look.items("front", cfg, self.cat):
            p = floor_pos(d, self.eyes.cams)
            if p is None:
                continue
            xy = to_world(look.pose, p)
            if (cfg.push_m <= math.dist(xy, self.grab_xy) <= PUSH_FAR_M
                    and all(math.dist(xy, o) > 1.5 * cfg.merge_radius_m for o in self.others)):
                return xy
        return None

    async def run(self) -> None:
        hits, opened = 0, False
        while self.at is None and self.eyes.cfg.push_watch_s > 0:  # read live: the tuning panel may turn it off
            grip = float(self.eyes.port.arm_state().get(GRIPPER, 0.0))
            opened = opened or grip >= self.grip_open
            if opened and grip < self.grip_open:
                return  # closed after opening: an item in the hand can show on the front camera, stop watching
            look = await self.eyes.glance(holding=True)
            xy = self.moved(look)
            hits = hits + 1 if xy else 0
            if hits >= 2:
                self.at = xy
            await asyncio.sleep(self.eyes.cfg.push_watch_s)

MAX_ERRORS_IN_ROW = 3


class ServoMission:
    def __init__(self, port: Any, eyes: Eyes, settings: Any, cfg: ServoConfig,
                 confirm: Callable[[str], Awaitable[None]] | None = None, clock: Callable[[], float] = time.monotonic,
                 time_limit_s: float | None = None, judge: Any = None) -> None:
        self.judge = judge  # servo/judge.py ClaudeJudge, or None: the local checks only
        self.port, self.eyes, self.settings, self.cfg = port, eyes, settings, cfg
        self.log = eyes.log
        self.confirm = confirm
        self.clock = clock
        self.limit = time_limit_s or cfg.time_limit_s
        self.stats: dict[str, Any] = {"sorted": 0, "grab_attempts": 0, "grab_ok": 0, "place_attempts": 0,
                                      "place_ok": 0, "place_outside": 0, "skipped": 0, "sweeps": 0, "errors": 0,
                                      "field_checks": 0}
        self.blocked: set[str] = set()  # categories whose box could not be found: their items are left
        self.box_misses: dict[str, int] = {}  # per category: deliveries that found no box
        self.sweep_views: list[tuple[Any, Any]] = []  # (pose, front image) of every stop of the last sweep

    # ------------------------------------------------------------------ helpers
    def _ctx(self, action: str) -> SkillContext:
        async def wait(msg: str) -> None:
            if self.confirm:
                await self.confirm(msg)

        # the arm moves (a VLA may push items, the wrist camera moves): robot parts only from looks after it
        self.eyes.past.clear()
        return SkillContext(execution_id=f"servo-{action}", action_id=action, implementation="policy", injected=None,
                            report_progress=lambda f, m: None, log=lambda m: self.log.event("skill_log", msg=m),
                            wait_for_operator=wait, robot=self.port)

    async def _step(self, what: str) -> None:
        self.log.event("phase", what=what, elapsed_s=round(self.clock() - self.t0, 1))
        if self.confirm:
            await self.confirm(what)

    async def _pose(self, gripper: str = "pose", pose: str = "home") -> None:
        await ArmPoseSkill(self.settings).run(self._ctx("arm_pose"), {"pose": pose, "gripper": gripper})

    async def _carry_pose(self) -> None:
        """Arm swung to the side (script.poses carry), gripper closed: the held item out of the front camera."""
        script = self.settings.script
        if self.cfg.carry_pan_deg and script is not None and "carry" in script.poses:
            await self._pose(gripper="close", pose="carry")
            self.log.event("carry_pose", pan_deg=self.cfg.carry_pan_deg)
        else:
            await self._pose(gripper="close")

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
                            if await self._field_check():
                                empty = 0
                                continue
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
        """Turn (one full turn at most) until an unsorted item is on the map: without stopping (scan.continuous), then
        one still look where it stopped; or in turn-stop-look steps."""
        self.stats["sweeps"] += 1
        await self._step("sweep")
        c = self.cfg.scan
        if c.continuous:
            found, views = await spin_scan(self.eyes, lambda: any(s.n >= c.spin_hits for s in self._candidates()),
                                           c.step_deg)
            self.sweep_views = [(v.pose, v.images["front"]) for v in views]
            for k, v in enumerate(views):
                self.eyes.snap(v, f"sweep{k}", f"sweep on the move, view {k + 1}")
            if found:
                look = await self.eyes.look("sweep_stop")
                self.eyes.snap(look, "sweep_stop", f"sweep stopped: {len(self._candidates())} unsorted item(s) on "
                               f"the map, boxes {sorted(self.eyes.map.boxes)}")
            self.log.event("sweep", found=found, views=len(views))
            return found
        n = int(math.ceil(360 / c.step_deg))
        self.sweep_views = []
        for k in range(n):
            look = await self.eyes.look(f"sweep{k}")
            self.sweep_views.append((look.pose, look.images["front"]))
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
            # the wrist never saw it where the front put it: a false detection (real run 2026-12-09: tripod feet as
            # red_marker); retrying only drives at it again, so skip it now
            target.failures = self.cfg.max_failures - 1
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
        """VLA grab; if the item was pushed away (seen during the run or after a miss), reposition the base on it and
        grab again, up to regrab_max times."""
        for rnd in range(self.cfg.regrab_max + 1):
            res = await self._grab_once(target, cat)
            if res != "moved":
                return res == "ok"
            if rnd == self.cfg.regrab_max or not await self._reposition(target, cat):
                break
        self._failed(target, "pushed away")
        return False

    async def _grab_once(self, target: Any, cat: str) -> str:
        """ok | missed (already counted as a failure) | moved (pushed off the grab point, still in view)."""
        cfg = self.cfg
        goal = cfg.goals[cat].grab
        self.stats["grab_attempts"] += 1
        await self._step(f"VLA grab {cat}")
        gbase = self.eyes.cams["wrist"].ground(goal.u, goal.v, goal.z) or (0.25, 0.0)
        assert self.settings.script is not None
        watch = PushWatch(self.eyes, target, cat, to_world(self.port.latest().odom, gbase),
                          self.settings.script.vla.gripper_open_min / 2)
        task = asyncio.create_task(watch.run())
        out: dict[str, Any] = {}
        err = None
        try:
            out = await VlaSkill("pick", self.settings).run(self._ctx("pick"),
                                                            {"category": cat, "abort": lambda: watch.at is not None})
        except SkillError as e:
            err = str(e)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if watch.at is not None:
            self.log.event("grab_pushed", category=cat, at=[round(v, 3) for v in watch.at])
            return "moved"
        grip = float(self.port.arm_state().get(GRIPPER, 0.0))
        look = await self.eyes.look("grab_check", holding=True)
        tu, tv = goal.tols()
        still = [d for d in look.items("wrist", cfg, cat)
                 if abs(d.point(goal.point)[0] - goal.u) <= 2 * tu and abs(d.point(goal.point)[1] - goal.v) <= 2 * tv]
        ok = err is None and grip > cfg.goals[cat].holding_min and not still
        verdict = await self._ask_judge(look, cat, grip)
        if verdict is not None:
            # the judge decides; the gripper only vetoes a half-open grab. Its reading says nothing more: closed on
            # nothing it read 7.4, the same as on a marker, a tool or a screw (real run 2026-12-09 062835: the
            # gripper overruled Claude's correct 'none' and the robot carried an empty gripper to the bin)
            jok = verdict.holding != "none" and grip <= cfg.gripper_held_max
            if jok != ok:
                self.log.event("judge_overrides", local_ok=ok, judge_ok=jok, judge_said=verdict.holding,
                               gripper=round(grip, 1))
            ok = jok
            if not ok and verdict.target != "none":
                self.log.event("grab_pushed", category=cat, at=verdict.target, gripper=round(grip, 1))
                return "moved"
        self.eyes.snap(look, "grab_check", f"grab {cat}: gripper {grip:.1f} (holding > {cfg.goals[cat].holding_min}), "
                       f"item still at goal: {bool(still)} -> {'OK' if ok else 'MISSED'}", goal)
        self.log.event("grab_result", ok=ok, gripper=round(grip, 1), still_seen=bool(still), error=err,
                       vla={k: out.get(k) for k in ("ended", "attempts", "duration_s", "max_gripper")})
        if not ok:
            # missed and the item is off the grab point but in view (wrist elsewhere, or front past the grab point)
            if verdict is None and not still and grip <= cfg.goals[cat].holding_min and (
                    look.items("wrist", cfg, cat) or watch.moved(look)):
                self.log.event("grab_pushed", category=cat, at=None)
                return "moved"
            self._failed(target, "grab VLA" if err else "grab missed")
            return "missed"
        if target in self.eyes.map.items:  # picked: its entry must not swallow a neighbour's sightings
            self.eyes.map.items.remove(target)
        self.stats["grab_ok"] += 1
        return "ok"

    async def _ask_judge(self, look: Look, cat: str, gripper: float) -> Any:
        """The judge's verdict on the grab_check frames, or None (no judge, error, timeout): the local check stands."""
        return await self._ask("after_grab", look.images, cat)

    async def _ask(self, what: str, *args: Any, timeout_s: float | None = None) -> Any:
        """judge.<what>(*args) in a thread, or None (no judge, error, timeout): the caller's local rule stands."""
        if self.judge is None:
            return None
        t0 = time.monotonic()
        try:
            v = await asyncio.wait_for(asyncio.to_thread(getattr(self.judge, what), *args),
                                       timeout_s or self.cfg.judge_timeout_s)
        except Exception as e:  # noqa: BLE001  no network / no key / spend cap / timeout: fall back
            self.log.event("judge", ask=what, error=f"{type(e).__name__}: {e}", s=round(time.monotonic() - t0, 1))
            return None
        self.log.event("judge", ask=what, s=round(time.monotonic() - t0, 1), **v.model_dump(),
                       spent_usd=round(float(getattr(self.judge, "spent", 0.0)), 4))
        return v

    async def _place_check(self, cat: str, box: str) -> bool:
        """After a VLA place (backed off, arm at the start pose): False when the judge sees the item outside the box.
        It goes back on the map where the judge saw it, pinned: the box keep-out would hide an item next to a box."""
        if self.judge is None:
            return True
        look = await self.eyes.look("place_check")
        v = await self._ask("after_place", look.images, cat, box)
        if v is None or v.result != "outside":
            return True
        self.stats["place_outside"] += 1
        p = self.eyes.cams["front"].ground(v.u, v.v, 0.0) if 0 <= v.u <= 1 and 0 <= v.v <= 1 else None
        xy = to_world(look.pose, p) if p is not None else None
        if xy is not None:
            label = next(lbl for lbl, c in self.cfg.items.items() if c == cat)
            self.eyes.map.items.append(Sighting("item", label, cat, xy, pinned=True))
        self.eyes.snap(look, "place_outside", f"judge: the {cat} fell outside the {box}: {v.reason}")
        self.log.event("place_outside", category=cat, box=box, xy=None if xy is None else [round(c, 3) for c in xy])
        return False

    async def _field_check(self) -> bool:
        """Before ending on an empty field, the judge looks at the last sweep's front views (OWL misses small screws
        from afar). True: it saw an item and the robot drove toward it; sweep again from there."""
        if self.judge is None or self.stats["field_checks"] >= self.cfg.field_checks or not self.sweep_views:
            return False
        self.stats["field_checks"] += 1
        v = await self._ask("field_left", [img for _, img in self.sweep_views],
                            timeout_s=2 * self.cfg.judge_timeout_s)  # one turn of images: a longer answer
        if v is None or v.object == "none" or not 0 <= v.view < len(self.sweep_views):
            return False
        p = self.eyes.cams["front"].ground(v.u, v.v, 0.0) if 0 <= v.u <= 1 and 0 <= v.v <= 1 else None
        if p is None:  # above the horizon: not on the floor
            return False
        xy = to_world(self.sweep_views[v.view][0], p)
        rel = to_frame(self.port.latest().odom, xy)
        dist = min(self.cfg.field_check_max_m, max(0.0, math.hypot(*rel) - self.cfg.field_check_stop_m))
        self.log.event("field_check", object=v.object, view=v.view, xy=[round(c, 3) for c in xy],
                       drive_m=round(dist, 3), reason=v.reason)
        await self._step(f"judge: a {v.object} left, drive {dist:.2f} m toward it")
        await move(self.port, dist, math.atan2(rel[1], rel[0]), self.cfg)
        return True

    async def _reposition(self, target: Any, cat: str) -> bool:
        """Arm back to the start pose, find the pushed item (wrist first, else front), bring it to the grab goal."""
        cfg = self.cfg
        goal = cfg.goals[cat].grab
        await self._step(f"reposition on {cat}")
        await self._pose()
        known = {id(s) for s in self.eyes.map.items}
        look = await self.eyes.look("reposition")
        # a new sighting of this category now is the pushed target itself: no second map entry to chase later
        self.eyes.map.items = [s for s in self.eyes.map.items if id(s) in known or s.category != target.category]
        if not look.items("wrist", cfg, cat):
            xs = [to_world(look.pose, p) for d in look.items("front", cfg, cat)
                  if (p := floor_pos(d, self.eyes.cams)) is not None]
            if not xs:
                self.log.event("reposition", status="not_found")
                return False
            target.xy = min(xs, key=lambda xy: math.dist(xy, target.xy))
            gbase = self.eyes.cams["wrist"].ground(goal.u, goal.v, goal.z) or (0.25, 0.0)
            res = await approach_item(self.eyes, target, gbase)
            if res["status"] != "handoff":
                self.log.event("reposition", status=res["status"])
                return False
        sres = await pixel_servo(self.eyes, goal, track(cat, "wrist", goal, cfg), f"regrab_{cat}")
        self.log.event("reposition", status=sres["status"], rounds=sres["rounds"])
        return sres["status"] == "at_goal"

    async def _wrist_on_box(self, label: str) -> None:
        """Creep forward until the wrist sees the box's colour, as at the demos' place starts. The front goal (the
        box's top edge, near the camera's height) barely moves with distance. Boxes without a colour: no check."""
        cfg = self.cfg
        if label not in cfg.colour_boxes:
            return
        for k in range(cfg.place_wrist_creeps + 1):
            look = await self.eyes.look(f"place_wrist{k}", holding=True)
            if any(d.label == label for d in colour_boxes(look.images["wrist"], "wrist", cfg, set())):
                self.log.event("place_wrist", box=label, status="seen", creeps=k)
                return
            if k < cfg.place_wrist_creeps:
                await drive(self.port, cfg.place_creep_m, self.port.cfg.back_speed_m_s)
        self.eyes.snap(look, "place_wrist_unseen", f"place: the wrist never saw the {label}")
        self.log.event("place_wrist", box=label, status="unseen", creeps=cfg.place_wrist_creeps)

    async def deliver(self, target: Any, cat: str) -> None:
        cfg = self.cfg
        label = cfg.container_for(cat)
        # gripper fully closed while carrying (real runs 2026-12-07, 61c565a11: items slipped with "hold"); arm swung
        # to the side so the held item does not hide the box from the front camera
        await self._carry_pose()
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
        if self.cfg.carry_pan_deg:
            await self._pose(gripper="close")  # swing back: the wrist check and the VLA place start from home
        grip = float(self.port.arm_state().get(GRIPPER, 0.0))
        if grip <= min(g.holding_min for g in cfg.goals.values()):
            self.log.event("dropped", gripper=round(grip, 1))  # lost on the way: nothing to place
            return
        if res["status"] not in ("at_goal", "max_iters"):
            # no box to place into: put the item down here (it is grabbed again later). A box on the map was only
            # hidden (real run 2026-12-09 062835: a marker held pointing forward covered the front camera); after
            # box_misses_max such deliveries, or a box never seen, leave the category alone
            self.box_misses[cat] = self.box_misses.get(cat, 0) + 1
            if label not in self.eyes.map.boxes or self.box_misses[cat] >= cfg.box_misses_max:
                self.blocked.add(cat)
            self.log.event("box_not_found", box=label, misses=self.box_misses[cat], blocked=sorted(self.blocked))
            await self._release_if_holding()
            await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
            await self._pose()
            return
        await self._wrist_on_box(label)
        self.stats["place_attempts"] += 1
        await self._step(f"VLA place {cat} ({res['status']})")
        params = {"station": cat}
        placed = False
        try:
            out = await VlaSkill("place", self.settings).run(self._ctx("place"), params)
            placed = True
            self.log.event("place_result", ok=True, at_goal=res["status"] == "at_goal",
                           vla={k: out.get(k) for k in ("ended", "attempts", "duration_s", "max_gripper")})
        except SkillError as e:
            self.log.event("place_vla_failed", error=str(e))
            await self._release_if_holding()
        await drive(self.port, -cfg.backoff_m, self.port.cfg.back_speed_m_s)
        await self._pose()
        if placed and await self._place_check(cat, label):
            self.stats["place_ok"] += 1
            self.stats["sorted"] += 1
