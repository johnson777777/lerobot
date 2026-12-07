"""Script controller (docs/HIGH_LEVEL_CONTROLLER.md): fixed route over the seat table, one step
at a time through the executor queue (every step logged, stoppable, Pass/Fail in dev mode).

Missions (configs/missions.yaml):
- `scripted_centre` / `scripted_direct`: per item, go to its seat -> arm home -> VLA pick ->
  arm carry -> (centre) -> go to its container -> arm home -> VLA place -> arm carry -> (centre).
  direct: every go_to_slot first backs out along its arrival line to circle.via_radius_m (`back_out`),
  so the robot never drives along the ring past a container (mission `contest`: slots_contest.yaml).
  Failed picks are retried after backing out, failed places are retried, and a place that keeps
  failing ends with the gripper opened where it is (`place(release=true)`). Ends at the centre.
- `dry_centre` / `dry_direct`: the same route, but at every seat only `gripper(cycle)`: no VLA,
  no arm poses, no retries, no success checks (mobility test on the real robot).

Base motion follows the camera rule: turns, forward drives, and backing up only along the line
just driven (`return_to_centre(mode=forward)`).
"""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..core.config import TaskConfig
from ..core.errors import Conflict, InvalidInput
from ..core.events import EventBus
from ..core.executor import AutoVerifier, Executor
from ..core.registry import Condition
from ..core.rollouts import RolloutLog
from ..core.schemas import MissionState, QueueItem, TaskMissionSpec, Verification, utcnow


class _MissionOver(Exception):
    pass


class ScriptSession:
    """What the runtime provides for one run: the robot view (odometry), a clock, the verifier."""

    def __init__(self, view: Any, clock: Callable[[], float], verifier: AutoVerifier | None,
                 environment: str, truth: Any = None) -> None:
        self.view = view            # live port (latest() -> Perception with odometry)
        self.clock = clock          # seconds (sim time in the simulator)
        self.verifier = verifier    # ground-truth verifier (simulation) or None
        self.environment = environment
        self.truth = truth          # simulator world (rollout logs only)


@dataclass
class Item:
    id: str          # seat name
    label: str
    category: str
    status: str = "on_seat"   # on_seat | held | sorted | skipped | given_up | visited
    skips: int = 0


class ScriptController:
    def __init__(self, executor: Executor, bus: EventBus, missions: list[TaskMissionSpec], settings: TaskConfig,
                 session: Callable[[], ScriptSession], halt: Callable[[str], Awaitable[None]],
                 rollouts: RolloutLog) -> None:
        self.executor = executor
        self.bus = bus
        self.missions = {m.id: m for m in missions}
        self.settings = settings
        self._session_factory = session
        self._halt = halt
        self.rollouts = rollouts
        self.mission: MissionState | None = None
        self._task: asyncio.Task[None] | None = None
        self.s: ScriptSession | None = None
        self.cfg = settings
        self.stats: dict[str, Any] = {}
        self.run_id = ""
        self.slots: Any = None    # navigation.slots.SlotTable (set by the runtime)
        self.script: Any = None   # core.config.ScriptConfig
        self.circle: Any = None   # core.config.CircleConfig
        self.categories: Any = None
        self._t0 = 0.0

    @property
    def active(self) -> bool:
        return self.mission is not None and self.mission.state == "running"

    # ------------------------------------------------------------------ control
    def start(self, mission_id: str, competition: bool | None = None) -> MissionState:
        spec = self.missions.get(mission_id)
        if spec is None:
            raise InvalidInput(f"unknown mission {mission_id!r}")
        if self.active:
            raise Conflict("a mission is already running")
        try:
            self.cfg = TaskConfig.model_validate({**self.settings.model_dump(), **spec.settings})
        except ValueError as exc:
            raise InvalidInput(f"mission {mission_id}: bad settings: {exc}") from exc
        if self.slots is None or not self.slots.items():
            raise Conflict("no seat table with item seats (paths.slots)")
        self.s = self._session_factory()
        comp = self.cfg.competition_mode if competition is None else competition
        self.run_id = f"{mission_id}-{uuid.uuid4().hex[:6]}"
        verification = "human Pass/Fail per step"
        verifier = None
        if comp:
            verifier = self.s.verifier
            verification = "automatic (sim ground truth)"
            if verifier is None:  # real robot: no ground truth, nobody to ask during a contest run
                verifier = _skill_report
                verification = "skill report (each skill's own checks, e.g. gripper; no ground truth)"
        self.stats = {"node": "START", "item": None, "sorted": 0, "skips": 0, "given_up": 0, "retries": 0,
                      "pick_attempts": 0, "place_attempts": 0, "competition": comp, "verification": verification,
                      "variant": self.cfg.script_variant, "dry_run": self.cfg.script_dry,
                      "time_limit_s": self.cfg.time_limit_s, "elapsed_s": 0.0, "end_reason": None,
                      "run_id": self.run_id}
        self.mission = MissionState(mission_id=mission_id)
        self.mission.details = self.stats
        self.executor.auto_verifier = verifier
        self._t0 = self.s.clock()
        self.bus.log("info", "controller", f"mission {mission_id} started ({verification}, "
                     f"time limit {self.cfg.time_limit_s:.0f} s)")
        self._task = asyncio.get_running_loop().create_task(self._loop())
        self.bus.changed()
        return self.mission

    def stop(self, reason: str = "stopped") -> None:
        if self.active:
            assert self.mission is not None
            self.mission.state = "stopped"
            self.stats["end_reason"] = "stop"
            self.bus.log("warn", "controller", f"mission {self.mission.mission_id} stopped: {reason}")
        self.executor.auto_verifier = None
        task, self._task = self._task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self.bus.changed()

    def _end(self, state: str, message: str, reason: str) -> None:
        assert self.mission is not None
        if self.mission.state != "running":
            return
        self._tick()
        self.mission.state = state  # type: ignore[assignment]
        self.stats["end_reason"] = reason
        self.stats["node"] = "END"
        self.executor.auto_verifier = None
        summary = {k: self.stats[k] for k in ("sorted", "skips", "given_up", "retries", "elapsed_s", "end_reason")}
        self.bus.log("info" if state == "completed" else "error", "controller",
                     f"mission {self.mission.mission_id} {state}: {message}", summary)
        self.bus.changed()

    # -------------------------------------------------------------------- steps
    def _now(self) -> float:
        assert self.s is not None
        return self.s.clock()

    def _tick(self) -> None:
        self.stats["elapsed_s"] = round(self._now() - self._t0, 1)

    def _time_up(self) -> bool:
        return self._now() - self._t0 >= self.cfg.time_limit_s - 1e-9

    async def _time_limit(self) -> None:
        self._end("completed", f"time limit {self.cfg.time_limit_s:.0f} s reached", "time_limit")
        await self._halt("time limit reached")
        raise _MissionOver

    def _implementation(self, action_id: str) -> str:
        assert self.s is not None
        if self.s.environment == "dummy":
            return "mock"  # no robot: timed stand-ins, to try the flow
        return "policy" if action_id in ("pick", "place") else "classical"

    async def _step(self, node: str, action_id: str, params: dict[str, Any], rationale: str) -> QueueItem:
        """Enqueue one skill, run it and wait until it is terminal (time limit checked while waiting)."""
        assert self.mission is not None
        if self._time_up():
            await self._time_limit()
        mission = self.mission
        mission.step += 1
        self.stats["node"] = node
        self._tick()
        entry = {"ts": utcnow().isoformat(), "mission_id": mission.mission_id, "action_id": action_id,
                 "parameters": params, "rationale": f"{node}: {rationale}", "node": node}
        mission.last_decision = entry
        self.bus.decision(entry)
        item = self.executor.enqueue(action_id, params, implementation=self._implementation(action_id),
                                     source="script_controller", rationale=f"{node}: {rationale}")
        if self.executor.state in ("idle", "completed", "stopped"):
            self.executor.run()
        waiter = asyncio.ensure_future(self.executor.wait_terminal(item.item_id))
        try:
            while not waiter.done():
                await asyncio.wait({waiter}, timeout=0.05)
                if mission.state != "running":
                    raise _MissionOver
                if not waiter.done() and self._time_up():
                    await self._time_limit()
        finally:
            if not waiter.done():
                waiter.cancel()
        done = waiter.result()
        if mission.state != "running":
            raise _MissionOver
        if done.status == "CANCELLED":
            self._end("stopped", f"{action_id} cancelled", "stop")
            raise _MissionOver
        if done.status in ("FAILED", "TIMED_OUT"):
            self.executor.clear()  # unblock the queue: the script handles the failure
        self.executor.prune(self.cfg.keep_queue_items)
        self._tick()
        self.bus.changed()
        return done

    # --------------------------------------------------------------------- loop
    async def _loop(self) -> None:
        try:
            await self._route()
        except _MissionOver:
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # report instead of dying silently
            if self.mission is not None and self.mission.state == "running":
                self._end("failed", f"controller error: {exc!r}", "error")
                await self._halt("script controller error")

    def _items(self) -> list[Item]:
        table = self.slots
        order = list(self.script.order) or [s.name for s in table.items()]
        bad = [n for n in order if (s := table.seat(n)) is None or s.kind != "item"]
        if bad:
            raise InvalidInput(f"script.order names unknown item seats: {bad}")
        return [Item(n, table.seat(n).label, table.seat(n).category) for n in order]

    async def _route(self) -> None:
        items = self._items()
        if self._away_from_centre():
            await self._ret("seat positions are measured from the centre: back to it first")
        if self.cfg.script_dry:
            await self._dry_route(items)
            return
        if self.script.align.enabled and not self.cfg.script_dry and self.s.environment != "dummy":
            from ..skills.align import preload  # noqa: PLC0415  (transformers only when alignment is on)

            self.bus.log("info", "controller", "loading the alignment detector")
            await preload(self.script.align, self.categories)
        await self._arm("carry", "close", "start: arm to the carry pose (keeps the front camera clear)")
        for _ in range(self.cfg.max_skips + 1):
            todo = [o for o in items if o.status in ("on_seat", "skipped")]
            if not todo:
                break
            for o in todo:
                await self._script_item(o)
        if self._away_from_centre():
            await self._ret("script done: back to the centre")
        await self._arm("home", "pose", "script done: arm back to home, as at the start")
        self._end("completed", f"script done: {self.stats['sorted']}/{len(items)} sorted "
                  f"({self.cfg.script_variant} variant)", "script_done")

    def _away_from_centre(self) -> bool:
        assert self.s is not None
        o = self.s.view.latest().odom
        return math.hypot(o.x, o.y) > 2 * self.circle.centre_tol_m

    def _retry_allowed(self) -> bool:
        left = self.cfg.time_limit_s - (self._now() - self._t0)
        if left < self.script.min_time_for_retry_s:
            self.bus.log("warn", "controller", f"only {left:.0f} s left: no retry")
            return False
        return True

    def _instr(self, action: str, category: str) -> str:
        cats = self.categories
        return (cats.instruction(action, category) if cats is not None else None) or f"{action} {category}"

    async def _arm(self, pose: str, gripper: str, why: str) -> QueueItem:
        a = await self._step("ARM_POSE", "arm_pose", {"pose": pose, "gripper": gripper}, why)
        if a.status != "SUCCEEDED":
            self.bus.log("warn", "controller", f"arm pose {pose!r} failed: "
                         f"{(a.result.error if a.result else None) or a.message}")
        return a

    async def _align(self, target: str, seat: str, why: str) -> QueueItem | None:
        """View alignment before a VLA call (script.align.enabled; skills/align.py). Its result never stops the item."""
        al = self.script.align
        if not al.enabled or self.cfg.script_dry or target.split("/")[0] not in al.stages:
            return None
        return await self._step("ALIGN", "align_view", {"target": target, "seat": seat}, why)

    async def _ret(self, why: str) -> QueueItem:
        return await self._step("RETURN", "return_to_centre", {"mode": "forward"}, why)

    async def _go(self, seat: str, why: str) -> QueueItem:
        refine = float(self.cfg.slot_refine_deg or 0.0)
        params: dict[str, Any] = {"seat": seat, **({"refine_deg": refine} if refine else {})}
        if self.cfg.script_variant == "direct":  # never drive along the ring past a container: back out first
            params["via_m"] = self.circle.via_radius_m
        return await self._step("GO_TO_SLOT", "go_to_slot", params, why)

    def _skip(self, o: Item, why: str) -> None:
        o.skips += 1
        self.stats["skips"] += 1
        if o.skips > self.cfg.max_skips:
            o.status = "given_up"
            self.stats["given_up"] += 1
            self.bus.log("warn", "controller", f"giving up on {o.id} ({o.label}): {why}")
        else:
            o.status = "skipped"
            self.bus.log("warn", "controller", f"skip {o.id} ({o.label}): {why}; retried in the next round")
        self.stats["item"] = None

    async def _script_item(self, o: Item) -> None:
        script, direct = self.script, self.cfg.script_variant == "direct"
        ign = self.cfg.ignore_failures  # demo run: one attempt each, always carry on to the container / next item
        pick_retries, place_retries = (0, 0) if ign else (script.pick_retries, script.place_retries)
        self.stats["item"] = f"{o.id} ({o.label}, {o.category})"
        picked = False
        for attempt in range(1, pick_retries + 2):
            if attempt > 1:
                if not self._retry_allowed():
                    break
                self.stats["retries"] += 1
            g = await self._go(o.id, f"{o.label} ({o.category}): face its seat, drive to the pick distance; "
                                     f"attempt {attempt}/{pick_retries + 1}")
            if g.status == "SUCCEEDED" or ign:
                await self._arm("home", "pose", f"{o.label}: arm to home, where the pick demos start")
                await self._align(f"pick/{o.category}", o.id, f"{o.label}: wrist camera, move to where the pick demos start")
                self.stats["pick_attempts"] += 1
                pk = await self._step("PICK", "pick", {"item_id": o.id, "category": o.category},
                                      f"VLA: {self._instr('pick', o.category)}; attempt {attempt}")
                self._log("pick", o, pk, attempt)
                await self._arm("carry", "close", f"{o.label}: carry pose, gripper fully closed (items slipped)")
                if pk.status == "SUCCEEDED" or ign:
                    if pk.status != "SUCCEEDED":  # demo: act as if picked, so the place step is not refused
                        self.executor.world.apply_effects(self.s.environment, [Condition(kind="holding", value=o.id)], {})
                    picked = True
                    break
            await self._ret(f"{o.label}: pick attempt {attempt} failed; back out before retrying")
        if not picked:
            self._skip(o, f"not picked after {pick_retries + 1} attempts")
            return
        o.status = "held"
        if not direct:
            await self._ret(f"holding the {o.label}: back to the centre")
        seat = self.slots.home_seat(o.category)
        placed = False
        for attempt in range(1, place_retries + 2):
            if attempt > 1:
                if not self._retry_allowed():
                    break
                self.stats["retries"] += 1
            g = await self._go(seat.name, f"holding the {o.label}: go to the {seat.label}; attempt {attempt}")
            if g.status != "SUCCEEDED" and not ign:
                await self._ret(f"could not reach the {seat.label}: back to the centre")
                continue
            await self._align(f"place/{o.category}", seat.name, f"at the {seat.label}: front camera, move to where the place demos start")
            await self._arm("home", "close", f"at the {seat.label}: arm to home, gripper closed, for the place demo")
            self.stats["place_attempts"] += 1
            pl = await self._step("PLACE", "place", {"item_id": o.id, "station": o.category},
                                  f"VLA: {self._instr('place', o.category)}; attempt {attempt}")
            self._log("place", o, pl, attempt)
            if pl.status == "SUCCEEDED":
                await self._arm("carry", "close", "placed: wrist up, gripper closed")
                placed = True
                break
            await self._arm("carry", "hold", "place failed: wrist up, keep the grip as it is (never squeeze)")
        if placed:
            o.status = "sorted"
            self.stats["sorted"] += 1
            self.bus.log("info", "controller", f"sorted {o.id} ({o.label}) into the {seat.label}")
        else:  # last resort: open the gripper here so the next pick starts empty
            await self._step("PLACE", "place", {"item_id": o.id, "station": o.category, "release": True},
                             f"placing the {o.label} failed: open the gripper here and move on")
            await self._arm("carry", "close", "released: wrist up, gripper closed")
            o.status = "given_up"
            self.stats["given_up"] += 1
        self.stats["item"] = None
        if not direct:
            await self._ret("back to the centre")

    async def _dry_route(self, items: list[Item]) -> None:
        """Mobility test: the route with gripper open/close in place of each VLA call. No retries, no
        success checks: a seat that cannot be reached is logged and the route goes on."""
        direct = self.cfg.script_variant == "direct"
        failed: list[str] = []
        for o in items:
            self.stats["item"] = f"{o.id} ({o.label}, {o.category})"
            seat = self.slots.home_seat(o.category)
            for target, what in ((o.id, f"{o.label} seat"), (seat.name, seat.label)):
                g = await self._go(target, f"dry run: drive to the {what}")
                if g.status == "SUCCEEDED":
                    await self._step("GRIPPER", "gripper", {"action": "cycle"},
                                     f"dry run: open + close the gripper at the {what} (stands in for the VLA)")
                else:
                    failed.append(target)
                    self.bus.log("warn", "controller", f"dry run: could not reach {target}; carrying on")
                if not direct or g.status != "SUCCEEDED":
                    await self._ret(f"dry run: back to the centre after the {what}")
            o.status = "visited"
            self.stats["sorted"] += 1
        if self._away_from_centre():
            await self._ret("dry run done: back to the centre")
        msg = f"dry run done: {len(items)} items routed ({self.cfg.script_variant} variant)"
        self._end("completed", msg + (f"; could not reach {failed}" if failed else ""), "dry_run_done")

    # --------------------------------------------------------------- rollout log
    def _log(self, kind: str, o: Item, item: QueueItem, attempt: int) -> None:
        assert self.s is not None and self.mission is not None
        r = item.result
        out = (r.outputs if r else {}) or {}
        v = r.verification if r else None
        self.rollouts.write({
            "kind": kind, "run_id": self.run_id, "mission_id": self.mission.mission_id, "attempt": attempt,
            "item_id": o.id, "label": o.label, "category": o.category, "status": item.status,
            "error": r.error if r else None, "instruction": out.get("instruction"), "ended": out.get("ended"),
            "gripper": out.get("gripper"), "duration_s": out.get("duration_s"), "policy": out.get("policy"),
            "verification": None if v is None else {"method": v.method, "status": v.status, "notes": v.notes},
            "environment": self.s.environment, "elapsed_s": round(self._now() - self._t0, 2),
            "physical_evidence": self.s.environment == "real" and not out.get("mock", False),
        })


async def _skill_report(item: Any, outputs: dict[str, Any]) -> Verification:
    """Competition mode without ground truth (real robot, dummy): a step passes when the skill finished
    without error (its own checks passed, e.g. pick: gripper closed on something; place: gripper opened)."""
    return Verification(method="skill_report", status="passed", verified_at=utcnow(),
                        notes="no ground truth: skill finished without error (its own checks passed)")
