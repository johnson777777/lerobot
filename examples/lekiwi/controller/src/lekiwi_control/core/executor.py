"""Single sequential action queue.

One asyncio worker dispatches PENDING items in order. Every dispatch gets a new
`execution_id`, which is also the command-ownership token: operator_done,
verify and base commands must present the active id, and Stop revokes it.
The executor holds no robot backend. Skills reach motors only through the
`ports` callback supplied by the runtime (ownership-checked, edge guard inside),
which gives a command port to `classical` skills on a backend with perception.
Items enqueued by the task controller can be verified automatically
(`auto_verifier`, competition mode); everything else waits for the human.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from .config import MockConfig
from .errors import Conflict, InvalidInput, NotFound
from .events import EventBus
from .registry import Registry, SkillSpec, validate_parameters
from .schemas import (
    TERMINAL_STATUSES,
    ActionResult,
    ItemStatus,
    QueueItem,
    QueueState,
    Source,
    Verification,
    utcnow,
)
from .world_state import WorldStateStore
from ..skills import SkillContext, SkillError, SkillSettings, build_skill

# Implementations that would command motion, per read-only environment.
# The real backend is READ-ONLY in the PoC (docs/REAL_BACKEND.md): mock (no backend
# access) and teleop (human drives the robot outside this app) stay allowed.
READ_ONLY_FORBIDDEN: dict[str, frozenset[str]] = {"real": frozenset({"manual", "policy", "classical"})}

# Environments with dev fault injection.
INJECTABLE_ENVIRONMENTS = frozenset({"dummy", "paraflex"})

WaitKind = Literal["operator", "verify"]
# (execution_id, implementation) -> (robot port or None, sim hooks or None)
PortsFn = Callable[[str, str], tuple[Any, Any]]
# (item, outputs) -> Verification (automatic verification, competition mode)
AutoVerifier = Callable[[QueueItem, dict[str, Any]], Awaitable[Verification]]


class Executor:
    def __init__(
        self,
        registry: Registry,
        world: WorldStateStore,
        bus: EventBus,
        mock_config: MockConfig | SkillSettings,
        environment: Callable[[], str],
        ports: PortsFn | None = None,
    ) -> None:
        self.registry = registry
        self.world = world
        self.bus = bus
        self.skill_settings = mock_config if isinstance(mock_config, SkillSettings) else SkillSettings(mock=mock_config)
        self.mock_config = self.skill_settings.mock
        self._environment = environment
        self._ports = ports
        # Set by the task controller while a competition-mode mission runs; applies only to
        # items it enqueued (source script_controller). None = human verification.
        self.auto_verifier: AutoVerifier | None = None
        # implementations that need motion and are refused in an environment (runtime overrides:
        # `classical` is allowed in `real` only while the real backend is armed)
        self.forbidden: Callable[[str], frozenset[str]] = lambda env: READ_ONLY_FORBIDDEN.get(env, frozenset())
        self.items: list[QueueItem] = []
        self.state: QueueState = "idle"
        self.active_item_id: str | None = None
        self.command_owner: str | None = None  # execution_id allowed to command motors
        self._counter = 0
        self._worker: asyncio.Task[None] | None = None
        self._waiter: tuple[str, WaitKind, asyncio.Future[Any]] | None = None
        self._blocked_item_id: str | None = None
        self._injections: dict[str, str] = {}
        self._terminal_event: asyncio.Event | None = None

    # ------------------------------------------------------------------ views
    def queue_view(self) -> dict[str, Any]:
        return {"state": self.state, "items": [i.model_dump(mode="json") for i in self.items]}

    @property
    def active_item(self) -> QueueItem | None:
        return self._find(self.active_item_id) if self.active_item_id else None

    @property
    def busy(self) -> bool:
        return self.active_item_id is not None

    def manual_control_owner(self) -> str | None:
        """execution_id of a manual item awaiting the operator (owns the base channel), else None."""
        item = self.active_item
        if (
            item is not None
            and item.implementation == "manual"
            and item.status == "AWAITING_OPERATOR"
            and self.command_owner == item.execution_id
        ):
            return item.execution_id
        return None

    def _find(self, item_id: str | None) -> QueueItem | None:
        return next((i for i in self.items if i.item_id == item_id), None)

    def _require_item(self, item_id: str) -> QueueItem:
        item = self._find(item_id)
        if item is None:
            raise NotFound(f"unknown item {item_id!r}")
        return item

    def _changed(self) -> None:
        self.bus.changed()

    def _set_state(self, state: QueueState) -> None:
        if state != self.state:
            self.state = state
            self.bus.log("info", "executor", f"queue {state}")
        self._changed()

    # ---------------------------------------------------------------- editing
    def enqueue(
        self,
        action_id: str,
        parameters: dict[str, Any] | None = None,
        implementation: str | None = None,
        source: Source = "human",
        rationale: str | None = None,
    ) -> QueueItem:
        spec = self.registry.require(action_id)
        params = dict(parameters or {})
        validate_parameters(spec.parameters, params)
        impl = implementation or spec.default_implementation
        if impl not in spec.implementations:
            raise InvalidInput(f"{action_id}: implementation {impl!r} not in {spec.implementations}")
        # a skill with its own `policy` handler (VLA runner) checks its model / provider itself
        if impl == "policy" and not spec.policy.configured and "policy" not in spec.handlers:
            raise InvalidInput("no checkpoint configured" if spec.policy.kind == "checkpoint" else "no VLA model configured")
        env = self._environment()
        if env not in spec.environments:
            raise InvalidInput(f"{action_id} is not available in environment {env!r}")
        if impl in self.forbidden(env):
            raise Conflict(f"{action_id}: implementation {impl!r} needs motion; {env} backend is read-only")
        self._counter += 1
        item = QueueItem(
            item_id=f"q-{self._counter}",
            action_id=action_id,
            parameters=params,
            implementation=impl,  # type: ignore[arg-type]
            source=source,
            rationale=rationale,
        )
        self.items.append(item)
        self.bus.log("info", "executor", f"enqueued {item.item_id} {action_id} ({impl}, {source})", {"item_id": item.item_id})
        self._changed()
        return item

    def remove(self, item_id: str) -> None:
        item = self._require_item(item_id)
        if item.status != "PENDING":
            raise Conflict(f"{item_id} is {item.status}; only PENDING items can be removed")
        self.items.remove(item)
        self._changed()

    def move(self, item_id: str, index: int) -> None:
        item = self._require_item(item_id)
        if item.status != "PENDING":
            raise Conflict(f"{item_id} is {item.status}; only PENDING items can be moved")
        pending = [i for i in self.items if i.status == "PENDING"]
        if not 0 <= index < len(pending):
            raise InvalidInput(f"index must be in [0, {len(pending) - 1}]")
        slots = [n for n, i in enumerate(self.items) if i.status == "PENDING"]
        pending.remove(item)
        pending.insert(index, item)
        for slot, it in zip(slots, pending):
            self.items[slot] = it
        self._changed()

    def clear(self) -> None:
        self.items = [i for i in self.items if i.status != "PENDING"]
        if self.state == "blocked":
            self._blocked_item_id = None
            self.state = "idle"
        self.bus.log("info", "executor", "cleared pending items")
        self._changed()

    def prune(self, keep: int) -> None:
        """Drop the oldest finished items beyond `keep` (long task-controller runs)."""
        done = [i for i in self.items if i.status in TERMINAL_STATUSES and i.item_id != self.active_item_id
                and i.item_id != self._blocked_item_id]
        drop = {i.item_id for i in done[: max(0, len(done) - keep)]}
        if drop:
            self.items = [i for i in self.items if i.item_id not in drop]
            self._changed()

    def inject(self, action_id: str, mode: str) -> None:
        self.registry.require(action_id)
        if mode == "none":
            self._injections.pop(action_id, None)
        else:
            self._injections[action_id] = mode
        self.bus.log("warn", "executor", f"fault injection for next {action_id}: {mode}")

    # ---------------------------------------------------------------- control
    def run(self) -> None:
        if self.state == "blocked":
            raise Conflict("queue blocked by a failed item: retry, skip or clear")
        self._set_state("running")
        self._ensure_worker()

    def pause(self) -> None:
        if self.state != "running":
            raise Conflict(f"cannot pause in state {self.state}")
        self._set_state("pause_requested")

    def resume(self) -> None:
        if self.state not in ("paused", "pause_requested"):
            raise Conflict(f"cannot resume in state {self.state}")
        self._set_state("running")
        self._ensure_worker()

    def retry(self) -> None:
        item = self._blocked_item()
        item.status, item.progress, item.message = "PENDING", 0.0, "retry"
        item.execution_id, item.result = None, None
        self._blocked_item_id = None
        self.bus.log("info", "executor", f"retry {item.item_id}")
        self._set_state("running")
        self._ensure_worker()

    def skip(self) -> None:
        item = self._blocked_item()
        if item.result is not None:
            item.result.verification.status = "skipped"
        item.message = "skipped by operator"
        self._blocked_item_id = None
        self.bus.log("warn", "executor", f"skip {item.item_id}")
        self._set_state("running")
        self._ensure_worker()

    def _blocked_item(self) -> QueueItem:
        if self.state != "blocked" or self._blocked_item_id is None:
            raise Conflict(f"queue is not blocked (state {self.state})")
        return self._require_item(self._blocked_item_id)

    def stop(self, reason: str = "stop requested") -> None:
        """Cancel the active item, revoke ownership, hold the queue. Valid in every state."""
        self.command_owner = None
        item = self.active_item
        if item is not None and item.status not in TERMINAL_STATUSES:
            self._finish(item, "CANCELLED", error=reason)
        self.active_item_id = None
        self._resolve_waiter_cancelled()
        worker, self._worker = self._worker, None
        if worker is not None and not worker.done():
            worker.cancel()
        self._blocked_item_id = None
        self.bus.log("warn", "executor", f"stop: {reason}")
        self._set_state("stopped")

    def operator_done(self, execution_id: str) -> QueueItem:
        item = self._require_waiter(execution_id, "operator", "AWAITING_OPERATOR")
        self.command_owner = None
        assert self._waiter is not None
        self._waiter[2].set_result(None)
        self._waiter = None
        return item

    def verify(self, execution_id: str, passed: bool, notes: str | None) -> QueueItem:
        item = self._require_waiter(execution_id, "verify", "AWAITING_VERIFICATION")
        assert self._waiter is not None
        self._waiter[2].set_result((passed, notes or ""))
        self._waiter = None
        return item

    def _require_waiter(self, execution_id: str, kind: WaitKind, status: ItemStatus) -> QueueItem:
        item = self.active_item
        w = self._waiter
        if item is None or item.execution_id != execution_id or w is None or w[0] != execution_id:
            raise Conflict(f"execution {execution_id!r} is not the active execution")
        if w[1] != kind or item.status != status:
            raise Conflict(f"execution {execution_id} is {item.status}, not {status}")
        return item

    def _resolve_waiter_cancelled(self) -> None:
        if self._waiter is not None:
            fut = self._waiter[2]
            if not fut.done():
                fut.cancel()
            self._waiter = None

    async def wait_terminal(self, item_id: str) -> QueueItem:
        while True:
            item = self._require_item(item_id)
            if item.status in TERMINAL_STATUSES:
                return item
            if self._terminal_event is None:
                self._terminal_event = asyncio.Event()
            await self._terminal_event.wait()

    # ----------------------------------------------------------------- worker
    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(self._run_loop())

    def _next_pending(self) -> QueueItem | None:
        return next((i for i in self.items if i.status == "PENDING"), None)

    async def _run_loop(self) -> None:
        me = asyncio.current_task()
        try:
            while self._worker is me:
                if self.state == "pause_requested":
                    self._set_state("paused")
                    return
                if self.state != "running":
                    return
                item = self._next_pending()
                if item is None:
                    self._set_state("completed")
                    return
                await self._execute(item)
                if self._worker is not me:
                    return
                if item.status in ("FAILED", "TIMED_OUT"):
                    self._blocked_item_id = item.item_id
                    self._set_state("blocked")
                    return
        finally:
            if self._worker is me:
                self._worker = None

    def _finish(self, item: QueueItem, status: ItemStatus, error: str | None = None, outputs: dict[str, Any] | None = None) -> None:
        now = utcnow()
        if item.result is None:
            item.result = ActionResult(
                execution_id=item.execution_id or "",
                action_id=item.action_id,
                environment=self._environment(),
                implementation=item.implementation,
                status=status,
                started_at=now,
            )
        r = item.result
        r.status = status
        r.ended_at = r.ended_at or now
        r.duration_s = round((r.ended_at - r.started_at).total_seconds(), 3)
        if outputs is not None:
            r.outputs = outputs
        if error is not None:
            r.error = error
        item.status = status
        item.message = error or status.lower()
        level = "info" if status == "SUCCEEDED" else "warn" if status == "CANCELLED" else "error"
        self.bus.log(level, "executor", f"{item.item_id} {item.action_id} {status}" + (f": {error}" if error else ""),
                     {"item_id": item.item_id, "execution_id": item.execution_id})
        if self._terminal_event is not None:
            self._terminal_event.set()
            self._terminal_event = None
        self._changed()

    def _progress(self, item: QueueItem, execution_id: str) -> Callable[[float, str], None]:
        def report(fraction: float, message: str) -> None:
            if item.execution_id == execution_id and item.status == "RUNNING":
                item.progress = max(0.0, min(1.0, fraction))
                item.message = message
                self._changed()
        return report

    async def _wait(self, execution_id: str, kind: WaitKind) -> Any:
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._waiter = (execution_id, kind, fut)
        return await fut

    async def _execute(self, item: QueueItem) -> None:
        spec: SkillSpec = self.registry.require(item.action_id)
        env = self._environment()
        execution_id = f"ex-{uuid.uuid4().hex[:8]}"
        item.execution_id, item.status, item.progress, item.result = execution_id, "RUNNING", 0.0, None
        item.message = "dispatched"
        self.active_item_id = item.item_id
        self.command_owner = execution_id
        started = utcnow()
        self.bus.log("info", "executor", f"dispatch {item.item_id} {item.action_id} ({item.implementation}) as {execution_id}",
                     {"item_id": item.item_id, "execution_id": execution_id, "parameters": item.parameters})
        self._changed()
        try:
            if item.implementation in self.forbidden(env):
                self._finish(item, "FAILED", error=f"implementation {item.implementation!r} needs motion; "
                                                   f"{env} backend is read-only")
                return
            unmet = self.world.unmet_preconditions(env, spec.preconditions, item.parameters)
            if unmet:
                self._finish(item, "FAILED", error="precondition failed: " + "; ".join(unmet))
                return
            injected = self._injections.pop(item.action_id, None) if env in INJECTABLE_ENVIRONMENTS else None
            skill = build_skill(spec, item.implementation, self.skill_settings)
            robot, sim = self._ports(execution_id, item.implementation) if self._ports else (None, None)
            if item.implementation == "classical" and robot is None:
                self._finish(item, "FAILED", error="implementation 'classical' needs a connected robot "
                                                   f"(paraflex running, or real connected AND armed); {env} has none")
                return

            async def wait_for_operator(message: str) -> None:
                item.status, item.message = "AWAITING_OPERATOR", message
                self._changed()
                await self._wait(execution_id, "operator")
                item.status = "RUNNING"

            ctx = SkillContext(
                execution_id=execution_id,
                action_id=item.action_id,
                implementation=item.implementation,
                injected=injected,
                report_progress=self._progress(item, execution_id),
                log=lambda msg: self.bus.log("info", "skill", f"{item.action_id}: {msg}"),
                wait_for_operator=wait_for_operator,
                robot=robot,
                sim=sim,
            )
            try:
                coro = skill.run(ctx, dict(item.parameters))
                outputs = await (coro if skill.operator_driven else asyncio.wait_for(coro, spec.timeout_s))
            except asyncio.TimeoutError:
                self._finish(item, "TIMED_OUT", error=f"timed out after {spec.timeout_s} s")
                return
            except SkillError as exc:
                self._finish(item, "FAILED", error=str(exc))
                return
            self.command_owner = None  # execution phase over; no motor commands while verifying
            ended = utcnow()
            item.progress = 1.0
            verifier = self.auto_verifier if item.source in ("script_controller", "cap_controller") else None
            item.status = "AWAITING_VERIFICATION"
            item.message = "automatic verification" if verifier else "awaiting human verification"
            item.result = ActionResult(
                execution_id=execution_id,
                action_id=item.action_id,
                environment=env,
                implementation=item.implementation,
                status="AWAITING_VERIFICATION",
                started_at=started,
                ended_at=ended,
                duration_s=round((ended - started).total_seconds(), 3),
                verification=Verification(method=spec.verification),
                outputs=outputs or {},
            )
            self._changed()
            if verifier is not None:
                v = await verifier(item, outputs or {})
                item.result.verification = v
                passed, notes = v.status == "passed", v.notes
            else:
                passed, notes = await self._wait(execution_id, "verify")
                v = item.result.verification
                v.status, v.notes, v.verified_at = ("passed" if passed else "failed"), notes, utcnow()
            if passed:
                self.world.apply_effects(env, spec.effects, item.parameters)
                self._finish(item, "SUCCEEDED")
            else:
                self._finish(item, "FAILED", error="verification failed" + (f": {notes}" if notes else ""))
        except asyncio.CancelledError:
            if item.status not in TERMINAL_STATUSES:
                self._finish(item, "CANCELLED", error="cancelled")
            raise
        except Exception as exc:  # defensive: never leave an item hanging
            if item.status not in TERMINAL_STATUSES:
                self._finish(item, "FAILED", error=f"internal error: {exc!r}")
        finally:
            if self.command_owner == execution_id:
                self.command_owner = None
            if self.active_item_id == item.item_id and item.status in TERMINAL_STATUSES:
                self.active_item_id = None
            if self._waiter is not None and self._waiter[0] == execution_id:
                self._waiter = None
            self._changed()
