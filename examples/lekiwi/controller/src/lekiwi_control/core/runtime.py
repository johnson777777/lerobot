"""Composition root: wires config, registry, world state, executor, script controller, backends.

Environments: `dummy` (no robot, timed mock skills), `paraflex` (the teammate's MuJoCo scene,
examples/lekiwi/paraflex_sim) and `real` (LeKiwi through lekiwi_host; read-only unless
`real.motion.enabled` AND armed on the dashboard). Controllers: `human` (queue skills by hand)
`script` (missions in configs/missions.yaml) and `cap` (code-as-policy: a language model writes
the programs, controllers/cap_controller.py, docs/CAP.md).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ..backends import ENVIRONMENTS, OBSERVED_ENVIRONMENTS
from ..backends.base import RobotBackend, clamp_base_command
from ..backends.dummy import DummyBackend
from ..backends.paraflex import ParaflexBackend, paraflex_unavailable_reason
from ..backends.real import ClientFactory, ReadOnlyError, RealLeKiwiBackend, real_unavailable_reason
from ..cap.llm import build_llm
from ..controllers.cap_controller import CapController
from ..controllers.script_controller import ScriptController, ScriptSession
from ..geometry2d import Pose2
from ..navigation.live_port import LiveCirclePort, LiveCircleState
from ..navigation.motion import Perception
from ..navigation.slots import SlotTable
from ..perception.detections import CategoryMap
from ..skills import SkillSettings
from .config import AppConfig, read_yaml_list
from .errors import Conflict, InvalidInput, NotFound, Unavailable
from .events import EventBus
from .executor import Executor
from .registry import Registry
from .rollouts import RolloutLog
from .schemas import ControllerMode, TaskMissionSpec
from .world_state import WorldStateStore

log = logging.getLogger(__name__)

CONTROLLER_MODES = ("human", "script", "cap")


class _CentreView:
    """Dummy environment: no odometry, the robot is always 'at the centre'."""

    def latest(self) -> Perception:
        return Perception(time.monotonic(), Pose2(0.0, 0.0, 0.0), None, (), False)


class Runtime:
    def __init__(
        self,
        config: AppConfig,
        backend: RobotBackend | None = None,
        real_client_factory: ClientFactory | None = None,
        paraflex_backend: Any = None,
    ) -> None:
        self.config = config
        self._real_factory = real_client_factory
        # `backend` overrides the dummy-environment backend, `paraflex_backend` the simulator (tests).
        self.backends: dict[str, Any] = {"dummy": backend if backend is not None else DummyBackend()}
        if paraflex_backend is not None:
            self.backends["paraflex"] = paraflex_backend
        reason = self.environment_reason(config.environment)
        if reason is not None:
            raise ValueError(f"environment {config.environment!r} is not available: {reason}")
        if config.controller not in CONTROLLER_MODES:
            raise ValueError(f"unknown controller {config.controller!r} (human | script | cap)")
        self.environment: str = config.environment
        self.controller_mode: ControllerMode = config.controller  # type: ignore[assignment]
        self.registry = Registry.load(config.resolve(config.paths.skills), config.resolve(config.paths.stations))
        missions: list[TaskMissionSpec] = []
        if config.paths.missions is not None and config.resolve(config.paths.missions).exists():
            missions = [TaskMissionSpec.model_validate(m)
                        for m in read_yaml_list(config.resolve(config.paths.missions), "missions")]
        events_path = config.resolve(config.paths.events_log) if config.paths.events_log else None
        self.bus = EventBus(events_path, config.logs.memory_limit)
        self.world = WorldStateStore(config.world.objects, config.world.initial_station)
        cat_path = config.resolve(config.paths.categories)
        self.categories: CategoryMap | None = CategoryMap.load(cat_path) if cat_path.exists() else None
        slot_path = config.resolve(config.paths.slots)
        self.slots: SlotTable | None = (SlotTable.load(slot_path, self.categories)
                                        if self.categories is not None and slot_path.exists() else None)
        settings = SkillSettings(config.mock, categories=self.categories, slots=self.slots, script=config.script,
                                 vla=self._vla_provider)
        self.executor = Executor(self.registry, self.world, self.bus, settings, lambda: self.environment,
                                 ports=self._skill_ports)
        rollouts_path = config.resolve(config.paths.rollouts_log) if config.paths.rollouts_log else None
        self.rollouts = RolloutLog(rollouts_path)
        self.script_controller = ScriptController(self.executor, self.bus, [m for m in missions if m.controller == "script"],
                                                  config.task, self._script_session, self.stop, self.rollouts)
        self.cap_controller = CapController(self.executor, self.bus, [m for m in missions if m.controller == "cap"],
                                            config.task, self._script_session, self.stop, self.rollouts)
        for sc in (self.script_controller, self.cap_controller):
            sc.slots, sc.script, sc.circle, sc.categories = self.slots, config.script, config.circle, self.categories
        # the code-writing model: tests replace `cap_llm_factory` with a scripted one
        self.cap_llm_factory: Any = lambda: build_llm(config.cap.llm, config.root)
        cc = self.cap_controller
        cc.cap, cc.root = config.cap, config.root
        cc.llm_factory = lambda: self.cap_llm_factory()
        # the vision model of detect_obs_vlm / ask_vision (None: those tools raise ToolError); tests replace it
        self.cap_vision_factory: Any = lambda: _vision_llm(config)
        cc.vision_factory = lambda: self.cap_vision_factory()
        cc.world_factory, cc.frame_source = self._cap_world, self._cap_frame
        cc.frame_timed, cc.clock = self._cap_frame_timed, self._cap_clock
        from .jpeg import default_jpeg_encoder  # noqa: PLC0415

        cc.jpeg = default_jpeg_encoder()[0]
        self._live_states: dict[str, LiveCircleState] = {}
        self._detector: Any = None
        self._vla: tuple[Any, Any] | None = None  # (key, provider)
        self.executor.forbidden = self._forbidden
        self._mission_owner: Any = self.script_controller  # whose mission the dashboard shows
        self.bus.set_snapshot_provider(self.snapshot)
        self.bus.log("info", "api", f"runtime ready: environment={self.environment} controller={self.controller_mode}")

    # -------------------------------------------------------------- backends
    def environment_reason(self, environment: str) -> str | None:
        """None if `environment` can be selected, else why not."""
        if environment not in ENVIRONMENTS:
            return f"unknown environment {environment!r}"
        if environment == "real":
            return real_unavailable_reason(self.config.real, self._real_factory)
        if environment == "paraflex":
            if "paraflex" in self.backends:  # injected (tests) or already built
                return None
            return paraflex_unavailable_reason(self.config.paraflex, self.config.root)
        return ENVIRONMENTS[environment]

    def real_backend(self) -> RealLeKiwiBackend:
        if "real" not in self.backends:
            self.backends["real"] = RealLeKiwiBackend(self.config.real, self._real_factory)
        return self.backends["real"]

    def paraflex_backend(self) -> ParaflexBackend:
        if "paraflex" not in self.backends:
            seats = self.slots.seats if self.slots is not None else []
            self.backends["paraflex"] = ParaflexBackend(self.config.paraflex, self.config.root, seats)
        return self.backends["paraflex"]

    def observed_backend(self, environment: str) -> Any:
        """Backend with connect / robot_state / cameras for `environment` (real or paraflex)."""
        if environment == "real":
            return self.real_backend()
        if environment == "paraflex":
            return self.paraflex_backend()
        raise Conflict(f"environment {environment!r} has no robot connection")

    @property
    def backend(self) -> RobotBackend:
        if self.environment in OBSERVED_ENVIRONMENTS:
            return self.observed_backend(self.environment)
        return self.backends["dummy"]

    def _skill_ports(self, execution_id: str, implementation: str) -> tuple[Any, Any]:
        """Executor callback: an ownership-checked live port for `classical` / `policy` skills on a
        running paraflex sim or an armed real robot; nothing otherwise (mock skills never get one)."""
        if self.environment not in OBSERVED_ENVIRONMENTS or implementation not in ("classical", "policy"):
            return None, None

        def owner() -> str | None:
            return execution_id if self.executor.command_owner == execution_id else None

        return self._live_port(owner), None

    def _forbidden(self, env: str) -> frozenset[str]:
        from .executor import READ_ONLY_FORBIDDEN  # noqa: PLC0415

        base = READ_ONLY_FORBIDDEN.get(env, frozenset())
        if env == "real" and self.real_armed:
            # armed: our skills may command (the backend still gates every key); manual stays off
            return base - {"classical", "policy"}
        return base

    @property
    def real_armed(self) -> bool:
        b = self.backends.get("real")
        return bool(b is not None and getattr(b, "armed", False))

    def live_state(self, env: str, reset: bool = False) -> LiveCircleState:
        if reset or env not in self._live_states:
            self._live_states[env] = LiveCircleState(self.config.circle, 1.0 / self.config.circle.control_hz)
        return self._live_states[env]

    def _circle_detector(self) -> Any:
        spec = self.config.circle.detector
        if spec and self._detector is None:
            from ..perception.detector import load_detector  # noqa: PLC0415

            vocab = self.categories.label_vocabulary() if self.categories else []
            self._detector = load_detector(spec, vocabulary=vocab, **self.config.circle.detector_args)
        return self._detector

    def _live_port(self, owner: Any) -> LiveCirclePort | None:
        """Port on a streaming backend (paraflex running, real connected AND armed). None if unavailable."""
        env = self.environment
        if env not in OBSERVED_ENVIRONMENTS:
            return None
        backend = self.observed_backend(env)
        if not backend.is_open or (env == "real" and not backend.armed):
            return None
        cc = self.config.circle
        stale = self.config.real.motion.max_obs_age_s if env == "real" else self.config.paraflex.stale_after_s
        return LiveCirclePort(backend, self.live_state(env), owner, cc, self.config.base_limits, self.categories,
                              self._circle_detector(), cc.control_hz, stale_s=stale)

    def _vla_provider(self) -> Any:
        """VLA for the `policy` pick / place skills (SkillSettings.vla), or None here."""
        pol, env = self.config.script.policy, self.environment
        if env not in OBSERVED_ENVIRONMENTS:
            return None
        backend = self.observed_backend(env)
        if pol == "mock":
            if env != "paraflex" or not backend.is_open:
                return None
            key: Any = ("mock", id(backend))
            if self._vla is None or self._vla[0] != key:
                from ..backends.paraflex_tools import MockVlaProvider, SimWorld  # noqa: PLC0415

                self._vla = (key, MockVlaProvider(SimWorld(backend, self.slots), self.config.script))
            return self._vla[1]
        key = ("smolvla", id(backend))
        if self._vla is None or self._vla[0] != key:
            from ..skills.smolvla import SmolVlaProvider  # noqa: PLC0415

            self._vla = (key, SmolVlaProvider(self.config.script.smolvla, backend.snapshot))
        return self._vla[1]

    # ------------------------------------------------------------ arm / disarm
    def robot_arm(self) -> dict[str, Any]:
        if self.environment != "real":
            raise Conflict("arming applies to the real robot only (select environment 'real')")
        backend = self.observed_backend("real")
        backend.arm()
        self.live_state("real", reset=True)  # odometry origin = pose when armed
        self.bus.log("warn", "backend", "real: ARMED - motion enabled for our skills "
                     f"(limits {self.config.real.motion.model_dump()})")
        self.bus.changed()
        return self.robot_state()

    async def robot_disarm(self, reason: str = "operator") -> dict[str, Any]:
        b = self.backends.get("real")
        if b is not None and b.armed:
            await b.disarm(reason)
            self.bus.log("warn", "backend", f"real: disarmed ({reason})")
            self.bus.changed()
        return self.robot_state()

    # ----------------------------------------------------------- script session
    def _script_session(self) -> ScriptSession:
        env = self.environment
        if env == "dummy":
            return ScriptSession(view=_CentreView(), clock=time.monotonic, verifier=None, environment=env)
        self.live_state(env, reset=True)  # odometry origin = pose at mission start
        port = self._live_port(lambda: None)
        if port is None:
            raise Conflict(f"no live port for {env!r}: " + ("start the simulator (Connect)" if env == "paraflex"
                                                             else "connect AND arm the real robot first"))
        if env == "paraflex":
            from ..backends.paraflex_tools import ParaflexVerifier, SimWorld  # noqa: PLC0415

            b = self.paraflex_backend()
            v = ParaflexVerifier(SimWorld(b, self.slots), self.slots.standoff if self.slots else (lambda s: 0.3))
            return ScriptSession(view=port, clock=lambda: b.sim_t, verifier=v.verify, environment=env, truth=b)
        return ScriptSession(view=port, clock=port.clock, verifier=None, environment=env)

    def _cap_world(self, env: str) -> Any:
        """Ground truth for the CaP oracle detector: the paraflex scene; None elsewhere (dummy builds its own)."""
        if env == "paraflex":
            from ..cap.world import ParaflexCapWorld  # noqa: PLC0415

            return ParaflexCapWorld(self.paraflex_backend(), self.slots)
        return None

    def _cap_frame_timed(self, camera: str) -> tuple[Any, float] | None:
        """(latest RGB frame of `camera`, its arrival time on the backend clock), or None."""
        if self.environment not in OBSERVED_ENVIRONMENTS or camera not in self.camera_names():
            return None
        b = self.observed_backend(self.environment)
        return b.latest_frame(camera) if b.is_open else None

    def _cap_clock(self) -> float:
        """The clock frame times are stamped with (backend clock; monotonic by default)."""
        if self.environment in OBSERVED_ENVIRONMENTS:
            b = self.observed_backend(self.environment)
            now = getattr(b, "now", None)
            if now is not None:
                return float(now())
            clock = getattr(b, "_clock", None)
            if clock is not None:
                return float(clock())
        return time.monotonic()

    def _cap_frame(self, camera: str) -> Any:
        """Latest RGB frame of `camera` for the CaP prompt, or None."""
        if self.environment not in OBSERVED_ENVIRONMENTS or camera not in self.camera_names():
            return None
        b = self.observed_backend(self.environment)
        got = b.latest_frame(camera) if b.is_open else None
        return got[0] if got else None

    # ---------------------------------------------------------------- cameras
    def camera_names(self) -> list[str]:
        if self.environment == "real":
            return list(self.config.real.cameras)
        if self.environment == "paraflex":
            return list(self.config.paraflex.cameras)
        return []

    def camera_source(self, name: str) -> Any:
        """Backend serving camera `name` in the current environment (has is_open, latest_frame, now)."""
        if name not in self.camera_names():
            raise NotFound(f"unknown camera {name!r} (configured: {self.camera_names()})")
        source = self.observed_backend(self.environment)
        if not source.is_open:
            raise Unavailable(f"no frame: {self.environment} backend not connected")
        return source

    def stream_config(self) -> Any:
        return self.config.paraflex.stream if self.environment == "paraflex" else self.config.real.stream

    # ------------------------------------------------------------------ views
    def status(self) -> dict[str, Any]:
        envs = []
        for env_id in ENVIRONMENTS:
            reason = self.environment_reason(env_id)
            entry: dict[str, Any] = {"id": env_id, "available": reason is None}
            if reason is not None:
                entry["reason"] = reason
            envs.append(entry)
        owner = self.executor.manual_control_owner()
        mission = self._mission_owner.mission
        return {
            "environment": self.environment,
            "available_environments": envs,
            "controller": self.controller_mode,
            "queue_state": self.executor.state,
            "armed": self.real_armed,
            "robot": self.backend.get_status().as_dict(),
            "active_item_id": self.executor.active_item_id,
            "world_state": self.world.get(self.environment).model_dump(mode="json"),
            "mission": mission.model_dump(mode="json") if mission else None,
            "manual_control": {"active": owner is not None, "execution_id": owner},
        }

    def snapshot(self) -> dict[str, Any]:
        return {"status": self.status(), "queue": self.executor.queue_view()}

    @property
    def busy(self) -> bool:
        return self.executor.busy or self.script_controller.active or self.cap_controller.active

    def missions(self) -> list[dict[str, str]]:
        return [m.summary() for c in (self.script_controller, self.cap_controller) for m in c.missions.values()]

    # --------------------------------------------------------------- commands
    def enqueue_human(self, action_id: str, parameters: dict[str, Any], implementation: str | None) -> Any:
        if self.controller_mode != "human":
            raise Conflict(f"controller is {self.controller_mode}: the {self.controller_mode} controller owns the queue")
        return self.executor.enqueue(action_id, parameters, implementation, source="human")

    async def stop(self, reason: str = "stop requested") -> None:
        self.script_controller.stop(reason)
        self.cap_controller.stop(reason)
        self.executor.stop(reason)
        await self.backend.stop()
        if self.real_armed:
            await self.robot_disarm(f"stop: {reason}")

    async def base_command(self, vx: float, vy: float, wz: float, ttl_ms: int) -> dict[str, Any]:
        if self.environment == "real":
            raise ReadOnlyError()
        owner = self.executor.manual_control_owner()
        if owner is None:
            raise Conflict("base commands need a manual item awaiting the operator")
        cmd, clamped = clamp_base_command(vx, vy, wz, ttl_ms, self.config.base_limits)
        if self.executor.manual_control_owner() != owner:  # no await in between: single event loop
            raise Conflict("command ownership revoked")
        await self.backend.send_action(cmd.as_action(), owner, ttl_s=cmd.ttl_ms / 1000.0)
        applied = {"vx": cmd.vx, "vy": cmd.vy, "wz": cmd.wz, "ttl_ms": cmd.ttl_ms}
        self.bus.log("info", "backend", f"base command {applied}" + (" (clamped)" if clamped else ""),
                     {"execution_id": owner, "requested": {"vx": vx, "vy": vy, "wz": wz, "ttl_ms": ttl_ms}})
        return {"accepted": True, "execution_id": owner, "applied": applied, "clamped": clamped}

    def select_controller(self, controller: ControllerMode) -> None:
        if controller not in CONTROLLER_MODES:
            raise InvalidInput(f"unknown controller {controller!r}")
        if self.busy:
            raise Conflict("cannot change controller while an item is running or a mission is active")
        self.controller_mode = controller
        self.bus.log("info", "api", f"controller -> {controller}")
        self.bus.changed()

    async def select_environment(self, environment: str) -> None:
        if environment not in ENVIRONMENTS:
            raise InvalidInput(f"unknown environment {environment!r}")
        reason = self.environment_reason(environment)
        if reason is not None:
            raise InvalidInput(f"environment {environment!r} unavailable: {reason}")
        if self.busy:
            raise Conflict("cannot change environment while an item is running or a mission is active")
        if environment == "paraflex" and self.environment != "paraflex":
            await self._connect_observed("paraflex")  # local simulator: start it on select
        if self.environment in OBSERVED_ENVIRONMENTS and environment != self.environment \
                and self.environment in self.backends:
            if self.real_armed:
                await self.robot_disarm("environment change")
            await self.backends[self.environment].disconnect()
        self.environment = environment
        self.world.reset(environment)
        self.bus.log("info", "api", f"environment -> {environment}; world state reset")
        self.bus.changed()

    # ------------------------------------------------- real robot / simulator
    def _require_observed(self) -> Any:
        if self.environment not in OBSERVED_ENVIRONMENTS:
            raise Conflict("robot connect/disconnect needs environment 'real' or 'paraflex'")
        return self.observed_backend(self.environment)

    async def _connect_observed(self, environment: str) -> None:
        backend = self.observed_backend(environment)
        if environment == "real":
            loop = asyncio.get_running_loop()
            backend.on_change = lambda: loop.call_soon_threadsafe(self.bus.changed)
            self.bus.log("info", "backend", "real: connecting (read-only until armed)")
        else:
            self.bus.log("info", "backend", f"paraflex: starting the simulator ({self.config.paraflex.scene}; "
                         "the first start builds the scene, ~10 s)")
        try:
            await backend.connect()
        except Exception as exc:
            self.bus.log("error", "backend", f"{environment}: connect failed: {getattr(exc, 'detail', exc)}")
            raise
        if environment == "real":
            self.bus.log("info", "backend", "real: connected (READ-ONLY until armed)")
        else:
            self.bus.log("info", "backend", f"paraflex: running; {len(backend.layout)} objects placed")
        self.bus.changed()

    async def robot_connect(self) -> dict[str, Any]:
        self._require_observed()
        await self._connect_observed(self.environment)
        return self.robot_state()

    async def robot_disconnect(self) -> dict[str, Any]:
        backend = self._require_observed()
        if self.busy:
            raise Conflict("cannot disconnect while an item is running or a mission is active")
        if self.environment == "real" and self.real_armed:
            await self.robot_disarm("disconnect")
        await backend.disconnect()
        self.bus.log("info", "backend", f"{self.environment}: disconnected")
        self.bus.changed()
        return self.robot_state()

    def robot_state(self) -> dict[str, Any]:
        if self.environment in OBSERVED_ENVIRONMENTS:
            return self.observed_backend(self.environment).robot_state()
        st = self.backend.get_status()
        return {"backend": st.backend, "connected": st.connected, "fresh": None, "age_s": None, "fps": None,
                "joints": None, "base_vel": {"x.vel": None, "y.vel": None, "theta.vel": None},
                "cameras": {}, "note": st.note}

    async def shutdown(self) -> None:
        await self.stop("server shutdown")
        for env in sorted(OBSERVED_ENVIRONMENTS):
            if env in self.backends:
                await self.backends[env].disconnect()

    async def reset_sim(self) -> None:
        """paraflex: objects back on their seats, robot at the centre."""
        if self.environment != "paraflex":
            raise Conflict("reset applies to the simulator (environment paraflex)")
        if self.busy:
            raise Conflict("busy: an item is running or a mission is active")
        await self.paraflex_backend().reset()
        self.live_state("paraflex", reset=True)
        self.bus.log("info", "backend", "paraflex: scene reset (objects on their seats, robot at the centre)")
        self.bus.changed()

    def start_mission(self, mission_id: str, competition: bool | None = None) -> dict[str, Any]:
        owner = next((c for c in (self.script_controller, self.cap_controller) if mission_id in c.missions), None)
        if owner is None:
            raise InvalidInput(f"unknown mission {mission_id!r}")
        want = owner.missions[mission_id].controller
        if self.controller_mode != want:
            raise Conflict(f"mission {mission_id!r} needs controller '{want}'")
        if self.busy:
            raise Conflict("busy: an item is running or a mission is active")
        self.executor.clear()
        self.world.reset(self.environment)
        self._mission_owner = owner
        return owner.start(mission_id, competition).model_dump(mode="json")

    def inject(self, action_id: str, mode: str) -> None:
        if self.environment not in ("dummy", "paraflex"):
            raise Conflict("fault injection is available only in the dummy and paraflex environments")
        self.executor.inject(action_id, mode)


def _vision_llm(config: AppConfig) -> Any:
    """The vision model for detect_obs_vlm / ask_vision: cap.llm's OpenRouter client with cap.vision's model
    and token limit; None offline (provider fake) or when disabled, so those tools raise ToolError."""
    v, llm = config.cap.vision, config.cap.llm
    if not v.enabled or llm.provider != "openrouter":
        return None
    return build_llm(llm.model_copy(update={"model": v.model or llm.model, "max_tokens": v.max_tokens,
                                            "temperature": 0.0}), config.root)
