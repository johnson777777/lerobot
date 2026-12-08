"""Real LeKiwi backend: observations through LeRobot 0.7 `LeKiwiClient`; READ-ONLY unless
base motion is enabled in config (`real.motion.enabled`) AND armed in this session.

Gated base motion (DECISIONS 2026-12-06, docs/REAL_BACKEND.md "Gated base motion"):
`arm()` needs the config flag, a fresh observation and all six arm positions.
While armed, `send_action` accepts the base keys (clamped to `real.motion` limits), the
gripper only with `motion.gripper_enabled` + `gripper_range` (clamped), every arm joint only
with `motion.arm_enabled` (each target at most `arm_max_step_deg` from the observed position:
no jumps); it refuses (and disarms) on a stale observation, and sends the base velocity
together with the arm's last COMMANDED goal, else its last observed positions (hold): stock `LeKiwi.send_action`
always writes Goal_Position from the `.pos` keys it receives, and with none it
would write an empty dict (behaviour unverified), so we never send a base-only dict.
`stop()` / `disarm()` send one zero-velocity command if anything was ever sent.
The host's 500 ms watchdog stays the last layer.

Ground truth and citations: docs/REAL_BACKEND.md. Summary:

- `LeKiwiClient.connect()` opens a ZMQ PUSH (commands) and a PULL (observations)
  socket and waits for one observation; it sends nothing. `get_observation()`
  only receives. `send_action()` is the only method that sends, and this module
  never calls it. `stop()` here is a no-op: since we never command motion, the
  host's 500 ms watchdog keeps the base stopped.
- The host PUSHes observations round-robin to every connected client, so a
  second client (e.g. `lerobot-record`) halves the rate each one sees.
- Frames arrive as numpy uint8 arrays in RGB order, shape (H, W, 3).
- When no new message arrived, `get_observation()` returns the *same* dict
  object as the previous call; a new message yields a new dict. We use that
  identity to tell fresh observations from cached ones.

`lerobot` is imported lazily (only in `lerobot_client_factory`) so the app runs
without it. Blocking client calls run in worker threads, never on the event loop.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from ..core.config import RealConfig
from ..core.errors import Conflict, InvalidInput, UpstreamError
from .base import BackendStatus, CommandToken, Observation, RobotAction

from ..geometry2d import Pose2
from ..geometry2d import integrate

log = logging.getLogger("lekiwi_control.real")

READ_ONLY_NOTE = "READ-ONLY: observations only, never sends commands"
JOINT_SUFFIX = ".pos"
BASE_VEL_KEYS = ("x.vel", "y.vel", "theta.vel")
GRIPPER_KEY = "arm_gripper.pos"
ARM_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
            "arm_wrist_flex.pos", "arm_wrist_roll.pos", "arm_gripper.pos")  # LeRobot 0.7 LeKiwi (verified keys)
FPS_WINDOW_S = 2.0
HOST_WATCHDOG_S = 0.5  # lekiwi_host keeps executing the last base command this long
# Reported base velocity below these counts as standing still. Was 1e-3 for all three: a VLA grab with the base
# commanded to zero for 13 s still tripped the gap guard (real run 2026-12-09), wheel readings jitter while the arm
# moves. Floors sit well under the slowest real motion (drive 0.01 m/s, turn min_wz 4 deg/s).
MOVING_EPS_M_S = 0.005
MOVING_EPS_DEG_S = 1.0

ClientFactory = Callable[[RealConfig], Any]


class ReadOnlyError(Conflict):
    def __init__(self, detail: str = "real backend is read-only") -> None:
        super().__init__(detail)


def lerobot_client_factory(cfg: RealConfig) -> Any:
    """Build a LeRobot 0.7 LeKiwiClient (not connected). Imports lerobot lazily."""
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig  # noqa: PLC0415

    config = LeKiwiClientConfig(
        remote_ip=cfg.remote_ip,
        port_zmq_cmd=cfg.port_zmq_cmd,
        port_zmq_observations=cfg.port_zmq_observations,
        polling_timeout_ms=cfg.polling_timeout_ms,
        connect_timeout_s=cfg.connect_timeout_s,
        id="lekiwi_control_readonly",
    )
    return LeKiwiClient(config)


_import_error: list[str | None] = []  # cached result of the lerobot import probe


def lerobot_import_error() -> str | None:
    """None if LeRobot's LeKiwi client and pyzmq import, else the reason. Cached."""
    if not _import_error:
        try:
            importlib.import_module("lerobot.robots.lekiwi.lekiwi_client")
            importlib.import_module("zmq")
            _import_error.append(None)
        except Exception as exc:  # ImportError, or anything lerobot raises at import
            _import_error.append(f"lerobot LeKiwi client not importable ({type(exc).__name__}: {exc})")
    return _import_error[0]


def real_unavailable_reason(cfg: RealConfig, factory: ClientFactory | None = None) -> str | None:
    """Why `real` cannot be selected, or None. Cheap checks first: no lerobot import without an IP."""
    if not cfg.remote_ip:
        return "real.remote_ip not set (configs/local.yaml)"
    if factory is not None:  # injected client (tests / dev harness): no lerobot needed
        return None
    return lerobot_import_error()


def _is_frame(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    return isinstance(shape, tuple) and len(shape) == 3


class RealLeKiwiBackend:
    name = "real"

    def __init__(
        self,
        cfg: RealConfig,
        client_factory: ClientFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._factory = client_factory or lerobot_client_factory
        self._clock = clock
        self.on_change = on_change  # called from the polling thread when freshness flips
        self._client: Any = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._lock = asyncio.Lock()
        self._mu = threading.Lock()
        self._open = False  # connect() succeeded and disconnect() not yet called
        self._obs: dict[str, Any] = {}
        self._obs_t: float | None = None
        self._cam_t: dict[str, float] = {}
        self._arrivals: deque[float] = deque()
        self._last_fresh = False
        self.poll_errors = 0
        self.last_error: str | None = None
        self.armed = False
        self.sent_commands = 0
        self._gripper_goal: float | None = None  # last commanded gripper target (held by base commands)
        self._arm_goal: dict[str, float] = {}     # last commanded arm joints (held by base commands)
        self._odom = Pose2(0.0, 0.0, 0.0)  # integrated in the poll thread (`base_odom`)
        self._odom_t: float | None = None
        self._odom_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)  # last reported base velocities
        self._odom_gap: float | None = None    # untracked observation gap while armed and possibly moving
        self._open_t: float | None = None      # when the current connection opened (rate check window)
        self._move_cmd_t: float | None = None  # when the last non-zero base command was sent
        self._send_lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle
    async def connect(self) -> None:
        async with self._lock:
            if self._open:
                return
            self._odom, self._odom_t = Pose2(0.0, 0.0, 0.0), None
            if not self.cfg.remote_ip:
                raise UpstreamError("real.remote_ip not set (configs/local.yaml)")
            try:
                client = await asyncio.to_thread(self._connect_blocking)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise UpstreamError(f"connect to lekiwi_host at {self.cfg.remote_ip}:"
                                    f"{self.cfg.port_zmq_observations} failed: {self.last_error}") from exc
            with self._mu:
                self._client, self._open = client, True
                self._open_t = self._clock()
                self._odom_gap, self._move_cmd_t = None, None
                self._obs, self._obs_t, self._cam_t = {}, None, {}
                self._arrivals.clear()
                self._last_fresh = False
                self.last_error = None
            self._stop_evt = threading.Event()
            self._thread = threading.Thread(target=self._poll_loop, args=(client, self._stop_evt),
                                            name="lekiwi-real-poll", daemon=True)
            self._thread.start()

    def _connect_blocking(self) -> Any:
        client = self._factory(self.cfg)
        try:
            client.connect()  # opens sockets, waits for one observation; sends nothing
        except Exception:
            _close_failed_client(client)
            raise
        return client

    async def disconnect(self) -> None:
        if self.armed:
            await self.disarm("disconnect")
        async with self._lock:
            if not self._open:
                return
            client, thread = self._client, self._thread
            self._open = False
            self._stop_evt.set()
            try:
                await asyncio.to_thread(self._disconnect_blocking, client, thread)
            finally:
                with self._mu:
                    self._client, self._thread = None, None
                self._notify()

    @staticmethod
    def _disconnect_blocking(client: Any, thread: threading.Thread | None) -> None:
        if thread is not None:
            thread.join(timeout=2.0)
        if client is not None and getattr(client, "is_connected", True):
            client.disconnect()  # closes sockets + terminates the ZMQ context; sends nothing

    # --------------------------------------------------------------- polling
    def _poll_loop(self, client: Any, stop_evt: threading.Event) -> None:
        period = 1.0 / self.cfg.polling_hz
        prev: Any = None
        while not stop_evt.is_set():
            t0 = self._clock()
            try:
                obs = client.get_observation()
            except Exception as exc:  # keep polling; freshness reports the outage
                self.poll_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                if self.poll_errors in (1, 10) or self.poll_errors % 100 == 0:
                    log.warning("real backend poll error #%d: %s", self.poll_errors, self.last_error)
                obs = None
            if obs is not None and obs is not prev and len(obs) > 0:
                prev = obs
                self._record(dict(obs), self._clock())
            self._check_freshness()
            stop_evt.wait(max(0.0, period - (self._clock() - t0)))

    def _record(self, obs: dict[str, Any], now: float) -> None:
        # Odometry from the reported base velocities x real.odom_scale, integrated at the observation rate
        # (every new observation, not just when a consumer reads), published as `base_odom`. Gaps longer
        # than real.odom_max_gap_s are not integrated (unknown motion); if the base may have been moving
        # across such a gap while armed, the gap is flagged and the next command disarms (send_action).
        # The odometry is relative to the connect pose.
        if all(k in obs for k in ("x.vel", "y.vel", "theta.vel")):
            vel = (float(obs["x.vel"]), float(obs["y.vel"]), float(obs["theta.vel"]))
            dt = 0.0 if self._odom_t is None else now - self._odom_t
            if 0.0 < dt <= self.cfg.odom_max_gap_s:
                sc = self.cfg.odom_scale
                self._odom = integrate(self._odom, sc.x * vel[0], sc.y * vel[1], math.radians(sc.theta * vel[2]), dt)
            elif dt > self.cfg.odom_max_gap_s and self.armed and self._maybe_moving(now - dt, vel):
                self._odom_gap = dt
                log.warning("real backend: %.2f s observation gap while the base may be moving: "
                            "odometry lost motion (velocity before %s, after %s)", dt, self._odom_vel, vel)
            self._odom_t, self._odom_vel = now, vel
            obs["base_odom"] = {"x_m": self._odom.x, "y_m": self._odom.y, "yaw_rad": self._odom.yaw}
        with self._mu:
            self._obs, self._obs_t = obs, now
            for key, value in obs.items():
                if _is_frame(value):
                    self._cam_t[key] = now
            self._arrivals.append(now)
            while self._arrivals and now - self._arrivals[0] > FPS_WINDOW_S:
                self._arrivals.popleft()

    def _maybe_moving(self, gap_start: float, vel: tuple[float, float, float]) -> bool:
        """Could the base have moved during a gap that started at `gap_start`? Yes if it reported motion
        just before or after the gap, or a non-zero command was sent recently enough for the host to
        still be executing it when the gap started."""
        for vx, vy, wz in (self._odom_vel, vel):
            if abs(vx) > MOVING_EPS_M_S or abs(vy) > MOVING_EPS_M_S or abs(wz) > MOVING_EPS_DEG_S:
                return True
        t = self._move_cmd_t
        return t is not None and t >= gap_start - HOST_WATCHDOG_S - 0.1

    def _check_freshness(self) -> None:
        fresh = self.fresh
        if fresh != self._last_fresh:
            self._last_fresh = fresh
            log.info("real backend observations %s", "fresh" if fresh else "STALE")
            self._notify()

    def _notify(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:  # never let UI plumbing kill the poller
                log.exception("on_change failed")

    # ----------------------------------------------------------------- views
    def now(self) -> float:
        return self._clock()

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def age_s(self) -> float | None:
        return None if self._obs_t is None else max(0.0, self._clock() - self._obs_t)

    @property
    def fresh(self) -> bool:
        age = self.age_s
        return self._open and age is not None and age <= self.cfg.stale_after_s

    def fps(self) -> float | None:
        with self._mu:
            if not self._open or not self._arrivals:
                return None
            now = self._clock()
            recent = [t for t in self._arrivals if now - t <= FPS_WINDOW_S]
        return round(len(recent) / FPS_WINDOW_S, 1)

    def latest_frame(self, camera: str) -> tuple[Any, float] | None:
        with self._mu:
            frame, t = self._obs.get(camera), self._cam_t.get(camera)
        if not self._open or not _is_frame(frame) or t is None:
            return None
        return frame, t

    def robot_state(self) -> dict[str, Any]:
        with self._mu:
            obs = dict(self._obs) if self._open else {}
            cam_t = dict(self._cam_t)
        now = self._clock()
        joints = {k: float(v) for k, v in obs.items() if k.endswith(JOINT_SUFFIX)}
        base_vel = {k: (float(obs[k]) if k in obs else None) for k in BASE_VEL_KEYS}
        cameras: dict[str, Any] = {}
        for name in self.cfg.cameras:
            frame = obs.get(name)
            cameras[name] = {
                "shape": list(frame.shape) if _is_frame(frame) else None,
                "age_s": round(now - cam_t[name], 3) if (name in cam_t and self._open) else None,
            }
        age = self.age_s if self._open else None
        return {
            "backend": "real",
            "connected": self.fresh,
            "fresh": self.fresh,
            "age_s": None if age is None else round(age, 3),
            "fps": self.fps(),
            "joints": joints or None,
            "base_vel": base_vel,
            "cameras": cameras,
            "armed": self.armed,
            "motion_enabled": self.cfg.motion.enabled,
            "sent_commands": self.sent_commands,
            "odom_gap_s": self._odom_gap,
            "note": "ARMED: base motion (arm held)" if self.armed else READ_ONLY_NOTE,
        }

    # -------------------------------------------------------------- protocol
    async def get_observation(self) -> Observation:
        with self._mu:
            return dict(self._obs) if self._open else {}

    def snapshot(self) -> dict[str, Any]:
        """Newest observation, synchronously (the SmolVLA runner reads it from a worker call)."""
        with self._mu:
            return dict(self._obs) if self._open else {}

    # ---------------------------------------------------------- gated motion
    def arm_reason(self) -> str | None:
        """None if arming is allowed now, else why not."""
        if not self.cfg.motion.enabled:
            return "real.motion.enabled is false (configs/local.yaml); the real backend stays read-only"
        if not self._open:
            return "not connected"
        age = self.age_s
        if self.cfg.safety and (age is None or age > self.cfg.motion.max_obs_age_s):
            return f"observations stale ({age if age is None else round(age, 3)} s)"
        missing = [k for k in ARM_KEYS if k not in self._obs]
        if missing:
            return f"arm positions missing from the observation: {missing}"
        rate_min = self.cfg.min_obs_rate_hz
        if self.cfg.safety and rate_min > 0 and self._open_t is not None and self._clock() - self._open_t >= FPS_WINDOW_S:
            fps = self.fps()
            if fps is None or fps < rate_min:
                return (f"observation rate {fps} Hz < real.min_obs_rate_hz {rate_min}: another client on "
                        "lekiwi_host (teleop, record, rollout, probe) or a weak link")
        return None

    def arm(self) -> None:
        reason = self.arm_reason()
        if reason is not None:
            raise Conflict(f"cannot arm: {reason}")
        self.armed = True
        self._odom_gap = None
        self._gripper_goal = None  # start by holding the observed gripper position
        self._arm_goal = {}        # and the observed arm joints
        log.warning("real backend ARMED: base motion enabled (limits %s)", self.cfg.motion.model_dump())
        self._notify()

    async def disarm(self, reason: str = "disarm") -> None:
        was = self.armed
        self.armed = False
        if was or self.sent_commands:
            await self._send_zero()
        if was:
            log.warning("real backend disarmed (%s)", reason)
            self._notify()

    def _hold_action(self, vx: float, vy: float, wz: float) -> dict[str, float]:
        with self._mu:
            obs = dict(self._obs)
        missing = [k for k in ARM_KEYS if k not in obs]
        if missing:
            raise Conflict(f"arm positions missing from the observation: {missing}")
        action = {k: float(obs[k]) for k in ARM_KEYS}
        action.update(self._arm_goal)  # last commanded joints (VLA / arm pose), if any
        if self._gripper_goal is not None:  # hold the last COMMANDED gripper value (not observed: keeps a grasp)
            action[GRIPPER_KEY] = self._gripper_goal
        action.update({"x.vel": vx, "y.vel": vy, "theta.vel": wz})
        return action

    def _send_blocking(self, action: dict[str, float]) -> None:
        with self._send_lock:
            client = self._client
            if client is None:
                raise Conflict("real backend not connected")
            client.send_action(action)
            self.sent_commands += 1

    async def _send_zero(self) -> None:
        if not self._open:
            return
        try:
            await asyncio.to_thread(self._send_blocking, self._hold_action(0.0, 0.0, 0.0))
            self._move_cmd_t = None
        except Exception as exc:  # best effort; the host watchdog stops the base anyway
            log.warning("zero-velocity command failed: %s", exc)

    async def send_action(self, action: RobotAction, owner: CommandToken, ttl_s: float | None = None) -> None:
        if not self.armed:
            raise ReadOnlyError("real backend is read-only (not armed)")
        if not owner:
            raise PermissionError("command without owner token")
        m = self.cfg.motion
        grip = action.get(GRIPPER_KEY)
        new_goal: float | None = None
        allowed = set(BASE_VEL_KEYS)
        if m.arm_enabled:
            allowed |= set(ARM_KEYS)
        elif m.gripper_enabled:
            allowed.add(GRIPPER_KEY)
        extra = sorted(set(action) - allowed)
        if extra:
            raise InvalidInput(f"armed real backend refuses {extra}: gripper needs real.motion.gripper_enabled "
                               "(+ gripper_range), other arm joints real.motion.arm_enabled")
        safe = self.cfg.safety
        joints = {k: float(action[k]) for k in ARM_KEYS if k != GRIPPER_KEY and k in action}
        if safe and any(not math.isfinite(v) for v in joints.values()):
            raise InvalidInput("non-finite arm command")
        if grip is not None:
            g = float(grip)
            if safe and not math.isfinite(g):
                raise InvalidInput("non-finite gripper command")
            if not safe:
                lo, hi = -math.inf, math.inf
            elif m.gripper_range is not None:
                lo, hi = sorted(m.gripper_range)
            elif m.arm_enabled:
                lo, hi = 0.0, 100.0
            else:
                raise InvalidInput("gripper command refused: set real.motion.gripper_range in configs/local.yaml")
            new_goal = max(lo, min(hi, g))
        vals = [float(action.get(k, 0.0)) for k in BASE_VEL_KEYS]
        if safe and any(not math.isfinite(v) for v in vals):
            raise InvalidInput("non-finite base command")
        vx, vy, wz = vals
        if safe:
            vx = max(-m.max_vx_m_s, min(m.max_vx_m_s, vx))
            vy = max(-m.max_vy_m_s, min(m.max_vy_m_s, vy))
            wz = max(-m.max_wz_deg_s, min(m.max_wz_deg_s, wz))
        age = self.age_s
        if safe and (age is None or age > m.max_obs_age_s):
            await self.disarm("stale observations")
            raise Conflict(f"observations stale ({age} s): disarmed")
        gap = self._odom_gap
        if safe and gap is not None:
            await self.disarm("odometry gap")
            raise Conflict(f"{gap:.2f} s observation gap while moving: odometry lost motion; disarmed")
        if new_goal is not None:
            self._gripper_goal = new_goal
        if joints:
            with self._mu:
                obs = dict(self._obs)
            step = m.arm_max_step_deg if safe else None
            self._arm_goal = {**self._arm_goal, **{k: v if step is None else max(float(obs[k]) - step,
                                                                                 min(float(obs[k]) + step, v))
                                                   for k, v in joints.items() if k in obs}}
        await asyncio.to_thread(self._send_blocking, self._hold_action(vx, vy, wz))
        # the host executes the newest command: a zero command ends "possibly moving" from our side
        self._move_cmd_t = self._clock() if max(abs(vx), abs(vy), abs(wz)) > 1e-3 else None  # any real command

    async def stop(self) -> None:
        """Read-only (never sent anything): no-op, the host watchdog keeps the base stopped.
        After any send: one zero-velocity command (arm held). Not an e-stop."""
        if self.armed or self.sent_commands:
            await self._send_zero()

    def get_status(self) -> BackendStatus:
        if not self._open:
            state = "disconnected"
        elif self.fresh:
            state = "observations fresh"
        else:
            state = "observations STALE"
        mode = "ARMED (base motion)" if self.armed else "READ-ONLY"
        return BackendStatus(backend="real", connected=self.fresh, note=f"{mode} | {state}")

    def capabilities(self) -> set[str]:
        return {"observe", "cameras", "base"} if self.armed else {"observe", "cameras"}


def _close_failed_client(client: Any) -> None:
    """LeKiwiClient.connect() leaves its sockets open when it times out, and its
    disconnect() refuses to run when not connected. An open PULL socket would keep
    taking round-robin observations from other clients, so close them here."""
    for attr in ("zmq_observation_socket", "zmq_cmd_socket"):
        sock = getattr(client, attr, None)
        if sock is not None:
            try:
                sock.close(linger=0)
            except Exception:
                pass
    ctx = getattr(client, "zmq_context", None)
    if ctx is not None:
        try:
            ctx.term()
        except Exception:
            pass
