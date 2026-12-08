"""Robot port for streaming backends (ParaFlex sim, real LeKiwi): send, wait one tick, observe.

`act(vx, vy, wz)`:
  1. ownership check (executor token),
  2. keep-in circle (odometry) + speed limits,
  3. `backend.send_action({x.vel, y.vel, theta.vel}, token, ttl)`; the real backend
     additionally requires being ARMED and holds the arm,
  4. wait one control tick, read the newest observation (refuses stale ones),
  5. integrate odometry from the MEASURED body velocities (`x.vel`, `y.vel` m/s,
     `theta.vel` deg/s; LeRobot 0.7 LeKiwi keys) over the elapsed time,
  6. detections: `front_detections` from the observation if the backend publishes
     them, else the configured detector on the `front` frame (dashboard overlay only).

`LiveCircleState` holds what must survive between skills (odometry origin = pose
at the first command, keep-in filter); the runtime keeps one per environment and
resets it on (re)connect or when a mission starts.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from typing import Any

from ..core.config import BaseLimits, CircleConfig
from ..geometry2d import Pose2, from_frame, integrate, to_frame, wrap
from ..perception.detections import CategoryMap, Detection, FrameObs
from ..perception.detector import annotate
from ..safety.keep_in import KeepInCircle, KeepInConfig
from .motion import NavError, Perception

MAX_ODOM_STEP_S = 0.5  # never integrate a longer gap (stopped base / link hiccup)


class LiveCircleState:
    def __init__(self, cfg: CircleConfig, dt: float) -> None:
        self.cfg = cfg
        self.odom = Pose2(0.0, 0.0, math.radians(cfg.start_heading_deg))
        self.keep_in = KeepInCircle(KeepInConfig(cfg.keep_in_radius_m, cfg.keep_in_slow_band_m, dt))
        self.last_t: float | None = None
        self.last_bo: Pose2 | None = None  # last backend odometry pose read (`base_odom`)
        self.last: Perception | None = None
        self.last_obs: dict[str, Any] = {}   # newest raw observation (arm joint state for arm skills)


class LiveCirclePort:
    def __init__(self, backend: Any, state: LiveCircleState, owner: Callable[[], str | None], cfg: CircleConfig,
                 limits: BaseLimits, categories: CategoryMap | None, detector: Any = None, control_hz: float = 10.0, clock: Callable[[], float] = time.monotonic,
                 stale_s: float = 0.5) -> None:
        self._b = backend
        self.state = state
        self._owner = owner
        self.cfg = cfg
        self.limits = limits
        self.categories = categories
        self.detector = detector
        self.dt = 1.0 / control_hz
        self.clock = clock
        self.stale_s = stale_s

    # ---------------------------------------------------------------- views
    def latest(self) -> Perception:
        if self.state.last is None:
            return Perception(self.clock(), self.state.odom, None, (), False)
        return self.state.last

    async def refresh(self) -> Perception:
        """Read one observation without commanding (used at session start)."""
        return await self._observe(())

    def arm_state(self) -> dict[str, float]:
        """`arm_*.pos` values of the newest observation (empty if the backend has no arm)."""
        return {k: float(v) for k, v in self.state.last_obs.items()
                if k.startswith("arm_") and k.endswith(".pos") and isinstance(v, (int, float))}

    # ------------------------------------------------------------- commands
    async def act(self, vx: float, vy: float, wz_deg_s: float, arm: dict[str, float] | None = None) -> Perception:
        """One control tick. `arm`: optional `arm_*.pos` targets sent with the base command (the base
        part is still clamped / keep-in filtered; backends without arm support reject them)."""
        token = self._owner()
        if not token:
            raise PermissionError("command ownership revoked")
        lim = self.limits
        if self._safe():
            cmd = (max(-lim.max_vx_m_s, min(lim.max_vx_m_s, vx)), max(-lim.max_vy_m_s, min(lim.max_vy_m_s, vy)),
                   max(-lim.max_wz_deg_s, min(lim.max_wz_deg_s, wz_deg_s)))
            out, reasons = self.state.keep_in.filter(cmd, self.state.odom)
        else:  # real.safety false: no velocity limits, no keep-in fence
            out, reasons = (vx, vy, wz_deg_s), []
        ttl = min(lim.max_ttl_ms / 1000.0, max(2.5 * self.dt, 0.2))
        action: dict[str, float] = {"x.vel": out[0], "y.vel": out[1], "theta.vel": out[2]}
        if arm:
            action.update({k: float(v) for k, v in arm.items()})
        await self._b.send_action(action, token, ttl_s=ttl)
        await asyncio.sleep(self.dt)
        return await self._observe(tuple(reasons))

    async def hold(self, seconds: float) -> Perception:
        p = self.latest()
        for _ in range(max(1, round(seconds / self.dt))):
            p = await self.act(0.0, 0.0, 0.0)
        return p

    def _safe(self) -> bool:
        return bool(getattr(getattr(self._b, "cfg", None), "safety", True))

    # ---------------------------------------------------------- observation
    async def _observe(self, reasons: tuple[str, ...]) -> Perception:
        age = getattr(self._b, "age_s", None)
        if self._safe() and (age is None or age > self.stale_s):
            await self._safe_stop()
            raise NavError(f"observations stale ({age} s)")
        obs = await self._b.get_observation()
        now = self.clock()
        st = self.state
        st.last_obs = obs
        # Odometry time base: the simulator's own clock when it reports one (a sim can run slower
        # than real time), else wall clock (real robot: velocities are measured in real time).
        t_odom = float(obs["sim_time_s"]) if "sim_time_s" in obs else now
        bo = obs.get("base_odom")
        if isinstance(bo, dict):
            # Preferred: odometry integrated by the backend at its source rate; apply the delta
            # since the last read (expressed in the previous backend pose) to our own odometry.
            cur = Pose2(float(bo["x_m"]), float(bo["y_m"]), float(bo["yaw_rad"]))
            if st.last_bo is not None:
                prev = st.last_bo
                d = to_frame(prev, (cur.x, cur.y))
                wx, wy = from_frame(Pose2(0.0, 0.0, st.odom.yaw), d)
                st.odom = Pose2(st.odom.x + wx, st.odom.y + wy, wrap(st.odom.yaw + wrap(cur.yaw - prev.yaw)))
            st.last_bo = cur
        elif st.last_t is not None:
            dt = min(MAX_ODOM_STEP_S, max(0.0, t_odom - st.last_t))
            st.odom = integrate(st.odom, float(obs.get("x.vel", 0.0)), float(obs.get("y.vel", 0.0)),
                                math.radians(float(obs.get("theta.vel", 0.0))), dt)
        st.last_t = t_odom
        frame = await self._frame(obs, now)
        st.last = Perception(now, st.odom, frame, reasons, False)
        return st.last

    async def _frame(self, obs: dict[str, Any], t: float) -> FrameObs | None:
        image = obs.get("front")
        if "front_detections" in obs:
            boxes = [Detection.from_dict(d) for d in obs["front_detections"] or []]
        elif self.detector is not None and image is not None and self.categories is not None:
            raw = await asyncio.to_thread(self.detector.detect, image)
            boxes = annotate(raw, self.categories)
        else:
            boxes = []
        return FrameObs(t, boxes, image)

    async def _safe_stop(self) -> None:
        try:
            await self._b.stop()
        except Exception:  # noqa: BLE001  best effort
            pass
