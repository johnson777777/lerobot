"""Environment `paraflex`: the teammate's MuJoCo LeKiwi (examples/lekiwi/paraflex_sim, `ParaFlexLeKiwiSim`)
behind the same interface as the real backend (observed: connect / robot_state / cameras / odometry).

- Actions and observations are the real LeKiwi client's keys and units (arm degrees of the real
  calibration, gripper 0-100, base x.vel / y.vel m/s forward / left, theta.vel deg/s), so the
  same skills drive both. Missing keys hold (the sim keeps its last action).
- The sim is built, stepped (`fps`, real time unless `realtime: false`) and rendered in ONE worker
  thread: the GL context belongs to the thread that made it. Commands are mailboxed; base
  velocities expire after their TTL (as the host watchdog).
- Odometry: the reported base velocities integrated at the sim rate, published as `base_odom`
  (the real backend does the same at its observation rate). Ground truth is used only by the
  verifier and the mock VLA, never by navigation.
- Scene: `arena_final.yaml` with every object moved onto its seat of configs/slots.yaml (ring
  around the start spot), the robot at the centre facing seat heading 0.

Simulation results are not physical evidence (docs/SAFETY.md).
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import ParaflexConfig
from ..core.errors import Conflict, InvalidInput
from ..geometry2d import Pose2, integrate
from .base import BackendStatus, CommandToken, Observation, RobotAction

log = logging.getLogger("lekiwi_control.paraflex")

BASE_VEL_KEYS = ("x.vel", "y.vel", "theta.vel")
GRIPPER_KEY = "arm_gripper.pos"
ARM_JOINTS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
              "arm_wrist_flex.pos", "arm_wrist_roll.pos")
CONTAINERS = ("mesh_pen_cup", "green_box", "blue_box")
FPS_WINDOW_S = 2.0
LFS_POINTER = b"version https://git-lfs"


def sim_dir(cfg: ParaflexConfig, root: Path) -> Path:
    return (cfg.sim_dir if cfg.sim_dir.is_absolute() else root / cfg.sim_dir).resolve()


def paraflex_unavailable_reason(cfg: ParaflexConfig, root: Path) -> str | None:
    """None if the simulator can start here, else why not (cheap: no import of the sim)."""
    for mod in ("mujoco", "cv2"):
        if importlib.util.find_spec(mod) is None:
            return f"python package {mod!r} not installed (pip install mujoco opencv-python-headless)"
    d = sim_dir(cfg, root)
    if not (d / "paraflex_env.py").exists():
        return f"paraflex_sim not found at {d} (paraflex.sim_dir)"
    if not (d / "configs" / cfg.scene).exists():
        return f"scene config {cfg.scene!r} not in {d / 'configs'}"
    manifest = d / "assets" / "generated" / "manifest.json"
    try:
        with manifest.open("rb") as f:
            if f.read(len(LFS_POINTER)) == LFS_POINTER:
                return "scene assets are git-lfs pointers: run `git lfs pull` in the repository"
    except OSError:
        return f"scene assets missing ({manifest})"
    return None


def seat_world_xy(heading_deg: float, distance_m: float, start_yaw_deg: float, centre=(0.0, 0.0)) -> tuple[float, float]:
    """Seat position in the sim world. Robot forward is world +y at sim yaw 0 (Isaac lekiwi.usd), so a
    seat at heading h (counter-clockwise from the start heading) lies at world angle yaw + 90 + h."""
    a = math.radians(start_yaw_deg + 90.0 + heading_deg)
    return centre[0] + distance_m * math.cos(a), centre[1] + distance_m * math.sin(a)


class ParaflexBackend:
    name = "paraflex"

    def __init__(self, cfg: ParaflexConfig, root: Path, seats: list[Any] | None = None,
                 clock=time.monotonic) -> None:
        self.cfg = cfg
        self.root = root
        self.seats = list(seats or [])
        self._clock = clock
        self._mu = threading.Lock()       # observation / command mailbox
        self.sim_lock = threading.RLock()  # held while the worker steps or renders; take it to touch the sim
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self.sim: Any = None
        self._open = False
        self._obs: dict[str, Any] = {}
        self._obs_t: float | None = None
        self._cam_t: dict[str, float] = {}
        self._arrivals: deque[float] = deque()
        self._base_cmd = (0.0, 0.0, 0.0)
        self._base_expiry = 0.0           # sim time
        self._arm_cmd: dict[str, float] = {}
        self.sim_t = 0.0
        self._odom = Pose2(0.0, 0.0, 0.0)
        self.held: str | None = None      # object attached to the gripper (mock VLA)
        self._held_geoms: list[tuple[int, int, int]] = []
        self.layout: dict[str, tuple[float, float, float]] = {}   # object id -> x, y, yaw_deg at reset
        self.seat_xy: dict[str, tuple[float, float]] = {}         # seat name -> world x, y
        self.start_xy = (0.0, 0.0)
        self.sent_commands = 0
        self.on_change = None
        self._fk_data: Any = None
        self._bounds: Any = None

    # ------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        if self._open:
            return
        reason = paraflex_unavailable_reason(self.cfg, self.root)
        if reason is not None:
            raise Conflict(f"paraflex unavailable: {reason}")
        self._stop_evt.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="paraflex-sim", daemon=True)
        self._thread.start()
        ok = await asyncio.to_thread(self._ready.wait, 120.0)
        if self._error is not None or not ok:
            self._stop_evt.set()
            raise Conflict(f"paraflex: simulator failed to start: {self._error or 'timeout'}")
        self._open = True

    async def disconnect(self) -> None:
        self._stop_evt.set()
        t, self._thread = self._thread, None
        if t is not None:
            await asyncio.to_thread(t.join, 10.0)
        self._open = False
        with self._mu:
            self._obs, self._obs_t = {}, None

    def _import_sim(self) -> Any:
        d = str(sim_dir(self.cfg, self.root))
        if d not in sys.path:
            sys.path.insert(0, d)
        import paraflex_env  # noqa: PLC0415  (the teammate's module; needs mujoco, cv2, yaml)

        return paraflex_env

    def _run(self) -> None:
        try:
            pe = self._import_sim()
            cams = tuple(self.cfg.cameras)
            self.sim = pe.ParaFlexLeKiwiSim(self.cfg.scene, fps=self.cfg.fps, cameras=cams, jpeg=self.cfg.jpeg)
            self._pe = pe
            with self.sim_lock:
                self._reset_world()
        except BaseException as exc:  # noqa: BLE001  reported by connect()
            log.exception("paraflex start failed")
            self._error = exc
            self._ready.set()
            return
        self._ready.set()
        period = 1.0 / self.cfg.fps
        render_every = max(1, round(self.cfg.fps / self.cfg.render_hz))
        n = 0
        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                with self.sim_lock:
                    self._step_once(render=(n % render_every == 0))
                n += 1
                if self.cfg.realtime:
                    self._stop_evt.wait(max(0.0, period - (time.monotonic() - t0)))
        except BaseException:  # noqa: BLE001
            log.exception("paraflex worker died")
        finally:
            sim, self.sim = self.sim, None
            if sim is not None:
                sim.close()
            self._open = False

    def _reset_world(self) -> None:
        """Robot at the centre, every mapped object on its seat (ring layout)."""
        sim = self.sim
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        layout: dict[str, tuple[float, float, float]] = {}
        self.seat_xy = {}
        for seat in self.seats:
            x, y = seat_world_xy(seat.heading_deg, seat.distance_m, cfg.start_yaw_deg)
            self.seat_xy[seat.name] = (x, y)
            oid = cfg.objects.get(seat.name)
            if oid is None:
                continue
            if cfg.seat_noise_m > 0:
                r, b = cfg.seat_noise_m * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
                x, y = x + r * math.cos(b), y + r * math.sin(b)
            ray = math.degrees(math.atan2(y, x))
            if oid in CONTAINERS:
                yaw = ray - 90.0  # local +y points away from the centre (as the wall-side containers of the arena)
            else:
                size = sim.cfg["objects"].get(oid, {}).get("size") or [0.0, 1.0]
                yaw = ray + 90.0 if size[0] > size[1] else ray  # long axis across the approach ray
            layout[oid] = (x, y, yaw)
        # objects without a seat: parked along the south wall, out of the way
        spare = [o for o in sim.cfg.get("objects", {}) if o not in layout and o in sim._object_ids()]
        for i, oid in enumerate(spare):
            layout[oid] = (-0.75 + 0.15 * i, -0.8, 0.0)
        self.layout = layout
        self._release_attached()
        sim.reset(seed=cfg.seed, layout=layout, robot_pose=(0.0, 0.0, cfg.start_yaw_deg))
        bx, by, _ = sim.base_pose
        self.start_xy = (bx, by)
        self.sim_t = 0.0
        self._odom = Pose2(0.0, 0.0, 0.0)
        with self._mu:
            self._base_cmd, self._base_expiry, self._arm_cmd = (0.0, 0.0, 0.0), 0.0, {}
        self._step_once(render=True, advance=False)

    async def reset(self) -> None:
        """New episode: objects back on their seats, robot at the centre, odometry zeroed."""
        if not self._open:
            raise Conflict("paraflex not running")
        await asyncio.to_thread(self._locked_reset)

    def _locked_reset(self) -> None:
        with self.sim_lock:
            self._reset_world()

    def _step_once(self, render: bool, advance: bool = True) -> None:
        sim = self.sim
        dt = 1.0 / self.cfg.fps
        if advance:
            with self._mu:
                base = self._base_cmd if self.sim_t < self._base_expiry else (0.0, 0.0, 0.0)
                action = {**dict(zip(BASE_VEL_KEYS, base, strict=True)), **self._arm_cmd}
            sim.step(action, render=False)
            self.sim_t += dt
            if self.held is not None:
                self._carry_held()
        state = {k: float(v) for k, v in zip(self._pe.STATE_NAMES, sim.state_vector(), strict=True)}
        if advance:
            self._odom = integrate(self._odom, state["x.vel"], state["y.vel"], math.radians(state["theta.vel"]), dt)
        state["base_odom"] = {"x_m": self._odom.x, "y_m": self._odom.y, "yaw_rad": self._odom.yaw}
        state["sim_time_s"] = self.sim_t
        now = self._clock()
        frames = {cam: sim.render(cam) for cam in self.cfg.cameras} if render else {}
        with self._mu:
            keep = {k: v for k, v in self._obs.items() if k in self.cfg.cameras}
            self._obs = {**keep, **state, **frames}
            self._obs_t = now
            for cam in frames:
                self._cam_t[cam] = now
            self._arrivals.append(now)
            while self._arrivals and now - self._arrivals[0] > FPS_WINDOW_S:
                self._arrivals.popleft()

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
            return round(sum(1 for t in self._arrivals if now - t <= FPS_WINDOW_S) / FPS_WINDOW_S, 1)

    def latest_frame(self, camera: str) -> tuple[Any, float] | None:
        with self._mu:
            frame, t = self._obs.get(camera), self._cam_t.get(camera)
        if not self._open or frame is None or t is None:
            return None
        return frame, t

    def robot_state(self) -> dict[str, Any]:
        with self._mu:
            obs = dict(self._obs) if self._open else {}
            cam_t = dict(self._cam_t)
        now = self._clock()
        joints = {k: round(float(v), 2) for k, v in obs.items() if k.endswith(".pos")}
        cams = {c: {"shape": list(obs[c].shape) if c in obs else None,
                    "age_s": round(now - cam_t[c], 3) if c in cam_t and self._open else None} for c in self.cfg.cameras}
        age = self.age_s if self._open else None
        return {"backend": "paraflex", "connected": self.fresh, "fresh": self.fresh,
                "age_s": None if age is None else round(age, 3), "fps": self.fps(), "joints": joints or None,
                "base_vel": {k: (round(float(obs[k]), 3) if k in obs else None) for k in BASE_VEL_KEYS},
                "cameras": cams, "sim_time_s": round(self.sim_t, 2), "held": self.held,
                "note": "SIMULATION (paraflex MuJoCo)" if self._open else "simulator not running"}

    async def get_observation(self) -> Observation:
        with self._mu:
            return dict(self._obs) if self._open else {}

    def snapshot(self) -> dict[str, Any]:
        """Newest observation, synchronously (the SmolVLA runner reads it from a worker call)."""
        with self._mu:
            return dict(self._obs) if self._open else {}

    # -------------------------------------------------------------- commands
    async def send_action(self, action: RobotAction, owner: CommandToken, ttl_s: float | None = None) -> None:
        if not self._open:
            raise Conflict("paraflex not running")
        if not owner:
            raise PermissionError("command without owner token")
        extra = sorted(set(action) - set(BASE_VEL_KEYS) - set(ARM_JOINTS) - {GRIPPER_KEY})
        if extra:
            raise InvalidInput(f"unknown action keys {extra}")
        vals = {k: float(v) for k, v in action.items()}
        if any(not math.isfinite(v) for v in vals.values()):
            raise InvalidInput("non-finite command")
        arm = {k: v for k, v in vals.items() if k not in BASE_VEL_KEYS}
        with self._mu:
            if any(k in vals for k in BASE_VEL_KEYS):
                self._base_cmd = tuple(vals.get(k, 0.0) for k in BASE_VEL_KEYS)  # type: ignore[assignment]
                self._base_expiry = self.sim_t + (ttl_s if ttl_s is not None else self.cfg.command_ttl_s)
            if arm:
                if not all(k in arm or k in self._arm_cmd for k in ARM_JOINTS) and any(k in arm for k in ARM_JOINTS):
                    # the sim moves the arm only with all five joints: fill the rest from the observation
                    arm = {**{k: float(self._obs[k]) for k in ARM_JOINTS if k in self._obs}, **self._arm_cmd, **arm}
                self._arm_cmd.update(arm)
            self.sent_commands += 1

    async def stop(self) -> None:
        with self._mu:
            self._base_cmd, self._base_expiry = (0.0, 0.0, 0.0), 0.0

    def get_status(self) -> BackendStatus:
        state = "running" if self._open else "stopped"
        return BackendStatus(backend="paraflex", connected=self.fresh, note=f"SIMULATION | {state}")

    def capabilities(self) -> set[str]:
        return {"observe", "cameras", "base", "arm", "ground_truth"} if self._open else set()

    # ---------------------------------------------- ground truth (verifier, mock VLA)
    def robot_pose(self) -> tuple[float, float, float]:
        """World x, y and FORWARD heading (rad; sim yaw + 90 deg)."""
        with self.sim_lock:
            x, y, yaw = self.sim.base_pose
        return x, y, yaw + math.pi / 2

    def object_xyz(self, oid: str) -> np.ndarray:
        with self.sim_lock:
            return self.sim.object_pose(oid)[0]

    def gripper_xyz(self) -> np.ndarray:
        with self.sim_lock:
            return self.sim.gripper_point()

    def try_grasp(self, oid: str, radius_m: float) -> bool:
        """Mock grasp: attach `oid` if it is within `radius_m` of the gripper point (3D)."""
        with self.sim_lock:
            if self.held is not None:
                return False
            d = float(np.linalg.norm(self.sim.object_pose(oid)[0] - self.sim.gripper_point()))
            if d > radius_m:
                log.info("mock grasp of %s missed: %.3f m from the gripper point", oid, d)
                return False
            m = self.sim.model
            body = m.body(oid).id
            self._held_geoms = [(g, int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
                                for g in range(m.ngeom) if m.geom_bodyid[g] == body]
            for g, _, _ in self._held_geoms:  # no contacts while carried: the jaws never fight a teleported body
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0
            self.held = oid
            self._carry_held()
            return True

    def _carry_held(self) -> None:
        gp = self.sim.gripper_point()
        x, y, yaw = self.sim.base_pose
        self.sim.set_object_pose(self.held, float(gp[0]), float(gp[1]), math.degrees(yaw), z=float(gp[2]) - 0.01)

    def _release_attached(self) -> None:
        if self.sim is not None:
            m = self.sim.model
            for g, ct, ca in self._held_geoms:
                m.geom_contype[g] = ct
                m.geom_conaffinity[g] = ca
        self._held_geoms = []
        self.held = None

    def release(self, container: str | None, radius_m: float) -> dict[str, Any]:
        """Mock release: drop the held object. Into `container` if the gripper point is within
        `radius_m` of it (horizontally), else straight down where it is."""
        with self.sim_lock:
            oid = self.held
            if oid is None:
                return {"dropped": None}
            gp = self.sim.gripper_point()
            into, d = None, None
            if container is not None:
                c = self.sim.object_pose(container)[0]
                d = float(math.hypot(gp[0] - c[0], gp[1] - c[1]))
                if d <= radius_m:
                    into = container
            self._release_attached()
            if into is not None:
                c = self.sim.object_pose(into)[0]
                self.sim.set_object_pose(oid, float(c[0]), float(c[1]), 0.0, z=float(c[2]) + 0.08)
            else:
                self.sim.set_object_pose(oid, float(gp[0]), float(gp[1]), 0.0, z=max(0.02, float(gp[2])))
        return {"dropped": oid, "into": into, "gripper_to_container_m": None if d is None else round(d, 3)}

    def reach_pose(self, target: np.ndarray, start: dict[str, float]) -> dict[str, float]:
        """Arm joints (dataset degrees) that put the gripper point nearest `target` (world xyz), by a
        coordinate search on a private copy of the state (forward kinematics only; mock VLA)."""
        import mujoco  # noqa: PLC0415

        pe = self._pe
        with self.sim_lock:
            m = self.sim.model
            qpos = self.sim.data.qpos.copy()
            if self._fk_data is None:
                self._fk_data = mujoco.MjData(m)
                lo = pe.sim_to_dataset_deg(np.degrees(self.sim._arm_ctrlrange[:, 0]), self.sim.offset_set)
                hi = pe.sim_to_dataset_deg(np.degrees(self.sim._arm_ctrlrange[:, 1]), self.sim.offset_set)
                self._bounds = (np.minimum(lo, hi), np.maximum(lo, hi))
            arm_qadr = self.sim._arm_qadr
            offset = self.sim.offset_set
        d = self._fk_data
        site = m.site("gripper_point").id
        lo, hi = self._bounds

        def fk(q: np.ndarray) -> np.ndarray:
            d.qpos[:] = qpos
            d.qpos[arm_qadr] = np.radians(pe.dataset_to_sim_deg(q, offset))
            mujoco.mj_kinematics(m, d)
            return d.site_xpos[site].copy()

        def cost(q: np.ndarray) -> float:
            p = fk(q)
            return float(np.linalg.norm(p - target)) + 5.0 * max(0.0, 0.004 - float(p[2]))

        q = np.clip(np.array([start[k] for k in ARM_JOINTS], dtype=float), lo, hi)
        best = cost(q)
        for step in (20.0, 10.0, 5.0, 2.0, 1.0, 0.5):
            improved = True
            while improved:
                improved = False
                for j in range(4):  # pan, lift, elbow, wrist flex (roll kept)
                    for s in (step, -step):
                        cand = q.copy()
                        cand[j] = np.clip(cand[j] + s, lo[j], hi[j])
                        c = cost(cand)
                        if c < best - 1e-6:
                            q, best, improved = cand, c, True
        return dict(zip(ARM_JOINTS, (float(v) for v in q), strict=True))
