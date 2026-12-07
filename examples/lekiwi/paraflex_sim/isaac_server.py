"""The world of nav_pipeline.py in Isaac Sim: the task LeIsaac-LeKiwi-NewEnv-ParaFlex-v0 of the brev package
(lekiwi_paraflex_newenv: the calibrated cameras, arm offset set H) in the closed arena of configs/arena_final.yaml,
served to isaac_client.IsaacSim over a local socket. Runs in the Isaac Lab env of the package, not in the lerobot env:

    source ~/claude/activate.sh && cd $ROOT/leisaac
    $PY -u isaac_server.py --headless --config $ROOT/configs/new_env/nav_arena.yaml --port 6100

One env, kept alive between client runs. The arena: the config's back wall at y +0.91 plus three walls made here
(background.arena). Units at the socket are those of ParaFlexLeKiwiSim: arm in dataset degrees, gripper in %, base
velocities in the robot frame (x.vel forward, y.vel left, m/s; theta.vel deg/s), 30 Hz steps (two 60 Hz env steps).
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import re
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--port", type=int, default=6100)
ap.add_argument(
    "--fps", type=int, default=30, help="Steps per second at the socket (the pipeline's control rate)."
)
ap.add_argument("--overview", type=int, nargs=2, default=(852, 480), metavar=("W", "H"))
ap.add_argument(
    "--no-overview", action="store_true", help="No overview camera (faster; no --video-overview)."
)
ap.add_argument(
    "--translucency-artifact",
    action="store_true",
    help="Keep the package's render (RTX translucency draws semi-transparent parts over what is in front of them).",
)
ap.add_argument(
    "--task-jaw-drive",
    action="store_true",
    help="Skills use the final task's jaw drive (robot.jaw_actuator) instead of the robot file's default (untested).",
)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
os.environ["LEKIWI_NEW_ENV_CONFIG"] = str(Path(args.config).resolve())
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import leisaac  # noqa: E402, F401  (registers the tasks)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.robot_utils import convert_lekiwi_wheel_action_robot2env  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

TASK = "LeIsaac-LeKiwi-NewEnv-ParaFlex-v0"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ARM_KEYS = [f"arm_{j}.pos" for j in ARM]
GRIPPER_KEY = "arm_gripper.pos"
BASE = ["base_x", "base_y", "base_theta"]
# the scripted grab and place of each target: the package's final task of its category (final_tasks.FinalPickPlace,
# the real set's phase times and gripper commands); the config next to --config
FINAL_CONFIGS = {
    "m5x40_screw_a": "final_screw.yaml",
    "m5x40_screw_b": "final_screw.yaml",
    "marker_red": "final_marker_red.yaml",
    "marker_blue": "final_marker_blue.yaml",
    "phillips_screwdriver": "final_tool_phillips.yaml",
    "slotted_screwdriver": "final_tool_slotted.yaml",
    "cutter": "final_tool_cutter.yaml",
}
HAND = re.compile(r"gripper|jaw|fin_")  # the gripper's bodies: they touch the held object while it is carried
AUTHKEY = os.environ.get("NAV_ISAAC_AUTHKEY", "paraflex-nav").encode()


def offsets_deg() -> np.ndarray:
    """Dataset minus sim angle per arm joint, the set of REAL_SIM_OFFSET_SET (tools/new_env/real_sim.py)."""
    import importlib.util  # noqa: PLC0415

    path = Path(os.environ["ROOT"]) / "tools/new_env/real_sim.py"
    spec = importlib.util.spec_from_file_location("real_sim", path)
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    name = os.environ.get("REAL_SIM_OFFSET_SET", "H")
    sets = getattr(rs, "OFFSET_SETS", None) or rs.OFFSETS
    o = sets[name]
    return np.array([o[j] for j in ARM], dtype=float), name


def srgb(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def look_at_quat(eye, target) -> tuple[float, ...]:
    """wxyz of an OpenGL camera (looks along -z, y up) at `eye` looking at `target`, world z up."""
    q = (
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        .GetInverse()
        .ExtractRotationQuat()
    )
    return (q.GetReal(), *q.GetImaginary())


def build_cfg(raw: dict):
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    cfg.recorders = None
    for name in list(vars(cfg.terminations)):  # no episode end: the client decides
        if not name.startswith("_"):
            setattr(cfg.terminations, name, None)
    b = raw["background"]
    arena = b["arena"]
    phys = raw["physics"]
    (cx, cy), (sx, sy), h, t = arena["centre"], arena["inner_size"], arena["height"], arena["thickness"]
    look = {
        "visual_material": sim_utils.PreviewSurfaceCfg(
            diffuse_color=tuple(map(srgb, arena["color_srgb"])), roughness=b["roughness"]
        ),
        "physics_material": sim_utils.RigidBodyMaterialCfg(
            static_friction=phys["static_friction"],
            dynamic_friction=phys["dynamic_friction"],
            restitution=0.0,
        ),
        "collision_props": sim_utils.CollisionPropertiesCfg(
            contact_offset=phys["contact_offset"], rest_offset=phys["rest_offset"]
        ),
    }
    # the config's back wall stands at y = cy + sy/2 + t/2 (background.back_wall_y); the other three:
    walls = {
        "WallSouth": ((sx + 2 * t, t, h), (cx, cy - sy / 2 - t / 2, h / 2)),
        "WallEast": ((t, sy + 2 * t, h), (cx + sx / 2 + t / 2, cy, h / 2)),
        "WallWest": ((t, sy + 2 * t, h), (cx - sx / 2 - t / 2, cy, h / 2)),
    }
    for name, (size, pos) in walls.items():
        setattr(
            cfg.scene,
            name.lower(),
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                spawn=sim_utils.CuboidCfg(size=size, **look),
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
            ),
        )
    ov = raw.get("verification", {}).get("overview", {"pos": [0.0, -0.75, 2.9], "look_at": [0.0, 0.0, 0.0]})
    w, hh = args.overview
    if args.no_overview:
        cfg.scene.overview = None
    else:
        cfg.scene.overview = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Overview",
            offset=TiledCameraCfg.OffsetCfg(
                pos=tuple(ov["pos"]), rot=look_at_quat(ov["pos"], ov["look_at"]), convention="opengl"
            ),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=36.0),  # 90 deg across
            width=w,
            height=hh,
        )
    cfg.scene.robot.spawn.activate_contact_sensors = True
    cfg.scene.robot_contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=0)
    return cfg


class World:
    def __init__(self):
        from leisaac.tasks.lekiwi_new_env.config import load_config  # noqa: PLC0415

        raw = load_config(os.environ["LEKIWI_NEW_ENV_CONFIG"])
        self.raw = raw
        cfg = build_cfg(raw)
        self.env = gym.make(TASK, cfg=cfg).unwrapped
        env = self.env
        import carb  # noqa: PLC0415

        cs = carb.settings.get_settings()
        if not args.translucency_artifact:
            # as ~/claude/real2sim/gen/rv/to_lerobot_rv.py on paraflex-isaacsim (2026-12-07): with the env cfg's RTX
            # translucency on, the semi-transparent materials (the marker's clear end, the screwdriver handles, the
            # green box's dividers) were drawn over opaque geometry in front of them (gripper, box wall, cup mesh)
            cs.set("/rtx/raytracing/fractionalCutoutOpacity", True)
        keys = ("/rtx/translucency/enabled", "/rtx/rendermode", "/rtx/raytracing/fractionalCutoutOpacity")
        print("RENDER carb:", {k: cs.get(k) for k in keys}, flush=True)
        self.dev = env.device
        self.robot = env.scene["robot"]
        self.pf = env.cfg.paraflex
        self.offsets, self.offset_set = offsets_deg()
        self.arm = self.robot.find_joints(ARM, preserve_order=True)[0]
        self.jaws = self.robot.find_joints(self.pf["joints"], preserve_order=True)[0]
        self.base = self.robot.find_joints(BASE, preserve_order=True)[0]
        self.ibase = self.robot.body_names.index("base")
        self.lo, self.hi = self.pf["jaw_opening_m"]
        self.origin = env.scene.env_origins[0]
        self.root = env.cfg.scene.robot.init_state.pos
        self.decim = max(1, round(1.0 / (args.fps * env.step_dt)))
        self.objects = [o for o in raw["objects"] if o in env.scene.keys()]  # noqa: SIM118  (no __contains__)
        self.contact = env.scene["robot_contacts"]
        self.wheels = [i for i, n in enumerate(self.contact.body_names) if "wheel" in n]
        self.stage = env.sim.stage
        self.robot_prim = self.stage.GetPrimAtPath(
            self.robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace(".*", "0")
        )
        if not self.robot_prim.IsValid():
            self.robot_prim = self.stage.GetPrimAtPath("/World/envs/env_0/Robot")
        with torch.inference_mode():
            env.reset()
        self.start = np.asarray(raw["robot"]["arm_start"], dtype=float)
        self.last = None
        self.judge, self.grasp, self.watch = None, None, False
        self.reset_judge()
        print(
            f"WORLD ready: objects {len(self.objects)}, contact bodies {len(self.contact.body_names)}, "
            f"wheels {[self.contact.body_names[i] for i in self.wheels]}, offset set {self.offset_set} "
            f"{self.offsets.tolist()}, env step {env.step_dt * 1000:.1f} ms x {self.decim}, origin "
            f"{self.origin.tolist()}, robot root {list(self.root)}",
            flush=True,
        )

    # ------------------------------------------------------------------------------------------------ helpers
    def reset_judge(self, carry: str | None = None) -> None:
        """Contacts from now on. carry = the held object: it moves with the robot and touches the gripper."""
        self.carrying = carry
        self.pushed: set[str] = set()
        self.touched: set[str] = set()
        self.poses0 = {o: self.object_pose(o) for o in self.objects}

    def action_tensor(self) -> torch.Tensor:
        a = self.last
        q = np.radians(np.array([a[k] for k in ARM_KEYS]) - self.offsets)
        jaw = self.lo + a[GRIPPER_KEY] / 100.0 * (self.hi - self.lo)
        theta = self.robot.data.joint_pos[:, self.base[2]]
        cmd = torch.tensor([[a["x.vel"], a["y.vel"], math.radians(a["theta.vel"])]], device=self.dev)
        vel = convert_lekiwi_wheel_action_robot2env(cmd, theta)[0]
        out = torch.zeros(1, self.env.action_manager.total_action_dim, device=self.dev)
        out[0, :5] = torch.tensor(q, device=self.dev)
        out[0, 5] = jaw
        out[0, 6:9] = vel
        return out

    def check_contacts(self) -> None:
        f = self.contact.data.net_forces_w[0].norm(dim=-1)  # (bodies,)
        for i, n in enumerate(self.contact.body_names):
            if i not in self.wheels and float(f[i]) > 0.5 and not (self.carrying and HAND.search(n)):
                self.touched.add(n)

    # ------------------------------------------------------------------------------------------------ calls
    def info(self) -> dict:
        return {
            "fps": args.fps,
            "objects": self.objects,
            "offset_set": self.offset_set,
            "contact_bodies": list(self.contact.body_names),
        }

    def reset(self, layout=None, robot_pose=None, settle_s: float = 0.5) -> None:
        env, r = self.env, self.robot
        rx, ry, ryaw = robot_pose or self.raw["robot"]["pose"]
        for oid in self.objects:
            o = self.raw["objects"][oid]
            x, y, yaw = (layout or {}).get(oid, o["pose"])
            a = math.radians(yaw) / 2
            pose = torch.tensor(
                [[x, y, o.get("z", 0.0), math.cos(a), 0.0, 0.0, math.sin(a)]], device=self.dev
            )
            pose[0, :3] += self.origin
            asset = env.scene[oid]
            asset.write_root_pose_to_sim(pose)
            asset.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))
        q = r.data.default_joint_pos.clone()
        q[0, self.arm] = torch.tensor(self.start[:5], device=self.dev, dtype=q.dtype)
        q[0, self.jaws] = float(self.start[5])
        q[0, self.base] = torch.tensor(
            [rx - self.root[0], ry - self.root[1], math.radians(ryaw)], device=self.dev, dtype=q.dtype
        )
        r.write_joint_state_to_sim(q, torch.zeros_like(q))
        r.set_joint_position_target(q)
        for term in env.action_manager.active_terms:  # the jaw servo model starts from the held opening
            env.action_manager.get_term(term).reset()
        start_pct = (self.start[5] - self.lo) / (self.hi - self.lo) * 100.0
        sv = self.state_vector()
        self.last = {
            **dict(zip(ARM_KEYS, sv[:5], strict=False)),
            GRIPPER_KEY: start_pct,
            "x.vel": 0.0,
            "y.vel": 0.0,
            "theta.vel": 0.0,
        }
        self.last.update(
            dict(zip(ARM_KEYS, (np.degrees(self.start[:5]) + self.offsets).tolist(), strict=False))
        )
        for _ in range(max(2, round(settle_s * args.fps))):
            self.step({})
        self.reset_judge()

    def step(self, action: dict) -> dict:
        self.last = {**self.last, **{k: float(v) for k, v in action.items()}}
        a = self.action_tensor()
        for _ in range(self.decim):
            a[0, 6:9] = self.action_tensor()[0, 6:9]  # the env-frame velocity follows the heading
            self.env.step(a)
            self.check_contacts()
            if self.watch:
                self.judge.update()
        s = self.state_vector()
        return dict(zip(("x.vel", "y.vel", "theta.vel"), map(float, s[6:9]), strict=False))

    def state_vector(self) -> list[float]:
        r = self.robot
        arm = np.degrees(r.data.joint_pos[0, self.arm].cpu().numpy()) + self.offsets
        grip = (float(r.data.joint_pos[0, self.jaws[0]]) - self.lo) / (self.hi - self.lo) * 100.0
        vx, vy, w = r.data.joint_vel[0, self.base].tolist()
        th = float(r.data.joint_pos[0, self.base[2]])
        fwd = -math.sin(th) * vx + math.cos(th) * vy  # forward is +y of the robot
        left = -math.cos(th) * vx - math.sin(th) * vy
        return [*arm.tolist(), grip, fwd, left, math.degrees(w)]

    def base_pose(self) -> list[float]:
        p = self.robot.data.body_link_pos_w[0, self.ibase] - self.origin
        q = self.robot.data.body_link_quat_w[0, self.ibase].tolist()
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return [float(p[0]), float(p[1]), yaw]

    def joint_base_pose(self) -> list[float]:
        x, y, t = self.robot.data.joint_pos[0, self.base].tolist()
        return [self.root[0] + x, self.root[1] + y, t]

    def object_pose(self, oid: str):
        d = self.env.scene[oid].data
        return (d.root_pos_w[0] - self.origin).tolist(), d.root_quat_w[0].tolist()

    def robot_contacts(self) -> list[str]:
        for o in self.objects:  # moved since the reset: pushed
            if o == self.carrying:
                continue
            p0, _ = self.poses0[o]
            p, _ = self.object_pose(o)
            if math.hypot(p[0] - p0[0], p[1] - p0[1]) > 0.003:
                self.pushed.add(o)
        return sorted(self.touched | {f"pushed:{o}" for o in self.pushed})

    # ------------------------------------------------------------------------------------------------ skills
    def _final(self, oid: str, container: str):
        """(task, obj) of the package's final task of the target's category, for this target and container."""
        from leisaac.tasks.lekiwi_new_env import pick as P  # noqa: PLC0415, N812
        from leisaac.tasks.lekiwi_new_env.config import load_config  # noqa: PLC0415

        raw = load_config(str(Path(os.environ["LEKIWI_NEW_ENV_CONFIG"]).parent / FINAL_CONFIGS[oid]))
        task = copy.deepcopy(raw["task"])
        o = raw["objects"][task["target_id"]]
        task["target_id"] = oid
        task["place"]["container"]["id"] = container  # the white tin of the final tasks is mesh_pen_cup here
        task["paraflex"] = self.pf
        task["floor_z"] = -(self.root[2] - P.ROBOT_BASE_Z)
        task.setdefault("return_to_start", self.start[:5].tolist())
        obj = {
            "id": oid,
            "geometry": {"size": tuple(o["size"]), "origin": "bottom"},
            "grasp_offset": o.get("grasp_offset"),
            "tip_axis": o.get("tip_axis"),
        }
        return task, obj, o, raw

    def _jaw_drive(self, raw: dict) -> dict:
        """The final task's jaw drive (robot.jaw_actuator: the servo of the real set for that object); the env is
        built from the arena config, which has the robot file's default drive."""
        want = {**self.pf["jaw_actuator"], **(raw.get("robot", {}).get("jaw_actuator") or {})}
        act = self.robot.actuators["paraflex-jaw"]
        act.stiffness[:] = float(want["stiffness"])
        act.damping[:] = float(want["damping"])
        if "armature" in want:
            ids = act.joint_indices if not isinstance(act.joint_indices, slice) else self.jaws
            arm = torch.full((1, len(ids)), float(want["armature"]), device=self.dev)
            self.robot.write_joint_armature_to_sim(arm, joint_ids=ids)
        return {k: want[k] for k in ("stiffness", "damping", "armature") if k in want}

    def _judge(self, task: dict, o: dict):
        """final_tasks.Judge on this env: grab_ok (held at rest) and the place success."""
        import types  # noqa: PLC0415

        from leisaac.tasks.lekiwi_new_env import final_tasks as FT  # noqa: PLC0415, N812

        objs = {k: {**self.raw["objects"][k], "random": {}} for k in self.objects}
        # the target as the final task has it: its grasp point (the arena config has none for the cutter and the
        # markers, so the judge measured the hold from the object origin, 4.5 cm off for the cutter)
        objs[task["target_id"]] = {
            **objs[task["target_id"]],
            "size": o["size"],
            "grasp_offset": o.get("grasp_offset"),
        }
        env = self.env

        class Env:
            cfg = types.SimpleNamespace(new_env={"task": task, "objects": objs}, paraflex=self.pf)

            def __getattr__(self, k):
                return getattr(env, k)

        return FT.Judge(Env())

    def skill_begin(self, kind: str, oid: str, container: str) -> dict:
        """Start the scripted grab of `oid` (from where the robot is, arm at rest) or the place into `container`."""
        from leisaac.tasks.lekiwi_new_env import (
            final_tasks as FT,  # noqa: PLC0415, N812
            pick as P,  # noqa: PLC0415, N812
            place_pick as PL,  # noqa: PLC0415, N812
        )

        task, obj, o, raw = self._final(oid, container)
        self.skill = {"kind": kind, "oid": oid, "container": container, "t": 0.0}
        self.skill["jaw"] = self._jaw_drive(raw) if args.task_jaw_drive else None
        if kind == "grab":
            self.judge = self._judge(task, o)
            self.ctrl = FT.Grab(obj, task)
            obs = self._obs(oid, ["shoulder_pan"])
            if self.ctrl._grasp(obs["base"], *obs["objects"][oid]) is None:
                # the tip rule (the real set's wrist rolls) has no plan for this heading: any roll the wrist can do
                task["grasp"]["roll_window_deg"] = (-155.0, 155.0)
                self.ctrl = FT.Grab(obj, task)
                self.ctrl.log.append("roll_window_relaxed")
            return {"ok": True}
        grab_ok = bool(self.judge.grab_ok[0]) if getattr(self, "judge", None) is not None else False
        self.judge = self._judge(task, o)  # its references: the scene now (the base drove here)
        self.judge.grab_ok[0] = grab_ok
        fp = FT.FinalPickPlace(obj, task)
        fp.pick, fp.grasp = None, self.grasp
        fp.q_cmd = [*np.radians(np.array([self.last[k] for k in ARM_KEYS]) - self.offsets).tolist()]
        fp.q_cmd.append(self.lo + self.last[GRIPPER_KEY] / 100.0 * (self.hi - self.lo))
        obs = P.observation(self.env, 0, container, ["shoulder_pan"])
        (cx, cy, _), cq = obs["objects"][container]
        fp.plan = FT.place_plan(task, obj, obs["base"], (cx, cy, PL.yaw_of(cq)), self.grasp["roll"])
        self.ctrl = fp
        if fp.plan is None:
            fp.phase = "failed"
            fp.log.append("no_place_plan")
            return {"ok": False, "log": fp.log}
        fp.log.append(f"place:k{fp.plan['k']}:tilt{math.degrees(fp.plan['tilt']):+.0f}")
        fp._go("place", list(fp.q_cmd), task["place"]["idle_s"], settle=False)
        return {"ok": True}

    def _obs(self, oid: str, arm) -> dict:
        """pick.observation with the target's quaternion cut to its yaw: a screw that settled rolls a little, and the
        planner's tip rule assumes a flat object (final_tasks.Grab asserts it)."""
        from leisaac.tasks.lekiwi_new_env import pick as P  # noqa: PLC0415, N812

        obs = P.observation(self.env, 0, oid, arm)
        pos, q = obs["objects"][oid]
        h = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)) / 2
        obs["objects"][oid] = (pos, [math.cos(h), 0.0, 0.0, math.sin(h)])
        return obs

    def grab_debug(self, oid: str, container: str) -> dict:
        """The grab planner's view now: the tip roll, and plans with the roll window and without it."""
        from leisaac.tasks.lekiwi_new_env import final_tasks as FT  # noqa: PLC0415, N812

        task, obj, _, _ = self._final(oid, container)
        obs = self._obs(oid, ["shoulder_pan"])
        pos, quat = obs["objects"][oid]
        roll = FT.tip_roll(
            obj, {**task, "grasp": {**task["grasp"], "roll_window_deg": (-180, 180)}}, obs["base"], pos, quat
        )
        out = {
            "base": obs["base"],
            "pos": pos,
            "tip_roll_deg": math.degrees(roll),
            "window": task["grasp"].get("roll_window_deg"),
        }
        for name, win in (("window", task["grasp"].get("roll_window_deg")), ("free", (-155.0, 155.0))):
            t = {**task, "grasp": {**task["grasp"], "roll_window_deg": win}}
            g = FT.Grab(obj, t)._grasp(obs["base"], pos, quat)
            out[name] = (
                None
                if g is None
                else {
                    k: (np.degrees(v).round(1).tolist() if k in ("pre", "grasp", "lift") else v)
                    for k, v in g.items()
                }
            )
        return out

    def judge_begin(self, kind: str, oid: str, container: str) -> dict:
        """The package's judge on plain steps (a policy drives the arm): kind 'grab' starts it fresh; 'place' keeps the
        grab's grab_ok and takes the scene now as its reference. judge_end() stops it."""
        task, _, o, raw = self._final(oid, container)
        grab_ok = bool(self.judge.grab_ok[0]) if kind == "place" and self.judge is not None else False
        self.judge = self._judge(task, o)
        self.judge.grab_ok[0] = grab_ok
        self.watch = True
        return {"jaw": self._jaw_drive(raw) if args.task_jaw_drive else None}

    def judge_end(self) -> None:
        self.watch = False

    def judge_status(self) -> dict:
        j = self.judge
        return {
            "grab_ok": bool(j.grab_ok[0]),
            "success": bool(j.success[0]),
            "why": j.why(0) if hasattr(j, "flags") else "",
            "detail": {k: round(float(v[0]), 4) for k, v in j.detail.items()},
        }

    def skill_step(self) -> dict:
        """One 30 Hz step of the running skill (two env steps, the controller at 60 Hz), base still."""
        from leisaac.tasks.lekiwi_new_env import paraflex_pick as PP  # noqa: PLC0415, N812

        c, sk = self.ctrl, self.skill
        q = None
        for _ in range(self.decim):  # a finished controller holds its last command
            q = c.step(self._obs(sk["oid"], PP.ARM))
            a = torch.zeros(1, self.env.action_manager.total_action_dim, device=self.dev)
            a[0, :6] = torch.tensor(q, device=self.dev)
            self.env.step(a)
            self.check_contacts()
            self.judge.update()
            sk["t"] += self.env.step_dt
        if q is not None:
            self.last.update(dict(zip(ARM_KEYS, (np.degrees(q[:5]) + self.offsets).tolist(), strict=True)))
            self.last[GRIPPER_KEY] = (q[5] - self.lo) / (self.hi - self.lo) * 100.0
        if sk["kind"] == "grab" and getattr(c, "grasp", None) is not None:
            self.grasp = c.grasp
        if sk["kind"] == "grab" and c.phase == "failed" and "debug" not in sk:
            sk["debug"] = self.grab_debug(sk["oid"], sk["container"])
        j = self.judge
        return {
            "phase": c.phase,
            "t": round(sk["t"], 3),
            "grab_ok": bool(j.grab_ok[0]),
            "success": bool(j.success[0]),
            "why": j.why(0) if hasattr(j, "flags") else "",
            "detail": {k: round(float(v[0]), 4) for k, v in j.detail.items()},
            "log": list(c.log),
            "grip_pct": self.last[GRIPPER_KEY],
            "debug": sk.get("debug"),
            "jaw": sk.get("jaw"),
        }

    def render(self, cam: str) -> np.ndarray:
        """The camera's image of the last env step (a render without an env step does not refresh the cameras)."""
        c = self.env.scene[cam]
        return c.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)

    def camera_model(self, cam: str) -> dict:
        """The camera in the base frame (x right, y forward, z up from the base origin; OpenGL camera axes), from the
        parent link's pose and the camera's offset; lens from the camera's intrinsic matrix (after the crop)."""
        c = self.env.scene[cam]
        parent = c.cfg.prim_path.rstrip("/").split("/")[-2]  # .../Robot/<link>/<camera>
        il = self.robot.body_names.index(parent)
        rl = matrix_from_quat(self.robot.data.body_link_quat_w[0, il]).cpu().numpy().astype(float)
        pl = (self.robot.data.body_link_pos_w[0, il] - self.origin).cpu().numpy().astype(float)
        off = c.cfg.offset
        assert off.convention == "opengl", off.convention
        ro = matrix_from_quat(torch.tensor(off.rot)).numpy().astype(float)
        r_wc, p_wc = rl @ ro, pl + rl @ np.asarray(off.pos, float)
        rb = matrix_from_quat(self.robot.data.body_link_quat_w[0, self.ibase]).cpu().numpy().astype(float)
        pb = (self.robot.data.body_link_pos_w[0, self.ibase] - self.origin).cpu().numpy().astype(float)
        k = c.data.intrinsic_matrices[0].cpu().numpy().astype(float)
        h, w = c.data.output["rgb"].shape[1:3]
        # Isaac Lab's own pose of the camera (OpenGL), for the check below
        live = None
        if hasattr(c.data, "quat_w_opengl") and c.data.quat_w_opengl is not None:
            live = {
                "pos": (c.data.pos_w[0] - self.origin).tolist(),
                "quat_w_opengl": c.data.quat_w_opengl[0].tolist(),
            }
        return {
            "parent": parent,
            "w": int(w),
            "h": int(h),
            "f": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]),
            "cy": float(k[1, 2]),
            "r_bc": (rb.T @ r_wc).tolist(),
            "t_bc": (rb.T @ (p_wc - pb)).tolist(),
            "root_z": float(pb[2]),
            "world_pos": p_wc.tolist(),
            "isaac": live,
        }

    def visual_prims(self) -> list:
        """The robot's visible geometry prims (meshes, or instance roots), each toggled on its own: a visibility change
        of the Robot prim alone does not reach the renderer at run time."""
        if not hasattr(self, "_visual_prims"):
            out = []
            for prim in Usd.PrimRange(self.robot_prim):
                if "/collisions" in str(prim.GetPath()) or not prim.IsA(UsdGeom.Imageable):
                    continue
                shown = UsdGeom.Imageable(prim).GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible
                if (prim.IsInstance() or prim.IsA(UsdGeom.Gprim)) and shown:
                    out.append(prim)
            self._visual_prims = out
            print(f"robot visual prims: {len(out)}", flush=True)
        return self._visual_prims

    def set_robot_visible(self, visible: bool) -> int:
        """Show or hide the robot for the renderer: Fabric's _worldVisibility of every mesh under the robot (the
        renderer reads Fabric; a USD visibility change made while the sim runs does not reach it)."""
        import omni.usd  # noqa: PLC0415
        import usdrt  # noqa: PLC0415

        if not hasattr(self, "_rt_meshes"):
            stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
            root = str(self.robot_prim.GetPath()) + "/"
            meshes = []
            for path in stage.GetPrimsWithTypeName("Mesh"):
                ps = str(path)
                if ps.startswith(root) and "/collisions" not in ps:
                    prim = stage.GetPrimAtPath(path)
                    attr = prim.GetAttribute("_worldVisibility")
                    if attr and attr.IsValid() and bool(attr.Get()):  # skip the hidden camera mounts
                        meshes.append(attr)
            self._rt_meshes = meshes
            print(f"robot meshes in Fabric: {len(meshes)}", flush=True)
        for attr in self._rt_meshes:
            attr.Set(bool(visible))
        tok = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        for prim in self.visual_prims():  # and in USD, for whatever reads USD
            UsdGeom.Imageable(prim).GetVisibilityAttr().Set(tok)
        return len(self._rt_meshes)

    def hold_image(self, cam: str, steps: int = 4) -> np.ndarray:
        """`cam`'s image after `steps` env steps holding the last action at zero base velocity (the image path of
        env.step, the one the episodes read)."""
        self.last.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        a = self.action_tensor()
        for _ in range(steps):
            self.env.step(a)
        return self.render(cam)

    def robot_mask(self, cam: str, thr: int = 12, frames: int = 8) -> np.ndarray:
        """Pixels that change when the robot is hidden (the robot, and its shadow on the floor)."""
        self.set_robot_visible(False)
        try:
            hidden = self.hold_image(cam, frames).astype(int)
        finally:
            self.set_robot_visible(True)
        shown = self.hold_image(cam, frames).astype(int)
        return np.abs(shown - hidden).max(axis=2) > thr

    def debug(self) -> dict:
        return {
            "base_pose": self.base_pose(),
            "joint_base_pose": self.joint_base_pose(),
            "limits": self.robot.data.joint_pos_limits[0, self.base].tolist(),
            "touched": sorted(self.touched),
        }


def serve(world: World) -> None:
    with Listener(("localhost", args.port), authkey=AUTHKEY) as listener:
        print(f"SERVING on localhost:{args.port}", flush=True)
        while True:
            conn = listener.accept()
            print("client connected", flush=True)
            t0 = time.time()
            while True:
                try:
                    name, a, kw = conn.recv()
                except (EOFError, ConnectionResetError):
                    break
                try:
                    with torch.inference_mode():
                        out = getattr(world, name)(*a, **kw)
                    conn.send((True, out))
                except Exception:  # noqa: BLE001  (the client gets the traceback)
                    tb = traceback.format_exc()
                    print(tb, flush=True)
                    conn.send((False, tb))
            print(f"client gone after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        serve(World())
    except BaseException:
        traceback.print_exc()
    os._exit(0)
