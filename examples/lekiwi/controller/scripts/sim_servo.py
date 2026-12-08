#!/usr/bin/env python
"""The visual-servo mission (scripts/run_servo.py, src/lekiwi_control/servo) in the MuJoCo scene of examples/lekiwi/
paraflex_sim, on the competition arena of lekiwi-comp (configs/arena_comp.yaml + COMP_LAYOUT: lerobot-c1's reading of the
user's top-view photo and the user's answers, 2026-12-08): 108 x 72 cm inside, 35 cm walls, no south wall, white bin
north, blue box SW, green box SE (fixed), five items on the arc of
the north half, the robot 20 cm south of the centre facing north.

Stand-ins (simulation only, not evidence that the real program works):
  - detector: MuJoCo segmentation as a perfect YOLO (`--detector oracle`, default): one box per visible object with the
    class of SHINE676767/lekiwi-yolo; `--detector yolo` runs the real YOLO on the rendered frames instead;
  - VLA: the paraflex mock (backends/paraflex_tools.py MockVla): pick = the nearest item of the asked category in front
    of the robot, attached if the gripper point reaches within paraflex.grasp_radius_m of it; place = released into
    the box if the gripper is within paraflex.place_radius_m of it;
  - gripper: while an item is held the jaw command is kept at least script.mock_vla.holding_gripper (the real jaw
    stops on the item, the sim's carried item has no contacts).
Everything else is the real program: Eyes / pixel servo / approach / ServoMission with configs/servo.yaml.

  MUJOCO_GL=egl MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python scripts/sim_servo.py --seed 0 --out outputs/sim_servo/s0
  -> <out>/events.jsonl, annotated looks, frames/ + video.mp4 (overview | front | wrist), result.json (scoring)
  python scripts/sim_servo.py --video-only <out>   # video.mp4 from the frames so far (also during a run)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lekiwi_control.backends.paraflex import GRIPPER_KEY, ParaflexBackend  # noqa: E402
from lekiwi_control.backends.paraflex_tools import MockVla  # noqa: E402
from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402
from lekiwi_control.geometry2d import Pose2  # noqa: E402
from lekiwi_control.servo.config import ServoConfig, load_servo_config  # noqa: E402
from lekiwi_control.servo.mission import ServoMission  # noqa: E402
from lekiwi_control.servo.servo import Eyes, RunLog  # noqa: E402
from lekiwi_control.skills import SkillSettings  # noqa: E402
from run_servo import overrides  # noqa: E402

# sim object -> YOLO class (which sim screwdriver is "big" is a guess; both are tools)
LABEL = {"marker_red": "red_marker", "marker_blue": "blue_marker", "m5x40_screw_a": "screw", "m5x40_screw_b": "screw",
         "phillips_screwdriver": "big_screwdriver", "slotted_screwdriver": "small_screwdriver", "cutter": "tool_cutter",
         "mesh_pen_cup": "white_bin", "green_box": "green_box", "blue_box": "blue_box"}
BOX_OID = {"white_bin": "mesh_pen_cup", "green_box": "green_box", "blue_box": "blue_box"}
ITEMS = ["marker_red", "marker_blue", "m5x40_screw_a", "phillips_screwdriver", "slotted_screwdriver"]  # comp set


# The comp arena as lerobot-c1 read it from the user's top-view photo (2026-12-08; its layout.json, copied to
# paraflex_sim/outputs/comp_layout/): metres, x east, y north, origin at the arena centre; configs/arena_comp.yaml
# builds the walls. Items: position and long-axis yaw (deg from +x, CCW) of the photo. Boxes: the photo centres are
# biased outward by their raised rims, so they stand against their wall at the photo's along-wall position, long side
# along the wall. The cutter is not in the photo: parked outside.
COMP_ITEMS = {
    "marker_red": ((-0.436, -0.015), -41.0),
    "phillips_screwdriver": ((-0.368, 0.180), -56.0),
    "m5x40_screw_a": ((-0.201, 0.171), -80.0),
    "slotted_screwdriver": ((0.168, 0.217), -113.0),
    "marker_blue": ((0.378, 0.034), 34.0),
}
# The user (2026-12-08, via lerobot-c1): boxes fixed, item places change between rounds, 5 items (one screw, the
# photo's second screw dropped), no cutter. `--layout random`: the items on the north-half arc of the photo (0.26-0.44 m
# from the centre), any order, any yaw, 0.12 m apart.
ARC = {"r": (0.26, 0.44), "bearing_from_north": (-95.0, 95.0), "min_gap": 0.12}
COMP_BOXES = {"mesh_pen_cup": ("north", 0.0), "blue_box": ("west", -0.23), "green_box": ("east", -0.23)}
ARENA_HALF = (0.54, 0.36)  # inner half size x, y (arena_comp.yaml)
COMP_ROBOT = (0.014, -0.241)  # base centre in the photo (raised part: rough), facing north


def comp_layout(sim: Any, rng: np.random.Generator, jitter_m: float = 0.0, random_items: bool = False
                ) -> dict[str, tuple[float, float, float]]:
    """Boxes against their walls; items at the photo spots (moved up to jitter_m, seeded) or, random_items, anywhere
    on the arc with any yaw (seeded)."""
    import arena  # noqa: PLC0415  (paraflex_sim, on sys.path once the backend imported the sim)

    fp = arena.footprints(sim)
    lay: dict[str, tuple[float, float, float]] = {}
    for oid, (wall, along) in COMP_BOXES.items():
        lo, hi = fp[oid]
        long_x = (hi[0] - lo[0]) >= (hi[1] - lo[1])
        if wall == "north":  # long side along the wall (x); the wall touches the far side
            yaw = 0.0 if long_x else 90.0
            far = hi[1] if long_x else -lo[0]
            lay[oid] = (along, ARENA_HALF[1] - 0.003 - far, yaw)
        else:
            sign = -1.0 if wall == "west" else 1.0
            yaw = 90.0 if long_x else 0.0  # long side along the wall (y)
            half_across = (hi[1] - lo[1]) / 2 if long_x else (hi[0] - lo[0]) / 2
            lay[oid] = (sign * (ARENA_HALF[0] - 0.003 - half_across), along, yaw)
    spots = {o: xy for o, (xy, _) in COMP_ITEMS.items()}
    if random_items:  # rejection sampling on the arc
        for _ in range(1000):
            pts = []
            for _ in ITEMS:
                r, b = rng.uniform(*ARC["r"]), math.radians(rng.uniform(*ARC["bearing_from_north"]))
                pts.append((r * math.sin(b), r * math.cos(b)))
            if all(math.dist(p, q) >= ARC["min_gap"] for i, p in enumerate(pts) for q in pts[:i]):
                spots = dict(zip(ITEMS, pts, strict=True))
                break
    for oid, (_, axis) in COMP_ITEMS.items():
        lo, hi = fp[oid]
        long_x = (hi[0] - lo[0]) >= (hi[1] - lo[1])
        yaw = float(rng.uniform(-180, 180)) if random_items else (axis if long_x else axis - 90.0)
        x, y = spots[oid]
        if jitter_m > 0:
            r, b = jitter_m * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
            x, y = x + r * math.cos(b), y + r * math.sin(b)
        lay[oid] = (x, y, yaw)
    spare = [o for o in sim.cfg.get("objects", {}) if o not in lay and o in sim._object_ids()]  # noqa: SLF001
    for i, oid in enumerate(spare):
        lay[oid] = (-0.8 + 0.2 * i, -1.6, 0.0)  # outside the arena
    return lay


class ArenaBackend(ParaflexBackend):
    """ParaflexBackend with the arena layout, the held-item jaw stop and on-demand segmentation boxes."""

    def __init__(self, cfg: Any, root: Path, jitter_m: float, hold_grip: float, hide_arm_front: bool = True,
                 start: tuple[float, float] = COMP_ROBOT, random_items: bool = False) -> None:
        super().__init__(cfg, root, [])
        self.jitter_m, self.hold_grip, self.start, self.random_items = jitter_m, hold_grip, start, random_items
        self.hide_arm_front, self._arm_hidden = hide_arm_front, False
        self._wall0: float | None = None
        self._seg_req, self._seg_done = threading.Event(), threading.Event()
        self._seg_out: list[list[dict[str, Any]]] = []
        self._lut: np.ndarray | None = None
        self._lut_oids: list[str] = []

    def _reset_world(self) -> None:
        sim, cfg = self.sim, self.cfg
        self.layout = comp_layout(sim, np.random.default_rng(cfg.seed), self.jitter_m, self.random_items)
        self._release_attached()
        sim.reset(seed=cfg.seed, layout=self.layout, robot_pose=(*self.start, cfg.start_yaw_deg))
        bx, by, _ = sim.base_pose
        self.start_xy = (bx, by)
        self.sim_t = 0.0
        self._odom = Pose2(0.0, 0.0, 0.0)
        with self._mu:
            self._base_cmd, self._base_expiry, self._arm_cmd = (0.0, 0.0, 0.0), 0.0, {}
        t = time.monotonic()
        for c in ("front", "wrist"):  # the segmentation renderers' GL contexts take seconds to make: now, not mid-look
            self._seg_boxes(c)
        print(f"segmentation renderers ready in {time.monotonic() - t:.1f} s")
        if self.hide_arm_front and not self._arm_hidden:
            self._hide_arm_in_front()
        self._step_once(render=True, advance=False)

    def _hide_arm_in_front(self) -> None:
        """The front camera renders (image and segmentation) without the arm. The sim's gripper fills the middle of
        the front view down to its bottom edge (the known ~1.5x size error of the port); the real front frames of
        lekiwi-comp show it in the upper half only, the floor below v 0.6 free. Arm geoms move to group 4 and the fin
        skins to skin group 4, shown by every other camera."""
        import functools  # noqa: PLC0415

        import mujoco  # noqa: PLC0415

        sim, m = self.sim, self.sim.model
        arm = {m.body("shoulder").id}
        for b in range(m.nbody):
            if m.body_parentid[b] in arm:
                arm.add(b)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in arm and m.geom_group[g] <= 2:
                m.geom_group[g] = 4
        m.skin_group[:] = 4
        shown, front = mujoco.MjvOption(), mujoco.MjvOption()
        shown.geomgroup[4] = 1
        shown.skingroup[4] = 1
        front.geomgroup[4] = 0
        front.skingroup[4] = 0
        for cam, r in [*sim.renderers.items(), *sim._seg_renderers.items()]:  # noqa: SLF001
            r.update_scene = functools.partial(r.update_scene, scene_option=front if cam == "front" else shown)
        self._arm_hidden = True

    async def send_action(self, action: Any, owner: Any, ttl_s: float | None = None) -> None:
        if self.held is not None and GRIPPER_KEY in action:  # the jaw stops on the item
            action = {**action, GRIPPER_KEY: max(float(action[GRIPPER_KEY]), self.hold_grip)}
        await super().send_action(action, owner, ttl_s)

    # ------------------------------------------------------------ segmentation "YOLO"
    def _step_once(self, render: bool, advance: bool = True) -> None:
        super()._step_once(render, advance)
        # Real-time pacing here, not ParaflexBackend's (paraflex.realtime false): its Event.wait parked the worker for
        # good several times on this machine (2026-12-08, cause not found). Without any pacing the worker runs a burst
        # of physics steps between the slow renders and each base command acts several times longer than a control
        # tick: drive_straight overshot and timed out. The sim never runs ahead of the wall clock; behind it (a render
        # takes ~0.15 s per camera here) it catches up without waiting.
        if advance:
            now = time.monotonic()
            if self._wall0 is None or self.sim_t <= 1.0 / self.cfg.fps:
                self._wall0 = now - self.sim_t
            ahead = self._wall0 + self.sim_t - now
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.5:  # far behind: do not burst to catch up, let sim time fall behind instead
                self._wall0 = now - self.sim_t - 0.5
        if self._seg_req.is_set():
            self._seg_req.clear()
            try:
                self._seg_out = [self._seg_boxes(c) for c in ("front", "wrist")]
            except Exception as e:  # noqa: BLE001  reported to the caller
                self._seg_out = e  # type: ignore[assignment]
            self._seg_done.set()

    def _seg_boxes(self, cam: str) -> list[dict[str, Any]]:
        import mujoco  # noqa: PLC0415

        sim, m = self.sim, self.sim.model
        if self._lut is None:
            self._lut_oids = list(LABEL)
            lut = np.full(m.ngeom + 1, -1, np.int32)
            for g in range(m.ngeom):
                root = sim._root_name(int(m.geom_bodyid[g]))  # noqa: SLF001
                if root in LABEL:
                    lut[g] = self._lut_oids.index(root)
            self._lut = lut
        seg = sim.segment(cam)
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        obj = self._lut[geom]
        h, w = obj.shape
        out = []
        for i in np.unique(obj):
            if i < 0:
                continue
            vs, us = np.nonzero(obj == i)
            if len(vs) < 25:
                continue
            out.append({"label": LABEL[self._lut_oids[i]], "score": 0.9,
                        "box": (us.min() / w, vs.min() / h, (us.max() + 1) / w, (vs.max() + 1) / h)})
        return out

    def seg_detect(self, timeout: float = 60.0) -> list[list[dict[str, Any]]]:
        self._seg_done.clear()
        self._seg_req.set()
        if not self._seg_done.wait(timeout):
            raise RuntimeError(f"segmentation render timed out (simulator running: {self.is_open})")
        if isinstance(self._seg_out, Exception):
            raise RuntimeError("segmentation render failed") from self._seg_out
        return self._seg_out


class FrameDump:
    """overview | front | wrist side by side as numbered JPEGs (5 fps, wall clock) and an mp4 from them with ffmpeg:
    the frames can be turned into a video at any time, also while the run goes on or after a crash (an OpenCV mp4
    has no index until it is closed)."""

    def __init__(self, backend: ArenaBackend, out: Path, fps: float = 5.0) -> None:
        self.b, self.dir, self.period = backend, out / "frames", 1.0 / fps
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.task: asyncio.Task | None = None

    async def run(self) -> None:
        import cv2  # noqa: PLC0415

        while True:
            tiles = []
            for cam in ("overview", "front", "wrist"):
                fr = self.b.latest_frame(cam)
                tiles.append(np.zeros((480, 640, 3), np.uint8) if fr is None else cv2.resize(np.asarray(fr[0]), (640, 480)))
            img = np.hstack(tiles)[..., ::-1].copy()
            cv2.putText(img, f"sim t {self.b.sim_t:6.1f} s", (10, 470), 0, 0.7, (0, 255, 255), 2)
            await asyncio.to_thread(cv2.imwrite, str(self.dir / f"{self.n:06d}.jpg"), img)
            self.n += 1
            await asyncio.sleep(self.period)

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
        make_video(self.dir.parent)


def make_video(out: Path, fps: float = 10.0) -> Path:
    """<out>/frames/*.jpg -> <out>/video.mp4 (H.264; played at 2x the capture rate)."""
    import subprocess  # noqa: PLC0415

    dst = out / "video.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(out / "frames" / "%06d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=1920:-2", str(dst)], check=False)
    return dst


class OracleDetector:
    """detect_many([front, wrist]) from the sim's segmentation at the current state (the base stands still)."""

    def __init__(self, backend: ArenaBackend) -> None:
        self.b = backend

    def detect_many(self, images: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        return self.b.seg_detect()


class ServoMockProvider:
    """SkillSettings.vla for the servo mission: the paraflex MockVla, aimed at the nearest item of the asked category
    in front of the robot (pick) or at the box of the category (place)."""

    def __init__(self, backend: ArenaBackend, cfg: ServoConfig, script: Any) -> None:
        self.b, self.cfg, self.script = backend, cfg, script
        self.cat_items = {c: [o for o in ITEMS if cfg.items.get(LABEL[o]) == c] for c in cfg.goals}
        self.cat_box = {c: BOX_OID[lab] for lab, c in cfg.containers.items()}
        self.picks: list[dict[str, Any]] = []

    # the MockVla's world: ids are passed through
    def object_of(self, oid: str) -> str | None:
        return oid

    def container_of(self, key: str) -> str | None:
        return self.cat_box.get(key, key if key in BOX_OID.values() else None)

    def _target(self, cat: str) -> str | None:
        x, y, fwd = self.b.robot_pose()
        aim = np.array([x + 0.27 * math.cos(fwd), y + 0.27 * math.sin(fwd)])
        free = [o for o in ITEMS if o != self.b.held and not self.in_box(o)]
        own = [o for o in free if o in self.cat_items[cat]] or free
        return min(own, key=lambda o: float(np.linalg.norm(self.b.object_xyz(o)[:2] - aim)), default=None)

    def in_box(self, oid: str) -> str | None:
        p = self.b.object_xyz(oid)
        for c in BOX_OID.values():
            if math.dist(p[:2], self.b.object_xyz(c)[:2]) < 0.12 and p[2] > 0.015:
                return c
        return None

    def make(self, kind: str, instruction: str, params: dict[str, Any]) -> MockVla:
        if kind == "pick":
            oid = self._target(str(params.get("category")))
            x, y, fwd = self.b.robot_pose()
            if oid is not None:
                p = self.b.object_xyz(oid)
                d = p[:2] - np.array([x, y])
                self.picks.append({"oid": oid, "forward_m": round(float(d @ [math.cos(fwd), math.sin(fwd)]), 3),
                                   "left_m": round(float(d @ [-math.sin(fwd), math.cos(fwd)]), 3)})
            p2 = {"item_id": oid}
        else:
            p2 = {"station": self.container_of(str(params.get("station")))}
        return MockVla(self, kind, p2, self.script.poses["home"], self.script.mock_vla)

    def release(self, station: str) -> dict[str, Any]:
        return self.b.release(self.container_of(station), self.b.cfg.place_radius_m)


def score(provider: ServoMockProvider, cfg: ServoConfig) -> dict[str, Any]:
    out = {}
    for o in ITEMS:
        box = provider.in_box(o)
        want = provider.cat_box[cfg.items[LABEL[o]]]
        out[o] = "held" if provider.b.held == o else ("correct" if box == want else (f"wrong box {box}" if box else "floor"))
    return {"items": out, "correct": sum(v == "correct" for v in out.values()), "total": len(ITEMS)}


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--servo", default=str(ROOT / "configs" / "servo.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sim_servo" / time.strftime("%Y%m%d_%H%M%S")))
    ap.add_argument("--detector", choices=["oracle", "yolo"], default="oracle")
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--start-yaw", type=float, default=0.0, help="deg counter-clockwise from north")
    ap.add_argument("--scene", default="arena_comp.yaml", help="paraflex_sim config")
    ap.add_argument("--layout", choices=["photo", "random"], default="photo",
                    help="items at the spots of the user's photo, or anywhere on the arc (seeded)")
    ap.add_argument("--jitter", type=float, default=0.0, help="move each item up to this far (m, seeded; "
                    "0 = the photo layout; the real episodes vary ~0.10)")
    ap.add_argument("--keep-in", type=float, default=0.5, help="odometry fence radius (m) around the start spot; "
                    "servo.yaml's 1.0 is far larger than this arena")
    ap.add_argument("--front-arm", action="store_true", help="keep the arm in the front camera (default: hidden, "
                                                               "see ArenaBackend._hide_arm_in_front)")
    ap.add_argument("--video-only", metavar="OUT", help="make OUT/video.mp4 from OUT/frames and exit")
    ap.add_argument("--snap-only", action="store_true", help="save the start frames and the layout, no mission")
    return ap.parse_args()


async def main(a: argparse.Namespace) -> int:
    if a.video_only:
        print(make_video(Path(a.video_only)))
        return 0
    cfg = load_servo_config(a.servo).model_copy(update={"keep_in_radius_m": a.keep_in})
    over = overrides(cfg, argparse.Namespace(policy=None, subfolder=None))
    over["script"]["policy"] = "mock"
    # render_hz 3: a camera render takes ~0.15 s here (shared GPU), 3 cameras at 10 Hz fell behind real time.
    # realtime False: ArenaBackend._step_once paces the sim itself
    over["paraflex"] = {"scene": a.scene, "seed": a.seed, "start_yaw_deg": a.start_yaw, "realtime": False, "render_hz": 3.0,
                        "stale_after_s": 3.0,  # a render step takes up to ~0.7 s here
                        "cameras": ["front", "wrist", "overview"]}
    app = load_config(a.config, overrides=over, use_local=False)
    backend = ArenaBackend(app.paraflex, app.root, a.jitter, app.script.mock_vla.holding_gripper,
                           hide_arm_front=not a.front_arm, random_items=a.layout == "random")
    rt = Runtime(app, paraflex_backend=backend)
    out = Path(a.out)
    log = RunLog(out)
    videos: list[Any] = []
    try:
        await rt.select_environment("paraflex")

        def watchdog() -> None:  # a stalled simulator: dump every thread once (diagnosis)
            import faulthandler  # noqa: PLC0415

            dumps = 0
            while backend.is_open and dumps < 3:
                time.sleep(0.5)
                if (backend.age_s or 0.0) > 2.5:
                    print(f"simulator stalled: age {backend.age_s:.2f} s, sim t {backend.sim_t:.2f}, obs_t "
                          f"{backend._obs_t}, now {time.monotonic():.2f}; thread dump", flush=True)  # noqa: SLF001
                    faulthandler.dump_traceback(all_threads=True)
                    dumps += 1
                    time.sleep(1.0)

        threading.Thread(target=watchdog, daemon=True).start()
        await asyncio.sleep(3.0)  # the first renders make their GL contexts (~1 s with no observation)
        port = rt._live_port(lambda: "servo-sim")  # noqa: SLF001
        # motion timeouts in SIM time: renders share the GPU here and the sim ran at ~0.2x real time (2026-12-08),
        # which timed drive_straight out on the wall clock (the VLA skill already reads sim_time_s)
        port.clock = lambda: backend.sim_t
        await port.refresh()
        (out / "layout.json").write_text(json.dumps({k: [round(v, 3) for v in p] for k, p in backend.layout.items()},
                                                    indent=1))
        # the arm to the start pose first, then the start frames
        provider = ServoMockProvider(backend, cfg, app.script)
        settings = SkillSettings(app.mock, categories=rt.categories, slots=None, script=app.script, vla=provider)
        if a.detector == "oracle":
            detector: Any = OracleDetector(backend)
        else:
            from lekiwi_control.servo.detector import make_detector  # noqa: PLC0415

            detector = make_detector(cfg)
        eyes = Eyes(port, detector, cfg, log)
        mission = ServoMission(port, eyes, settings, cfg, clock=lambda: backend.sim_t, time_limit_s=a.time_limit)
        if a.snap_only:
            mission.t0 = 0.0
            await mission._pose()  # noqa: SLF001
            look = await eyes.look("start")
            eyes.snap(look, "start", f"start: {len(look.dets)} detections")
            import cv2  # noqa: PLC0415

            for cam in ("front", "wrist", "overview"):
                fr = backend.latest_frame(cam)
                if fr is not None:
                    cv2.imwrite(str(out / f"start_{cam}.jpg"), fr[0][..., ::-1])
            print(json.dumps([(d.cam, d.label, [round(v, 2) for v in d.box]) for d in look.dets]))
            return 0
        dump = FrameDump(backend, out)
        dump.start()
        videos.append(dump)
        t = time.time()
        res = await mission.run()
        res["wall_s"] = round(time.time() - t, 1)
        res["score"] = score(provider, cfg)
        res["picks"] = provider.picks
        (out / "result.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return 0
    finally:
        for v in videos:
            v.close()
        await rt.shutdown()


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(main(parse())))
