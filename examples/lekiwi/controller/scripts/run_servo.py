"""Real LeKiwi, visual servoing: find an item, grab it (SmolVLA), bring it to its box, place it, until the field is empty.

No seat table and no simulation: YOLO (configs/servo.yaml) on the front and wrist cameras, look-then-move steps on
odometry, pixel goals from the first frames of the Maxwell-HSU/lekiwi-comp demos. Start the robot at the arena
centre. Every look is saved annotated (detections, target, goal) in logs/servo/<stamp>/ with events.jsonl.

  # 1. read-only check (no motion): link rate, arm pose, frame colours, what YOLO sees, floor estimates
  python scripts/run_servo.py --check
  # 2. the mission, step by step (Enter before every phase), both cameras recorded
  python scripts/run_servo.py --arm --step --policy <smolvla checkpoint> --video
  # detections on the recording afterwards:
  python scripts/overlay_servo.py logs/servo/<stamp>/video

Needs configs/local.yaml: real.remote_ip and real.motion {enabled, gripper_enabled, gripper_range, arm_enabled};
`pip install ultralytics`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402
from lekiwi_control.servo.config import ServoConfig, load_servo_config  # noqa: E402
from lekiwi_control.servo.mission import ServoMission  # noqa: E402
from lekiwi_control.servo.servo import Eyes, RunLog  # noqa: E402
from lekiwi_control.servo.vision import annotate, floor_item, floor_pos, in_container, typed  # noqa: E402
from lekiwi_control.skills import SkillSettings  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--servo", default=str(ROOT / "configs" / "servo.yaml"))
    ap.add_argument("--check", action="store_true", help="read-only perception check, no motion")
    ap.add_argument("--arm", action="store_true", help="run the mission (the robot moves; asks for confirmation)")
    ap.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    ap.add_argument("--step", action="store_true", help="wait for Enter before every phase")
    ap.add_argument("--policy", help="SmolVLA checkpoint trained on Maxwell-HSU/lekiwi-comp (Hub id or local "
                                     "pretrained_model dir); required with --arm")
    ap.add_argument("--subfolder", help="checkpoint subfolder inside the Hub repo")
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--video", action="store_true", help="record front and wrist mp4s into the run directory")
    ap.add_argument("--allow-placeholder-goals", action="store_true")
    return ap.parse_args()


def overrides(cfg: ServoConfig, a: argparse.Namespace) -> dict[str, Any]:
    smol: dict[str, Any] = {}
    if a.policy:
        smol["path"] = a.policy
        smol["subfolder"] = a.subfolder
    return {
        "environment": "dummy",
        "script": {
            "policy": "smolvla", "smolvla": smol,
            "poses": {"home": dict(cfg.pose)},  # the VLA stop rule and arm_pose use the demo start pose
            # lekiwi-comp: grabs 7.0 s median, 12.6 s max; places 5.6 / 9.0 s
            "vla": {"attempt_timeout_s": 15.0, "gripper_empty_max": min(g.holding_min for g in cfg.goals.values())},
        },
        "circle": {"keep_in_radius_m": cfg.keep_in_radius_m},
    }


class Recorder:
    """front / wrist mp4 at 10 fps from the backend's newest frames (client frames are RGB: converted to BGR)."""

    def __init__(self, backend: Any, stem: Path, frames_bgr: bool) -> None:
        self.b, self.stem, self.bgr = backend, stem, frames_bgr
        self.w: dict[str, Any] = {}
        self.task: asyncio.Task | None = None

    async def run(self) -> None:
        import cv2  # noqa: PLC0415

        while True:
            for cam in ("front", "wrist"):
                fr = self.b.latest_frame(cam)
                if fr is None:
                    continue
                img = np.asarray(fr[0])
                img = img if self.bgr else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if cam not in self.w:
                    h, w = img.shape[:2]
                    self.w[cam] = cv2.VideoWriter(f"{self.stem}_{cam}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10.0,
                                                  (w, h))
                self.w[cam].write(img)
            await asyncio.sleep(0.1)

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
        for w in self.w.values():
            w.release()


def startup_check(backend: Any, detector: Any, cfg: ServoConfig, log: RunLog) -> None:
    """Saves the raw frames and an annotated pair; prints detections, floor estimates and the arm pose."""
    import cv2  # noqa: PLC0415
    from lekiwi_control.navigation.align import Pinhole  # noqa: PLC0415

    obs = backend.snapshot()
    imgs = {c: np.asarray(obs[c]) for c in ("front", "wrist") if obs.get(c) is not None}
    for c, img in imgs.items():
        print(f"{c}: frame {img.shape} (expected (480, 640, 3))")
        if log.dir is not None:
            cv2.imwrite(str(log.dir / f"startup_{c}.jpg"), img if cfg.yolo.frames_bgr else img[..., ::-1])
    if len(imgs) < 2:
        print("missing a camera: front and wrist are both needed")
        return
    raw = detector.detect_many([imgs["front"], imgs["wrist"]])
    dets = typed(raw[0], "front", cfg) + typed(raw[1], "wrist", cfg)
    cams = {k: Pinhole(v) for k, v in cfg.cameras.items()}
    boxes = [d for d in dets if d.kind == "container"]
    for d in dets:
        p = floor_pos(d, cams)
        note = ""
        if d.kind == "item":
            note = "in a box" if in_container(d, boxes, cfg.container_max_area) else ("on the floor" if floor_item(d, cfg) else "not on the floor")
        where = f"floor ~ fwd {p[0]:.2f} left {p[1]:+.2f} m" if p else "no floor point"
        print(f"  {d.cam:5s} {d.label:18s} {d.score:.2f} box {tuple(round(x, 2) for x in d.box)}  {where}  {note}")
    if not dets:
        print(f"  YOLO sees nothing (conf >= {cfg.yolo.conf:.2f})")
    log.snap("startup", annotate(imgs, dets, "startup check: colours must look right (blue box blue, red marker red)",
                                 cfg))
    arm = {k: float(obs[k]) for k in cfg.pose if k in obs}
    off = {k.split("_", 1)[1].replace(".pos", ""): round(arm[k] - v, 1) for k, v in cfg.pose.items() if k in arm}
    print(f"arm minus start pose (deg): {off}")
    print(f"saved: {log.dir}/startup_front.jpg, startup_wrist.jpg and the annotated pair")


async def main(a: argparse.Namespace) -> int:
    cfg = load_servo_config(a.servo)
    rt = Runtime(load_config(a.config, overrides=overrides(cfg, a)))
    log = RunLog(ROOT / cfg.log_dir / time.strftime("%Y%m%d_%H%M%S"))
    rec: Recorder | None = None
    try:
        reason = rt.environment_reason("real")
        if reason:
            print(f"real robot unavailable: {reason}")
            return 2
        await rt.select_environment("real")
        await rt.robot_connect()
        for _ in range(50):
            if rt.robot_state()["connected"]:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(2.2)  # one observation-rate window
        st = rt.robot_state()
        print(f"link: {st.get('fps')} Hz observations, newest {st.get('age_s')} s old")
        backend = rt.observed_backend("real")
        print("loading YOLO ...")
        from lekiwi_control.servo.yolo import YoloDetector  # noqa: PLC0415

        detector = await asyncio.to_thread(YoloDetector, cfg.yolo)
        await asyncio.to_thread(startup_check, backend, detector, cfg, log)
        if a.check or not a.arm:
            if not a.check:
                print("read-only: add --arm to run the mission")
            return 0
        if not a.policy:
            print("--policy <checkpoint> is required: the default script.smolvla.path is a lekiwi-all model")
            return 2
        ph = cfg.placeholders()
        if ph and not a.allow_placeholder_goals:
            print(f"goals not measured yet: {ph} (configs/servo.yaml); refusing to move")
            return 2
        reason = backend.arm_reason()
        if reason:
            print(f"cannot arm: {reason}")
            return 2
        provider = rt._vla_provider()  # noqa: SLF001
        print("loading SmolVLA ...")
        await asyncio.to_thread(provider.ensure_loaded)
        if not a.yes:
            ans = await asyncio.to_thread(input, "The robot will MOVE. Clear the area, hand on the stop. Type ARM: ")
            if ans.strip() != "ARM":
                print("not armed")
                return 2
        rt.robot_arm()
        port = rt._live_port(lambda: "servo-mission")  # noqa: SLF001
        if port is None:
            print("no live port (not armed?)")
            return 2
        await port.refresh()
        if a.video:
            rec = Recorder(backend, (log.dir or Path(".")) / "video", cfg.yolo.frames_bgr)
            rec.start()
        settings = SkillSettings(rt.config.mock, categories=rt.categories, slots=None, script=rt.config.script,
                                 vla=rt._vla_provider)  # noqa: SLF001

        async def confirm(what: str) -> None:
            await asyncio.to_thread(input, f"  next: {what} - Enter to go, Ctrl+C to stop ")

        mission = ServoMission(port, Eyes(port, detector, cfg, log), settings, cfg,
                               confirm=confirm if a.step else None, time_limit_s=a.time_limit)
        out = await mission.run()
        print(f"mission end: {out}")
        return 0 if out["end"] in ("field_empty", "time_limit") else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        if rec is not None:
            rec.close()
        await rt.shutdown()  # stops the base, disarms, disconnects
        print(f"run directory: {log.dir}")


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse())))
    except KeyboardInterrupt:
        sys.exit(130)
