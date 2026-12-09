"""Real LeKiwi, visual servoing: find an item, grab it (SmolVLA), bring it to its box, place it, until the field is empty.

No seat table and no simulation: YOLO (configs/servo.yaml) on the front and wrist cameras, look-then-move steps on
odometry, pixel goals from the first frames of the Maxwell-HSU/lekiwi-comp demos. Start the robot at the arena
centre. Every look is saved annotated (detections, target, goal) in logs/servo/<stamp>/ with events.jsonl.

  # 1. read-only check (no motion): link rate, arm pose, frame colours, what YOLO sees, floor estimates
  python scripts/run_servo.py --check
  # 2. the mission, step by step (Enter before every phase), both cameras recorded
  python scripts/run_servo.py --arm --step --policy <smolvla checkpoint> --video
  python scripts/run_servo.py --arm --policy <checkpoint> --gui   # + live tuning panel
  python scripts/run_servo.py --arm --policy <checkpoint> --judge haiku   # Claude checks every grab
  # add --display_data=true: live cameras in Rerun with YOLO boxes (green: would grab, grey: ignored, blue: boxes)
  # detections on the recording afterwards:
  python scripts/overlay_servo.py logs/servo/<stamp>/video

Needs configs/local.yaml: real.remote_ip and real.motion {enabled, gripper_enabled, gripper_range, arm_enabled};
`pip install ultralytics`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
from lekiwi_control.servo.servo import Eyes, Look, RunLog  # noqa: E402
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
    ap.add_argument("--carry-pan", type=float, metavar="DEG",
                    help="carrying to the box: turn shoulder_pan this far from home so the held item stays out of the "
                         "front camera (servo.yaml carry_pan_deg, default 30; negative = the other side; 0 = off)")
    ap.add_argument("--video", action="store_true", help="record front and wrist mp4s into the run directory")
    ap.add_argument("--allow-placeholder-goals", action="store_true")
    ap.add_argument("--judge", choices=["local", "haiku", "sonnet"], default="local",
                    help="who checks the grab: local (gripper + OWL) or Claude (needs ANTHROPIC_API_KEY); with Claude "
                         "the OWL push watch during the VLA is off (frees the GPU; turn it back on in --gui)")
    ap.add_argument("--judge-usd", type=float, default=5.0, help="Claude spend cap for this run (USD, estimate)")
    ap.add_argument("--gui", action="store_true",
                    help="live tuning panel: VLA inference (refill, RTC horizon, denoise steps), control rate, push watch")
    ap.add_argument("--dashboard", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="live web dashboard at http://localhost:PORT (default 8765): cameras, detections, map, "
                         "stats, Claude's verdicts, events")
    ap.add_argument("--display_data", type=lambda v: v.lower() in ("1", "true", "yes"), default=False,
                    help="true: live front / wrist in Rerun with the detector's boxes")
    return ap.parse_args()


PAN = "arm_shoulder_pan.pos"


def overrides(cfg: ServoConfig, a: argparse.Namespace) -> dict[str, Any]:
    smol: dict[str, Any] = {}
    if a.policy:
        smol["path"] = a.policy
        smol["subfolder"] = a.subfolder
    return {
        "environment": "dummy",
        "script": {
            "policy": "smolvla", "smolvla": smol,
            # the VLA stop rule and arm_pose use the demo start pose; carry = the same, arm turned to the side
            "poses": {"home": dict(cfg.pose), "carry": {**cfg.pose, PAN: cfg.pose.get(PAN, 0.0) + cfg.carry_pan_deg}},
            # lekiwi-comp: grabs 7.0 s median, 12.6 s max; places 5.6 / 9.0 s
            "vla": {"attempt_timeout_s": 15.0, "gripper_empty_max": min(g.holding_min for g in cfg.goals.values())},
        },
        # the VLA sends one queued action per tick, as lerobot-rollout at --fps 30
        "circle": {"keep_in_radius_m": cfg.keep_in_radius_m, "control_hz": 30},
    }


async def stream(backend: Any, frames_bgr: bool) -> None:
    """Rerun: the newest front / wrist frames at 10 fps (RunLog.show draws the boxes over them)."""
    import rerun as rr  # noqa: PLC0415

    while True:
        for cam in ("front", "wrist"):
            fr = backend.latest_frame(cam)
            if fr is not None:
                img = np.asarray(fr[0])
                rr.log(cam, rr.Image(img[..., ::-1] if frames_bgr else img).compress())
        await asyncio.sleep(0.1)


class Recorder:
    """front / wrist mp4 at 10 fps from the backend's newest frames (client frames are RGB: converted to BGR), and
    `<stem>_poses.jsonl`: per front video frame its receive time and the newest odometry (scripts/measure_lag.py)."""

    def __init__(self, backend: Any, stem: Path, frames_bgr: bool, port: Any = None) -> None:
        self.b, self.stem, self.bgr, self.port = backend, stem, frames_bgr, port
        self.w: dict[str, Any] = {}
        self.poses: Any = None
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
                if cam == "front" and self.port is not None:
                    if self.poses is None:
                        self.poses = open(f"{self.stem}_poses.jsonl", "w")  # noqa: SIM115  closed in close()
                    p = self.port.latest()
                    self.poses.write(json.dumps({"frame_t": fr[1], "odom_t": p.t, "x": p.odom.x, "y": p.odom.y,
                                                 "yaw": p.odom.yaw}) + "\n")
            await asyncio.sleep(0.1)

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
        for w in self.w.values():
            w.release()
        if self.poses is not None:
            self.poses.close()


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
        print(f"  {cfg.detector} sees nothing")
    seen = Look(None, dets, imgs)
    log.show(dets, seen.items("front", cfg) + seen.items("wrist", cfg))
    log.snap("startup", annotate(imgs, dets, "startup check: colours must look right (blue box blue, red marker red)",
                                 cfg))
    arm = {k: float(obs[k]) for k in cfg.pose if k in obs}
    off = {k.split("_", 1)[1].replace(".pos", ""): round(arm[k] - v, 1) for k, v in cfg.pose.items() if k in arm}
    print(f"arm minus start pose (deg): {off}")
    print(f"saved: {log.dir}/startup_front.jpg, startup_wrist.jpg and the annotated pair")


def open_tuner(smol: Any, provider: Any, get_port: Any) -> None:
    """Live panel with lerobot's own inference settings only (lerobot-rollout --inference.type=rtc): the RTC ones
    apply from the next VLA run (a changed one rebuilds the engine), the denoising steps from the next chunk."""
    from lekiwi_control.servo.tuner import Param, start_tuner  # noqa: PLC0415

    pc = provider._loaded[0].config  # noqa: SLF001
    steps = "num_inference_steps" if hasattr(pc, "num_inference_steps") else "num_steps"  # pi0.5 | SmolVLA

    def status() -> str:
        run = provider.current
        if run is None:
            return "VLA not run yet"
        lat = run.latencies
        return (f"inference {np.median(lat) * 1000 if lat else 0:.0f} ms (median, {len(lat)} chunks)   "
                f"starved ticks this run: {run.starved}")

    def fps(v: float) -> None:
        smol.fps = float(v)
        get_port().dt = 1.0 / v  # one queued action per control tick

    start_tuner([
        Param("rtc.execution_horizon", 1, 50, 1, lambda: smol.rtc_horizon,
              lambda v: setattr(smol, "rtc_horizon", int(v)), "--inference.rtc.execution_horizon (next run)"),
        Param("rtc.max_guidance_weight", 1, 50, 1, lambda: smol.max_guidance_weight,
              lambda v: setattr(smol, "max_guidance_weight", float(v)), "--inference.rtc.max_guidance_weight (next run)"),
        Param("queue_threshold", 0, 50, 1, lambda: smol.queue_threshold,
              lambda v: setattr(smol, "queue_threshold", int(v)), "--inference.queue_threshold (next run)"),
        Param("fps", 5, 30, 1, lambda: smol.fps, fps, "--fps: actions per second, one per control tick"),
        Param(steps, 1, 20, 1, lambda: getattr(pc, steps), lambda v: setattr(pc, steps, int(v)),
              "the policy's denoising steps (next chunk)"),
    ], status)


async def connect(rt: Runtime) -> Any:
    """Connect to the real LeKiwi (read-only); the observed backend, or None."""
    reason = rt.environment_reason("real")
    if reason:
        print(f"real robot unavailable: {reason}")
        return None
    await rt.select_environment("real")
    await rt.robot_connect()
    for _ in range(50):
        if rt.robot_state()["connected"]:
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(2.2)  # one observation-rate window
    st = rt.robot_state()
    print(f"link: {st.get('fps')} Hz observations, newest {st.get('age_s')} s old")
    return rt.observed_backend("real")


async def arm_robot(rt: Runtime, backend: Any, yes: bool) -> tuple[Any, Any] | None:
    """Load the VLA, ask for ARM, arm: (provider, live port), or None."""
    reason = backend.arm_reason()
    if reason:
        print(f"cannot arm: {reason}")
        return None
    provider = rt._vla_provider()  # noqa: SLF001
    print("loading the VLA ...")
    await asyncio.to_thread(provider.ensure_loaded)
    if hasattr(provider, "prepare"):  # build the RTC engine now (~2.5 s), not at the first grab
        await asyncio.to_thread(provider.prepare)
    if not yes:
        ans = await asyncio.to_thread(input, "The robot will MOVE. Clear the area, hand on the stop. Type ARM: ")
        if ans.strip() != "ARM":
            print("not armed")
            return None
    rt.robot_arm()
    port = rt._live_port(lambda: "servo-mission")  # noqa: SLF001
    if port is None:
        print("no live port (not armed?)")
        return None
    await port.refresh()
    return provider, port


async def main(a: argparse.Namespace) -> int:
    cfg = load_servo_config(a.servo)
    if a.carry_pan is not None:
        cfg.carry_pan_deg = a.carry_pan
    rt = Runtime(load_config(a.config, overrides=overrides(cfg, a)))
    log = RunLog(ROOT / cfg.log_dir / time.strftime("%Y%m%d_%H%M%S"))
    rec: Recorder | None = None
    live: asyncio.Task | None = None
    try:
        backend = await connect(rt)
        if backend is None:
            return 2
        if a.display_data:
            from lerobot.utils.rerun_visualization import init_rerun  # noqa: PLC0415

            init_rerun("lekiwi_servo")
            log.rerun = True
            live = asyncio.get_running_loop().create_task(stream(backend, cfg.yolo.frames_bgr))
        print(f"loading {cfg.detector} ...")
        from lekiwi_control.servo.detector import make_detector  # noqa: PLC0415

        detector = await asyncio.to_thread(make_detector, cfg)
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
        armed = await arm_robot(rt, backend, a.yes)
        if armed is None:
            return 2
        provider, port = armed
        if a.video:
            rec = Recorder(backend, (log.dir or Path(".")) / "video", cfg.yolo.frames_bgr, port)
            rec.start()
        settings = SkillSettings(rt.config.mock, categories=rt.categories, slots=None, script=rt.config.script,
                                 vla=rt._vla_provider)  # noqa: SLF001

        async def confirm(what: str) -> None:
            await asyncio.to_thread(input, f"  next: {what} - Enter to go, Ctrl+C to stop ")

        judge = None
        if a.judge != "local":
            from lekiwi_control.servo.judge import ClaudeJudge  # noqa: PLC0415

            judge = ClaudeJudge(a.judge, a.judge_usd, lambda m: log.event("judge_log", msg=m))
            cfg.push_watch_s = 0.0  # the judge looks after the VLA instead
        cur = {"port": port}
        if a.gui:
            open_tuner(rt.config.script.smolvla, provider, lambda: cur["port"])
        dash = None
        out: dict[str, Any] = {}
        for rnd in range(1, 10_000):
            # every round: fresh map, stats and odometry origin; the VLA checkpoint, its engine (context reset at every
            # VLA run), the detector, dashboard and recording stay loaded
            mission = ServoMission(port, Eyes(port, detector, cfg, log), settings, cfg,
                                   confirm=confirm if a.step else None, time_limit_s=a.time_limit, judge=judge)
            if a.dashboard is not None:
                if dash is None:
                    from lekiwi_control.servo.dashboard import Dashboard  # noqa: PLC0415

                    dash = Dashboard(mission, provider, cfg.yolo.frames_bgr)
                    print(f"dashboard: http://localhost:{dash.start(a.dashboard)}")
                else:
                    dash.m = mission
            log.event("round", n=rnd)
            out = await mission.run()
            print(f"round {rnd} end: {out}" + (f", Claude judge ~${judge.spent:.3f}" if judge else ""))
            await rt.robot_disarm("round end")
            if a.yes:
                break
            ans = await asyncio.to_thread(
                input, f"Round {rnd} done, robot disarmed (model stays loaded). Reset the field, put the robot at the "
                       "arena centre, then type ARM for the next round (anything else quits): ")
            if ans.strip() != "ARM":
                break
            reason = backend.arm_reason()
            if reason:
                print(f"cannot arm: {reason} (restart the host on the Pi?)")
                break
            rt.robot_arm()  # odometry origin = where the robot stands now
            port = rt._live_port(lambda: "servo-mission")  # noqa: SLF001
            if port is None:
                print("no live port (not armed?)")
                break
            port.dt = 1.0 / rt.config.script.smolvla.fps
            await port.refresh()
            cur["port"] = port
            if rec is not None:
                rec.port = port
        return 0 if out.get("end") in ("field_empty", "time_limit") else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        if live is not None:
            live.cancel()
        if rec is not None:
            rec.close()
        await rt.shutdown()  # stops the base, disarms, disconnects
        print(f"run directory: {log.dir}")


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse())))
    except KeyboardInterrupt:
        sys.exit(130)
