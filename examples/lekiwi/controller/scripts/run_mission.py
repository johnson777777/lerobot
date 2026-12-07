#!/usr/bin/env python
"""Run one mission from the command line (no dashboard), printing every step.

    # simulation (the teammate's MuJoCo scene), mock VLA, video of the overview camera
    python scripts/run_mission.py --env paraflex --mission scripted_centre --video outputs/run.mp4

    # real robot: dry run (gripper open/close instead of the VLA), seats of configs/slots_test.yaml
    python scripts/run_mission.py --env real --mission dry_centre --slots configs/slots_test.yaml --arm

    # contest route (clockwise, no return to the centre, 8 min); dry_contest = same route without the VLA
    python scripts/run_mission.py --env paraflex --mission contest --slots configs/slots_contest.yaml

Real robot: needs configs/local.yaml (real.remote_ip, real.motion.enabled: true, and for the dry run
real.motion.gripper_enabled + gripper_range; for VLA runs real.motion.arm_enabled), lekiwi_host running
on the Pi, and `--arm` (asks you to type ARM). Ctrl+C stops the base and disarms.
--step: step-by-step mode, you answer Pass/Fail after every step (competition mode off).
Simulation results are not evidence of physical success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["paraflex", "real", "dummy"], default="paraflex")
    ap.add_argument("--mission", required=True, choices=["dry_centre", "dry_direct", "dry_contest", "scripted_centre", "scripted_direct", "contest"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--slots", help="seat table (default paths.slots, configs/slots.yaml)")
    ap.add_argument("--items", help="comma-separated item seats in order (default script.order / the seat table)")
    ap.add_argument("--policy", choices=["mock", "smolvla"], help="override script.policy")
    ap.add_argument("--align", nargs="*", choices=["pick", "place"], help="view alignment before the VLA (script.align); no value = the configured stages")
    ap.add_argument("--seat-noise", type=float, help="paraflex: move every object up to this far off its seat (m)")
    ap.add_argument("--step", action="store_true", help="step-by-step: answer Pass/Fail after every step")
    ap.add_argument("--video", help="write an mp4 (paraflex: overview camera, real: front camera)")
    ap.add_argument("--camera", help="camera(s) for --video, comma-separated, e.g. front,wrist: one mp4 each "
                                    "(<name>_<camera>.mp4); default overview in paraflex, front on the real robot")
    ap.add_argument("--arm", action="store_true", help="real robot: arm motion (asks for confirmation)")
    ap.add_argument("--time-limit", type=float, help="seconds; overrides the mission's time limit (e.g. to time a full run)")
    ap.add_argument("--yes", action="store_true", help="real robot: skip the typed confirmation (you are at the robot)")
    return ap.parse_args()


class Video:
    def __init__(self, path: str, backend, camera: str, fps: float = 10.0, bgr: bool = False) -> None:
        import cv2  # noqa: PLC0415

        self.cv2, self.path, self.b, self.cam, self.period = cv2, path, backend, camera, 1.0 / fps
        self.bgr = bgr  # real robot: the LeKiwi client decodes JPEGs with OpenCV, frames are already BGR
        self.w = None
        self.n = 0
        self.task: asyncio.Task | None = None

    async def run(self) -> None:
        cv2 = self.cv2
        while True:
            fr = self.b.latest_frame(self.cam)
            if fr is not None:
                img = fr[0] if self.bgr else cv2.cvtColor(fr[0], cv2.COLOR_RGB2BGR)
                if self.w is None:
                    Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                    h, w = img.shape[:2]
                    self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / self.period, (w, h))
                self.w.write(img)
                self.n += 1
            await asyncio.sleep(self.period)

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
        if self.w is not None:
            self.w.release()
            print(f"video: {self.path} ({self.n} frames)")


async def main(a: argparse.Namespace) -> int:
    over: dict = {"environment": "dummy", "controller": "script"}
    if a.slots:
        over.setdefault("paths", {})["slots"] = a.slots
    if a.items:
        over.setdefault("script", {})["order"] = [s.strip() for s in a.items.split(",") if s.strip()]
    if a.policy:
        over.setdefault("script", {})["policy"] = a.policy
    if a.align is not None:
        al = over.setdefault("script", {}).setdefault("align", {})
        al["enabled"] = True
        if a.align:
            al["stages"] = list(a.align)
    if a.seat_noise is not None:
        over.setdefault("paraflex", {})["seat_noise_m"] = a.seat_noise
    rt = Runtime(load_config(a.config, overrides=over))
    videos: list[Video] = []
    try:
        if a.env != "dummy":
            reason = rt.environment_reason(a.env)
            if reason:
                print(f"environment {a.env} unavailable: {reason}")
                return 2
            t = time.time()
            await rt.select_environment(a.env)
            if a.env == "real":
                await rt.robot_connect()
                for _ in range(50):
                    if rt.robot_state()["connected"]:
                        break
                    await asyncio.sleep(0.1)
                await asyncio.sleep(2.2)  # one observation-rate window (backends/real.py FPS_WINDOW_S)
                st = rt.robot_state()
                print(f"link: {st.get('fps')} Hz observations, newest {st.get('age_s')} s old "
                      f"(arming needs >= {rt.config.real.min_obs_rate_hz} Hz)")
                if not a.arm:
                    print("real robot connected READ-ONLY; add --arm to run a mission (it moves the robot)")
                    return 2
                reason = rt.observed_backend("real").arm_reason()
                if reason:
                    print(f"cannot arm: {reason}")
                    return 2
                if not a.yes:
                    ans = await asyncio.to_thread(input, "The robot will MOVE. Clear the area, hand on the stop. Type ARM: ")
                    if ans.strip() != "ARM":
                        print("not armed")
                        return 2
                rt.robot_arm()
            print(f"{a.env} ready in {time.time() - t:.1f} s")
        if a.video and a.env != "dummy":
            cams = [c.strip() for c in (a.camera or ("overview" if a.env == "paraflex" else "front")).split(",")]
            for cam in cams:
                p = Path(a.video)
                path = str(p.with_name(f"{p.stem}_{cam}{p.suffix or '.mp4'}")) if len(cams) > 1 else a.video
                videos.append(Video(path, rt.observed_backend(a.env), cam, bgr=a.env == "real"))
                videos[-1].start()
        if a.time_limit:
            rt.script_controller.missions[a.mission].settings["time_limit_s"] = a.time_limit
        rt.start_mission(a.mission, competition=not a.step)
        print(f"mission {a.mission} started ({'step-by-step' if a.step else 'competition mode'}); Ctrl+C stops")
        seen: dict[str, str] = {}
        while rt.script_controller.active:
            for it in rt.executor.queue_view()["items"]:
                st = it["status"]
                if seen.get(it["item_id"]) == st:
                    continue
                seen[it["item_id"]] = st
                if st == "RUNNING":
                    print(f"  > {it['action_id']} {json.dumps(it['parameters'])}  ({it.get('rationale') or ''})")
                elif st in ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED"):
                    r = it.get("result") or {}
                    v = r.get("verification") or {}
                    note = v.get("notes") or r.get("error") or ""
                    print(f"    {st} [{v.get('status') or '-'}] {note}")
                    if it["action_id"] == "align_view" and r.get("outputs"):  # the alignment's own report
                        print(f"      align: {json.dumps(r['outputs'])}")
                elif st == "AWAITING_VERIFICATION" and a.step:
                    ans = await asyncio.to_thread(input, f"    {it['action_id']} done - pass? [Y/n] ")
                    rt.executor.verify(it["execution_id"], not ans.strip().lower().startswith("n"), "CLI operator")
            await asyncio.sleep(0.1)
        m = rt.script_controller.mission
        d = m.details or {}
        print(f"mission {m.state}: " + json.dumps({k: d.get(k) for k in
              ("sorted", "skips", "given_up", "retries", "pick_attempts", "place_attempts", "elapsed_s", "end_reason")}))
        return 0 if m.state == "completed" else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        for v in videos:
            v.close()
        await rt.shutdown()  # stops the base, disarms, disconnects


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse())))
    except KeyboardInterrupt:
        sys.exit(130)
