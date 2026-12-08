"""Tune VLA inference on the real LeKiwi: the arm only, the base never moves (every command sends base 0).

Put an item in front of the gripper (as at a grab start), press Enter: the VLA runs the same way the servo mission
runs it (VlaSkill on lerobot's own RTC engine, as lerobot-rollout --inference.type=rtc); then the arm goes back to the
start pose and the run's numbers are printed and appended to logs/tune_vla/<stamp>.jsonl together with the settings
it ran with, every tick in <stamp>_run<N>.npz. Change lerobot's own settings in the panel (rtc.execution_horizon,
rtc.max_guidance_weight, queue_threshold, fps, denoising steps) between runs and compare.

  python scripts/tune_vla.py --policy <pretrained_model dir> [--task screws|tools|markers] [--place]

Numbers per run: inference latency, starved ticks (the queue ran empty: nothing sent; the first chunk included),
the real control rate, and the per-tick target change (jump) and its change (jerk), in degrees.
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
sys.path.insert(0, str(ROOT / "scripts"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.errors import Conflict  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402
from lekiwi_control.navigation.motion import NavError  # noqa: E402
from lekiwi_control.servo.config import load_servo_config  # noqa: E402
from lekiwi_control.skills import SkillContext, SkillError, SkillSettings  # noqa: E402
from lekiwi_control.skills.arm import ArmPoseSkill  # noqa: E402
from lekiwi_control.skills.vla import VlaSkill  # noqa: E402
from run_servo import arm_robot, connect, open_tuner, overrides, stream  # noqa: E402


def vla_stats(ticks: list[tuple[float, dict[str, float], bool, int]], latencies: list[float], starved: int,
              ages: list[float] | None = None) -> dict[str, Any]:
    """ticks: (wall time, targets, a new chunk started this tick, attempt) per control tick of one VLA run;
    ages: observation age (s) per tick (the Pi link). Differences never span two attempts (the arm is sent home in
    between); jerk is over the arm joints only (the gripper is on its own 0-100 scale)."""
    out: dict[str, Any] = {"ticks": len(ticks), "starved_ticks": starved, "inferences_last_attempt": len(latencies)}
    if ages:
        out["obs_age_ms_max"] = round(max(ages) * 1000)
    if latencies:
        lat = np.asarray(latencies) * 1000
        out |= {"latency_ms_p50": round(float(np.median(lat))), "latency_ms_max": round(float(lat.max()))}
    if len(ticks) < 3:
        return out
    keys = sorted(ticks[0][1])
    a = np.asarray([[x[1].get(k, np.nan) for k in keys] for x in ticks])
    att = np.asarray([x[3] for x in ticks])
    t = np.asarray([x[0] for x in ticks])
    same1 = att[1:] == att[:-1]
    same2 = same1[1:] & same1[:-1]
    out["attempts"] = len(set(att.tolist()))
    dt = np.diff(t)[same1]
    out |= {"control_hz": round(float(1 / np.median(dt)), 1), "tick_gap_ms_max": round(float(dt.max() * 1000))}
    d1 = np.abs(np.diff(a, axis=0))[same1]
    out["jump_p95"] = {k.removeprefix("arm_").removesuffix(".pos"): round(float(np.nanpercentile(d1[:, i], 95)), 2)
                       for i, k in enumerate(keys)}
    arm = [i for i, k in enumerate(keys) if "gripper" not in k]
    jerk = np.nanmax(np.abs(np.diff(a[:, arm], 2, axis=0)), axis=1)  # jerk[i] is centred on tick i + 1
    sw = np.zeros(len(jerk), bool)  # next to a chunk switch (the tick before or of the switch)
    for i, x in enumerate(ticks):
        if x[2]:
            sw[max(0, i - 2):min(len(sw), i + 1)] = True
    if (sw & same2).any():
        out["jerk_switch_deg_max"] = round(float(jerk[sw & same2].max()), 2)
    if (~sw & same2).any():  # "other" only when switches are known
        out["jerk_other_deg_p95" if sw.any() else "jerk_deg_p95"] = round(float(np.percentile(jerk[~sw & same2], 95)), 2)
    return out


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--servo", default=str(ROOT / "configs" / "servo.yaml"))
    ap.add_argument("--policy", required=True, help="pretrained_model dir (or Hub id with --subfolder)")
    ap.add_argument("--subfolder", default=None)
    ap.add_argument("--task", choices=["screws", "tools", "markers"], default="markers")
    ap.add_argument("--place", action="store_true", help="run the place instruction instead of the grab")
    ap.add_argument("--yes", action="store_true", help="skip the typed ARM confirmation")
    ap.add_argument("--attempts", type=int, default=1,
                    help="VLA attempts per run (the mission uses 3: on timeout the arm is sent home and it restarts)")
    ap.add_argument("--attempt-timeout", type=float, default=40.0, help="seconds per attempt (the mission uses 15)")
    ap.add_argument("--display_data", type=lambda v: v.lower() in ("1", "true", "yes"), default=True,
                    help="Rerun (default true): cameras + per-joint target vs observed, latency, starved ticks")
    return ap.parse_args()


async def main(a: argparse.Namespace) -> int:
    cfg = load_servo_config(a.servo)
    rt = Runtime(load_config(a.config, overrides=overrides(cfg, a)))
    log_path = ROOT / "logs" / "tune_vla" / f"{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    live: asyncio.Task | None = None
    try:
        backend = await connect(rt)
        if backend is None:
            return 2
        armed = await arm_robot(rt, backend, a.yes)
        if armed is None:
            return 2
        provider, port = armed
        rr = None
        if a.display_data:
            import rerun as rr  # noqa: PLC0415

            from lerobot.utils.rerun_visualization import init_rerun  # noqa: PLC0415

            init_rerun("lekiwi_tune_vla")
            live = asyncio.get_running_loop().create_task(stream(backend, cfg.yolo.frames_bgr))
        smol = rt.config.script.smolvla
        vcfg = rt.config.script.vla
        vcfg.max_attempts, vcfg.attempt_timeout_s = a.attempts, a.attempt_timeout
        open_tuner(smol, provider, port)
        settings = SkillSettings(rt.config.mock, categories=rt.categories, slots=None, script=rt.config.script,
                                 vla=rt._vla_provider)  # noqa: SLF001

        ticks: list[tuple[float, dict[str, float], bool, int]] = []
        ages: list[float] = []
        seen: list[dict[str, float]] = []  # observed arm per tick
        attempt = [0]
        make = provider.make

        def recording_make(kind: str, instruction: str, params: dict[str, Any]) -> Any:
            run = make(kind, instruction, params)
            step = run.step
            attempt[0] += 1

            def rec(t: float, arm: dict[str, float]) -> dict[str, float]:
                out = step(t, arm)
                if not out:  # queue empty: counted in run.starved
                    return out
                ticks.append((time.monotonic(), dict(out), False, attempt[0]))
                ages.append(backend.age_s or 0.0)
                seen.append({k: float(arm[k]) for k in out if k in arm})
                if rr is not None:  # one plot per joint: target (VLA) vs observed; stutter = flat target steps
                    for k, v in out.items():
                        j = k.removeprefix("arm_").removesuffix(".pos")
                        rr.log(f"joints/{j}/target", rr.Scalars(float(v)))
                        if k in arm:
                            rr.log(f"joints/{j}/observed", rr.Scalars(float(arm[k])))
                    rr.log("vla/starved_ticks", rr.Scalars(float(run.starved)))
                    if lat := run.latencies:
                        rr.log("vla/latency_ms", rr.Scalars(lat[-1] * 1000))
                return out

            run.step = rec
            return run

        provider.make = recording_make

        def ctx(action: str) -> SkillContext:
            async def wait(msg: str) -> None:
                return None

            return SkillContext(execution_id=f"tune-{action}", action_id=action, implementation="policy",
                                injected=None, report_progress=lambda f, m: None, log=lambda m: None,
                                wait_for_operator=wait, robot=port)

        kind = "place" if a.place else "pick"
        params = {"station": a.task} if a.place else {"category": a.task}
        n = 0
        while True:
            ans = await asyncio.to_thread(input, f"\n[{n + 1}] Enter = run the {kind} VLA ({a.task}), q = quit: ")
            if ans.strip().lower() == "q":
                return 0
            if not backend.armed:  # a link gap disarmed it: re-arm once the observations are fresh again
                reason = backend.arm_reason()
                if reason:
                    print(f"  cannot re-arm: {reason}")
                    continue
                rt.robot_arm()
            n += 1
            ticks.clear()
            ages.clear()
            seen.clear()
            attempt[0] = 0
            pc = provider._loaded[0].config  # noqa: SLF001
            knobs = {"execution_horizon": smol.rtc_horizon, "max_guidance_weight": smol.max_guidance_weight,
                     "queue_threshold": smol.queue_threshold, "fps": smol.fps,
                     "denoise_steps": getattr(pc, "num_inference_steps", getattr(pc, "num_steps", None))}
            err = None
            try:
                res = await VlaSkill(kind, settings).run(ctx(kind), params)
                ended = res.get("ended")
            except SkillError as e:
                err, ended = str(e), None
            except (NavError, Conflict) as e:  # Pi link gap (observations stale): record it, keep tuning
                err, ended = f"link: {e}", None
            run = provider.current
            st = vla_stats(ticks, run.latencies if run else [], run.starved if run else 0, ages)
            rec = {"run": n, "kind": kind, "task": a.task, **knobs, "ended": ended, "error": err, **st}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if ticks:  # every tick, for a closer look afterwards
                keys = sorted(ticks[0][1])
                np.savez(log_path.with_name(f"{log_path.stem}_run{n}.npz"), keys=np.asarray(keys),
                         t=np.asarray([x[0] for x in ticks]), switched=np.asarray([x[2] for x in ticks]),
                         attempt=np.asarray([x[3] for x in ticks]), age=np.asarray(ages),
                         target=np.asarray([[x[1].get(k, np.nan) for k in keys] for x in ticks]),
                         observed=np.asarray([[o.get(k, np.nan) for k in keys] for o in seen]))
            print("  settings: " + "  ".join(f"{k}={v}" for k, v in knobs.items()))
            print("  result:   " + "  ".join(f"{k}={v}" for k, v in st.items()) + (f"\n  VLA: {err}" if err else ""))
            try:
                await ArmPoseSkill(settings).run(ctx("arm_pose"), {"pose": "home", "gripper": "pose"})
            except (SkillError, NavError, Conflict) as e:
                print(f"  arm back home failed: {e} (Enter re-arms and tries the next run)")
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        if live is not None:
            live.cancel()
        await rt.shutdown()  # stops the base, disarms, disconnects
        print(f"log: {log_path}")


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse())))
    except KeyboardInterrupt:
        sys.exit(130)
