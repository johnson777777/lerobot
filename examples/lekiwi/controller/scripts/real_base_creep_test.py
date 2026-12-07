#!/usr/bin/env python3
"""SUPERVISED base creep test on the real LeKiwi (docs/PLAN.md to-do 12). MOVES THE ROBOT.

Run only with a person at the robot, hand on the power switch, robot on the FLOOR (not the
table) with free space around it, arm in a safe tucked pose, and the dashboard / teleop /
lerobot-record / lerobot-rollout NOT connected (they share the host's sockets).

    python scripts/real_base_creep_test.py --ip <pi ip> --i-am-supervising
    # calibration at mission speed, longer moves (20 cm, 60 deg):
    python scripts/real_base_creep_test.py --ip <pi ip> --i-am-supervising --speed 0.05 --seconds 4 --wz 15
    python scripts/real_base_creep_test.py --dry-run          # fake client, no network, no motion

Steps (each waits for Enter; Ctrl-C at any time sends a zero command and exits):
  0. observe 2 s: observation rate, base velocities ~0, arm positions present
  1. forward  +x --speed for --seconds   (default 0.03 m/s x 2 s = ~6 cm; measure with a tape)
  2. backward -x
  3. left     +y                         (LeRobot convention: +y = left; verify)
  4. rotate   +--wz deg/s for --seconds  (counter-clockwise seen from above; verify sign)
  5. watchdog: send one command, then nothing: the host must stop the base within ~0.5 s
After each move it prints the RAW odometry (real.odom_scale is not applied here) and asks for the tape
value (mm, or degrees for the rotation; Enter skips). At the end it prints the `real.odom_scale` to put
into configs/local.yaml (true motion / odometry, per axis).

Commands go through RealLeKiwiBackend's gated path (arm held at its observed pose, limits from
real.motion, refused on stale observations or an odometry gap while moving).
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.backends.real import RealLeKiwiBackend  # noqa: E402
from lekiwi_control.core.config import RealConfig, RealMotionConfig  # noqa: E402
from lekiwi_control.geometry2d import Pose2  # noqa: E402
from lekiwi_control.navigation.odom_calib import relative, scale_yaml, suggest_scale  # noqa: E402


def odom_of(obs: dict) -> Pose2 | None:
    o = obs.get("base_odom")
    return None if not o else Pose2(float(o["x_m"]), float(o["y_m"]), float(o["yaw_rad"]))


async def drive(b: RealLeKiwiBackend, cmd: tuple[float, float, float], seconds: float, hz: float) -> Pose2:
    """Command `cmd` for `seconds`, then zeros for 0.8 s; return the raw odometry of the move (start frame)."""
    p0 = odom_of(await b.get_observation())
    t_end = time.monotonic() + seconds
    while True:
        now = time.monotonic()
        c = cmd if now < t_end else (0.0, 0.0, 0.0)
        await b.send_action({"x.vel": c[0], "y.vel": c[1], "theta.vel": c[2]}, owner="creep-test")
        await asyncio.sleep(1.0 / hz)
        if time.monotonic() > t_end + 0.8:  # keep sending zeros until the base has settled
            break
    p1 = odom_of(await b.get_observation())
    if p0 is None or p1 is None:
        raise RuntimeError("no base_odom in the observation (x.vel / y.vel / theta.vel missing?)")
    return relative(p0, p1)


def ask_float(prompt: str, enabled: bool) -> float | None:
    if not enabled:
        return None
    while True:
        s = input(prompt).strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            print("  a number please (or Enter to skip)")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=None)
    ap.add_argument("--i-am-supervising", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="fake client from tests/ (no network, no motion)")
    ap.add_argument("--speed", type=float, default=0.03, help="m/s for the straight moves (missions drive 0.05)")
    ap.add_argument("--seconds", type=float, default=2.0, help="duration of every move")
    ap.add_argument("--wz", type=float, default=15.0, help="deg/s for the rotation")
    ap.add_argument("--no-tape", action="store_true", help="do not ask for tape values")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--yes", action="store_true", help="dry-run only: do not wait for Enter")
    args = ap.parse_args()
    factory = None
    if args.dry_run:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_lekiwi import FakeFactory  # noqa: PLC0415

        factory = FakeFactory()
        args.ip = args.ip or "192.0.2.10"
    elif not (args.ip and args.i_am_supervising):
        sys.exit("needs --ip and --i-am-supervising (or --dry-run). This script MOVES the robot.")
    motion = RealMotionConfig(enabled=True)
    if args.speed > motion.max_vx_m_s or args.wz > motion.max_wz_deg_s:
        sys.exit(f"--speed / --wz above the creep limits ({motion.max_vx_m_s} m/s, {motion.max_wz_deg_s} deg/s)")
    cfg = RealConfig(remote_ip=args.ip, motion=motion, stale_after_s=0.5)  # odom_scale 1: raw odometry
    b = RealLeKiwiBackend(cfg, factory)
    interactive = not (args.dry_run and args.yes)
    v, secs, wz = args.speed, args.seconds, args.wz
    steps = [
        ("forward +x", (v, 0.0, 0.0), "x"),
        ("backward -x", (-v, 0.0, 0.0), "x"),
        ("left +y", (0.0, v, 0.0), "y"),
        (f"rotate +{wz:g} deg/s", (0.0, 0.0, wz), "theta"),
    ]
    samples: dict[str, list[tuple[float, float]]] = {"x": [], "y": [], "theta": []}

    def wait(msg: str) -> None:
        if not interactive:
            print(f"[dry-run] {msg}")
            return
        input(f"{msg}  [Enter to run, Ctrl-C to abort] ")

    await b.connect()
    try:
        await asyncio.sleep(2.2)
        st = b.robot_state()
        print(f"observations: fps={st['fps']} age={st['age_s']} base_vel={st['base_vel']}")
        print(f"arm joints: {st['joints']}")
        reason = b.arm_reason()
        if reason:
            sys.exit(f"cannot arm: {reason}")
        if not args.dry_run:
            if input("Type MOVE to arm the base (robot on the floor, person at the switch): ").strip() != "MOVE":
                sys.exit("not armed")
        b.arm()
        print("ARMED")
        for name, cmd, axis in steps:
            wait(f"step: {name} {cmd} for {secs} s")
            o = await drive(b, cmd, secs, args.hz)
            print(f"  raw odometry: x={o.x * 1000:+.1f} mm y={o.y * 1000:+.1f} mm yaw={math.degrees(o.yaw):+.1f} deg"
                  f"  (commanded: {cmd[0] * secs * 1000:+.0f} mm, {cmd[1] * secs * 1000:+.0f} mm,"
                  f" {cmd[2] * secs:+.0f} deg)")
            if axis == "theta":
                got = ask_float("  measured rotation in deg (Enter = skip): ", interactive and not args.no_tape)
                if got is not None:
                    samples["theta"].append((got, math.degrees(o.yaw)))
            else:
                got = ask_float("  tape distance in mm (Enter = skip): ", interactive and not args.no_tape)
                if got is not None:
                    samples[axis].append((got, (o.x if axis == "x" else o.y) * 1000))
        wait(f"step: watchdog (one {v} m/s command, then silence)")
        await b.send_action({"x.vel": v, "y.vel": 0.0, "theta.vel": 0.0}, owner="creep-test")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            await asyncio.sleep(0.1)
            st = b.robot_state()
            xv = st["base_vel"]["x.vel"]
            print(f"  t={time.monotonic() - t0:4.1f}s x.vel={'-' if xv is None else f'{xv:+.4f}'}")
        print("expect x.vel back to ~0 within ~0.5 s (host watchdog). Record what you saw.")
    except KeyboardInterrupt:
        print("aborted")
    finally:
        await b.disarm("creep test end")
        await b.disconnect()
        print(f"disarmed; commands sent: {b.sent_commands}")
        if any(samples.values()):
            scale = suggest_scale(samples)
            print("\nmeasured / odometry pairs:", {k: [(round(m, 1), round(o, 1)) for m, o in p] for k, p in samples.items()})
            print("suggested odometry scale (put into configs/local.yaml; axes without a measurement stay 1.0):")
            print(scale_yaml(scale))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
