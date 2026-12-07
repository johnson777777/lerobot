#!/usr/bin/env python
"""Read-only probe of a LeKiwi running stock LeRobot 0.7 `lekiwi_host`.

Uses LeRobot's LeKiwiClient directly: connect, poll observations for N seconds,
print keys, joint values, camera shapes, observation rate and inter-arrival
latency, disconnect. It NEVER calls send_action (no commands are sent).

Do not run it at the same time as the dashboard (connected to `real`) or
`lerobot-record`/teleop clients: the host PUSHes observations round-robin to all
connected clients, so each one sees only part of the stream (docs/REAL_BACKEND.md).

    python scripts/probe_real.py --ip 192.168.x.y [--seconds 10]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", required=True, help="IP of the Raspberry Pi running lekiwi_host")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--port-cmd", type=int, default=5555)
    ap.add_argument("--port-obs", type=int, default=5556)
    ap.add_argument("--connect-timeout", type=int, default=5)
    args = ap.parse_args(argv)

    try:
        from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    except Exception as exc:  # noqa: BLE001
        print(f"cannot import LeRobot LeKiwi client: {exc!r}\n"
              "install: pip install 'lerobot[lekiwi]==0.7.0' (Python >= 3.12)", file=sys.stderr)
        return 2

    cfg = LeKiwiClientConfig(remote_ip=args.ip, port_zmq_cmd=args.port_cmd, port_zmq_observations=args.port_obs,
                             connect_timeout_s=args.connect_timeout, id="probe_readonly")
    client = LeKiwiClient(cfg)
    print(f"connecting to tcp://{args.ip}:{args.port_obs} (observations; READ-ONLY, no commands) ...")
    t0 = time.monotonic()
    try:
        client.connect()  # opens sockets, waits for one observation; sends nothing
    except Exception as exc:  # noqa: BLE001
        print(f"connect failed after {time.monotonic() - t0:.1f} s: {exc}", file=sys.stderr)
        print("is lekiwi_host running on the Pi, and is the IP/port right?", file=sys.stderr)
        return 1
    print(f"connected in {time.monotonic() - t0:.2f} s")

    arrivals: list[float] = []
    calls = 0
    prev = None
    last: dict = {}
    end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < end:
            obs = client.get_observation()  # same dict object when nothing new arrived
            calls += 1
            if obs is not prev and obs:
                arrivals.append(time.monotonic())
                prev, last = obs, obs
            time.sleep(0.002)
    finally:
        client.disconnect()

    print(f"\nobservation keys ({len(last)}): {sorted(last)}")
    print("\njoint / base values (last observation):")
    for k in sorted(last):
        v = last[k]
        if isinstance(v, (int, float)):
            print(f"  {k:28s} {v:10.3f}")
    print("\ncameras:")
    for k, v in sorted(last.items()):
        shape = getattr(v, "shape", None)
        if shape is not None and len(shape) == 3:
            print(f"  {k:10s} shape={tuple(shape)} dtype={getattr(v, 'dtype', '?')} (RGB order)")
    n = len(arrivals)
    print(f"\n{n} new observations in {args.seconds:.1f} s over {calls} get_observation() calls")
    if n >= 2:
        gaps = sorted((b - a) * 1000 for a, b in zip(arrivals, arrivals[1:]))
        p95 = gaps[min(len(gaps) - 1, int(0.95 * len(gaps)))]
        span = arrivals[-1] - arrivals[0]
        print(f"obs rate      {(n - 1) / span:.1f} Hz (host loop is capped at 30 Hz)")
        print(f"inter-arrival mean {statistics.mean(gaps):.1f} ms  median {statistics.median(gaps):.1f} ms  "
              f"p95 {p95:.1f} ms  max {gaps[-1]:.1f} ms")
        if (n - 1) / span < 20:
            print("WARNING: well below ~30 Hz: another client may share the round-robin stream, or Pi CPU / Wi-Fi limits")
    print("\nsent commands: 0 (send_action is never called)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
