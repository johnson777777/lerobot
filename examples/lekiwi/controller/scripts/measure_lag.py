"""Camera delay of a servo run recorded with --video: how much older the front frame is than its odometry.

  python scripts/measure_lag.py logs/servo/<stamp>

Needs video_front.mp4 and video_poses.jsonl (written by run_servo.py --video) and some turning in the run (the
sweep turns are enough). Prints the lag that best matches the image motion to the odometry, the correlation
(> 0.8: trust it) and the gain (~1: the camera focal length and the odometry yaw agree).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.servo.config import load_servo_config  # noqa: E402
from lekiwi_control.servo.lag import estimate_lag, image_dyaw  # noqa: E402


def main() -> int:
    import cv2  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--servo", default=str(ROOT / "configs" / "servo.yaml"))
    a = ap.parse_args()
    f_px = load_servo_config(a.servo).cameras["front"].f
    rows = [json.loads(line) for line in (a.run / "video_poses.jsonl").read_text().splitlines()]
    cap = cv2.VideoCapture(str(a.run / "video_front.mp4"))
    times, dyaw, prev, prev_t = [], [], None, None
    for row in rows:
        ok, img = cap.read()
        if not ok:
            break
        if row["frame_t"] == prev_t:  # the recorder wrote the same frame again
            continue
        h = img.shape[0]
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[int(0.55 * h):int(0.95 * h)]  # below the raised gripper
        if prev is not None:
            dyaw.append(image_dyaw(prev, grey, f_px))
        times.append(row["frame_t"])
        prev, prev_t = grey, row["frame_t"]
    odom = sorted({(r["odom_t"], r["yaw"]) for r in rows})
    ot, oy = np.array([o[0] for o in odom]), np.array([o[1] for o in odom])
    lag, r, gain = estimate_lag(np.array(times), np.array(dyaw), ot, oy, np.arange(-0.2, 0.8, 0.01))
    turning = int(np.sum(np.abs(np.diff(np.interp(times, ot, np.unwrap(oy)))) > np.radians(1.0)))
    print(f"{len(dyaw)} frame pairs, {turning} while turning")
    print(f"camera lag {lag * 1000:.0f} ms (correlation {r:.2f}, gain {gain:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
