"""How much older a camera frame is than the odometry read with it (scripts/measure_lag.py).

While the base turns, the scene slides sideways in the front image by f * tan(dyaw). The yaw change seen between
two frames is compared with the odometry yaw change over the same interval shifted back by a lag; the lag that
fits best is the camera delay to compensate (an Eyes look then pairs a frame with the pose at frame time - lag).
"""

from __future__ import annotations

import math

import numpy as np


def image_dyaw(prev: np.ndarray, cur: np.ndarray, f_px: float) -> float:
    """Yaw change (rad, CCW +) between two grey frames of a turning camera, from their horizontal shift."""
    import cv2  # noqa: PLC0415

    a, b = (np.float32(x) for x in (prev, cur))
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, _), _ = cv2.phaseCorrelate(a, b, win)
    return math.atan2(dx, f_px)  # turning left (CCW) moves the scene right: dx > 0


def estimate_lag(frame_t: np.ndarray, img_dyaw: np.ndarray, odom_t: np.ndarray, odom_yaw: np.ndarray,
                 lags: np.ndarray) -> tuple[float, float, float]:
    """frame_t: N+1 frame times; img_dyaw: N yaw changes between consecutive frames; odom samples (yaw unwrapped
    here). Returns (lag s, correlation, gain image/odometry: ~1 if the focal length and odometry agree; negative
    correlation and gain: the image moves the other way, a mirrored camera)."""
    yaw = np.unwrap(odom_yaw)
    best = (0.0, 0.0, 0.0)
    for lag in lags:
        y = np.interp(frame_t - lag, odom_t, yaw)
        d = np.diff(y)
        if np.std(d) < 1e-6:
            continue
        r = float(np.corrcoef(d, img_dyaw)[0, 1])
        if abs(r) > abs(best[1]):
            best = (float(lag), r, float(np.dot(d, img_dyaw) / np.dot(d, d)))
    return best
