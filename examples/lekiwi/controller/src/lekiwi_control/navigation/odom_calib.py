"""Odometry calibration from creep-test measurements (scripts/real_base_creep_test.py).

The real backend integrates the base velocities that `lekiwi_host` reports. On the floor the robot
moves a few percent more or less than that (wheel slip, wheel radius, carpet), differently per axis.
`real.odom_scale` corrects it: true motion = scale x reported motion. Measure each axis with a tape
(or protractor), divide by the odometry of the same move, and set the ratio.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from ..geometry2d import Pose2, wrap

AXES = ("x", "y", "theta")


def relative(p0: Pose2, p1: Pose2) -> Pose2:
    """Motion from pose p0 to pose p1, expressed in p0's frame (yaw wrapped to [-pi, pi))."""
    dx, dy = p1.x - p0.x, p1.y - p0.y
    c, s = math.cos(p0.yaw), math.sin(p0.yaw)
    return Pose2(c * dx + s * dy, -s * dx + c * dy, wrap(p1.yaw - p0.yaw))


def suggest_scale(samples: dict[str, Iterable[tuple[float, float]]],
                  current: dict[str, float] | None = None) -> dict[str, float | None]:
    """Per-axis scale from (measured, odometry) pairs of the same moves.

    Magnitudes only (signs ignored), lengths in any one unit per axis. The ratio of the sums weights long
    moves more than short ones. `current` is the scale the odometry was already integrated with
    (default 1.0): the result is the new absolute scale. None for an axis without usable pairs.
    """
    out: dict[str, float | None] = {}
    for axis in AXES:
        pairs = [(abs(m), abs(o)) for m, o in samples.get(axis, ()) if abs(o) > 1e-9 and abs(m) > 0]
        if not pairs:
            out[axis] = None
            continue
        ratio = sum(m for m, _ in pairs) / sum(o for _, o in pairs)
        out[axis] = round(ratio * (current or {}).get(axis, 1.0), 3)
    return out


def scale_yaml(scale: dict[str, float | None], fallback: dict[str, float] | None = None) -> str:
    """`real.odom_scale` block for configs/local.yaml; axes without a value keep `fallback` (default 1.0)."""
    vals = {a: scale.get(a) if scale.get(a) is not None else (fallback or {}).get(a, 1.0) for a in AXES}
    return "real:\n  odom_scale: {" + ", ".join(f"{a}: {vals[a]}" for a in AXES) + "}"
