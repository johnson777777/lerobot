"""Pinhole model of the front camera, used ONLY by simulators to fake detector boxes
and tiny images. Navigation never uses it (it works in image space).

Defaults are PROVISIONAL design values (front camera):
horizontal FOV 100 deg, mount 0.08 m ahead of the base centre, 0.14 m high,
pitched 20 deg down. Not a calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry2d import Point


@dataclass(frozen=True)
class CameraModel:
    hfov_deg: float = 100.0      # PROVISIONAL (cameras.json design value)
    width_px: int = 640          # LeRobot 0.7 lekiwi_cameras_config() front
    height_px: int = 480
    mount_x_m: float = 0.08      # PROVISIONAL
    mount_z_m: float = 0.14      # PROVISIONAL
    pitch_deg: float = 20.0      # PROVISIONAL, down
    min_box_px: float = 6.0      # smaller boxes are not detected (far objects)

    @property
    def fx_n(self) -> float:      # focal length / image width
        return 0.5 / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def fy_n(self) -> float:      # focal length / image height (square pixels)
        return self.fx_n * self.width_px / self.height_px

    def project(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """Robot-frame point (x fwd, y left, z up) -> normalized (u, v), or None if behind."""
        p = math.radians(self.pitch_deg)
        dx, dy, dz = x - self.mount_x_m, y, z - self.mount_z_m
        zc = dx * math.cos(p) - dz * math.sin(p)          # along the optical axis
        if zc <= 0.02:
            return None
        xc = -dy                                          # right
        yc = -(dx * math.sin(p) + dz * math.cos(p))       # down
        return 0.5 + self.fx_n * xc / zc, 0.5 + self.fy_n * yc / zc

    def box_of(self, centre: Point, radius: float, height: float) -> tuple[float, float, float, float] | None:
        """Image box of an upright cylinder-ish object (robot frame), clipped to the image;
        None if not visible (behind, outside, or too small)."""
        cx, cy = centre
        rng = math.hypot(cx, cy)
        if rng < 1e-6:
            return None
        # points on the silhouette: left/right of the view ray, near/far side, bottom/top
        ux, uy = cx / rng, cy / rng
        px, py = -uy, ux
        pts = []
        for a, b in ((radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)):
            for z in (0.0, height):
                pts.append((cx + a * ux + b * px, cy + a * uy + b * py, z))
        uv = [self.project(*q) for q in pts]
        if any(q is None for q in uv):
            return None
        us = [q[0] for q in uv]  # type: ignore[index]
        vs = [q[1] for q in uv]  # type: ignore[index]
        u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
        full_area = (u1 - u0) * (v1 - v0)
        cu0, cu1, cv0, cv1 = max(0.0, u0), min(1.0, u1), max(0.0, v0), min(1.0, v1)
        if cu1 <= cu0 or cv1 <= cv0:
            return None
        if full_area > 0 and (cu1 - cu0) * (cv1 - cv0) < 0.4 * full_area:
            return None                                   # mostly outside the image
        if (cu1 - cu0) * self.width_px < self.min_box_px or (cv1 - cv0) * self.height_px < self.min_box_px:
            return None
        return cu0, cv0, cu1, cv1
