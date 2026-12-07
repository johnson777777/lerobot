"""Front-camera geometry for detect_obs(): image box -> bearing and distance.

Robot frame: x forward, y left, z up, origin = robot centre ON THE FLOOR (z = 0 is the table/floor
plane the objects stand on). A camera = pinhole intrinsics (fx, fy, cx, cy in pixels, image size)
+ pose in the robot frame: `t` (position) and `R` (columns = the camera's right, up and backward
axes in robot coordinates; it looks along -backward, as MuJoCo cameras).

Distance (docs/CAP.md, team choice 2026-12-07): ground-plane projection of the box's bottom-centre
pixel (the object's nearest floor point), plus half the object's depth, and a size check: the
distance implied by the box width and the object's known width. The two disagreeing a lot flags
the detection (bad box, object not on the floor, partly hidden).

Values: the sim camera comes from the MuJoCo model (`from_mujoco`); the real camera from config
(`from_config`), measured by the team. There are no real-camera defaults here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CameraGeometry:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray        # (3, 3) columns: camera right, up, backward in the robot frame
    t: np.ndarray        # (3,) camera position in the robot frame (z above the floor)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_pitch(cls, width: int, height: int, hfov_deg: float | None, mount: tuple[float, float, float],
                   pitch_down_deg: float, yaw_deg: float = 0.0, fx: float | None = None, fy: float | None = None,
                   cx: float | None = None, cy: float | None = None) -> CameraGeometry:
        """Camera at `mount` (x, y, z in the robot frame), looking forward, pitched down by `pitch_down_deg`,
        turned left by `yaw_deg`. Focal length from `fx` (pixels) or the horizontal FOV."""
        if fx is None:
            if hfov_deg is None:
                raise ValueError("need fx or hfov_deg")
            fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        p, y = math.radians(pitch_down_deg), math.radians(yaw_deg)
        view = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
        right = np.array([math.sin(y), -math.cos(y), 0.0])
        back = -view
        up = np.cross(back, right)
        return cls(width, height, fx, fy if fy is not None else fx, cx if cx is not None else width / 2,
                   cy if cy is not None else height / 2, np.stack([right, up, back], 1), np.asarray(mount, float))

    @classmethod
    def from_config(cls, c: Any) -> CameraGeometry:
        """From `cap.camera` (core.config.CapCameraConfig). Raises if the team's values are not set."""
        missing = [k for k in ("width", "height", "mount_x_m", "mount_z_m", "pitch_down_deg") if getattr(c, k) is None]
        if c.fx_px is None and c.hfov_deg is None:
            missing.append("fx_px or hfov_deg")
        if missing:
            raise ValueError(f"cap.camera not set (measure the real front camera): {missing}")
        return cls.from_pitch(c.width, c.height, c.hfov_deg, (c.mount_x_m, c.mount_y_m, c.mount_z_m),
                              c.pitch_down_deg, c.yaw_deg, c.fx_px, c.fy_px, c.cx_px, c.cy_px)

    @classmethod
    def from_mujoco(cls, model: Any, camera: str = "front", base_body: str = "base") -> CameraGeometry:
        """The sim camera. MuJoCo base frame (paraflex scene): x right, y forward, z up, origin at the
        base body's height above the floor."""
        import mujoco  # noqa: PLC0415

        cid = model.camera(camera).id
        w, h = (int(v) for v in model.cam_resolution[cid])
        f = (h / 2) / math.tan(math.radians(float(model.cam_fovy[cid])) / 2)
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, model.cam_quat[cid])
        r_b = r.reshape(3, 3)
        root_z = float(model.body(base_body).pos[2])
        m = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # base (right, fwd, up) -> robot (fwd, left, up)
        t = m @ np.asarray(model.cam_pos[cid], float) + np.array([0.0, 0.0, root_z])
        return cls(w, h, f, f, w / 2, h / 2, m @ r_b, t)

    # --------------------------------------------------------------- geometry
    def project(self, pts: np.ndarray) -> np.ndarray | None:
        """(N, 3) robot-frame points -> (N, 2) pixels (u right, v down); None if any is behind the camera."""
        pc = (np.atleast_2d(pts) - self.t) @ self.R
        if np.any(pc[:, 2] > -1e-3):
            return None
        u = self.cx + self.fx * pc[:, 0] / -pc[:, 2]
        v = self.cy - self.fy * pc[:, 1] / -pc[:, 2]
        return np.stack([u, v], 1)

    def floor_point(self, u: float, v: float, z: float = 0.0) -> np.ndarray | None:
        """Robot-frame (x, y) where the ray through pixel (u, v) meets the plane z; None above the horizon."""
        d = self.R @ np.array([(u - self.cx) / self.fx, -(v - self.cy) / self.fy, -1.0])
        if d[2] >= -1e-6:
            return None
        s = (z - self.t[2]) / d[2]
        return (self.t + s * d)[:2]

    def bearing_deg(self, u: float, v: float) -> float:
        """Horizontal angle (+ = left) of pixel (u, v) seen from the robot centre, on the floor plane."""
        p = self.floor_point(u, v)
        if p is None:   # above the horizon: direction of the ray
            d = self.R @ np.array([(u - self.cx) / self.fx, 0.0, -1.0])
            return math.degrees(math.atan2(d[1], d[0]))
        return math.degrees(math.atan2(p[1], p[0]))


@dataclass
class BoxEstimate:
    bearing_deg: float
    distance_m: float | None       # robot centre -> object centre (projection + half depth)
    size_distance_m: float | None  # from the box width and the known width (None: size unknown)
    flag: str | None               # why the estimate is doubtful (None: fine)


def estimate(box: tuple[float, float, float, float], geom: CameraGeometry, size: tuple[float, float] | None = None,
             cut_margin_px: float = 2.0, disagree_frac: float = 0.35) -> BoxEstimate:
    """Box in NORMALISED image coordinates (u0, v0, u1, v1 in 0..1) -> bearing and distance.
    `size`: (width_m, depth_m) of the object on the floor, if known."""
    u0, v0, u1, v1 = box[0] * geom.width, box[1] * geom.height, box[2] * geom.width, box[3] * geom.height
    uc = 0.5 * (u0 + u1)
    flag = None
    near = geom.floor_point(uc, v1)
    cut_bottom = v1 >= geom.height - cut_margin_px
    if near is None:
        return BoxEstimate(round(geom.bearing_deg(uc, v1), 1), None, None, "box bottom above the horizon")
    half_depth = 0.5 * size[1] if size else 0.0
    rng = float(np.hypot(*near))
    centre = near * (rng + half_depth) / rng if rng > 1e-6 else near
    dist = float(np.hypot(*centre))
    bearing = math.degrees(math.atan2(centre[1], centre[0]))
    if cut_bottom:
        flag = "box cut off at the image bottom: real distance is shorter"
    size_d = None
    if size and size[0] > 0 and not (u0 <= cut_margin_px or u1 >= geom.width - cut_margin_px):
        slant = geom.fx * size[0] / max(1.0, u1 - u0)                # camera -> object, from the apparent width
        horiz = math.sqrt(max(0.0, slant ** 2 - geom.t[2] ** 2))     # along the floor, from below the camera
        d = centre - geom.t[:2]
        d = d / max(1e-6, float(np.hypot(*d)))                        # same direction as the projected point
        size_d = float(np.hypot(*(geom.t[:2] + horiz * d)))
        if flag is None and abs(size_d - dist) > disagree_frac * dist:
            flag = f"size says {size_d:.2f} m, projection {dist:.2f} m"
    return BoxEstimate(round(bearing, 1), round(dist, 3), None if size_d is None else round(size_d, 3), flag)
