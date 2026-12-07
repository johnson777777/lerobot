"""What the CaP tools see of the world in the dummy and paraflex environments.

- `DummyCapWorld` (environment dummy): a flat 2D world. Objects sit on their seats
  (configs/slots.yaml), moves are exact, a pick holds the item when the guard's geometry says the
  robot stands at it. Mock skills run the timing; this class keeps the state. Tests only.
- `ParaflexCapWorld` (environment paraflex): ground truth from the MuJoCo scene.
- `oracle_detect`: the ground-truth "detector" for both. Objects are projected through the front
  camera geometry (cap/geometry.py: the sim camera, or cap.camera in dummy), so it misses what a
  real detector would also miss: objects outside the view, and small or far ones. Neither is
  evidence that a real detector works.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import CameraGeometry, estimate


@dataclass
class WorldObject:
    id: str            # seat name (sim ground truth; logging and the sim verifier only)
    label: str
    category: str
    kind: str          # "item" | "container"
    x: float           # odometry frame (dummy) / robot frame (as returned by objects_in_robot_frame)
    y: float
    state: str = "present"   # item: present | held | placed


class DummyCapWorld:
    """2D stand-in for the dummy environment. Frame = odometry (start pose = origin, +x = start heading)."""

    def __init__(self, slots: Any, start_heading_deg: float = 0.0) -> None:
        self.objects: list[WorldObject] = []
        for s in slots.seats:
            a = math.radians(start_heading_deg + s.heading_deg)
            kind = "container" if s.kind == "home" else "item"
            self.objects.append(WorldObject(s.name, s.label, s.category, kind,
                                            s.distance_m * math.cos(a), s.distance_m * math.sin(a)))
        self.x = self.y = self.yaw = 0.0
        self.held: WorldObject | None = None

    def pose(self) -> tuple[float, float, float]:
        return self.x, self.y, self.yaw

    def drive(self, d: float) -> None:
        self.x += d * math.cos(self.yaw)
        self.y += d * math.sin(self.yaw)

    def turn(self, deg: float) -> None:
        self.yaw = math.atan2(math.sin(self.yaw + math.radians(deg)), math.cos(self.yaw + math.radians(deg)))

    def visible_objects(self) -> list[WorldObject]:
        """Present items and all containers, in the ROBOT frame (x forward, y left)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        out = []
        for o in self.objects:
            if o.kind == "item" and o.state != "present":
                continue
            dx, dy = o.x - self.x, o.y - self.y
            out.append(WorldObject(o.id, o.label, o.category, o.kind, c * dx + s * dy, -s * dx + c * dy, o.state))
        return out

    def find(self, oid: str) -> WorldObject | None:
        return next((o for o in self.objects if o.id == oid), None)

    def pick(self, oid: str) -> bool:
        o = self.find(oid)
        if o is None or o.kind != "item" or o.state != "present" or self.held is not None:
            return False
        o.state, self.held = "held", o
        return True

    def place(self, container_id: str) -> bool:
        c = self.find(container_id)
        if self.held is None or c is None or c.category != self.held.category:
            return False
        self.held.state, self.held = "placed", None
        return True


class ParaflexCapWorld:
    """Ground truth of the paraflex scene for the oracle detector (backends/paraflex.py)."""

    def __init__(self, backend: Any, slots: Any, in_container_m: float = 0.10) -> None:
        self.b = backend
        self.slots = slots
        self.in_container_m = in_container_m
        self.oid = dict(backend.cfg.objects)  # seat -> object id

    def camera_geometry(self) -> CameraGeometry:
        return CameraGeometry.from_mujoco(self.b.sim.model)

    def visible_objects(self) -> list[WorldObject]:
        rx, ry, fwd = self.b.robot_pose()
        c, s = math.cos(fwd), math.sin(fwd)
        containers = {seat.category: self.oid.get(seat.name) for seat in self.slots.seats if seat.kind == "home"}
        out = []
        for seat in self.slots.seats:
            oid = self.oid.get(seat.name)
            if oid is None:
                continue
            p = self.b.object_xyz(oid)
            if seat.kind == "item":
                if self.b.held == oid:
                    continue
                cont = containers.get(seat.category)
                if cont is not None:
                    q = self.b.object_xyz(cont)
                    if math.hypot(p[0] - q[0], p[1] - q[1]) <= self.in_container_m:
                        continue  # already sorted: inside its container
            dx, dy = float(p[0]) - rx, float(p[1]) - ry
            out.append(WorldObject(seat.name, seat.label, seat.category,
                                   "container" if seat.kind == "home" else "item", c * dx + s * dy, -s * dx + c * dy))
        return out


def oracle_detect(objects: list[WorldObject], camera: CameraGeometry, cfg: Any, rng: random.Random) -> list[dict[str, Any]]:
    """Robot-frame objects -> detect_obs() results (see cap/tools.py). `cfg`: core.config.CapOracleConfig.
    Ground truth is projected to an image box through the camera geometry, then turned back into bearing and
    distance by the same projection a real detector's boxes go through (cap/geometry.py): blind zone, box cut
    at the image edge and projection error included. `_true` = (bearing, distance) ground truth (checks only)."""
    dets = []
    for o in objects:
        dist = math.hypot(o.x, o.y)
        if dist > cfg.max_range_m or o.x <= 0:
            continue
        radius, height = (cfg.container_size if o.kind == "container"
                          else cfg.size_by_category.get(o.category, (0.01, 0.02)))
        box = _project_box(camera, o.x, o.y, radius, height, cfg.min_box_px)
        if box is None:
            continue
        if cfg.box_noise_px:
            box = tuple(min(1.0, max(0.0, b + rng.gauss(0, cfg.box_noise_px) / (camera.width if i % 2 == 0 else camera.height)))
                        for i, b in enumerate(box))
        est = estimate(box, camera, (2 * radius, 2 * radius))   # the real pipeline: box -> projection + size check
        dets.append({"label": o.label, "category": o.category, "kind": o.kind,
                     "bearing_deg": est.bearing_deg, "distance_m": est.distance_m, "conf": 1.0,
                     "box": [round(v, 3) for v in box], "warning": est.flag, "_gt": o.id,
                     "_true": (round(math.degrees(math.atan2(o.y, o.x)), 1), round(dist, 3))})
    dets.sort(key=lambda d: d["distance_m"] if d["distance_m"] is not None else 99.0)
    return dets


def _project_box(geom: CameraGeometry, x: float, y: float, radius: float, height: float,
                 min_box_px: float) -> tuple[float, float, float, float] | None:
    """Normalised image box of an upright object (square footprint 2*radius, `height`) at robot-frame (x, y);
    None if behind the camera, mostly outside the image, or smaller than `min_box_px`."""
    pts = np.array([[x + sx * radius, y + sy * radius, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, height)])
    uv = geom.project(pts)
    if uv is None:
        return None
    u0, v0 = uv.min(0)
    u1, v1 = uv.max(0)
    cu0, cv0, cu1, cv1 = max(0.0, u0), max(0.0, v0), min(geom.width, u1), min(geom.height, v1)
    if cu1 <= cu0 or cv1 <= cv0 or (cu1 - cu0) * (cv1 - cv0) < 0.4 * (u1 - u0) * (v1 - v0):
        return None
    if cu1 - cu0 < min_box_px or cv1 - cv0 < min_box_px:
        return None
    return cu0 / geom.width, cv0 / geom.height, cu1 / geom.width, cv1 / geom.height
