"""Drive the LeKiwi to the front of the green or the blue box in the final scene, by visual servoing on the front camera.

    python examples/lekiwi/paraflex_sim/nav_box.py --episodes 20 --mode privileged   # controller on the true box pose
    python examples/lekiwi/paraflex_sim/nav_box.py --episodes 20 --mode vision       # controller on the camera estimate
    python examples/lekiwi/paraflex_sim/nav_box.py --episodes 2 --mode vision --view --video-dir outputs/nav_box

Goal ("in front of the box"): the place-ready pose of the Isaac final tasks (configs/final_screw.yaml green_box and
final_tool_*.yaml blue_box, random.robot_frame): the box centre 0.28-0.40 m forward and +-0.15 m right of the robot
centre, its yaw within +-10 deg of the robot heading (long side to the front camera), its rectangle >= boundary_radius
+ robot_gap (0.19 + 0.03 m) from the robot centre, at least half its outline in the front image. Added here: the robot
touched nothing on the way. The controller aims at forward 0.35 m, right 0, yaw 0.

Scene: scene_final.yaml (mat, backdrop, partitions, pen cup, both boxes). The loose objects (markers, screws,
screwdrivers, cutter) are parked out of the room: there is no obstacle avoidance, and the sim base floats 3 mm above
the floor, so every object on the floor is an obstacle. The boxes get random poses in their final_objects.yaml ranges
and the robot a random start 0.9-1.8 m back, heading +-60 deg; a layout is kept only if the goal pose and the stand-off
pose before it are collision-free.

Controller (holonomic base, LeKiwi client units: x.vel forward m/s, y.vel left m/s, theta.vel CCW deg/s):
  SEARCH   no estimate: turn on the spot toward the side the box was last seen (30 deg/s).
  APPROACH drive to the stand-off pose (box 0.55 m ahead, centred, square), facing the box while far, aligning with
           its yaw near the stand-off. There the box's bottom edge and both ends are in the front image.
  FINAL    from the stand-off, straight in by the remaining range on wheel odometry (the box's bottom edge leaves the
           front image below about 0.43 m). The sim base does not slip, which flatters this step.
Vision estimate: HSV mask of the box colour in the front image (pixels of the robot itself excluded), then the box pose
(forward, right, yaw) whose projected silhouette (convex hull of its 8 corners, known size, calibrated camera) best
overlaps the mask (IoU, Nelder-Mead).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np
from paraflex_env import ParaFlexLeKiwiSim

CONFIG = "arena_final.yaml"  # the closed arena; scene_final.yaml (open room) also works
BOXES = ("green_box", "blue_box")
LOOSE = (
    "phillips_screwdriver",
    "slotted_screwdriver",
    "cutter",
    "marker_red",
    "marker_blue",
    "m5x40_screw_a",
    "m5x40_screw_b",
)
BOX_SIZE = np.array([0.23, 0.16, 0.055])  # final_common.yaml objects.*_box.size (outer)
# final_screw.yaml / final_tool_*.yaml random.robot_frame (the place-ready pose of the real place episodes)
GOAL = {
    "forward": (0.28, 0.40),
    "right": (-0.15, 0.15),
    "yaw_deg": (-10.0, 10.0),
    "robot_gap": 0.03,
    "min_area_in_image": 0.5,
}
GOAL_FORWARD, STANDOFF_FORWARD = 0.35, 0.55
# Arm pose while driving (dataset degrees: pan, lift, elbow, wrist_flex, roll): the rest pose with the elbow and the
# wrist folded up. At the rest pose the fins fill 69 % of the sim front image (53 % of its lower half, where the floor
# and the objects are; the sim gripper sits ~5 cm nearer to the lens than the real one); here 1 %, no self contact, the
# arm nearer than the base to a box at the stop. The episode folds into it, drives, and unfolds back to rest.
TRAVEL_POSE = (-4.7, -103.8, 40.0, 0.0, 8.8)
ARM_RAMP_S = 1.5
ARM_KEYS_DS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
)
ROBOT_RADIUS = 0.19  # scene.yaml robot.boundary_radius
HSV = {  # OpenCV HSV ranges of the sim box colours (green_box rgba 0.70 0.94 0.36, blue_box 0.16 0.56 0.88)
    "green_box": (
        (37, 90, 80),
        (55, 255, 255),
    ),  # >= 37: not the yellow pads (H 33) of the Phillips screwdriver
    "blue_box": ((95, 120, 80), (115, 255, 255)),
}
FPS = 30


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def box_rel_yaw(dyaw_deg: float) -> float:
    """A box looks the same turned by 180 deg: relative yaw in (-90, 90]."""
    a = wrap_deg(dyaw_deg)
    return a - 180.0 if a > 90.0 else a + 180.0 if a <= -90.0 else a


def yaw_of_quat(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ------------------------------------------------------------------------------------------------ geometry
def rel_pose(robot: tuple[float, float, float], box_xy, box_yaw: float) -> tuple[float, float, float]:
    """Box pose in the robot frame: forward m, right m, relative yaw deg (robot heading 0 = facing +y; base +x right)."""
    x, y, th = robot
    dx, dy = box_xy[0] - x, box_xy[1] - y
    right = math.cos(th) * dx + math.sin(th) * dy
    fwd = -math.sin(th) * dx + math.cos(th) * dy
    return fwd, right, box_rel_yaw(math.degrees(box_yaw - th))


def rect_dist(p, centre, yaw: float, half) -> float:
    """distance from point p to a rectangle on the floor (Isaac config.py rect_dist); yaw in rad"""
    d = np.asarray(p, float) - np.asarray(centre, float)
    u = np.array([math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]])
    return float(np.linalg.norm(np.maximum(np.abs(u) - np.asarray(half), 0.0)))


class FrontCamera:
    """Pinhole model of the front camera in the base frame (from the MuJoCo model: the calibration of Isaac)."""

    def __init__(self, sim: ParaFlexLeKiwiSim):
        m = sim.model
        cid = m.camera("front").id
        assert m.body(m.cam_bodyid[cid]).name == "base"
        self.w, self.h = (int(v) for v in m.cam_resolution[cid])
        self.f = (self.h / 2) / math.tan(math.radians(m.cam_fovy[cid]) / 2)
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, m.cam_quat[cid])
        self.r_bc = r.reshape(
            3, 3
        )  # camera axes in the base frame (MuJoCo camera: x right, y up, looks along -z)
        self.t_bc = m.cam_pos[cid].copy()
        self.root_z = float(m.body("base").pos[2])  # base frame origin height above the floor
        self.cx, self.cy = self.w / 2, self.h / 2  # principal point (px); MuJoCo cameras are centred

    def project(self, pts_base: np.ndarray, scale: float = 1.0) -> np.ndarray | None:
        """(N, 3) base-frame points -> (N, 2) pixels (u right, v down); None if any point is behind the camera."""
        pc = (pts_base - self.t_bc) @ self.r_bc
        if np.any(pc[:, 2] > -1e-3):
            return None
        u = self.cx + self.f * pc[:, 0] / -pc[:, 2]
        v = self.cy - self.f * pc[:, 1] / -pc[:, 2]
        return np.stack([u, v], 1) * scale

    def floor_point(self, u: float, v: float, height: float = 0.0) -> np.ndarray | None:
        """Base-frame (right, forward) where the ray of pixel (u, v) meets the plane `height` m above the floor."""
        d = self.r_bc @ np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])
        z0 = self.t_bc[2] - (height - self.root_z)
        if d[2] >= -1e-6:
            return None
        s = z0 / -d[2]
        p = self.t_bc + s * d
        return p[:2]


def box_corners_base(
    fwd: float, right: float, yaw_deg: float, root_z: float, size: np.ndarray = BOX_SIZE
) -> np.ndarray:
    """8 corners of the box in the base frame (x right, y forward, z up from the base origin)."""
    a = math.radians(yaw_deg)
    hx, hy, h = size[0] / 2, size[1] / 2, size[2]
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = sx * hx, sy * hy
            out += [
                [
                    right + math.cos(a) * lx - math.sin(a) * ly,
                    fwd + math.sin(a) * lx + math.cos(a) * ly,
                    z - root_z,
                ]
                for z in (0.0, h)
            ]
    return np.array(out)


def outline_inside_fraction(cam: FrontCamera, fwd: float, right: float, yaw_deg: float) -> float:
    """Share of the box's edges (12 edges, sampled) that project inside the front image (Isaac `visible` rule, the
    `inside` share; points behind the camera count as outside)."""
    c = box_corners_base(fwd, right, yaw_deg, cam.root_z)
    edges = [
        (i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1
    ]  # corners differ in one of the three bits (x, y, z): 12 box edges
    pts = np.concatenate([c[i] + np.linspace(0, 1, 20)[:, None] * (c[j] - c[i]) for i, j in edges])
    pc = (pts - cam.t_bc) @ cam.r_bc
    front = pc[:, 2] < -1e-3
    u = cam.cx + cam.f * pc[:, 0] / np.where(front, -pc[:, 2], 1)
    v = cam.cy - cam.f * pc[:, 1] / np.where(front, -pc[:, 2], 1)
    inside = front & (u >= 0) & (u <= cam.w) & (v >= 0) & (v <= cam.h)
    return float(inside.mean())


# ------------------------------------------------------------------------------------------------ the goal
def goal_status(sim: ParaFlexLeKiwiSim, cam: FrontCamera, box: str) -> dict:
    """The place-ready rules of the Isaac final tasks (config.py place_rest), on the true poses."""
    bpos, bquat = sim.object_pose(box)
    byaw = yaw_of_quat(bquat)
    robot = sim.base_pose
    fwd, right, dyaw = rel_pose(robot, bpos[:2], byaw)
    gap = rect_dist(robot[:2], bpos[:2], byaw, BOX_SIZE[:2] / 2)
    inside = outline_inside_fraction(cam, fwd, right, dyaw)
    c = cam.project(box_corners_base(fwd, right, dyaw, cam.root_z).mean(0, keepdims=True))
    centre_in = c is not None and 0 <= c[0, 0] <= cam.w and 0 <= c[0, 1] <= cam.h
    ok = (
        GOAL["forward"][0] <= fwd <= GOAL["forward"][1]
        and GOAL["right"][0] <= right <= GOAL["right"][1]
        and GOAL["yaw_deg"][0] <= dyaw <= GOAL["yaw_deg"][1]
        and gap >= ROBOT_RADIUS + GOAL["robot_gap"]
        and centre_in
        and inside >= GOAL["min_area_in_image"]
    )
    return {
        "forward": fwd,
        "right": right,
        "yaw_deg": dyaw,
        "gap": gap,
        "inside": inside,
        "in_goal": bool(ok),
    }


def robot_contacts(sim: ParaFlexLeKiwiSim) -> set[str]:
    """Names of the bodies (or world geoms) that the robot touches now."""
    if hasattr(sim, "robot_contacts"):  # isaac_client.IsaacSim
        return sim.robot_contacts()
    m, d = sim.model, sim.data
    if not hasattr(sim, "_robot_bodies"):
        rb = set()
        for b in range(m.nbody):
            n = b
            while m.body_parentid[n] != 0:
                n = m.body_parentid[n]
            if m.body(n).name == "base":
                rb.add(b)
        sim._robot_bodies = rb
    out = set()
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 in sim._robot_bodies) == (b2 in sim._robot_bodies):
            continue
        g, b = (c.geom2, b2) if b1 in sim._robot_bodies else (c.geom1, b1)
        out.add(m.geom(g).name if b == 0 else m.body(b).name)
    return out


# ------------------------------------------------------------------------------------------------ layouts
def sample_layout(
    sim: ParaFlexLeKiwiSim, rng: np.random.Generator, target: str, tries: int = 2000
) -> dict | None:
    """Box poses (final_objects.yaml ranges), robot start, and the check that the stand-off and the goal pose of the
    target are free. Returns {'objects': {id: (x, y, yaw_deg)}, 'robot': (x, y, yaw_deg), 'rejects': {...}}.
    In a closed arena (configs/arena_*.yaml) every object goes along a wall instead (arena.py)."""
    cfg = sim.cfg
    if "arena" in cfg["background"]:
        from arena import sample_arena_layout  # noqa: PLC0415

        return sample_arena_layout(sim, rng)
    bg = cfg["background"]
    wall = bg["back_wall_y"] - bg["wall_thickness"] / 2
    parts = bg.get("partitions") or []
    tin = np.array(cfg["objects"]["mesh_pen_cup"]["pose"][:2])
    box_r = float(np.linalg.norm(BOX_SIZE[:2] / 2))
    rejects: dict[str, int] = {}

    def hits_partition(xy, clearance):
        for p in parts:
            y0, y1 = p["y"]
            if rect_dist(xy, [p["x"], (y0 + y1) / 2], 0.0, [p["thickness"] / 2, (y1 - y0) / 2]) < clearance:
                return True
        return False

    def robot_free(xy, boxes, margin=0.03):
        r = ROBOT_RADIUS + margin
        if xy[1] + r > wall or hits_partition(xy, r) or np.linalg.norm(xy - tin) < r + 0.06:
            return False
        return all(rect_dist(xy, b[:2], math.radians(b[2]), BOX_SIZE[:2] / 2) >= r for b in boxes)

    for _ in range(tries):
        boxes = {}
        for b in BOXES:
            rnd = cfg["objects"][b]["random"]
            for _ in range(100):
                p = np.array([rng.uniform(*rnd["x"]), rng.uniform(*rnd["y"]), rng.uniform(*rnd["yaw_deg"])])
                if (
                    p[1] + box_r > wall
                    or hits_partition(p[:2], box_r + 0.02)
                    or np.linalg.norm(p[:2] - tin) < box_r + 0.05 + 0.05
                ):
                    continue
                if any(np.linalg.norm(p[:2] - q[:2]) < 2 * box_r + 0.05 for q in boxes.values()):
                    continue
                boxes[b] = p
                break
        if len(boxes) < 2:
            rejects["boxes"] = rejects.get("boxes", 0) + 1
            continue
        t = boxes[target]
        th = math.radians(t[2])
        fwd_dir = np.array([-math.sin(th), math.cos(th)])
        others = [boxes[b] for b in BOXES if b != target]
        if not all(robot_free(t[:2] - d * fwd_dir, others) for d in (GOAL_FORWARD, STANDOFF_FORWARD)):
            rejects["goal_blocked"] = rejects.get("goal_blocked", 0) + 1
            continue
        start = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-1.8, -0.9)])
        heading = rng.uniform(-60.0, 60.0)
        if not robot_free(start, list(boxes.values()), margin=0.1):
            rejects["start_blocked"] = rejects.get("start_blocked", 0) + 1
            continue
        objects = {b: tuple(float(v) for v in boxes[b]) for b in BOXES}
        objects.update(
            {o: (-1.5 + 0.3 * i, -3.5, 0.0) for i, o in enumerate(LOOSE)}
        )  # parked out of the room
        return {
            "objects": objects,
            "robot": (float(start[0]), float(start[1]), float(heading)),
            "rejects": rejects,
        }
    return None


# ------------------------------------------------------------------------------------------------ vision
class BoxEstimator:
    """Box pose (forward, right, yaw) from the front image: HSV mask, then a silhouette fit with the known box size."""

    def __init__(self, cam: FrontCamera, box: str, self_mask: np.ndarray, scale: float = 0.5):
        self.cam, self.box, self.scale = cam, box, scale
        self.box_size = BOX_SIZE
        if box in HSV:
            self.lo, self.hi = (np.array(v, np.uint8) for v in HSV[box])
        hs, ws = int(cam.h * scale), int(cam.w * scale)
        self.size = (ws, hs)
        self.valid = cv2.resize(
            (~self_mask).astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        self.self_full = self_mask
        self.last: np.ndarray | None = None

    def mask_full(self, rgb: np.ndarray) -> np.ndarray:
        """Full-resolution mask of the box colour: the main blob(s) only (components of at least 30 % of the largest),
        so that small things of a similar colour (the blue marker, the blue ferrule of the slotted screwdriver) drop out.
        The fins can split the box in two, hence more than one blob."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = cv2.morphologyEx(cv2.inRange(hsv, self.lo, self.hi), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return np.zeros(m.shape, bool)
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.nonzero(areas >= max(0.3 * areas.max(), 20))[0]
        return np.isin(labels, keep)

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        self._full = self.mask_full(rgb)
        return cv2.resize(self._full.astype(np.uint8) * 255, self.size, interpolation=cv2.INTER_AREA) > 127

    def silhouette(self, p) -> np.ndarray | None:
        px = self.cam.project(box_corners_base(p[0], p[1], p[2], self.cam.root_z, self.box_size), self.scale)
        if px is None or np.abs(px).max() > 1e5:
            return None
        hull = cv2.convexHull(np.round(px).astype(np.int32))
        out = np.zeros(self.size[::-1], np.uint8)
        cv2.fillConvexPoly(out, hull, 1)
        return out.astype(bool)

    def cost(self, p, m) -> float:
        s = self.silhouette(p)
        if s is None:
            return 2.0
        s, mm = s & self.valid, m & self.valid
        union = (s | mm).sum()
        return 1.0 - (s & mm).sum() / union if union else 2.0

    def initial(self, m) -> list[np.ndarray]:
        ys, xs = np.nonzero(m & self.valid)
        low = ys >= np.percentile(ys, 90)
        u, v = np.median(xs[low]) / self.scale, np.max(ys[low]) / self.scale
        p = self.cam.floor_point(u, min(v, self.cam.h - 1))
        if p is None:
            return []
        right, fwd = p
        return [np.array([fwd + self.box_size[1] / 2, right, a]) for a in (-30.0, 0.0, 30.0)]

    def edge_yaw(self, rgb_mask_full: np.ndarray, yaw_hint: float) -> tuple[float, float] | None:
        """Yaw (deg) of the box face nearest the camera from its bottom edge: the lowest mask pixel of each column,
        where it is not at the image border or next to the robot, back-projected onto the floor; a RANSAC line through
        those floor points. Returns (yaw, length of the inlier segment in m) or None. Of the two box axes the line can
        be (the front face or a side face), the one nearer `yaw_hint` (the silhouette fit) is kept."""
        m, h, w = rgb_mask_full, self.cam.h, self.cam.w
        cols = np.nonzero(m.any(0))[0]
        if len(cols) < 15:
            return None
        low = h - 1 - np.argmax(m[::-1, cols], 0)  # lowest mask row per column
        keep = (low < h - 3) & (cols > 2) & (cols < w - 3)
        below = np.minimum(low + 3, h - 1)
        keep &= ~self.self_full[below, cols]
        pts = [self.cam.floor_point(c + 0.5, r + 1.0) for c, r in zip(cols[keep], low[keep], strict=True)]
        pts = np.array([p for p in pts if p is not None])
        if len(pts) < 15:
            return None
        rng = np.random.default_rng(0)
        best = None
        for _ in range(60):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            n = np.linalg.norm(d)
            if n < 0.02:
                continue
            d /= n
            dist = np.abs((pts - pts[i]) @ np.array([-d[1], d[0]]))
            inl = dist < 0.004
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 12:
            return None
        q = pts[best]
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c)
        d = vt[0]
        length = float(np.ptp((q - c) @ d))
        if length < 0.06:
            return None
        yaw = math.degrees(math.atan2(d[1], d[0]))  # direction of the edge in (right, forward)
        cands = [
            box_rel_yaw(yaw),
            box_rel_yaw(yaw + 90.0),
        ]  # front face (box x axis) or a side face (box y axis)
        return min(cands, key=lambda a: abs(box_rel_yaw(a - yaw_hint))), length

    def __call__(self, rgb: np.ndarray, min_px: int = 25) -> dict | None:
        m = self.mask(rgb)
        n = int((m & self.valid).sum())
        if n < min_px * self.scale**2 * 4:
            return None
        best = nelder_mead(lambda p: self.cost(p, m), self.last) if self.last is not None else None
        if best is None or best[1] > 0.25:  # not tracked yet, or lost: start from the mask's lowest pixels
            starts = self.initial(m)
            fits = [nelder_mead(lambda p: self.cost(p, m), s) for s in starts] + ([best] if best else [])
            if not fits:
                return None
            best = min(fits, key=lambda r: r[1])
        p, c = best
        if c > 0.5:  # the fit does not explain the mask
            self.last = None
            return None
        # the yaw from the silhouette is weak (a low camera sees a thin strip); the bottom edge, while it is in the
        # image (box centre beyond ~0.43 m), gives it directly: refit forward/right with that yaw
        edge = self.edge_yaw(self._full, box_rel_yaw(p[2]))  # the full-resolution mask of this frame (mask())
        src = "silhouette"
        if edge is not None:
            yaw = edge[0]
            q, c2 = nelder_mead2(lambda x: self.cost([x[0], x[1], yaw], m), p[:2])
            p, c, src = np.array([q[0], q[1], yaw]), c2, f"edge {edge[1] * 100:.0f} cm"
        self.last = p
        return {
            "forward": float(p[0]),
            "right": float(p[1]),
            "yaw_deg": float(box_rel_yaw(p[2])),
            "fit_iou": 1.0 - c,
            "px": n,
            "yaw_from": src,
        }


def nelder_mead(f, x0, steps=(0.03, 0.03, 6.0), iters=80, tol=1e-4) -> tuple[np.ndarray, float]:
    """Plain Nelder-Mead; len(x0) parameters with initial simplex steps `steps`."""
    k = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(k)[i] * steps[i] for i in range(k)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        c = np.mean(pts[:-1], 0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], float(vals[i])


def nelder_mead2(f, x0, steps=(0.02, 0.02)) -> tuple[np.ndarray, float]:
    return nelder_mead(f, [x0[0], x0[1]], steps=steps, iters=50)


def self_mask(sim: ParaFlexLeKiwiSim) -> np.ndarray:
    """Pixels of the robot itself in the front image (the arm holds its pose while driving; on the real robot a
    picture of the static scene does the same)."""
    seg = sim.segment("front")
    if not hasattr(sim, "_robot_bodies"):
        robot_contacts(sim)
    geoms = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] in sim._robot_bodies]
    robot_px = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], geoms)
    robot_px |= seg[..., 1] == int(mujoco.mjtObj.mjOBJ_SKIN)  # the fins
    return cv2.dilate(robot_px.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


# ------------------------------------------------------------------------------------------------ controller
@dataclass
class Controller:
    v_max: float = 0.25  # m/s, the middle speed level of the LeKiwi client
    w_max: float = 60.0  # deg/s
    k_v: float = 1.2
    k_w: float = 2.0
    final_v: float = 0.08
    phase: str = "SEARCH"
    last_side: float = 1.0
    final_left: float = 0.0
    odo: list = field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )  # FINAL: forward, left, yaw (deg) since its start
    settle: int = 0
    alpha: float = 1.0  # exponential smoothing of the estimates (1 = none; vision uses less)
    stable_frames: int = 1  # the stand-off must hold this many frames before FINAL
    filt: np.ndarray | None = None
    stable: int = 0
    goal_forward: float = GOAL_FORWARD  # target this far ahead of the robot centre at the stop
    standoff: float = STANDOFF_FORWARD  # the last camera fix before the blind leg on odometry

    def __call__(self, est: dict | None, odo_vel: np.ndarray) -> dict:
        """est: box pose estimate (forward, right, yaw_deg) or None; odo_vel: x.vel, y.vel, theta.vel read back."""
        zero = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        if self.phase == "DONE":
            return zero
        if self.phase == "FINAL":
            # straight in on odometry: the remaining range was measured at the stand-off
            dt = 1.0 / FPS
            yaw = math.radians(self.odo[2])
            self.odo[0] += (math.cos(yaw) * odo_vel[0] - math.sin(yaw) * odo_vel[1]) * dt
            self.odo[1] += (math.sin(yaw) * odo_vel[0] + math.cos(yaw) * odo_vel[1]) * dt
            self.odo[2] += odo_vel[2] * dt
            rest = self.final_left - self.odo[0]
            if rest < 0.003:
                self.settle += 1
                if self.settle > 10:
                    self.phase = "DONE"
                return zero
            return {
                "x.vel": float(np.clip(2.0 * rest, 0.02, self.final_v)),
                "y.vel": float(-2.0 * self.odo[1]),
                "theta.vel": float(-2.0 * self.odo[2]),
            }
        if est is None:
            self.phase = "SEARCH" if self.phase in ("SEARCH", "APPROACH") else self.phase
            self.filt, self.stable = None, 0
            return {**zero, "theta.vel": 30.0 * self.last_side}
        x = np.array([est["forward"], est["right"], est["yaw_deg"]])
        self.filt = x if self.filt is None else self.alpha * x + (1 - self.alpha) * self.filt
        fwd, right, psi = self.filt
        self.last_side = -1.0 if right > 0 else 1.0  # box to the right: turn clockwise
        self.phase = "APPROACH"
        # the stand-off pose in the robot frame: the box STANDOFF ahead along its own normal
        a = math.radians(psi)
        ex = right + self.standoff * math.sin(a)  # m to the right
        ey = fwd - self.standoff * math.cos(a)  # m forward
        dist = math.hypot(ex, ey)
        bearing = math.degrees(math.atan2(right, fwd))  # + = box to the right
        w_face = min(1.0, max(0.0, (dist - 0.05) / 0.25))  # far: keep facing the box; near: square up to it
        yaw_err = w_face * (-bearing) + (1 - w_face) * psi  # deg, + = turn CCW
        self.stable = self.stable + 1 if (dist < 0.01 and abs(psi) < 1.5) else 0
        if self.stable >= self.stable_frames:
            self.phase = "FINAL"
            self.final_left = fwd - self.goal_forward
            self.odo = [0.0, 0.0, 0.0]
            return zero
        v = np.array([ex, ey]) * self.k_v
        n = np.linalg.norm(v)
        if n > self.v_max:
            v *= self.v_max / n
        return {
            "x.vel": float(v[1]),
            "y.vel": float(-v[0]),
            "theta.vel": float(np.clip(self.k_w * yaw_err, -self.w_max, self.w_max)),
        }


# ------------------------------------------------------------------------------------------------ episodes
def truth_estimate(sim: ParaFlexLeKiwiSim, box: str) -> dict:
    bpos, bquat = sim.object_pose(box)
    fwd, right, dyaw = rel_pose(sim.base_pose, bpos[:2], yaw_of_quat(bquat))
    return {"forward": fwd, "right": right, "yaw_deg": dyaw}


def run_episode(
    sim: ParaFlexLeKiwiSim,
    cam: FrontCamera,
    layout: dict,
    box: str,
    mode: str,
    max_s: float,
    video: Path | None = None,
    view: bool = False,
) -> dict:
    """Fold the arm into TRAVEL_POSE, drive to the box, unfold back to the rest pose; then judge the goal."""
    t0 = time.time()
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    rest = sim.state_vector()[:5].copy()
    ctrl = Controller(alpha=0.4, stable_frames=6) if mode == "vision" else Controller()
    state = {"writer": None, "contacts": set(), "steps": 0, "obs": None}
    render = mode == "vision" or video is not None or view

    def tick(cmd: dict, label: str) -> None:
        """one 30 Hz step with bookkeeping: contacts, viewer inset, video"""
        obs = sim.step(cmd, render=render)
        if obs is None:
            obs = {
                k: float(v)
                for k, v in zip(("x.vel", "y.vel", "theta.vel"), sim.state_vector()[6:], strict=True)
            }
        state["obs"], state["steps"] = obs, state["steps"] + 1
        state["contacts"] |= robot_contacts(sim)
        if view:
            if obs.get("front") is not None:
                sim.show_in_viewer({"front": obs["front"]}, width=480)
            if not sim.viewer.is_running():
                raise KeyboardInterrupt
        if video is not None and obs.get("front") is not None:
            t = truth_estimate(sim, box)
            img = obs["front"].copy()
            cv2.putText(
                img,
                f"{label} t={state['steps'] / FPS:4.1f}s fwd={t['forward']:.2f} right={t['right']:+.2f} "
                f"yaw={t['yaw_deg']:+.1f}",
                (8, 470),
                0,
                0.5,
                (255, 255, 0),
                1,
            )
            if obs.get("overview") is not None:  # front | top view (--video-overview)
                top = cv2.resize(
                    obs["overview"], (round(480 * obs["overview"].shape[1] / obs["overview"].shape[0]), 480)
                )
                cv2.putText(
                    top,
                    f"target: {box}"
                    + (
                        "   CONTACT " + ",".join(sorted(state["contacts"] - {"floor"}))
                        if state["contacts"] - {"floor"}
                        else ""
                    ),
                    (8, 24),
                    0,
                    0.6,
                    (255, 255, 0),
                    2,
                )
                img = np.hstack([img, top])
            if state["writer"] is None:
                video.parent.mkdir(parents=True, exist_ok=True)
                state["writer"] = cv2.VideoWriter(
                    str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0])
                )
            state["writer"].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def arm_ramp(a: np.ndarray, b: np.ndarray, label: str) -> None:
        n = round(ARM_RAMP_S * FPS)
        for i in range(
            n + round(0.2 * FPS)
        ):  # the ramp, then a short hold (the arm command is delayed 5 frames)
            q = a + min(1.0, (i + 1) / n) * (b - a)
            tick(
                {
                    **dict(zip(ARM_KEYS_DS, q.tolist(), strict=True)),
                    "x.vel": 0.0,
                    "y.vel": 0.0,
                    "theta.vel": 0.0,
                },
                label,
            )

    arm_ramp(rest, np.array(TRAVEL_POSE), "FOLD")
    obs = sim.observation() if render else state["obs"]
    est_fn = BoxEstimator(cam, box, self_mask(sim)) if mode == "vision" else None
    est_err = []
    for _ in range(round(max_s * FPS)):
        truth = truth_estimate(sim, box)
        if mode == "vision":
            est = est_fn(obs["front"])
            if est is not None:
                est_err.append(
                    [
                        est["forward"] - truth["forward"],
                        est["right"] - truth["right"],
                        est["yaw_deg"] - truth["yaw_deg"],
                    ]
                )
        else:
            visible = outline_inside_fraction(cam, truth["forward"], truth["right"], truth["yaw_deg"]) > 0
            est = truth if visible else None
        cmd = ctrl(est, np.array([obs["x.vel"], obs["y.vel"], obs["theta.vel"]]))
        tick(cmd, ctrl.phase)
        obs = state["obs"]
        if ctrl.phase == "DONE":
            break
    arm_ramp(np.array(TRAVEL_POSE), rest, "UNFOLD")
    step = state["steps"] - 1
    writer, contacts = state["writer"], state["contacts"]
    if writer is not None:
        writer.release()
    g = goal_status(sim, cam, box)
    wrong_box = any(goal_status(sim, cam, b)["in_goal"] for b in BOXES if b != box)  # parked at the other box
    contacts.discard("floor")
    e = np.abs(np.array(est_err)) if est_err else None
    return {
        "box": box,
        "success": bool(g["in_goal"] and not contacts and ctrl.phase == "DONE"),
        "in_goal": g["in_goal"],
        "wrong_box": bool(wrong_box),
        "done": ctrl.phase == "DONE",
        "contacts": sorted(contacts),
        "final": {k: round(float(g[k]), 4) for k in ("forward", "right", "yaw_deg", "gap", "inside")},
        "error_to_aim": [round(g["forward"] - GOAL_FORWARD, 4), round(g["right"], 4), round(g["yaw_deg"], 2)],
        "time_s": round((step + 1) / FPS, 2),
        "wall_s": round(time.time() - t0, 1),
        "est_mae": None if e is None else np.round(e.mean(0), 4).tolist(),
        "start": layout["robot"],
        "objects": {b: layout["objects"][b] for b in BOXES},
    }


def self_log(box: str, ep: int, r: dict) -> None:
    logging.info(
        "%s %02d: %s final %s contacts %s %.1fs (wall %.0fs) est_mae %s",
        box,
        ep,
        "OK " if r["success"] else "FAIL",
        r["final"],
        r["contacts"],
        r["time_s"],
        r["wall_s"],
        r["est_mae"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG, help="arena_final.yaml (closed arena) or scene_final.yaml.")
    ap.add_argument("--mode", choices=("privileged", "vision"), default="vision")
    ap.add_argument("--episodes", type=int, default=10, help="Episodes per box colour.")
    ap.add_argument("--boxes", nargs="+", default=list(BOXES), choices=BOXES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=40.0)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument(
        "--video-overview", action="store_true", help="Videos: the top view next to the front image."
    )
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)
    rng = np.random.default_rng(args.seed)
    cams = ("front", "overview") if args.video_overview else ("front",)
    results, rejects = [], {}
    with ParaFlexLeKiwiSim(args.config, cameras=cams, view=args.view) as sim:
        cam = FrontCamera(sim)
        try:
            for box in args.boxes:
                for ep in range(args.episodes):
                    layout = sample_layout(sim, rng, box)
                    if layout is None:
                        logging.warning("no layout for %s", box)
                        continue
                    for k, v in layout["rejects"].items():
                        rejects[k] = rejects.get(k, 0) + v
                    video = args.video_dir / f"{box}_{ep:02d}.mp4" if args.video_dir else None
                    r = run_episode(sim, cam, layout, box, args.mode, args.max_seconds, video, args.view)
                    r["episode"] = ep
                    results.append(r)
                    self_log(box, ep, r)
                    if args.view:  # keep the final pose on screen for a moment
                        for _ in range(round(2.0 * FPS)):
                            sim.step({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}, render=False)
                            time.sleep(1.0 / FPS)
                            if not sim.viewer.is_running():
                                raise KeyboardInterrupt
        except KeyboardInterrupt:
            logging.info("stopped; %d episodes finished", len(results))
    summary = {}
    for box in args.boxes:
        rs = [r for r in results if r["box"] == box]
        if not rs:
            continue
        err = np.abs(np.array([r["error_to_aim"] for r in rs if r["done"]]))
        summary[box] = {
            "success": f"{sum(r['success'] for r in rs)}/{len(rs)}",
            "in_goal": sum(r["in_goal"] for r in rs),
            "done": sum(r["done"] for r in rs),
            "with_contact": sum(bool(r["contacts"]) for r in rs),
            "median_time_s": float(np.median([r["time_s"] for r in rs])),
            "median_abs_error_fwd_right_yaw": None
            if not len(err)
            else np.round(np.median(err, 0), 4).tolist(),
        }
    print(json.dumps({"mode": args.mode, "summary": summary, "layout_rejects": rejects}, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {"mode": args.mode, "summary": summary, "layout_rejects": rejects, "episodes": results},
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
