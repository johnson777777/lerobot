"""Drive to any object of the closed arena (configs/arena_final.yaml): containers to their place-ready pose, the
objects to be grasped to where the real robot grasped them.

    python examples/lekiwi/paraflex_sim/nav_object.py --mode privileged --episodes 10            # all 10 objects
    python examples/lekiwi/paraflex_sim/nav_object.py --mode privileged --targets cutter marker_red --view

The stop of each object comes from arena.TARGETS (one source for the layout sampler, the controller and the judge):
a reference point (the container centre, or the grasp point of the object to be grasped) straight ahead of the robot
at `aim`, the robot facing the wall the object stands at. Success: containers inside the Isaac place-ready region;
graspables with the true grasp point inside the p10..p90 of the real grasps of jjjff/lekiwi-all (either M5 screw
counts: a real detector cannot tell them apart); no robot contact; the arm unfolded back to rest at the end.

Modes: privileged = the controller gets the true reference point and the wall heading while the point is in the front
image (else it searches); oracle = the front camera, with MuJoCo's segmentation as a perfect class detector (no part
ids, the configs' seen_at_reset pixel floors): OracleEstimator for the position, the foot of the wall behind the
target for the heading (YawGate drops flips).
Each episode folds the arm into nav_box.TRAVEL_POSE, drives (search, approach to the target's stand-off, straight in on
odometry), and unfolds back to rest, as nav_box.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from arena import TARGETS, footprints, pairing, reference_point, sample_arena_layout
from nav_box import (
    ARM_KEYS_DS,
    ARM_RAMP_S,
    FPS,
    TRAVEL_POSE,
    BoxEstimator,
    Controller,
    FrontCamera,
    box_rel_yaw,
    rect_dist,
    rel_pose,
    robot_contacts,
    wrap_deg,
    yaw_of_quat,
)
from paraflex_env import ParaFlexLeKiwiSim

CONFIG = "arena_final.yaml"
ROBOT_RADIUS = 0.19
ROBOT_GAP = 0.03  # Isaac robot_frame robot_gap (containers)


def object_centre(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """World xy of the middle of the object's footprint now (it may have been pushed)."""
    pos, quat = sim.object_pose(oid)
    yaw = yaw_of_quat(quat)
    lo, hi = sim._arena_fps[oid]
    off = (lo + hi) / 2
    return pos[:2] + np.array(
        [math.cos(yaw) * off[0] - math.sin(yaw) * off[1], math.sin(yaw) * off[0] + math.cos(yaw) * off[1]]
    )


def object_ref(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """World xy of the object's reference point now: its grasp point, or the footprint middle (containers)."""
    pos, quat = sim.object_pose(oid)
    return reference_point(oid, pos[:2], math.degrees(yaw_of_quat(quat)), object_centre(sim, oid))


def wall_heading(normal) -> float:
    """Robot heading (rad; 0 = facing +y) that faces the wall whose inward normal is `normal`."""
    return math.atan2(normal[0], -normal[1])


def outline_inside(cam: FrontCamera, sim: ParaFlexLeKiwiSim, oid: str) -> float:
    """Share of the object's footprint box (12 edges at its height) that projects inside the front image."""
    pos, quat = sim.object_pose(oid)
    yaw = yaw_of_quat(quat)
    lo, hi = sim._arena_fps[oid]
    h = sim._arena_heights[oid]
    x, y, th = sim.base_pose
    pts = []
    for sx in (lo[0], hi[0]):
        for sy in (lo[1], hi[1]):
            for z in (0.0, h):
                wx = pos[0] + math.cos(yaw) * sx - math.sin(yaw) * sy
                wy = pos[1] + math.sin(yaw) * sx + math.cos(yaw) * sy
                fwd, right, _ = rel_pose((x, y, th), (wx, wy), 0.0)
                pts.append([right, fwd, z - cam.root_z])
    c = np.array(pts)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    p = np.concatenate([c[i] + np.linspace(0, 1, 20)[:, None] * (c[j] - c[i]) for i, j in edges])
    pc = (p - cam.t_bc) @ cam.r_bc
    front = pc[:, 2] < -1e-3
    u = cam.w / 2 + cam.f * pc[:, 0] / np.where(front, -pc[:, 2], 1)
    v = cam.h / 2 - cam.f * pc[:, 1] / np.where(front, -pc[:, 2], 1)
    return float((front & (u >= 0) & (u <= cam.w) & (v >= 0) & (v <= cam.h)).mean())


def wall_lines(
    cam: FrontCamera, rgb: np.ndarray, valid: np.ndarray | None = None, v_dark: int = 45, max_lines: int = 2
) -> list[dict]:
    """The foot of the black arena walls in the front image, as lines on the floor (robot frame: x right, y forward).
    Per image column the lowest dark-to-floor edge (a dark run of >= 6 px above a non-dark pixel), back-projected onto
    the floor; then up to `max_lines` RANSAC lines (two at a corner). Each: point, unit direction, inliers, length,
    distance from the robot centre, and `yaw_deg`: the turn (+ = CCW) that would square the robot up to that wall."""
    dark = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2] < v_dark
    h, w = dark.shape
    pts = []
    for u in range(2, w - 2, 3):
        col = dark[:, u]
        edges = np.nonzero(col[:-1] & ~col[1:])[0]  # dark at r, floor at r + 1
        for r in edges[::-1]:
            ok = valid is None or (valid[min(r + 3, h - 1), u] and valid[r - 5 : r + 1, u].all())
            if r >= 6 and col[r - 5 : r + 1].all() and ok:  # neither side may be an object (a dark marker)
                p = cam.floor_point(u + 0.5, r + 1.0)
                if p is not None and np.hypot(*p) < 3.0:
                    pts.append(p)
                break
    pts = np.array(pts)
    rng = np.random.default_rng(0)
    lines = []
    while len(pts) >= 12 and len(lines) < max_lines:
        best = None
        for _ in range(80):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            n = np.linalg.norm(d)
            if n < 0.05:
                continue
            d /= n
            inl = np.abs((pts - pts[i]) @ np.array([-d[1], d[0]])) < 0.01
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 12:
            break
        q = pts[best]
        c = q.mean(0)
        d = np.linalg.svd(q - c)[2][0]
        normal = np.array([-d[1], d[0]])
        dist = abs(float(c @ normal))
        yaw = math.degrees(math.atan2(d[1], d[0]))
        yaw = (yaw + 90.0) % 180.0 - 90.0  # the line has no direction
        lines.append(
            {
                "point": c,
                "dir": d,
                "inliers": int(best.sum()),
                "length": float(np.ptp((q - c) @ d)),
                "distance": dist,
                "yaw_deg": yaw,
            }
        )
        pts = pts[~best]
    return lines


def floor_points(cam: FrontCamera, u: np.ndarray, v: np.ndarray, height: float = 0.0) -> np.ndarray:
    """Vectorised FrontCamera.floor_point: (N,) pixels -> (M, 2) base-frame (right, forward) on the plane `height`."""
    d = np.stack([(u - cam.w / 2) / cam.f, -(v - cam.h / 2) / cam.f, -np.ones_like(u, float)], 1) @ cam.r_bc.T
    d = d[d[:, 2] < -1e-6]
    s = (cam.t_bc[2] - (height - cam.root_z)) / -d[:, 2]
    return (cam.t_bc + s[:, None] * d)[:, :2]


class Segmenter:
    """Per pixel of the front image: the index of the object (into `names`), ROBOT, or BACKGROUND (floor, walls).
    The stand-in for a trained detector: class masks, no part ids."""

    ROBOT, BACKGROUND = -2, -1

    def __init__(self, sim: ParaFlexLeKiwiSim):
        m = sim.model
        if not hasattr(sim, "_robot_bodies"):
            robot_contacts(sim)
        self.sim, self.names = sim, list(sim.cfg["objects"])
        lab = np.full(m.ngeom + 1, self.BACKGROUND, np.int32)  # the last entry: no geom
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in sim._robot_bodies:
                lab[g] = self.ROBOT
            elif (root := sim._root_name(b)) in self.names:
                lab[g] = self.names.index(root)
        self.lab = lab

    def __call__(self) -> np.ndarray:
        seg = self.sim.segment("front")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        out = self.lab[geom]
        out[seg[..., 1] == int(mujoco.mjtObj.mjOBJ_SKIN)] = self.ROBOT  # the fins
        return out


class MaskBoxEstimator(BoxEstimator):
    """nav_box.BoxEstimator (silhouette fit + bottom-edge yaw) on a given mask and footprint, long side first."""

    def __init__(self, cam: FrontCamera, size: np.ndarray, self_mask: np.ndarray):
        super().__init__(cam, "mask", self_mask)
        self.box_size = np.array(size, float)
        self.frame_mask: np.ndarray | None = None

    def mask_full(self, rgb: np.ndarray) -> np.ndarray:
        return self.frame_mask


class YawGate:
    """Rejects heading jumps (90 deg flips of a box edge, a wrong wall at a corner): a candidate more than `max_jump`
    from the held value is used only after `relock` frames in a row. The held value follows the robot's own turn."""

    def __init__(self, max_jump: float = 30.0, relock: int = 5):
        self.max_jump, self.relock = max_jump, relock
        self.held: float | None = None
        self.pending = 0
        self.rejected = 0

    def turn(self, dtheta_deg: float) -> None:
        if self.held is not None:
            self.held -= dtheta_deg

    def __call__(self, psi: float | None) -> float | None:
        if psi is None:
            return self.held
        if self.held is None or abs(wrap_deg(psi - self.held)) <= self.max_jump:
            self.held, self.pending = psi, 0
            return psi
        self.pending += 1
        self.rejected += 1
        if self.pending >= self.relock:
            self.held, self.pending = psi, 0
        return self.held


class OracleEstimator:
    """Target position from its class mask; heading from the arena wall behind it.
    - containers: the silhouette fit of nav_box (footprint of the class), centre = the reference point;
    - graspables: the mask pixels back-projected to half the class height, their mean (no part ids, so this is the
      object's middle, not its grasp point); M5 screws: either one, the blob nearest the last estimate;
    - heading: the wall-foot line nearest the target (wall_lines on pixels that are not robot or object), else the
      container's own edge yaw; both through YawGate; a container yaw > 30 deg off the wall is a flip and dropped."""

    def __init__(
        self,
        cam: FrontCamera,
        seg: Segmenter | None,
        oid: str,
        size: np.ndarray,
        self_mask: np.ndarray,
        min_px: int | None = None,
        class_level: bool = False,
        gate=None,
    ):
        """seg: None when the masks come from elsewhere (from_mask, vision.py); min_px: the detection floor (pixels of
        the instance; default the target's seen_at_reset floor); class_level: any object of the target's category is
        the target (M5 screws always); gate: (right, forward) -> bool, instances outside it are not seen (two_stage:
        only near the container)."""
        self.cam, self.spec = cam, TARGETS[oid]
        cat = self.spec["category"]
        self.min_px = max(self.spec["min_px"], min_px or 0)
        self.gate = gate
        names = seg.names if seg is not None else []
        same = [
            o
            for o in names
            if o == oid or ((class_level or cat == "screw") and TARGETS.get(o, {}).get("category") == cat)
        ]
        self.ids = [names.index(o) for o in same]
        self.size = np.array(size, float)  # footprint long side, short side, height
        self.box = MaskBoxEstimator(cam, self.size, self_mask) if cat == "container" else None
        self.yaw_gate = YawGate()
        self.last: np.ndarray | None = None  # (right, forward) of the last estimate
        self.line: dict | None = None

    def _blob(self, mask: np.ndarray) -> np.ndarray:
        """One instance: the blob (pieces within 3 px joined) nearest the last estimate, else the largest. Picks one of
        the two M5 screws, and drops stray pixels of the class far from the object (a detector gives instances)."""
        n, comp, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), connectivity=8
        )
        if n <= 2 and self.gate is None:
            return mask
        best, key = None, None
        for k in range(1, n):
            part = mask & (comp == k)
            ys, xs = np.nonzero(part)
            if not len(xs):
                continue
            pts = floor_points(self.cam, xs + 0.5, ys + 0.5, self.size[2] / 2)
            if not len(pts):
                continue
            if self.gate is not None and not self.gate(*pts.mean(0)):
                continue
            score = np.linalg.norm(pts.mean(0) - self.last) if self.last is not None else -len(xs)
            if key is None or score < key:
                best, key = part, score
        if best is None and self.gate is not None:
            return np.zeros_like(mask)
        return best if best is not None else mask

    def point(self, mask: np.ndarray) -> tuple[float, float] | None:
        """(right, forward) of an object to be grasped: its mask back-projected to half the class height, the mean."""
        ys, xs = np.nonzero(mask)
        pts = floor_points(self.cam, xs + 0.5, ys + 0.5, self.size[2] / 2)
        if not len(pts):
            return None
        right, fwd = pts.mean(0)
        return float(right), float(fwd)

    def __call__(self, rgb: np.ndarray, lab: np.ndarray, dtheta_deg: float) -> dict | None:
        return self.from_mask(rgb, np.isin(lab, self.ids), lab == Segmenter.BACKGROUND, dtheta_deg)

    def from_mask(
        self, rgb: np.ndarray, mask: np.ndarray, valid: np.ndarray, dtheta_deg: float
    ) -> dict | None:
        """The estimate from a mask of the target's class (any number of instances) and `valid`, the pixels that are
        neither robot nor object (for the wall-foot line). dtheta_deg: the robot's turn since the last call."""
        self.yaw_gate.turn(dtheta_deg)
        if mask.sum() < self.min_px:
            if self.box is not None:
                self.box.last = None
            return None
        mask = self._blob(mask)
        if mask.sum() < self.min_px:  # the instance itself, not scattered pixels of the class
            return None
        psi_obj = None
        if self.box is not None:
            # a detector's mask is solid; the render of the wire-mesh tin is a lattice the wall shows through
            hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
            mask = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), hull, 1).astype(bool)
            self.box.frame_mask = mask
            b = self.box(rgb, min_px=1)
            if b is None:
                return None
            fwd, right, psi_obj = b["forward"], b["right"], b["yaw_deg"]
        else:
            p = self.point(mask)
            if p is None:
                return None
            right, fwd = p
        self.last = np.array([right, fwd])
        self.line = None
        # where the target meets the floor: the lowest mask pixel of each column, on the floor. A floor point like the
        # wall foot, so a camera pitch error moves both alike (1 deg moves a floor point at 0.8 m by ~15 cm, the
        # silhouette fit of a container much less: compared with the fit, the wall of the round tin fell in front)
        cols = np.nonzero(mask.any(0))[0]
        low = mask.shape[0] - 1 - np.argmax(mask[::-1, cols], axis=0)
        foot = floor_points(self.cam, cols + 0.5, low + 1.0)
        for ln in wall_lines(self.cam, rgb, valid):
            off = abs(float(np.cross(self.last - ln["point"], ln["dir"])))
            nrm = np.array([-ln["dir"][1], ln["dir"][0]])
            nrm = nrm if ln["point"] @ nrm > 0 else -nrm  # away from the robot
            ref = float(np.median(foot @ nrm)) if len(foot) else float(self.last @ nrm)
            behind = ln["point"] @ nrm > ref - 0.02  # the target's wall is behind the target
            if off < 0.35 and behind and (self.line is None or off < self.line["offset"]):
                self.line = {**ln, "offset": off}
        psi_wall = self.line["yaw_deg"] if self.line else None
        src = "wall" if psi_wall is not None else None
        if psi_wall is not None and psi_obj is not None and abs(box_rel_yaw(psi_obj - psi_wall)) > 30.0:
            psi_obj = None  # a flipped box edge
        cand = psi_wall if psi_wall is not None else psi_obj
        if src is None and psi_obj is not None:
            src = "object"
        psi = self.yaw_gate(cand)
        if psi is None:
            psi, src = 0.0, "none"
        elif cand is None or psi != cand:
            src = "held"
        return {
            "forward": float(fwd),
            "right": float(right),
            "yaw_deg": float(psi),
            "px": int(mask.sum()),
            "yaw_from": src,
            "mask": mask,
        }


def class_size(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """Footprint long side, short side and height of the object (a class prior of a detector)."""
    lo, hi = sim._arena_fps[oid]
    ext = np.sort(hi - lo)[::-1]
    return np.array([ext[0], ext[1], sim._arena_heights[oid]])


def ref_in_image(cam: FrontCamera, fwd: float, right: float) -> bool:
    px = cam.project(np.array([[right, fwd, -cam.root_z + 0.005]]))
    return px is not None and 0 <= px[0, 0] <= cam.w and 0 <= px[0, 1] <= cam.h


def judge(
    sim: ParaFlexLeKiwiSim, cam: FrontCamera, layout: dict, oid: str, class_level: bool = False
) -> dict:
    """Where the robot stopped against the target's region. Either M5 screw counts; with class_level any object of
    the target's category counts, each with its own reference point and wall."""
    t = TARGETS[oid]
    x, y, th = sim.base_pose

    def yaw_to_wall(o: str) -> float:  # + = the robot should turn CCW to face the wall
        return wrap_deg(math.degrees(wall_heading(layout["walls"][o][1]) - th))

    yaw_err = yaw_to_wall(oid)
    cands = (
        [o for o in TARGETS if TARGETS[o]["category"] == t["category"] and o in layout["objects"]]
        if t["category"] == "screw" or class_level
        else [oid]
    )
    best = None
    for o in cands:
        fwd, right, _ = rel_pose((x, y, th), object_ref(sim, o), 0.0)
        reg = t["region"]
        ok = reg["forward"][0] <= fwd <= reg["forward"][1] and reg["right"][0] <= right <= reg["right"][1]
        if t["category"] == "container":
            pos, quat = sim.object_pose(o)
            lo, hi = sim._arena_fps[o]
            ok = ok and reg["yaw_deg"][0] <= yaw_err <= reg["yaw_deg"][1]
            ok = (
                ok
                and rect_dist((x, y), object_ref(sim, o), yaw_of_quat(quat), (hi - lo) / 2)
                >= ROBOT_RADIUS + ROBOT_GAP
            )
            ok = ok and outline_inside(cam, sim, o) >= 0.5
        mf, mr, _ = rel_pose((x, y, th), object_centre(sim, o), 0.0)
        middle_ok = reg["forward"][0] <= mf <= reg["forward"][1] and reg["right"][0] <= mr <= reg["right"][1]
        r = {
            "object": o,
            "forward": fwd,
            "right": right,
            "yaw_deg": yaw_to_wall(o) if class_level else yaw_err,
            "in_region": bool(ok),
            "middle_in_region": bool(middle_ok),
        }
        if class_level:  # the one in its region, else the one nearest the aim
            key = (not r["in_region"], math.hypot(fwd - t["aim"], right))
            if best is None or key < best[0]:
                best = (key, r)
        elif best is None or (r["in_region"] and not best["in_region"]):
            best = r
    return best[1] if class_level else best


class EpisodeIO:
    """The 30 Hz steps of one episode and their bookkeeping: robot contacts, the viewer inset, the video (front image
    with the estimate's mask and wall line, optionally the overview)."""

    def __init__(self, sim, cam, oid, video=None, view=False, overview=False, render=True):
        self.sim, self.cam, self.oid = sim, cam, oid
        self.video, self.view, self.overview, self.render = video, view, overview, render
        self.writer = None
        self.contacts: set[str] = set()
        self.steps = 0
        self.obs: dict | None = None
        self.est: dict | None = None
        self.estimator = None

    def tick(self, cmd: dict, label: str) -> None:
        sim, cam = self.sim, self.cam
        obs = sim.step(cmd, render=self.render)
        if obs is None:
            obs = {
                k: float(v)
                for k, v in zip(("x.vel", "y.vel", "theta.vel"), sim.state_vector()[6:], strict=True)
            }
        self.obs, self.steps = obs, self.steps + 1
        self.contacts |= robot_contacts(sim) - {"floor"}
        if self.view:
            if obs.get("front") is not None:
                sim.show_in_viewer({"front": obs["front"]}, width=480)
            if not sim.viewer.is_running():
                raise KeyboardInterrupt
        if self.video is not None and obs.get("front") is not None:
            img = obs["front"].copy()
            e = self.est
            if e is not None:
                cs, _ = cv2.findContours(
                    e["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(img, cs, -1, (255, 0, 255), 2)
                ln = self.estimator.line if self.estimator is not None else None
                if ln is not None:
                    ends = np.array([[*(ln["point"] + k * 0.5 * ln["dir"]), -cam.root_z] for k in (-1, 1)])
                    px = cam.project(ends)
                    if px is not None and np.abs(px).max() < 1e4:
                        cv2.line(
                            img, tuple(int(v) for v in px[0]), tuple(int(v) for v in px[1]), (255, 60, 60), 2
                        )
                cv2.putText(
                    img,
                    f"est fwd={e['forward']:.2f} right={e['right']:+.2f} yaw={e['yaw_deg']:+.1f} "
                    f"({e['yaw_from']}) {e['px']}px",
                    (8, 450),
                    0,
                    0.5,
                    (255, 255, 0),
                    1,
                )
            cv2.putText(
                img, f"{label} {self.oid} t={self.steps / FPS:4.1f}s", (8, 470), 0, 0.5, (255, 255, 0), 1
            )
            if self.overview and obs.get("overview") is not None:
                top = cv2.resize(
                    obs["overview"], (round(480 * obs["overview"].shape[1] / obs["overview"].shape[0]), 480)
                )
                if self.contacts:
                    cv2.putText(
                        top, "CONTACT " + ",".join(sorted(self.contacts)), (8, 24), 0, 0.6, (255, 80, 80), 2
                    )
                img = np.hstack([img, top])
            if self.writer is None:
                self.video.parent.mkdir(parents=True, exist_ok=True)
                self.writer = cv2.VideoWriter(
                    str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0])
                )
            self.writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def arm_ramp(self, a: np.ndarray, b: np.ndarray, label: str) -> None:
        n = round(ARM_RAMP_S * FPS)
        for i in range(n + round(0.2 * FPS)):
            q = a + min(1.0, (i + 1) / n) * (b - a)
            self.tick(
                {
                    **dict(zip(ARM_KEYS_DS, q.tolist(), strict=True)),
                    "x.vel": 0.0,
                    "y.vel": 0.0,
                    "theta.vel": 0.0,
                },
                label,
            )

    def odometry(self, odo_error: float) -> np.ndarray:
        """x.vel, y.vel, theta.vel read back, with the scale error of the wheel odometry."""
        o = self.obs
        return np.array([o["x.vel"], o["y.vel"], o["theta.vel"]]) * (1.0 + odo_error)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def failure_reason(success: bool, contacts, done: bool, seen: bool, in_region: bool) -> str:
    if success:
        return "ok"
    if contacts:
        return "contact"
    if not seen:
        return "not_found"
    if not done:
        return "timeout"
    return "out_of_region" if not in_region else "other"


def run_episode(
    sim,
    cam,
    layout,
    oid,
    mode,
    max_s,
    video=None,
    view=False,
    odo_error=0.0,
    overview=False,
    floors: dict | None = None,
    class_level: bool = False,
) -> dict:
    """Direct: search by turning in place, approach the target's stand-off, straight in on odometry."""
    t0 = time.time()
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    rest = sim.state_vector()[:5].copy()
    spec = TARGETS[oid]
    if mode == "oracle":
        ctrl = Controller(alpha=0.4, stable_frames=6, goal_forward=spec["aim"], standoff=spec["standoff"])
        if not hasattr(sim, "_segmenter"):
            sim._segmenter = Segmenter(sim)
        seg = sim._segmenter
    else:
        ctrl = Controller(goal_forward=spec["aim"], standoff=spec["standoff"])
    side, normal = layout["walls"][oid]
    heading = wall_heading(normal)
    io = EpisodeIO(sim, cam, oid, video, view, overview, render=mode == "oracle" or video is not None or view)
    errs, at_final, yaw_src, first_seen = [], None, {}, None

    io.arm_ramp(rest, np.array(TRAVEL_POSE), "FOLD")
    if mode == "oracle":
        io.estimator = OracleEstimator(
            cam,
            seg,
            oid,
            class_size(sim, oid),
            seg() == Segmenter.ROBOT,
            min_px=(floors or {}).get(spec["category"]),
            class_level=class_level,
        )
    for _ in range(round(max_s * FPS)):
        x, y, th = sim.base_pose
        fwd, right, _ = rel_pose((x, y, th), object_ref(sim, oid), 0.0)
        psi_true = wrap_deg(math.degrees(heading - th))
        odo = io.odometry(odo_error)
        est = None
        if mode == "privileged" and ref_in_image(cam, fwd, right):
            est = {"forward": fwd, "right": right, "yaw_deg": psi_true}
        elif mode == "oracle" and ctrl.phase in ("FINAL", "DONE"):
            io.est = None  # the blind leg
        elif mode == "oracle":
            est = io.estimator(io.obs["front"], seg(), odo[2] / FPS)
            io.est = est
            if est is not None:
                if first_seen is None:
                    first_seen = {
                        "t": round(io.steps / FPS, 2),
                        "px": est["px"],
                        "range": round(math.hypot(est["forward"], est["right"]), 3),
                    }
                yaw_src[est["yaw_from"]] = yaw_src.get(est["yaw_from"], 0) + 1
                if ctrl.phase == "APPROACH" and fwd < 1.0:
                    errs.append(
                        [est["forward"] - fwd, est["right"] - right, wrap_deg(est["yaw_deg"] - psi_true)]
                    )
        phase = ctrl.phase
        cmd = ctrl(est, odo)
        if phase != "FINAL" and ctrl.phase == "FINAL" and ctrl.filt is not None:
            f = ctrl.filt
            at_final = [round(f[0] - fwd, 4), round(f[1] - right, 4), round(wrap_deg(f[2] - psi_true), 2)]
        io.tick(cmd, ctrl.phase)
        if ctrl.phase == "DONE":
            break
    io.arm_ramp(np.array(TRAVEL_POSE), rest, "UNFOLD")
    io.close()
    j = judge(sim, cam, layout, oid, class_level)
    success = bool(j["in_region"] and not io.contacts and ctrl.phase == "DONE")
    seen = first_seen is not None or mode == "privileged"
    return {
        "target": oid,
        "category": spec["category"],
        "mode": mode,
        "strategy": "direct",
        "success": success,
        "reason": failure_reason(success, io.contacts, ctrl.phase == "DONE", seen, j["in_region"]),
        "in_region": j["in_region"],
        "done": ctrl.phase == "DONE",
        "contacts": sorted(io.contacts),
        "judged_object": j["object"],
        "middle_in_region": j["middle_in_region"],
        "first_seen": first_seen,  # oracle: first frame with a detection: time s, instance px, estimated range m
        "est_error_at_final": at_final,  # filtered estimate - truth when the blind leg starts: fwd m, right m, yaw deg
        "est_mae_near": (
            np.round(np.abs(errs).mean(0), 4).tolist() if errs else None
        ),  # APPROACH, target < 1 m
        "yaw_from": yaw_src,
        "yaw_rejected": io.estimator.yaw_gate.rejected if io.estimator else 0,
        "final": {k: round(float(j[k]), 4) for k in ("forward", "right", "yaw_deg")},
        "error_to_aim": [round(j["forward"] - spec["aim"], 4), round(j["right"], 4)],
        "time_s": round(io.steps / FPS, 2),
        "wall_s": round(time.time() - t0, 1),
        "wall": side,
        "start": layout["robot"],
    }


class WallSearch:
    """Stage 2 of the two-stage approach. From the container's stand-off, facing its wall: drive along the wall, first
    left then right, up to `room` m from the start each way, heading and distance to the wall held on odometry, until
    the target is seen. Odometry from the start of the search (with the run's odometry error) also gives the gate: only
    instances near the wall beside the container count (start frame: `depth` m ahead, within `reach` m to the side).
    dwell_s: hold still this long at the end of each leg (more looks for a detector that sees a small object only in
    some frames); revisit(left): one more leg, to a place along the wall."""

    def __init__(
        self, room: float, speed: float = 0.12, depth=(0.25, 0.90), reach: float = 0.85, dwell_s: float = 0.0
    ):
        self.room, self.speed, self.depth, self.reach = room, speed, depth, reach
        self.pose = np.zeros(3)  # left m, forward m, yaw deg (+ CCW) since the start
        self.legs = [room, -room]
        self.leg = 0
        self.travelled = 0.0
        self.dwell_n, self.held = round(dwell_s * FPS), 0

    def revisit(self, left: float) -> None:
        self.legs.append(float(np.clip(left, -self.room, self.room)))

    def update(self, odo_vel: np.ndarray) -> None:
        dt, a = 1.0 / FPS, math.radians(self.pose[2])
        df = (math.cos(a) * odo_vel[0] - math.sin(a) * odo_vel[1]) * dt
        dl = (math.sin(a) * odo_vel[0] + math.cos(a) * odo_vel[1]) * dt
        self.pose += [dl, df, odo_vel[2] * dt]
        self.travelled += math.hypot(dl, df)

    def to_start(self, right: float, fwd: float) -> tuple[float, float]:
        """A point of the current robot frame (right, forward) in the start frame (right, forward)."""
        a = math.radians(self.pose[2])
        return (
            math.cos(a) * right - math.sin(a) * fwd - self.pose[0],
            math.sin(a) * right + math.cos(a) * fwd + self.pose[1],
        )

    def gate(self, right: float, fwd: float, margin: float = 0.0) -> bool:
        x, y = self.to_start(right, fwd)
        return self.depth[0] - margin <= y <= self.depth[1] + margin and abs(x) <= self.reach + margin

    def __call__(self) -> dict | None:
        """The next command, None when both legs are done."""
        while self.leg < len(self.legs) and abs(self.legs[self.leg] - self.pose[0]) < 0.01:
            if self.held < self.dwell_n:
                self.held += 1
                return {
                    "x.vel": float(-2.0 * self.pose[1]),
                    "y.vel": 0.0,
                    "theta.vel": float(-2.0 * self.pose[2]),
                }
            self.leg += 1
            self.held = 0
        if self.leg >= len(self.legs):
            return None
        err = self.legs[self.leg] - self.pose[0]
        return {
            "x.vel": float(-2.0 * self.pose[1]),
            "y.vel": float(np.clip(2.0 * err, -self.speed, self.speed)),
            "theta.vel": float(-2.0 * self.pose[2]),
        }


def run_two_stage(
    sim,
    cam,
    layout,
    oid,
    container,
    max_s,
    video=None,
    view=False,
    odo_error=0.0,
    overview=False,
    floors: dict | None = None,
    room: float = 0.35,
) -> dict:
    """Oracle only. Stage 1: the container's stand-off (seen from anywhere), no blind leg. Stage 2: WallSearch for any
    object of the target's category near the container, then approach and the blind leg as `run_episode`."""
    t0 = time.time()
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    rest = sim.state_vector()[:5].copy()
    spec, cspec = TARGETS[oid], TARGETS[container]
    floors = floors or {}
    if not hasattr(sim, "_segmenter"):
        sim._segmenter = Segmenter(sim)
    seg = sim._segmenter
    io = EpisodeIO(sim, cam, oid, video, view, overview, render=True)
    n_max = round(max_s * FPS)
    io.arm_ramp(rest, np.array(TRAVEL_POSE), "FOLD")
    robot_mask = seg() == Segmenter.ROBOT
    # stage 1
    ctrl = Controller(alpha=0.4, stable_frames=6, goal_forward=cspec["standoff"], standoff=cspec["standoff"])
    io.estimator = OracleEstimator(
        cam, seg, container, class_size(sim, container), robot_mask, min_px=floors.get(cspec["category"])
    )
    steps0 = io.steps
    while io.steps - steps0 < n_max and ctrl.phase != "DONE":
        odo = io.odometry(odo_error)
        est = None
        if ctrl.phase not in ("FINAL", "DONE"):
            est = io.estimator(io.obs["front"], seg(), odo[2] / FPS)
        io.est = est
        io.tick(ctrl(est, odo), f"1:{container}")
    stage1 = {"done": ctrl.phase == "DONE", "time_s": round((io.steps - steps0) / FPS, 2)}
    # stage 2
    search = WallSearch(room)
    io.estimator = OracleEstimator(
        cam,
        seg,
        oid,
        class_size(sim, oid),
        robot_mask,
        min_px=floors.get(spec["category"]),
        class_level=True,
        gate=search.gate,
    )
    ctrl2 = Controller(alpha=0.4, stable_frames=6, goal_forward=spec["aim"], standoff=spec["standoff"])
    searching, hits, first_seen, yaw_src = True, 0, None, {}
    while stage1["done"] and io.steps - steps0 < n_max and ctrl2.phase != "DONE":
        odo = io.odometry(odo_error)
        search.update(odo)
        est = None
        if ctrl2.phase not in ("FINAL", "DONE"):
            est = io.estimator(io.obs["front"], seg(), odo[2] / FPS)
        io.est = est
        if est is not None:
            yaw_src[est["yaw_from"]] = yaw_src.get(est["yaw_from"], 0) + 1
            if first_seen is None:
                first_seen = {
                    "t": round(io.steps / FPS, 2),
                    "px": est["px"],
                    "range": round(math.hypot(est["forward"], est["right"]), 3),
                    "searched_m": round(search.travelled, 3),
                }
        if searching:
            hits = hits + 1 if est is not None else 0
            if hits < 3:
                cmd = search()
                if cmd is None:
                    break  # not found near the container
                io.tick(cmd, "2:SEARCH")
                continue
            searching = False
        io.tick(ctrl2(est, odo), f"2:{ctrl2.phase}")
    io.arm_ramp(np.array(TRAVEL_POSE), rest, "UNFOLD")
    io.close()
    j = judge(sim, cam, layout, oid, class_level=True)
    done = ctrl2.phase == "DONE"
    success = bool(j["in_region"] and not io.contacts and done)
    reason = failure_reason(success, io.contacts, done, first_seen is not None, j["in_region"])
    if not stage1["done"] and not success:
        reason = "stage1_" + ("contact" if io.contacts else "not_reached")
    return {
        "target": oid,
        "category": spec["category"],
        "mode": "oracle",
        "strategy": "two_stage",
        "container": container,
        "success": success,
        "reason": reason,
        "in_region": j["in_region"],
        "done": done,
        "contacts": sorted(io.contacts),
        "judged_object": j["object"],
        "middle_in_region": j["middle_in_region"],
        "stage1": stage1,
        "first_seen": first_seen,  # stage 2: time s, instance px, estimated range m, distance driven searching m
        "searched_m": round(search.travelled, 3),
        "yaw_from": yaw_src,
        "yaw_rejected": io.estimator.yaw_gate.rejected,
        "final": {k: round(float(j[k]), 4) for k in ("forward", "right", "yaw_deg")},
        "error_to_aim": [round(j["forward"] - spec["aim"], 4), round(j["right"], 4)],
        "time_s": round(io.steps / FPS, 2),  # with the fold and unfold, as run_episode
        "wall_s": round(time.time() - t0, 1),
        "wall": layout["walls"][j["object"]][0],
        "start": layout["robot"],
    }


def parse_floors(items: list[str] | None) -> dict:
    """['screw=80', 'tool=400'] -> {'screw': 80, 'tool': 400} (category -> px)"""
    out = {}
    for it in items or []:
        k, v = it.split("=")
        cats = {t["category"] for t in TARGETS.values()}
        if k not in cats:
            raise ValueError(f"--floor {it}: category must be one of {sorted(cats)}")
        out[k] = int(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--mode", choices=("privileged", "oracle"), default="privileged")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--episodes", type=int, default=5, help="Episodes per target.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument(
        "--odo-error", type=float, default=0.0, help="Scale error of the wheel odometry (e.g. 0.03)."
    )
    ap.add_argument(
        "--layout", choices=("free", "paired"), default="free", help="paired: arena.pairing groups."
    )
    ap.add_argument(
        "--strategy",
        choices=("direct", "two_stage"),
        default="direct",
        help="two_stage (oracle, paired layout): the target's container first, then search beside it.",
    )
    ap.add_argument(
        "--floor",
        nargs="*",
        metavar="CATEGORY=PX",
        help="Detection floor per category (screw, marker, tool, container): an instance is seen only with at least "
        "this many pixels. Default: the configs' seen_at_reset floors (screw 20, others 200).",
    )
    ap.add_argument(
        "--class-level", action="store_true", help="Any object of the target's category is the target."
    )
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument("--video-overview", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.strategy == "two_stage" and (args.mode != "oracle" or args.layout != "paired"):
        ap.error("--strategy two_stage needs --mode oracle --layout paired")
    floors = parse_floors(args.floor)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)
    rng = np.random.default_rng(args.seed)
    cams = ("front", "overview") if args.video_overview else ("front",)
    results = []
    with ParaFlexLeKiwiSim(args.config, cameras=cams, view=args.view) as sim:
        cam = FrontCamera(sim)
        sim._arena_fps = footprints(sim)
        sim._arena_heights = _heights(sim)
        pair = pairing(sim.cfg)
        try:
            for oid in args.targets:
                for ep in range(args.episodes):
                    layout = sample_arena_layout(sim, rng, paired=args.layout == "paired")
                    if layout is None:
                        logging.warning("%s %02d: no layout found", oid, ep)
                        continue
                    video = args.video_dir / f"{oid}_{ep:02d}.mp4" if args.video_dir else None
                    common = {
                        "video": video,
                        "view": args.view,
                        "odo_error": args.odo_error,
                        "overview": args.video_overview,
                        "floors": floors,
                    }
                    if args.strategy == "two_stage":
                        container = pair["partner"].get(oid)
                        if container is None:
                            raise ValueError(f"{oid} is in no pairing group")
                        r = run_two_stage(
                            sim,
                            cam,
                            layout,
                            oid,
                            container,
                            args.max_seconds,
                            room=pair["search_room"],
                            **common,
                        )
                    else:
                        r = run_episode(
                            sim,
                            cam,
                            layout,
                            oid,
                            args.mode,
                            args.max_seconds,
                            class_level=args.class_level,
                            **common,
                        )
                    r["episode"] = ep
                    r["layout"] = args.layout
                    results.append(r)
                    logging.info(
                        "%-22s %02d: %s %-13s final %s contacts %s %.1fs",
                        oid,
                        ep,
                        "OK " if r["success"] else "FAIL",
                        r["reason"],
                        r["final"],
                        r["contacts"],
                        r["time_s"],
                    )
        except KeyboardInterrupt:
            logging.info("stopped; %d episodes finished", len(results))
    summary = {}
    for oid in args.targets:
        rs = [r for r in results if r["target"] == oid]
        if rs:
            reasons: dict[str, int] = {}
            for r in rs:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            summary[oid] = {
                "success": f"{sum(r['success'] for r in rs)}/{len(rs)}",
                "in_region": sum(r["in_region"] for r in rs),
                "with_contact": sum(bool(r["contacts"]) for r in rs),
                "median_time_s": float(np.median([r["time_s"] for r in rs])),
                "middle_in_region": sum(r["middle_in_region"] for r in rs),
                "reasons": reasons,
            }
            fin = [r["est_error_at_final"] for r in rs if r.get("est_error_at_final")]
            if fin:
                summary[oid]["est_error_at_final_median_abs"] = np.round(
                    np.median(np.abs(fin), 0), 4
                ).tolist()
    head = {
        "mode": args.mode,
        "odo_error": args.odo_error,
        "layout": args.layout,
        "strategy": args.strategy,
        "class_level": args.class_level or args.strategy == "two_stage",
        "floors": floors,
        "seed": args.seed,
    }
    print(json.dumps({**head, "summary": summary}, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**head, "summary": summary, "episodes": results}, indent=1))


def _heights(sim) -> dict[str, float]:
    """Object heights from the exported collision geometry."""
    import json as _json  # noqa: PLC0415

    from build_scene import bbox_of  # noqa: PLC0415
    from paraflex_config import ASSETS  # noqa: PLC0415

    man = _json.loads((ASSETS / "generated" / "manifest.json").read_text())
    out = {}
    for oid, o in sim.cfg["objects"].items():
        mo = man["objects"].get(o.get("usd"))
        if mo:
            geoms = [g for b in mo["bodies"] for g in b["geoms"] if g["collision"]]
            out[oid] = float(bbox_of(geoms)[1][2])
    return out


if __name__ == "__main__":
    main()
