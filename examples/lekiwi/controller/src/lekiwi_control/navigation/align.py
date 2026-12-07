"""View alignment before a VLA call: bring the object to where it was at the start of the real demonstrations.

The seat table (navigation/slots.py) gets the robot to within a few cm of the object on odometry; seat placement and
odometry errors remain. Before every pick (arm at home) the WRIST camera, before every place (arm at carry) the FRONT
camera looks: the object's box is turned into a floor point (pinhole models, core/align_config.py) and compared with
the target point (the median of the real demos). If it is off by more than `tol_m` (in the real demos the object
starts 4-5 cm from the median, 75 % within 6-7 cm: smaller errors are left to the VLA), the base moves it there: too
far - turn about the centre onto the target's bearing, then drive forward; too close - back straight first (along
the line it drove in on: the camera rule), then turn. Up to `max_iters` look-move rounds.

No match (not detected, or farther than `gate_m` from the target point) = no move: the VLA runs from where the seat
table put the robot, as without alignment. Detections run only while the robot stands still (one detector call per
frame, tens of ms), not every control tick.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

import numpy as np

from ..core.align_config import AlignConfig, AlignTarget, CameraModelConfig
from .motion import drive_straight, turn_to


class Pinhole:
    """Pixel (normalized) -> point on a horizontal plane, in the controller's base frame (x forward, y left)."""

    def __init__(self, c: CameraModelConfig) -> None:
        self.w, self.h, self.f = c.w, c.h, c.f
        self.r, self.t, self.root_z = np.array(c.r, float), np.array(c.t, float), c.root_z

    def ground(self, u: float, v: float, z: float = 0.0) -> tuple[float, float] | None:
        px, py = u * self.w, v * self.h
        d = self.r @ np.array([(px - self.w / 2) / self.f, -(py - self.h / 2) / self.f, -1.0])
        if abs(d[2]) < 1e-6:
            return None
        s = ((z - self.root_z) - self.t[2]) / d[2]  # the plane may be above the camera (white bin rim): ray upward
        if s <= 0:
            return None
        p = self.t + s * d            # sim base frame: x right, y forward
        return float(p[1]), float(-p[0])

    def pixel(self, fwd: float, left: float, z: float = 0.0) -> tuple[float, float] | None:
        """Inverse of ground (tests, overlays)."""
        p = np.array([-left, fwd, z - self.root_z]) - self.t
        c = self.r.T @ p
        if c[2] > -1e-6:
            return None
        return (self.w / 2 + self.f * c[0] / -c[2]) / self.w, (self.h / 2 - self.f * c[1] / -c[2]) / self.h


def box_point(box: tuple[float, float, float, float], point: str) -> tuple[float, float]:
    u0, v0, u1, v1 = box
    return ((u0 + u1) / 2, v0) if point == "top" else ((u0 + u1) / 2, (v0 + v1) / 2)


def target_point(tgt: AlignTarget, cam: Pinhole) -> tuple[float, float]:
    p = cam.ground(tgt.u, tgt.v, tgt.z)
    if p is None:
        raise ValueError(f"target pixel ({tgt.u}, {tgt.v}) does not meet the floor")
    return p


def pick_match(dets: list[dict[str, Any]], tgt: AlignTarget, cam: Pinhole, cfg: AlignConfig,
               goal: tuple[float, float]) -> tuple[float, float, dict[str, Any]] | None:
    """The highest-scoring detection within gate_m of the target point, as (fwd, left, detection)."""
    best = None
    for d in dets:
        if float(d.get("score", 1.0)) < cfg.min_score:
            continue
        u, v = box_point(tuple(d["box"]), tgt.point)
        if tgt.camera == "wrist" and u > cfg.wrist_mask_u_min:
            continue
        p = cam.ground(u, v, tgt.z)
        if p is None:
            continue
        e = math.hypot(p[0] - goal[0], p[1] - goal[1])
        sc = float(d.get("score", 1.0))
        if e <= cfg.gate_m and (best is None or sc > best[0]):
            best = (sc, p, d)
    return None if best is None else (best[1][0], best[1][1], best[2])


def move_for(obj: tuple[float, float], goal: tuple[float, float], cfg: AlignConfig) -> tuple[str, float, float]:
    """(order, turn rad, drive m) that brings the object at `obj` to `goal` (both base frame), clamped to
    max_turn_deg / max_drive_m. Too far: turn about the base centre onto the goal's bearing, then drive forward the
    range difference (into what the camera sees). Too close: back straight first, along the line just driven in on
    (camera rule), until the object is at the goal's range, then turn."""
    lim = math.radians(cfg.max_turn_deg)
    rg = math.hypot(*goal)
    if math.hypot(*obj) >= rg or abs(obj[1]) >= rg:
        order, drive = "turn_drive", math.hypot(*obj) - rg
        turn = math.atan2(obj[1], obj[0]) - math.atan2(goal[1], goal[0])
    else:
        order, drive = "drive_turn", obj[0] - math.sqrt(rg * rg - obj[1] * obj[1])
        turn = math.atan2(obj[1], obj[0] - drive) - math.atan2(goal[1], goal[0])
    return order, max(-lim, min(lim, turn)), max(-cfg.max_drive_m, min(cfg.max_drive_m, drive))


def save_snapshot(path: str, img: Any, dets: list[dict[str, Any]], chosen: dict[str, Any] | None, tgt: AlignTarget,
                  cfg: AlignConfig, text: str) -> None:
    """The frame of a look with every box (thin), the chosen one (thick green), the target pixel and the ignored
    gripper region (wrist). Frames are taken as RGB (as the LeKiwi client delivers them and the VLA sees them): if the
    snapshot's colours look swapped, the camera stream is BGR."""
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        return
    from pathlib import Path  # noqa: PLC0415

    bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if tgt.camera == "wrist":
        x = int(cfg.wrist_mask_u_min * w)
        bgr[:, x:] = (bgr[:, x:] * 0.5).astype(np.uint8)
    for d in dets:
        u0, v0, u1, v1 = d["box"]
        big = chosen is not None and d is chosen
        col = (0, 255, 0) if big else (0, 200, 255)
        cv2.rectangle(bgr, (int(u0 * w), int(v0 * h)), (int(u1 * w), int(v1 * h)), col, 3 if big else 1)
        cv2.putText(bgr, f"{d['label']} {float(d.get('score', 1)):.2f}", (int(u0 * w), max(12, int(v0 * h) - 4)), 0,
                    0.45, col, 1)
    cv2.drawMarker(bgr, (int(tgt.u * w), int(tgt.v * h)), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(bgr, text, (6, h - 8), 0, 0.5, (255, 255, 255), 2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, bgr)


async def look(port: Any, detect: Any, tgt: AlignTarget, prompts: list[str], cam: Pinhole, cfg: AlignConfig,
               goal: tuple[float, float], snap: str | None = None, bgr: bool = False) -> dict[str, Any]:
    """`frames` detections on a still robot -> median object point, or None if fewer than min_hits matched."""
    await port.hold(cfg.settle_s)
    pts, raw = [], []
    for k in range(cfg.frames):
        if k:
            await port.hold(0.1)
        img = port.state.last_obs.get(tgt.camera)
        if img is None:
            raise RuntimeError(f"no {tgt.camera} image in the observation")
        if bgr:
            img = np.ascontiguousarray(np.asarray(img)[..., ::-1])
        if tuple(np.shape(img)[:2]) != (cam.h, cam.w):  # the model and the targets are for the dataset's frames
            return {"found": False, "hits": 0, "boxes": [],
                    "why": f"{tgt.camera} frame {tuple(np.shape(img)[:2])}, model expects {(cam.h, cam.w)}"}
        dets = await asyncio.to_thread(detect, img, prompts)
        m = pick_match(dets, tgt, cam, cfg, goal)
        if snap and k == 0:
            txt = (f"{tgt.camera}: object {m[0]:.3f} fwd {m[1]:+.3f} left, target {goal[0]:.3f} {goal[1]:+.3f}"
                   if m else f"{tgt.camera}: no match within {cfg.gate_m} m of the target")
            await asyncio.to_thread(save_snapshot, snap, img, dets, m[2] if m else None, tgt, cfg, txt)
        if m is not None:
            pts.append(m[:2])
            raw.append({"label": m[2]["label"], "score": round(float(m[2]["score"]), 3),
                        "box": [round(float(v), 4) for v in m[2]["box"]]})
    if len(pts) < min(cfg.min_hits, cfg.frames):
        return {"found": False, "hits": len(pts), "boxes": raw}
    med = np.median(np.array(pts), 0)
    return {"found": True, "hits": len(pts), "obj": (float(med[0]), float(med[1])), "boxes": raw}


async def align_view(port: Any, detect: Any, key: str, prompts: list[str], cfg: AlignConfig,
                     circle_cfg: Any, frames_bgr: bool = False) -> dict[str, Any]:
    """Look-move rounds for target `key` ("pick/<category>" or "place/<category>"). Returns a report; never raises
    for a missing detection (no move)."""
    tgt = cfg.targets[key]
    cam = Pinhole(cfg.cameras[tgt.camera])
    goal = target_point(tgt, cam)
    prompts = tgt.prompts or prompts
    rounds = []
    status = "not_found"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for i in range(cfg.max_iters):
        snap = (f"{cfg.snapshot_dir}/{stamp}_{key.replace('/', '-')}_r{i + 1}.jpg" if cfg.snapshot_dir else None)
        seen = await look(port, detect, tgt, prompts, cam, cfg, goal, snap, frames_bgr)
        r: dict[str, Any] = {"hits": seen["hits"], "boxes": seen["boxes"], **({"why": seen["why"]} if "why" in seen else {}),
                             **({"snapshot": snap} if snap else {})}
        rounds.append(r)
        if not seen["found"]:
            status = "not_found" if len(rounds) == 1 else status
            break
        obj = seen["obj"]
        err = math.hypot(obj[0] - goal[0], obj[1] - goal[1])
        r.update(obj_m=[round(v, 4) for v in obj], err_m=round(err, 4))
        if err <= cfg.tol_m:
            status = "ok" if len(rounds) == 1 else "aligned"
            break
        order, turn, drive = move_for(obj, goal, cfg)
        r.update(order=order, turn_deg=round(math.degrees(turn), 2), drive_m=round(drive, 4))
        for step in order.split("_"):
            if step == "turn" and abs(turn) > math.radians(0.5):
                await turn_to(port, port.latest().odom.yaw + turn, circle_cfg, 0.5)
            elif step == "drive" and abs(drive) > 0.003:
                await drive_straight(port, drive, cfg.speed_m_s)
        status = "moved"
    return {"target": key, "camera": tgt.camera, "goal_m": [round(v, 4) for v in goal], "status": status,
            "rounds": rounds}
