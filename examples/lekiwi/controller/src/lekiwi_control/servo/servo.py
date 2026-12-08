"""Look, approach and pixel servo on a LiveCirclePort (real LeKiwi, armed).

Every move is look-then-move: the base stops, settles, the detector runs on `scan.frames` frames off the event loop
(detections must be in all of them), then one bounded `turn_to` / `drive_straight` on odometry. Never detection while
moving: no motion blur, and the backend's 0.2 s observation-age gate never waits on the detector.

Pixel servo: the goal is a pixel of the demo frames. The step comes from a 2x2 image Jacobian (pixel per metre driven
and per turn), first from the camera model at the goal pixel, then corrected after every move from what the pixel
actually did (Broyden). If the error grows after moves `servo.diverge_count` times in a row the servo stops with
ServoError: a wrong sign (wrist camera orientation is unverified on the robot) must not drive the robot away.
Turns before forward drives, backward drives before turns (camera rule: back only along the line just driven).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry2d import Pose2, to_frame, wrap
from ..navigation.align import Pinhole
from ..navigation.motion import drive_straight, turn_to
from .config import PixelGoal, ServoConfig
from .vision import (
    Det,
    WorldMap,
    annotate,
    area,
    colour_boxes,
    confirm,
    floor_item,
    floor_pos,
    in_container,
    jacobian,
    to_world,
    typed,
)

FRAME_SHAPE = (480, 640, 3)
YAW_SCALE = 0.3  # m: turns enter the Jacobian as the arc at this radius


class ServoError(Exception):
    """Stop the mission: something systematic is wrong (servo diverging, wrong frame size)."""


class RunLog:
    """logs/servo/<stamp>/: events.jsonl (one JSON object per line) and an annotated jpg per look."""

    def __init__(self, root: str | Path | None) -> None:
        self.dir = Path(root) if root else None
        self.n = 0
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **data: Any) -> None:
        rec = {"t": round(time.time(), 3), "kind": kind, **data}
        print(f"[servo] {kind}: {json.dumps(data, default=str)}", flush=True)
        if self.dir is not None:
            with open(self.dir / "events.jsonl", "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    def snap(self, name: str, img_bgr: np.ndarray) -> str | None:
        self.n += 1
        if self.dir is None:
            return None
        import cv2  # noqa: PLC0415

        path = self.dir / f"{self.n:04d}_{name}.jpg"
        cv2.imwrite(str(path), img_bgr)
        return str(path)


@dataclass
class Look:
    pose: Pose2
    dets: list[Det]
    images: dict[str, np.ndarray]

    def items(self, cam: str, cfg: ServoConfig, category: str | None = None) -> list[Det]:
        """Items that may lie on the floor and are not in a box, on camera `cam`."""
        boxes = [d for d in self.dets if d.kind == "container"]
        return [d for d in self.dets if d.cam == cam and d.kind == "item" and floor_item(d, cfg)
                and not in_container(d, boxes, cfg.container_max_area) and (category is None or d.category == category)]

    def boxes(self, cam: str, label: str | None = None, max_area: float = 0.6) -> list[Det]:
        return [d for d in self.dets if d.cam == cam and d.kind == "container" and (label is None or d.label == label)
                and area(d.box) <= max_area]


class Eyes:
    """Looks through both cameras while the base stands still; keeps the map of sightings up to date."""

    def __init__(self, port: Any, detector: Any, cfg: ServoConfig, log: RunLog) -> None:
        self.port, self.detector, self.cfg, self.log = port, detector, cfg, log
        self.cams = {k: Pinhole(v) for k, v in cfg.cameras.items()}
        self.map = WorldMap(cfg)

    async def look(self, tag: str, holding: bool = False) -> Look:
        c = self.cfg.scan
        await self.port.hold(c.settle_s)
        frames: list[list[Det]] = []
        images: dict[str, np.ndarray] = {}
        for k in range(c.frames):
            if k:
                await self.port.act(0.0, 0.0, 0.0)
            obs = self.port.state.last_obs
            images = {}
            for cam in ("front", "wrist"):
                img = obs.get(cam)
                if img is None:
                    raise ServoError(f"no {cam} image in the observation")
                img = np.asarray(img)
                if img.shape != FRAME_SHAPE:
                    raise ServoError(f"{cam} frame {img.shape}, expected {FRAME_SHAPE}: start the host as in Note.md "
                                     "(640x480, rotation 0); the goals and camera models are for those frames")
                images[cam] = img
            raw = await asyncio.to_thread(self.detector.detect_many, [images["front"], images["wrist"]])
            front = typed(raw[0], "front", self.cfg)
            front += colour_boxes(images["front"], "front", self.cfg, {d.label for d in front if d.kind == "container"})
            frames.append(front + typed(raw[1], "wrist", self.cfg))
        look = Look(self.port.latest().odom, confirm(frames), images)
        self._remember(look, holding)
        return look

    def _remember(self, look: Look, holding: bool) -> None:
        for d in look.dets:
            if d.kind == "container":
                if d.cam != "front" or d.box[3] >= self.cfg.approach.box_far_v:
                    continue  # bottom edge cut off: no floor position
            elif holding or d not in look.items(d.cam, self.cfg):
                continue
            p = floor_pos(d, self.cams)
            if p is not None:
                self.map.add(d, to_world(look.pose, p))

    def snap(self, look: Look, name: str, text: str, goal: PixelGoal | None = None, target: Det | None = None) -> None:
        self.log.snap(name, annotate(look.images, look.dets, text, self.cfg, goal, target))


async def turn_by(port: Any, dyaw: float, tol_deg: float) -> None:
    """Turn by dyaw (rad); small turns (< 3 deg) end within 0.5 deg (min_wz 4 deg/s at 10 Hz = 0.4 deg a tick)."""
    deg = abs(math.degrees(dyaw))
    tol = min(tol_deg, 0.5) if deg < 3.0 else tol_deg
    if deg > tol:
        await turn_to(port, wrap(port.latest().odom.yaw + dyaw), port.cfg, tol_deg=tol)


async def drive(port: Any, dist: float, speed: float) -> None:
    if abs(dist) >= 0.005:
        await drive_straight(port, dist, speed)


async def move(port: Any, dx: float, dyaw: float, cfg: ServoConfig) -> tuple[float, float]:
    """Turn then drive forward, or drive backward then turn. Returns the move odometry measured (dx along the
    starting heading, dyaw)."""
    p0 = port.latest().odom
    tol = cfg.approach.turn_tol_deg
    speed = port.cfg.max_speed_m_s
    if dx < 0:
        await drive(port, dx, port.cfg.back_speed_m_s)
        await turn_by(port, dyaw, tol)
    else:
        await turn_by(port, dyaw, tol)
        await drive(port, dx, speed)
    p1 = port.latest().odom
    return to_frame(p0, (p1.x, p1.y))[0], wrap(p1.yaw - p0.yaw)


async def pixel_servo(eyes: Eyes, goal: PixelGoal, pick: Callable[[Look, np.ndarray | None], Det | None], tag: str,
                      holding: bool = False) -> dict[str, Any]:
    """Bring the detection chosen by `pick(look, predicted_pixel)` to `goal` (pixels). Status at_goal | not_found |
    max_iters; ServoError when the error keeps growing."""
    cfg, port = eyes.cfg, eyes.port
    sc = cfg.servo
    jac = jacobian(eyes.cams[goal.camera], goal, YAW_SCALE)
    if jac is None or abs(np.linalg.det(jac)) < 1e-6:
        raise ServoError(f"{tag}: camera model gives no usable Jacobian at goal ({goal.u}, {goal.v})")
    sign0 = np.sign(np.linalg.det(jac))
    rounds: list[dict[str, Any]] = []
    prev_e: np.ndarray | None = None
    prev_m: np.ndarray | None = None
    predicted: np.ndarray | None = None
    grew = 0
    for it in range(sc.max_iters + 1):
        look = await eyes.look(f"{tag}{it}", holding)
        det = pick(look, predicted)
        if det is None:
            eyes.snap(look, f"{tag}_r{it}_lost", f"{tag} round {it}: target not found", goal)
            return {"status": "not_found", "rounds": rounds}
        px = np.array(det.point(goal.point))
        e = px - np.array([goal.u, goal.v])
        tols = np.array(goal.tols())
        err = float(np.max(np.abs(e) / tols))  # <= 1: at goal
        r: dict[str, Any] = {"round": it, "label": det.label, "px": px.round(3).tolist(), "err": round(err, 2)}
        rounds.append(r)
        if err <= 1.0:
            eyes.snap(look, f"{tag}_r{it}_ok", f"{tag} round {it}: {det.label} at goal (err {err:.3f})", goal, det)
            return {"status": "at_goal", "rounds": rounds, "det": det}
        if prev_e is not None and prev_m is not None:
            if err > float(np.max(np.abs(prev_e) / tols)) * sc.diverge_ratio + 0.2:
                grew += 1
                if grew >= sc.diverge_count:
                    eyes.snap(look, f"{tag}_r{it}_diverged", f"{tag}: error grew {grew}x - stopped", goal, det)
                    raise ServoError(f"{tag}: pixel error grew after {grew} moves in a row ({rounds}): the camera "
                                     "direction or the goal is wrong; not moving further")
            else:
                grew = 0
            if float(np.linalg.norm(prev_m)) > 1e-3:  # Broyden: make jac reproduce the pixel change just seen
                jac_new = jac + np.outer((e - prev_e) - jac @ prev_m, prev_m) / float(prev_m @ prev_m)
                if np.sign(np.linalg.det(jac_new)) == sign0 and abs(np.linalg.det(jac_new)) > 1e-6:
                    jac = jac_new
        if it == sc.max_iters:
            eyes.snap(look, f"{tag}_r{it}_max", f"{tag}: not at goal after {it} moves (err {err:.3f})", goal, det)
            return {"status": "max_iters", "rounds": rounds, "det": det}
        e_cmd = np.where(np.abs(e) <= tols, 0.0, e)  # an axis already within its tolerance is left alone
        step = -sc.gain * np.linalg.solve(jac, e_cmd)
        dx = float(np.clip(step[0], -sc.max_drive_m, sc.max_drive_m))
        dyaw = float(np.clip(step[1] / YAW_SCALE, -math.radians(sc.max_turn_deg), math.radians(sc.max_turn_deg)))
        if abs(dx) < sc.min_drive_m and abs(math.degrees(dyaw)) < sc.min_turn_deg:
            # below the motion resolution: the smallest move of the component that moves the pixel most
            if np.linalg.norm(jac[:, 1]) * abs(step[1]) > np.linalg.norm(jac[:, 0]) * abs(step[0]):
                dx, dyaw = 0.0, math.copysign(math.radians(sc.min_turn_deg), step[1])
            else:
                dx, dyaw = math.copysign(sc.min_drive_m, step[0]), 0.0
        r.update(cmd_dx=round(dx, 3), cmd_turn_deg=round(math.degrees(dyaw), 1))
        eyes.snap(look, f"{tag}_r{it}", f"{tag} round {it}: {det.label} err {err:.3f} -> drive {dx:+.3f} m, "
                  f"turn {math.degrees(dyaw):+.1f} deg", goal, det)
        mx, myaw = await move(port, dx, dyaw, cfg)
        prev_m = np.array([mx, myaw * YAW_SCALE])
        prev_e = e
        predicted = px + jac @ prev_m
        r.update(done_dx=round(mx, 3), done_turn_deg=round(math.degrees(myaw), 1))
    raise AssertionError("unreachable")


def track(category: str | None, cam: str, goal: PixelGoal, cfg: ServoConfig,
          boxes_label: str | None = None) -> Callable[[Look, np.ndarray | None], Det | None]:
    """The target of a pixel servo: an item of `category` (floor items only) or the container `boxes_label`, the
    sighting nearest the predicted pixel (first round: nearest the goal), within servo.track_gate after round 0."""

    def pick(look: Look, predicted: np.ndarray | None) -> Det | None:
        cands = look.boxes(cam, boxes_label) if boxes_label else look.items(cam, cfg, category)
        if not cands:
            return None
        ref = predicted if predicted is not None else np.array([goal.u, goal.v])
        best = min(cands, key=lambda d: float(np.linalg.norm(np.array(d.point(goal.point)) - ref)))
        if predicted is not None and float(np.linalg.norm(np.array(best.point(goal.point)) - ref)) > cfg.servo.track_gate:
            return None
        return best

    return pick


async def approach_item(eyes: Eyes, target: Any, grab_goal_base: tuple[float, float]) -> dict[str, Any]:
    """Drive toward an item sighting (odometry map) until the wrist camera sees an item on the floor.
    grab_goal_base: where the grab goal pixel lies on the floor (base frame), to aim the item at the goal's side.
    Status handoff | lost."""
    cfg, port = eyes.cfg, eyes.port
    a = cfg.approach
    creeps = 0
    p0 = port.latest().odom
    rel0 = to_frame(p0, target.xy)
    await turn_by(port, math.atan2(rel0[1], rel0[0]), a.turn_tol_deg)  # face it first: it may be out of view now
    for k in range(a.max_steps):
        look = await eyes.look(f"approach{k}")
        wrist = look.items("wrist", cfg)
        if wrist:
            eyes.snap(look, f"approach{k}_handoff", f"approach: wrist sees {[d.label for d in wrist]}", None, wrist[0])
            return {"status": "handoff", "steps": k}
        best, best_xy = None, None
        for d in look.items("front", cfg, target.category):
            p = floor_pos(d, eyes.cams)
            if p is None:
                continue
            xy = to_world(look.pose, p)
            if math.dist(xy, target.xy) <= a.gate_m and (best_xy is None or
                                                         math.dist(xy, target.xy) < math.dist(best_xy, target.xy)):
                best, best_xy = d, xy
        if best_xy is not None:
            target.xy = best_xy
        rel = to_frame(look.pose, target.xy)
        rng = math.hypot(*rel)
        if best is None and rng > a.handoff_m + 0.15:
            eyes.snap(look, f"approach{k}_lost", f"approach: {target.category} not seen ({rng:.2f} m by the map)")
            return {"status": "lost", "steps": k, "range_m": round(rng, 3)}
        aim = math.atan2(rel[1], rel[0]) - math.asin(max(-0.9, min(0.9, grab_goal_base[1] / max(rng, 1e-3))))
        if best is None or rng <= a.handoff_m:  # close but the wrist does not see it yet: creep
            if creeps >= a.creep_steps:
                eyes.snap(look, f"approach{k}_lost", "approach: wrist never saw the item")
                return {"status": "lost", "steps": k, "range_m": round(rng, 3)}
            creeps += 1
            dist = a.creep_m
        else:
            dist = min(a.max_step_m, rng - a.handoff_m + a.creep_m)
        eyes.snap(look, f"approach{k}", f"approach {target.category}: {rng:.2f} m, turn {math.degrees(aim):+.0f} deg, "
                  f"drive {dist:.2f} m", None, best)
        await move(port, dist, aim, cfg)
    return {"status": "lost", "steps": a.max_steps}


async def find_box(eyes: Eyes, label: str, holding: bool) -> Look | None:
    """Face the box `label`: turn toward its map position if known, then sweep in scan steps until the front camera
    sees it."""
    cfg, port = eyes.cfg, eyes.port
    s = eyes.map.boxes.get(label)
    if s is not None:
        p = port.latest().odom
        rel = to_frame(p, s.xy)
        await turn_by(port, math.atan2(rel[1], rel[0]), cfg.approach.turn_tol_deg)
    for _ in range(int(math.ceil(360 / cfg.scan.step_deg)) + 1):
        look = await eyes.look("find_box", holding)
        if look.boxes("front", label):
            return look
        await turn_by(port, math.radians(cfg.scan.step_deg), cfg.approach.turn_tol_deg)
    return None


async def approach_box(eyes: Eyes, label: str, goal: PixelGoal) -> dict[str, Any]:
    """Front camera: drive at the box while its bottom edge is visible (floor estimate), then pixel servo on the
    place goal. Status at_goal | not_found | max_iters."""
    cfg, port = eyes.cfg, eyes.port
    a = cfg.approach
    look = await find_box(eyes, label, holding=True)
    if look is None:
        return {"status": "not_found", "phase": "find"}
    for k in range(a.max_steps):
        boxes = look.boxes("front", label)
        if not boxes:
            eyes.snap(look, f"box{k}_lost", f"{label} lost")
            return {"status": "not_found", "phase": "far"}
        b = max(boxes, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
        if b.box[3] >= a.box_far_v:
            break  # bottom edge cut off: close; pixel servo from here
        p = floor_pos(b, eyes.cams)
        if p is None:
            break
        rng = math.hypot(*p)
        dist = min(a.max_step_m, max(a.creep_m, rng - 0.30))
        aim = math.atan2(p[1], p[0])
        eyes.snap(look, f"box{k}", f"{label}: near edge {rng:.2f} m, turn {math.degrees(aim):+.0f}, drive {dist:.2f}",
                  goal, b)
        await move(port, dist, aim, cfg)
        look = await eyes.look(f"box{k + 1}", holding=True)
    res = await pixel_servo(eyes, goal, track(None, "front", goal, cfg, boxes_label=label), f"place_{label}",
                            holding=True)
    return res
