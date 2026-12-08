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
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry2d import Pose2, to_frame, wrap
from ..navigation.align import Pinhole
from ..navigation.motion import ACCEL_M_S2, ACCEL_WZ_DEG_S2, NavError, drive_straight, turn_to
from .config import PixelGoal, ServoConfig
from .vision import (
    Det,
    WorldMap,
    annotate,
    area,
    box_middle,
    colour_boxes,
    confirm,
    floor_item,
    floor_pos,
    in_container,
    iou,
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
        self.recent: deque[dict[str, Any]] = deque(maxlen=300)  # for the dashboard
        self.look: Any = None                                   # the last Look (dashboard)
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **data: Any) -> None:
        rec = {"t": round(time.time(), 3), "kind": kind, **data}
        self.recent.append(json.loads(json.dumps(rec, default=str)))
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

    rerun = False  # run_servo.py --display_data=true

    def show(self, dets: list[Det], pickable: list[Det]) -> None:
        """Rerun: YOLO boxes over the live `front` / `wrist` images; items it would grab coloured, the rest grey."""
        if not self.rerun:
            return
        import rerun as rr  # noqa: PLC0415

        w, h = FRAME_SHAPE[1], FRAME_SHAPE[0]
        for cam in ("front", "wrist"):
            ds = [d for d in dets if d.cam == cam]
            rr.log(f"{cam}/yolo", rr.Boxes2D(
                array=np.array([[d.box[0] * w, d.box[1] * h, d.box[2] * w, d.box[3] * h] for d in ds]).reshape(-1, 4),
                array_format=rr.Box2DFormat.XYXY, labels=[f"{d.label} {d.score:.2f}" for d in ds],
                colors=[(0, 120, 255) if d.kind == "container" else (0, 220, 0) if d in pickable else (150, 150, 150)
                        for d in ds]))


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
        self.past: deque[tuple[Pose2, bool, list[Det]]] = deque(maxlen=cfg.scan.own_history)
        self.own: dict[bool, list[Det]] = {False: [], True: []}  # robot parts found so far, per arm state

    async def _detect(self) -> tuple[Pose2, dict[str, np.ndarray], list[Det]]:
        """The newest frame pair, its odometry pose (taken together, before detecting) and its detections."""
        obs, pose = self.port.state.last_obs, self.port.latest().odom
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
        return pose, images, front + typed(raw[1], "wrist", self.cfg)

    def _seen(self, look: Look, holding: bool, hits: int) -> Look:
        look.dets = self._not_own(look, holding)
        self.log.look = look
        self.log.show(look.dets, look.items("front", self.cfg) + look.items("wrist", self.cfg))
        self._remember(look, holding, hits)
        return look

    def _not_own(self, look: Look, holding: bool) -> list[Det]:
        """Drops detections that move with the base: parts of the robot (real runs 2026-12-09: the raised gripper in
        the front camera read as green_box and chased for a minute; a wrist `screw` at the same pixel in three places
        of the arena). Once found, such a box is dropped for the rest of the mission (per arm state)."""
        c, own = self.cfg.scan, self.own[holding]

        def same(a: Det, b: Det) -> bool:
            return a.cam == b.cam and a.label == b.label and iou(a.box, b.box) >= c.own_iou

        def on_robot(d: Det, o: Det, then: Pose2) -> bool:
            """d now, o at pose `then`: does it fit 'fixed on the robot' clearly better than 'fixed on the floor'?"""
            if d.box[3] >= 0.98 or o.box[3] >= 0.98:  # bottom cut off (a box filling the view): no floor point
                return False
            a, b = floor_pos(d, self.cams), floor_pos(o, self.cams)
            if a is None or b is None:  # above the horizon, not on the floor: same pixels while the base moved
                return (math.hypot(then.x - look.pose.x, then.y - look.pose.y) >= c.own_moved_m
                        or abs(math.degrees(wrap(then.yaw - look.pose.yaw))) >= c.own_moved_deg)
            floor = to_frame(look.pose, to_world(then, b))  # where it would be now, lying still on the floor
            # driving straight at a box keeps its pixel box alike: the base must have moved that point own_moved_m
            return math.dist(b, floor) >= c.own_moved_m and math.dist(a, b) < math.dist(a, floor) / 3

        keep = []
        for d in look.dets:
            if any(same(d, o) for o in own):
                continue
            if any(h == holding and any(same(d, o) and on_robot(d, o, p) for o in dets) for p, h, dets in self.past):
                own.append(d)
                self.log.event("own_part", cam=d.cam, label=d.label, box=[round(v, 3) for v in d.box],
                               holding=holding)
                continue
            keep.append(d)
        self.past.append((look.pose, holding, look.dets))
        return keep

    async def look(self, tag: str, holding: bool = False) -> Look:
        """Base still (settle), detections confirmed over scan.frames frame pairs."""
        c = self.cfg.scan
        await self.port.hold(c.settle_s)
        frames: list[list[Det]] = []
        images: dict[str, np.ndarray] = {}
        for k in range(c.frames):
            if k:
                await self.port.act(0.0, 0.0, 0.0)
            _, images, dets = await self._detect()
            frames.append(dets)
        return self._seen(Look(self.port.latest().odom, confirm(frames), images), holding, c.frames)

    async def glance(self, holding: bool = False) -> Look:
        """One frame pair while the base may be moving (no settle, no confirmation): for tracking on the move."""
        pose, images, dets = await self._detect()
        return self._seen(Look(pose, dets, images), holding, 1)

    def _remember(self, look: Look, holding: bool, hits: int) -> None:
        for d in look.dets:
            if d.kind == "container":
                if d.cam != "front" or d.box[3] >= self.cfg.approach.box_far_v:
                    continue  # bottom edge cut off: no floor position
            elif holding or d not in look.items(d.cam, self.cfg):
                continue
            r = None
            if d.kind == "container":
                m = box_middle(d, self.cams)
                p, r = m if m is not None else (None, None)
            else:
                p = floor_pos(d, self.cams)
            xy = to_world(look.pose, p) if p is not None else None
            # beyond the arena (2026-12-09: `screw` on room furniture through the arena's open side, mapped 3 m out)
            if xy is not None and math.hypot(*xy) <= self.cfg.map_max_m:
                self.map.add(d, xy, hits, r)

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


async def spin_scan(eyes: Eyes, found: Callable[[], bool], view_deg: float) -> tuple[bool, list[Look]]:
    """Turn left at scan.spin_wz_deg_s without stopping, detecting on every new frame pair, until found() or one full
    turn. Returns (found, a look every view_deg turned: for the judge's field check)."""
    port, c = eyes.port, eyes.cfg.scan
    t0, last = port.latest().t, port.latest().odom.yaw
    turned = wz = 0.0
    views: list[Look] = []
    task: asyncio.Future | None = None
    try:
        while True:
            if task is None:
                task = asyncio.ensure_future(eyes.glance())
            elif task.done():
                look, task = task.result(), None
                if turned >= len(views) * view_deg:
                    views.append(look)
                if found():
                    return True, views
            if turned >= 360.0:
                return False, views
            p = port.latest()
            if p.t - t0 > 2 * 360.0 / c.spin_wz_deg_s + 5:
                raise NavError(f"sweep turn stalled ({turned:.0f} deg turned)")
            wz = min(c.spin_wz_deg_s, wz + ACCEL_WZ_DEG_S2 * port.dt)
            p = await port.act(0.0, 0.0, wz)
            turned += math.degrees(wrap(p.odom.yaw - last))
            last = p.odom.yaw
    finally:
        if task is not None:
            task.cancel()
        while wz > 0.5:  # brake instead of stopping dead
            wz = max(0.0, wz - ACCEL_WZ_DEG_S2 * port.dt)
            await port.act(0.0, 0.0, wz)


async def track_drive(eyes: Eyes, xy: tuple[float, float], update: Callable[[Look], Any], stop_m: float,
                      holding: bool = False) -> str:
    """Drive at the floor point `xy` (odometry) without stopping to look: turn and drive blended, accelerations
    limited, while the detector runs on every new frame pair. `update(look)` returns a refreshed xy, None (not seen
    this time) or "done". Returns "done", "near" (within stop_m) or "lost" (no sighting for approach.lost_s)."""
    port, a, c = eyes.port, eyes.cfg.approach, eyes.port.cfg
    t0 = t_seen = port.latest().t
    v = wz = 0.0
    blocked = 0
    task: asyncio.Future | None = None
    status = "lost"
    try:
        while True:
            if task is None:
                task = asyncio.ensure_future(eyes.glance(holding))
            elif task.done():
                r = update(task.result())
                task = None
                if r == "done":
                    status = "done"
                    break
                if r is not None:
                    xy, t_seen = r, port.latest().t
            p = port.latest()
            rel = to_frame(p.odom, xy)
            rng, aim = math.hypot(*rel), math.atan2(rel[1], rel[0])
            if rng <= stop_m:
                status = "near"
                break
            if p.t - t_seen > a.lost_s or p.t - t0 > a.track_timeout_s:
                break
            v_goal = 0.0 if abs(math.degrees(aim)) > a.drive_turn_deg else \
                min(c.max_speed_m_s, math.sqrt(2 * ACCEL_M_S2 * (rng - stop_m)))
            v = min(v_goal, v + ACCEL_M_S2 * port.dt) if v_goal > v else max(v_goal, v - 2 * ACCEL_M_S2 * port.dt)
            wz_goal = max(-c.scan_wz_deg_s, min(c.scan_wz_deg_s, math.degrees(c.k_yaw * aim)))
            wz += max(-ACCEL_WZ_DEG_S2 * port.dt, min(ACCEL_WZ_DEG_S2 * port.dt, wz_goal - wz))
            p = await port.act(v, 0.0, wz)
            blocked = blocked + 1 if "keep_in_stop" in p.guard_reasons else 0
            if blocked > 5:
                raise NavError("keep-in boundary reached while tracking")
    finally:
        if task is not None:
            task.cancel()
        while v > 1e-3 or abs(wz) > 0.5:  # brake instead of stopping dead
            v, wz = max(0.0, v - 2 * ACCEL_M_S2 * port.dt), wz * 0.5
            await port.act(v, 0.0, wz)
    return status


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

    def follow(look: Look) -> Any:
        if look.items("wrist", cfg):
            return "done"
        xs = [to_world(look.pose, p) for d in look.items("front", cfg, target.category)
              if (p := floor_pos(d, eyes.cams)) is not None]
        xs = [xy for xy in xs if math.dist(xy, target.xy) <= a.gate_m]
        if xs:
            target.xy = min(xs, key=lambda xy: math.dist(xy, target.xy))
            return target.xy
        return None

    # on to where the grab goal lies on the floor: the wrist sees the item on the way ("done"), the front loses it
    # below ~0.35 m and odometry carries the rest
    moved = await track_drive(eyes, target.xy, follow, max(a.creep_min_m, grab_goal_base[0]))
    eyes.log.event("track", what=target.category, status=moved)
    if moved == "lost":
        return {"status": "lost", "steps": 0, "phase": "track"}
    # "done" (the wrist sees an item) or "near": the still looks below confirm it, creep if needed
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
            if creeps >= a.creep_steps or rng < a.creep_min_m:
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
    cfg = eyes.cfg
    a = cfg.approach
    look = await find_box(eyes, label, holding=True)
    if look is None:
        return {"status": "not_found", "phase": "find"}

    def near_edge(lk: Look) -> Any:  # floor point of the box's near edge; "done" once that edge is cut off (close)
        boxes = lk.boxes("front", label)
        if not boxes:
            return None
        b = max(boxes, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
        p = floor_pos(b, eyes.cams) if b.box[3] < a.box_far_v else None
        return "done" if p is None else to_world(lk.pose, p)

    start = near_edge(look)
    if start != "done":
        eyes.snap(look, "box_track", f"{label}: drive at its near edge on the move", goal)
        moved = await track_drive(eyes, start, near_edge, 0.30, holding=True)
        eyes.log.event("track", what=label, status=moved)
        if moved == "lost":
            return {"status": "not_found", "phase": "far"}
    res = await pixel_servo(eyes, goal, track(None, "front", goal, cfg, boxes_label=label), f"place_{label}",
                            holding=True)
    return res
