"""Pure helpers of the visual-servo mission: typed detections, floor positions, the sorted filter, the image
Jacobian used to size servo steps, the odometry map of sightings, and annotated snapshots."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry2d import Pose2, from_frame
from ..navigation.align import Pinhole
from .config import PixelGoal, ServoConfig

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Det:
    cam: str          # front | wrist
    label: str        # YOLO class
    score: float
    box: Box          # normalized u0, v0, u1, v1
    kind: str         # item | container
    category: str     # markers | screws | tools (a container: the category it takes)

    def point(self, which: str = "centre") -> tuple[float, float]:
        u0, v0, u1, v1 = self.box
        v = {"top": v0, "bottom": v1}.get(which, (v0 + v1) / 2)
        return (u0 + u1) / 2, v


def typed(raw: list[dict[str, Any]], cam: str, cfg: ServoConfig) -> list[Det]:
    """Detector output -> Det, without the robot's own parts: the gripper (wrist: right of wrist_mask_u_min; front:
    above the floor line, where nothing standing on the floor has its bottom edge), whose bolts OWLv2 calls
    `screw`; without a screw on an arena stand foot or the bolt on its pole above (OWLv2 `stand`, real run
    2026-12-09); and without an item box lying inside a larger item of another class (real run 2026-12-09: the red
    marker's cap as `screw`)."""
    out = []
    stands = [b for d in raw if d["label"] == "stand"
              and (b := tuple(float(x) for x in d["box"]))[2] - b[0] <= cfg.stand_max_w]
    for d in raw:
        lbl = d["label"]
        if lbl in cfg.items:
            kind, cat = "item", cfg.items[lbl]
        elif lbl in cfg.containers:
            kind, cat = "container", cfg.containers[lbl]
        else:
            continue
        box = tuple(float(x) for x in d["box"])
        if (cam == "wrist" and kind == "item" and (box[0] + box[2]) / 2 >= cfg.wrist_mask_u_min) or \
                (cam == "front" and box[3] < cfg.front_floor_v_min) or \
                (kind == "item" and cat == "screws" and any(_touches(box, (s[0], s[1] - cfg.stand_above, s[2], s[3]), cfg.stand_margin)
                                          for s in stands)):
            continue
        out.append(Det(cam, lbl, float(d.get("score", 1.0)), box, kind, cat))
    return [d for d in out if not any(o.kind == "item" == d.kind and o.label != d.label and area(o.box) > 2 * area(d.box)
                                      and _inside(d.box, o.box) for o in out)]


def _touches(a: tuple[float, ...], b: tuple[float, ...], margin: float) -> bool:
    """Box a overlaps box b grown by margin on every side."""
    return a[0] < b[2] + margin and a[2] > b[0] - margin and a[1] < b[3] + margin and a[3] > b[1] - margin


def _inside(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """At least 80 % of box a lies in box b."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h >= 0.8 * max(area(a), 1e-9)


def colour_boxes(img: np.ndarray, cam: str, cfg: ServoConfig, have: set[str]) -> list[Det]:
    """Containers YOLO did not report (`have`), from their colour (cfg.colour_boxes): the largest blob's box."""
    import cv2  # noqa: PLC0415

    out = []
    hsv = None
    h, w = img.shape[:2]
    for label, rng in cfg.colour_boxes.items():
        if label in have or label not in cfg.containers:
            continue
        if hsv is None:
            hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV)
        m = cv2.inRange(hsv, np.array(rng.lo, np.uint8), np.array(rng.hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(m)
        blobs = stats[1:]
        if cam == "front":  # a box stands on the floor (real run 2026-12-09: a beige wall above it as green_box)
            blobs = blobs[blobs[:, 1] + blobs[:, 3] >= cfg.front_floor_v_min * h]
        if not len(blobs):
            continue
        x, y, bw, bh, a = (int(v) for v in blobs[int(np.argmax(blobs[:, cv2.CC_STAT_AREA]))])
        if a < cfg.colour_min_area * h * w:
            continue
        out.append(Det(cam, label, 0.5, (x / w, y / h, (x + bw) / w, (y + bh) / h), "container", cfg.containers[label]))
    return out


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def confirm(frames: list[list[Det]], min_iou: float = 0.3) -> list[Det]:
    """Detections present in every frame (same class, overlapping box), with the boxes and scores averaged.
    Single-frame flickers (a false hit on a pole, a hand) are dropped."""
    if not frames:
        return []
    out = []
    for d in frames[0]:
        group = [d]
        for other in frames[1:]:
            best = max((o for o in other if o.label == d.label and o.cam == d.cam), key=lambda o: iou(o.box, d.box),
                       default=None)
            if best is None or iou(best.box, d.box) < min_iou:
                break
            group.append(best)
        else:
            box = tuple(float(np.mean([g.box[i] for g in group])) for i in range(4))
            out.append(Det(d.cam, d.label, float(np.mean([g.score for g in group])), box, d.kind, d.category))
    return out


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def in_container(item: Det, containers: list[Det], max_area: float = 0.6) -> bool:
    """Same camera: the item's bottom edge lies inside a container's box (horizontally within it, vertically between
    its top and its bottom edge): the item is in the box, or held over it, or sticks out of it. An item on the floor
    in front of a box has its bottom edge below the box's and stays pickable. Container boxes larger than `max_area`
    of the image are ignored (YOLO on lekiwi-comp: whole-frame false green_box on the wrist floor)."""
    u = item.point()[0]
    for c in containers:
        if c.cam != item.cam or area(c.box) > max_area:
            continue
        u0, v0, u1, v1 = c.box
        if u0 <= u <= u1 and v0 - 0.02 <= item.box[3] <= v1 - 0.01:
            return True
    return False


def floor_item(item: Det, cfg: ServoConfig) -> bool:
    """Could be an item lying on the floor. Front: its bottom edge below the floor line and the box not tall (YOLO
    marks the arena's poles as red_marker, floor-to-top). Wrist: the box entirely left of the gripper (a held item
    reaches into it) and not huge (false whole-frame markers)."""
    u0, v0, u1, v1 = item.box
    if item.cam == "front":
        return v1 >= cfg.front_floor_v_min and v1 - v0 <= cfg.front_item_max_h
    return u1 <= cfg.wrist_mask_u_min + 0.05 and area(item.box) <= cfg.wrist_item_max_area


def floor_pos(det: Det, cams: dict[str, Pinhole]) -> tuple[float, float] | None:
    """(forward, left) in the base frame: front - bottom edge middle on the floor (the near side of the object; no
    height assumption); wrist (looks down) - box centre on the floor."""
    u, v = det.point("bottom" if det.cam == "front" else "centre")
    return cams[det.cam].ground(u, v, 0.0)


def box_middle(det: Det, cams: dict[str, Pinhole]) -> tuple[tuple[float, float], float | None] | None:
    """Front container -> (its middle on the floor in the base frame, its radius or None when cut off at a side): half
    its width behind the near edge, along the camera ray. The near edge alone hid a screw lying 16 cm in front of the
    white bin (real run 2026-12-09: the bin's keep-out circle was centred on its near edge)."""
    p = floor_pos(det, cams)
    if p is None:
        return None
    cam = cams[det.cam]
    c = (float(cam.t[1]), -float(cam.t[0]))  # camera on the floor plan: forward, left
    rng = math.dist(p, c)
    r = (det.box[2] - det.box[0]) * cam.w * rng / cam.f / 2
    k = (rng + r) / max(rng, 1e-6)
    mid = (c[0] + (p[0] - c[0]) * k, c[1] + (p[1] - c[1]) * k)
    return mid, (r if det.box[0] > 0.01 and det.box[2] < 0.99 else None)


def to_world(pose: Pose2, p: tuple[float, float]) -> tuple[float, float]:
    return from_frame(pose, p)


def _pixel_after(cam: Pinhole, fwd: float, left: float, z: float, dx: float, dyaw: float) -> np.ndarray | None:
    """Pixel of a fixed floor point after the robot drives dx forward and then turns dyaw (CCW, rad)."""
    f, l_ = fwd - dx, left
    c, s = math.cos(dyaw), math.sin(dyaw)
    p = cam.pixel(c * f + s * l_, -s * f + c * l_, z)
    return None if p is None else np.array(p)


def jacobian(cam: Pinhole, goal: PixelGoal, yaw_scale: float = 0.3) -> np.ndarray | None:
    """d(u, v) / d(drive m, turn rad * yaw_scale) at the goal pixel, from the camera model (2x2). The turn column is
    scaled so both columns are in metres (an arc at yaw_scale m) for the Broyden update."""
    base = cam.ground(goal.u, goal.v, goal.z)
    if base is None:
        return None
    p0 = _pixel_after(cam, base[0], base[1], goal.z, 0.0, 0.0)
    h = 1e-3
    px = _pixel_after(cam, base[0], base[1], goal.z, h, 0.0)
    pt = _pixel_after(cam, base[0], base[1], goal.z, 0.0, h / yaw_scale)
    if p0 is None or px is None or pt is None:
        return None
    return np.stack([(px - p0) / h, (pt - p0) / h], 1)


@dataclass
class Sighting:
    kind: str
    label: str
    category: str
    xy: tuple[float, float]     # odometry frame
    n: int = 1
    failures: int = 0
    done: bool = False          # item: sorted / given up / picked
    pinned: bool = False        # put there by the judge (fell next to a box): the box keep-out does not hide it
    r: float = 0.0              # container: radius (mean over the sightings not cut off at a side, rn of them)
    rn: int = 0


def _merge(s: Sighting, xy: tuple[float, float], hits: int) -> None:
    n = s.n + hits  # running mean, weighted by frames
    s.xy = ((s.xy[0] * s.n + xy[0] * hits) / n, (s.xy[1] * s.n + xy[1] * hits) / n)
    s.n = n


@dataclass
class WorldMap:
    """Sightings on the odometry map (items already in a box are never added: `in_container` per frame)."""

    cfg: ServoConfig
    items: list[Sighting] = field(default_factory=list)
    boxes: dict[str, Sighting] = field(default_factory=dict)

    def add(self, det: Det, xy: tuple[float, float], hits: int = 1, r: float | None = None) -> Sighting:
        """hits: frames behind the detection (a still look confirms scan.frames, a glance on the move 1); container:
        xy its middle, r its radius (None: unknown from this sighting)."""
        if det.kind == "container":
            s = self.boxes.get(det.label)
            if s is None:
                s = self.boxes[det.label] = Sighting("container", det.label, det.category, xy, n=hits)
            else:
                _merge(s, xy, hits)
            if r is not None:
                s.r, s.rn = (s.r * s.rn + r * hits) / (s.rn + hits), s.rn + hits
            return s
        for s in self.items:
            if s.category == det.category and math.dist(s.xy, xy) <= self.cfg.merge_radius_m:
                _merge(s, xy, hits)
                return s
        s = Sighting("item", det.label, det.category, xy, n=hits)
        self.items.append(s)
        return s

    def candidates(self) -> list[Sighting]:
        # per-frame `in_container` needs the box in the same camera; this also covers items seen without their box.
        # Glances count one frame each: as many as one still look needs before an item is a target.
        return [s for s in self.items if not s.done and (s.pinned or (s.n >= self.cfg.scan.frames and all(
            math.dist(s.xy, b.xy) > b.r + self.cfg.box_keepout_m for b in self.boxes.values())))]

    def nearest(self, pose: Pose2) -> Sighting | None:
        c = self.candidates()
        return min(c, key=lambda s: math.dist(s.xy, (pose.x, pose.y))) if c else None


COLOURS = {"markers": (255, 0, 255), "screws": (0, 200, 255), "tools": (255, 140, 0)}  # BGR


def annotate(images: dict[str, np.ndarray], dets: list[Det], text: str, cfg: ServoConfig,
             goal: PixelGoal | None = None, target: Det | None = None) -> np.ndarray:
    """front | wrist side by side (BGR, 640x480 each): every detection, the target thick, the goal cross, the
    ignored regions (wrist gripper side, front above the floor line) dimmed, a status line."""
    import cv2  # noqa: PLC0415

    tiles = []
    for cam in ("front", "wrist"):
        img = images.get(cam)
        if img is None:
            tiles.append(np.zeros((480, 640, 3), np.uint8))
            continue
        bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (640, 480))
        if cam == "wrist":
            x = int(cfg.wrist_mask_u_min * 640)
            bgr[:, x:] = (bgr[:, x:] * 0.55).astype(np.uint8)
        else:
            y = int(cfg.front_floor_v_min * 480)
            cv2.line(bgr, (0, y), (639, y), (90, 90, 90), 1)
        for d in dets:
            if d.cam != cam:
                continue
            col = (0, 255, 0) if d.kind == "container" else COLOURS.get(d.category, (255, 255, 255))
            u0, v0, u1, v1 = d.box
            thick = 3 if target is not None and d is target else 1
            cv2.rectangle(bgr, (int(u0 * 640), int(v0 * 480)), (int(u1 * 640), int(v1 * 480)), col, thick)
            cv2.putText(bgr, f"{d.label} {d.score:.2f}", (int(u0 * 640), max(12, int(v0 * 480) - 4)), 0, 0.45, col, 1)
        if goal is not None and goal.camera == cam:
            cv2.drawMarker(bgr, (int(goal.u * 640), int(goal.v * 480)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
            tu, tv = goal.tols()
            cv2.rectangle(bgr, (int((goal.u - tu) * 640), int((goal.v - tv) * 480)),
                          (int((goal.u + tu) * 640), int((goal.v + tv) * 480)), (0, 0, 255), 1)
        cv2.putText(bgr, cam, (8, 22), 0, 0.7, (0, 255, 255), 2)
        tiles.append(bgr)
    out = np.hstack(tiles)
    cv2.rectangle(out, (0, 452), (1279, 479), (0, 0, 0), -1)
    cv2.putText(out, text[:150], (8, 472), 0, 0.5, (255, 255, 255), 1)
    return out
