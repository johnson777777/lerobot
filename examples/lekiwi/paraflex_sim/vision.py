"""Camera-only perception for the navigation pipeline (nav_pipeline.py): open-vocabulary detection instead of MuJoCo's
segmentation, so the same code can run on the real LeKiwi.

- OwlSam: OWLv2 (google/owlv2-base-patch16-ensemble) boxes with per-prompt scores and the class-agnostic objectness,
  SAM2 (facebook/sam2.1-hiera-base-plus) masks for the boxes kept. The stack of the jjjff/lekiwi-all auto-labels.
- container_mask / object_candidates: the target container by its prompts; the small objects beside it by objectness
  (OWLv2 localises them well but often names them wrong; with the paired layout every small object in the search zone
  belongs to the container's category, so no class is needed), filtered by the floor size of the class.
- Track: a detection belongs to the image it came from; between detector ticks (and over its latency) the estimate is
  carried on the wheel odometry, and it is lost only after `lost_s` without a detection.
- WristCamera: the wrist camera with the arm at rest is a second fixed camera over the floor in front of the robot.
- Faults: dropped detections and false boxes, injected on purpose to test the pipeline.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from nav_box import FrontCamera

CONTAINER_PROMPTS = {
    "green_box": ["green box", "green plastic box"],
    "blue_box": ["blue box", "blue plastic box"],
    "mesh_pen_cup": ["white mesh pen cup", "white pen holder", "white wire mesh cup"],
}
SMALL_PROMPTS = [
    "screw",
    "metal bolt",
    "marker pen",
    "screwdriver",
    "utility knife",
    "hand tool",
    "small object",
]


class OwlSam:
    """OWLv2 + SAM2 on one GPU. detect(rgb) -> {'boxes' (N, 4) px x0 y0 x1 y1, 'obj' (N,), 'scores' (N, P)}, P = the
    prompts; masks(rgb, boxes) -> (K, H, W) bool."""

    OWL = "google/owlv2-base-patch16-ensemble"
    SAM = "facebook/sam2.1-hiera-base-plus"

    def __init__(self, prompts: list[str], device: str = "cuda", top: int = 60):
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            Owlv2ForObjectDetection,
            Owlv2Processor,
            Sam2Model,
            Sam2Processor,
        )

        torch.set_num_threads(1)  # the models run on the GPU; the CPU is the simulator's
        self.torch, self.device, self.top = torch, device, top
        self.prompts = list(prompts)
        self.proc = Owlv2Processor.from_pretrained(self.OWL)
        self.owl = Owlv2ForObjectDetection.from_pretrained(self.OWL).to(device).eval()
        self.text = self.proc(text=[self.prompts], return_tensors="pt").to(device)
        self.sam_proc = Sam2Processor.from_pretrained(self.SAM)
        self.sam = Sam2Model.from_pretrained(self.SAM).to(device).eval()

    def index(self, prompts: list[str]) -> list[int]:
        return [self.prompts.index(p) for p in prompts]

    def detect(self, rgb: np.ndarray) -> dict:
        from PIL import Image  # noqa: PLC0415

        torch = self.torch
        h, w = rgb.shape[:2]
        s = max(h, w)  # OWLv2 pads to a square at the bottom right
        inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.owl(
                input_ids=self.text["input_ids"],
                attention_mask=self.text["attention_mask"],
                pixel_values=inp["pixel_values"],
            )
        obj = out.objectness_logits[0].sigmoid().cpu().numpy()
        sc = out.logits[0].sigmoid().cpu().numpy()
        bx = out.pred_boxes[0].cpu().numpy() * s  # cx cy w h
        keep = np.argsort(-np.maximum(obj, sc.max(1)))[: self.top]
        b = bx[keep]
        boxes = np.stack(
            [b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1
        )
        boxes = np.clip(boxes, 0, [w, h, w, h])
        return {"boxes": boxes, "obj": obj[keep], "scores": sc[keep]}

    def masks(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        from PIL import Image  # noqa: PLC0415

        if not len(boxes):
            return np.zeros((0, *rgb.shape[:2]), bool)
        inp = self.sam_proc(
            images=Image.fromarray(rgb),
            input_boxes=[[[float(v) for v in b] for b in boxes]],
            return_tensors="pt",
        ).to(self.device)
        with self.torch.no_grad():
            o = self.sam(**inp, multimask_output=False)
        # Under WSL, with MuJoCo's EGL rendering in the same process, a call that waits for the GPU sometimes never
        # returns (here, and in OWLv2's text encoder): nav_pipeline.py runs every episode under a watchdog
        m = self.sam_proc.post_process_masks(o.pred_masks, inp["original_sizes"])[0][:, 0]
        return m.cpu().numpy() > 0


def nms(boxes: np.ndarray, score: np.ndarray, iou: float = 0.5) -> list[int]:
    order, keep = list(np.argsort(-score)), []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if box_iou(boxes[i], boxes[j]) < iou]
    return keep


def box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return float(i / u) if u > 0 else 0.0


def covered(small, big) -> float:
    """Share of box `small` inside box `big`."""
    x0, y0, x1, y1 = (
        max(small[0], big[0]),
        max(small[1], big[1]),
        min(small[2], big[2]),
        min(small[3], big[3]),
    )
    a = max(1e-6, (small[2] - small[0]) * (small[3] - small[1]))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) / a


class Faults:
    """Injected detector faults: each detection call is dropped with `drop`, and with `false_box` a box of a small
    object's size with a high objectness is added somewhere on the floor band of the image."""

    def __init__(self, drop: float = 0.0, false_box: float = 0.0, seed: int = 0):
        self.drop, self.false_box = drop, false_box
        self.rng = np.random.default_rng(seed)
        self.dropped = self.added = 0

    def __call__(self, det: dict, h: int, w: int) -> dict:
        if self.drop and self.rng.random() < self.drop:
            self.dropped += 1
            return {k: v[:0] for k, v in det.items()}
        if self.false_box and self.rng.random() < self.false_box:
            self.added += 1
            bw, bh = self.rng.uniform(20, 120), self.rng.uniform(8, 40)
            x0, y0 = self.rng.uniform(0, w - bw), self.rng.uniform(h * 0.6, h - bh)
            det = {
                "boxes": np.vstack([det["boxes"], [[x0, y0, x0 + bw, y0 + bh]]]),
                "obj": np.append(det["obj"], 0.6),
                "scores": np.vstack([det["scores"], np.full((1, det["scores"].shape[1]), 0.3)]),
            }
        return det


def container_box(
    det: dict, idx: list[int], threshold: float, last_box=None, other_idx: list[list[int]] | None = None
) -> tuple[np.ndarray, float] | None:
    """The target container's box: best of its prompts >= threshold and above every other container class
    (other_idx: the prompts of each other container; "green box" scores up to 0.5 on the blue box, "blue box" more),
    after NMS; the one overlapping the last box first."""
    if not len(det["boxes"]):
        return None
    s = det["scores"][:, idx].max(1)
    ok = s >= threshold
    for o in other_idx or []:
        ok &= s > det["scores"][:, o].max(1)
    ok = np.nonzero(ok)[0]
    if not len(ok):
        return None
    keep = [ok[k] for k in nms(det["boxes"][ok], s[ok])]
    if last_box is not None:
        keep.sort(key=lambda k: -box_iou(det["boxes"][k], last_box))
    k = keep[0]
    return det["boxes"][k], float(s[k])


def small_boxes(
    det: dict,
    idx: list[int],
    obj_threshold: float,
    prompt_threshold: float,
    exclude: list[np.ndarray],
    max_n: int | None = 6,
    size: tuple[int, int] = (640, 480),
    border: int = 3,
) -> list[int]:
    """Boxes of small objects: objectness >= obj_threshold or a small-object prompt >= prompt_threshold; NMS; not
    mostly inside an excluded box (the container); not touching the left, right or bottom image edge (a cut object:
    its floor size and middle are wrong); at most max_n by score (None: all)."""
    if not len(det["boxes"]):
        return []
    s = np.maximum(det["obj"], det["scores"][:, idx].max(1) * obj_threshold / max(prompt_threshold, 1e-6))
    ok = np.nonzero(s >= obj_threshold)[0]
    w, h = size
    ok = [
        k
        for k in ok
        if all(covered(det["boxes"][k], e) < 0.5 for e in exclude)
        and det["boxes"][k][0] > border
        and det["boxes"][k][2] < w - border
        and det["boxes"][k][3] < h - border
    ]
    if not ok:
        return []
    keep = [ok[k] for k in nms(det["boxes"][ok], s[ok], 0.4)]
    return keep[:max_n]


def box_near(cam, box: np.ndarray, gate, margin: float = 0.15) -> bool:
    """The floor point under the middle of the box's bottom edge (the near edge of an object lying on the floor, the
    foot of anything standing on it) passes gate(right, forward, margin); False above the horizon."""
    p = floor_points_cam(cam, np.array([(box[0] + box[2]) / 2]), np.array([float(box[3])]))
    return bool(len(p)) and bool(gate(float(p[0, 0]), float(p[0, 1]), margin))


def near_small_boxes(
    det: dict,
    idx: list[int],
    obj_threshold: float,
    prompt_threshold: float,
    exclude: list[np.ndarray],
    cam,
    gate,
    max_n: int = 6,
    size: tuple[int, int] = (640, 480),
) -> tuple[list[int], list[int]]:
    """Stage 2's boxes: small_boxes, then only those near the search zone (box_near), then the best max_n by score.
    The geometry comes before the cap: on real front frames at the 0.05 threshold OWLv2 gives some 20 boxes (the arm,
    a container, marks on a wall), and the best 6 by score alone left out labelled objects. Returns (kept,
    every small box)."""
    every = small_boxes(det, idx, obj_threshold, prompt_threshold, exclude, max_n=None, size=size)
    return [k for k in every if box_near(cam, det["boxes"][k], gate)][:max_n], every


def mask_floor_stats(cam, mask: np.ndarray, height: float) -> dict | None:
    """Floor statistics of a mask in a camera with a floor_point model: middle (right, forward) of the pixels
    back-projected to `height` and the extent along the robot's right and forward axes (p5..p95)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    pts = floor_points_cam(cam, xs + 0.5, ys + 0.5, height)
    if len(pts) < 3:
        return None
    lo, hi = np.percentile(pts, 5, 0), np.percentile(pts, 95, 0)
    return {"middle": pts.mean(0), "extent": hi - lo, "n": len(pts)}


def floor_contact(
    cam, mask: np.ndarray, half_depth: float, near_pct: float = 20.0
) -> tuple[float, float] | None:
    """(right, forward) of the middle of an object lying on the floor, from the bottom edge of its mask: per image
    column the lowest mask pixel, back-projected onto the floor (z = 0). No height assumption: the front camera looks
    at the floor at 6-10 deg, where 1 cm of assumed height moves a point 6 cm. Parts lifted off the floor (a shaft
    resting on its handle) only look farther, so the near edge is a low percentile of the forward values; the middle
    is half the class depth beyond it."""
    cols = np.nonzero(mask.any(0))[0]
    if len(cols) < 2:
        return None
    rows = mask.shape[0] - 1 - np.argmax(mask[::-1, cols], 0)
    pts = floor_points_cam(cam, cols + 0.5, rows + 1.0, 0.0)
    if len(pts) < 2:
        return None
    return float(pts[:, 0].mean()), float(np.percentile(pts[:, 1], near_pct) + half_depth)


def floor_points_cam(cam, u: np.ndarray, v: np.ndarray, height: float = 0.0) -> np.ndarray:
    """(N,) pixels -> (M, 2) base-frame (right, forward) on the plane `height` m above the floor (pinhole `cam`)."""
    d = np.stack([(u - cam.cx) / cam.f, -(v - cam.cy) / cam.f, -np.ones_like(u, float)], 1) @ cam.r_bc.T
    d = d[d[:, 2] < -1e-6]
    s = (cam.t_bc[2] - (height - cam.root_z)) / -d[:, 2]
    return (cam.t_bc + s[:, None] * d)[:, :2]


class WristCamera(FrontCamera):
    """The wrist camera as a fixed pinhole in the base frame, for the arm pose the sim is in now (call it with the arm
    at rest). On the real robot this pose comes from a one-time floor calibration of the rest pose."""

    def __init__(self, sim):  # noqa: D107  (FrontCamera's model, other camera)
        import mujoco  # noqa: PLC0415

        m, d = sim.model, sim.data
        mujoco.mj_forward(m, d)
        cid = m.camera("wrist").id
        self.w, self.h = (int(v) for v in m.cam_resolution[cid])
        self.f = (self.h / 2) / math.tan(math.radians(m.cam_fovy[cid]) / 2)
        b = m.body("base").id
        rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        self.r_bc = rb.T @ d.cam_xmat[cid].reshape(3, 3)
        self.t_bc = rb.T @ (d.cam_xpos[cid] - pb)
        self.root_z = float(pb[2])
        self.cx, self.cy = self.w / 2, self.h / 2


def rotate_camera(cam, k: int):
    """The pinhole model of np.rot90(image, k) (k quarter turns counter-clockwise) of the image of `cam`."""
    c = copy.copy(cam)
    m = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for _ in range(k % 4):  # pixel (u, v) -> (v, w - u)
        c.r_bc, c.cx, c.cy, c.w, c.h = c.r_bc @ m, c.cy, c.w - c.cx, c.h, c.w
    return c


def upright_turns(cam) -> int:
    """The quarter turns (np.rot90) that bring the floor's up nearest to the image's up."""
    return max(range(4), key=lambda k: float((rotate_camera(cam, k).r_bc.T @ np.array([0.0, 0.0, 1.0]))[1]))


class Track:
    """One target in the odometry frame. update() takes an estimate (forward, right, yaw_deg) of the image taken at
    the odometry pose `at`; get() gives it in the current robot frame, or None `lost_s` after the last update.
    Odometry: x forward, y left, theta CCW (rad), integrated from the commanded-and-measured base velocities."""

    def __init__(self, lost_s: float = 1.0, blend: float = 0.6, jump: float = 0.15, fps: int = 30):
        self.lost_n, self.blend, self.jump, self.fps = round(lost_s * fps), blend, jump, fps
        self.pose = np.zeros(3)  # odometry pose of the robot now
        self.p: np.ndarray | None = None  # target point, odometry frame (x, y)
        self.phi: float | None = None  # heading that faces the target's wall, odometry frame (rad)
        self.age = 0
        self.pending_far = 0
        self.updates = 0

    def step(self, odo_vel: np.ndarray) -> None:
        dt, th = 1.0 / self.fps, self.pose[2]
        self.pose += [
            (math.cos(th) * odo_vel[0] - math.sin(th) * odo_vel[1]) * dt,
            (math.sin(th) * odo_vel[0] + math.cos(th) * odo_vel[1]) * dt,
            math.radians(odo_vel[2]) * dt,
        ]
        self.age += 1

    @staticmethod
    def to_odo(est: dict, at: np.ndarray) -> tuple[np.ndarray, float]:
        th = at[2]
        f, r = est["forward"], est["right"]  # robot frame: forward = x, left = -right
        p = at[:2] + np.array([math.cos(th) * f + math.sin(th) * r, math.sin(th) * f - math.cos(th) * r])
        return p, th + math.radians(est["yaw_deg"])

    def update(self, est: dict, at: np.ndarray) -> None:
        p, phi = self.to_odo(est, at)
        if self.p is not None and np.linalg.norm(p - self.p) > self.jump and self.age < self.lost_n:
            self.pending_far += 1  # another instance or an outlier: replace only if it persists
            if self.pending_far < 2:
                return
        if self.p is None or self.pending_far >= 2 or self.age >= self.lost_n:
            self.p, self.phi = p, phi
        else:
            a = self.blend
            self.p = a * p + (1 - a) * self.p
            self.phi = self.phi + a * math.atan2(math.sin(phi - self.phi), math.cos(phi - self.phi))
        self.pending_far, self.age = 0, 0
        self.updates += 1

    def get(self) -> dict | None:
        if self.p is None or self.age >= self.lost_n:
            return None
        th = self.pose[2]
        d = self.p - self.pose[:2]
        f = math.cos(th) * d[0] + math.sin(th) * d[1]
        left = -math.sin(th) * d[0] + math.cos(th) * d[1]
        psi = math.degrees(math.atan2(math.sin(self.phi - th), math.cos(self.phi - th)))
        return {"forward": float(f), "right": float(-left), "yaw_deg": float(psi)}
